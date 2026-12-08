"""Offline A111 checks for paid LLM secrets in pull_request_target workflows.

Uses a small, non-executing YAML structural reader, not a full YAML loader.
Block/flow mappings, lists, quoted keys and block scalars are supported. Unknown
conditions are treated as potentially runnable; only provable fork exclusions
suppress findings. Repository settings and reusable workflow bodies are unknown.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re

__all__ = ["scan_github_workflow"]


@dataclass
class _Node:
    key: str
    value: str
    line: int
    children: list[_Node] = field(default_factory=list)

    def get(self, key: str) -> _Node | None:
        return next((n for n in reversed(self.children) if n.key == key), None)


def _split(text: str, delimiter: str) -> list[str]:
    """Split outside quotes, flow containers, and Actions expressions."""
    parts, start, depth, quote, i = [], 0, 0, '', 0
    while i < len(text):
        char = text[i]
        if quote:
            if char == '\\' and quote == '"':
                i += 2
                continue
            if char == quote:
                if i + 1 < len(text) and text[i + 1] == quote:
                    i += 2
                    continue
                quote = ''
        elif char in "\"'":
            quote = char
        elif char in '([{':
            depth += 1
        elif char in ')]}':
            depth -= 1
        elif depth == 0 and text.startswith(delimiter, i):
            parts.append(text[start:i].strip())
            start = i + len(delimiter)
            i = start
            continue
        i += 1
    return parts + [text[start:].strip()]


def _unquote(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1].replace("''", "'")
    return text


def _comment(text: str) -> str:
    # YAML comments must be separated from a plain scalar by whitespace.
    quote = ''
    i = 0
    while i < len(text):
        c = text[i]
        if quote:
            if c == '\\' and quote == '"':
                i += 2
                continue
            if c == quote:
                if i + 1 < len(text) and text[i + 1] == quote:
                    i += 2
                    continue
                quote = ''
        elif c in "\"'":
            quote = c
        elif c == '#' and (i == 0 or text[i - 1].isspace()):
            return text[:i].rstrip()
        i += 1
    return text.rstrip()


def _flow(node: _Node) -> None:
    value = node.value.strip()
    if value.startswith('{') and value.endswith('}'):
        for part in _split(value[1:-1], ','):
            pair = _split(part, ':')
            if len(pair) >= 2:
                child = _Node(_unquote(pair[0]), ':'.join(pair[1:]).strip(), node.line)
                _flow(child)
                node.children.append(child)
    elif value.startswith('[') and value.endswith(']'):
        for part in _split(value[1:-1], ','):
            child = _Node('-', part, node.line)
            _flow(child)
            node.children.append(child)


def _read(source: str) -> _Node:
    root = _Node('', '', 1)
    stack = [(-1, root)]
    lines = source.splitlines()
    i = 0
    while i < len(lines):
        raw = lines[i]
        line = i + 1
        i += 1
        text = _comment(raw.lstrip(' '))
        indent = len(raw) - len(raw.lstrip(' '))
        if not text or text in ('---', '...'):
            continue
        # Indentless sequences ("steps:\n- run:") are valid YAML.
        sequence = text == '-' or text.startswith('- ')
        while len(stack) > 1 and (stack[-1][0] > indent or
                (stack[-1][0] == indent and not
                 (sequence and stack[-1][1].key != '-' and not stack[-1][1].value))):
            stack.pop()
        parent = stack[-1][1]
        if sequence:
            item = _Node('-', '', line)
            parent.children.append(item)
            stack.append((indent, item))
            parent = item
            text = text[1:].strip()
            indent += 2
        pair = _split(text, ':')
        if len(pair) < 2:
            parent.value = _unquote(text)
            _flow(parent)
            continue
        node = _Node(_unquote(pair[0]), ':'.join(pair[1:]).strip(), line)
        parent.children.append(node)
        stack.append((indent, node))
        if re.fullmatch(r'[|>][+\-0-9]*', node.value):
            chunks = []
            while i < len(lines):
                following = lines[i]
                level = len(following) - len(following.lstrip(' '))
                if following.strip() and level <= indent:
                    break
                chunks.append(following.strip())
                i += 1
            node.value = '\n'.join(chunks)
        else:
            _flow(node)
    return root


def _possible(condition: str) -> set[bool]:
    """Abstract boolean evaluation assuming the PR is from an external fork."""
    text = _unquote(condition).strip()
    if text.startswith('${{') and text.endswith('}}'):
        text = text[3:-2].strip()
    # Strip only parentheses enclosing the entire expression. _split handles
    # quotes as well, so parentheses inside a string cannot create a safe guard.
    while text.startswith('(') and text.endswith(')'):
        if len(_split(text, '&&')) > 1 or len(_split(text, '||')) > 1:
            break
        depth, quote, end = 0, '', -1
        for index, char in enumerate(text):
            if quote:
                if char == quote:
                    quote = ''
            elif char in "\"'":
                quote = char
            elif char == '(':
                depth += 1
            elif char == ')':
                depth -= 1
                if depth == 0:
                    end = index
                    break
        if end != len(text) - 1:
            break
        text = text[1:-1].strip()
    for operator in ('||', '&&'):
        parts = _split(text, operator)
        if len(parts) > 1:
            result = _possible(parts[0])
            for part in parts[1:]:
                rhs = _possible(part)
                result = {(a or b) if operator == '||' else (a and b)
                          for a in result for b in rhs}
            return result
    if text.startswith('!') and not text.startswith('!='):
        return {not value for value in _possible(text[1:])}
    compact = re.sub(r'\s+', '', text).lower()
    # Bracket notation is equivalent to property access in Actions expressions.
    compact = re.sub(r"\[['\"]([a-z_][a-z_0-9]*)['\"]\]", r'.\1', compact)
    fork = 'github.event.pull_request.head.repo.fork'
    if compact in ('true', 'always()', 'success()', fork):
        return {True} if compact != 'success()' else {True, False}
    if compact in ('false', 'null', '0', "''", '""'):
        return {False}
    comparison = re.fullmatch(r'(.+?)(==|!=)(.+)', compact)
    if comparison:
        left, op, right = comparison.groups()
        if right == fork:
            left, right = right, left
        truth = None
        if left == fork and right in ('true', 'false'):
            truth = right == 'true'
        head = 'github.event.pull_request.head.repo.full_name'
        base = {'github.repository', 'github.event.pull_request.base.repo.full_name'}
        if (left == head and right in base) or (right == head and left in base):
            truth = False
        if left == 'github.event_name' and right in ("'pull_request_target'", '"pull_request_target"'):
            truth = True
        if truth is not None:
            return {truth if op == '==' else not truth}
    return {True, False}


def _runnable(node: _Node) -> bool:
    condition = node.get('if')
    return condition is None or True in _possible(condition.value)


def _secrets(node: _Node):
    # Match actual Actions secret references, including bracket access. Merely
    # naming an env variable or mentioning a secret in a comment is insufficient.
    pattern = re.compile(
        r"\bsecrets\s*(?:\.\s*(OPENAI_API_KEY|ANTHROPIC_API_KEY)\b|"
        r"\[\s*['\"](OPENAI_API_KEY|ANTHROPIC_API_KEY)['\"]\s*\])", re.I)
    for expression in re.finditer(r'\$\{\{([\s\S]*?)\}\}', node.value):
        # Mask string literals so echoing a literal secret reference is harmless.
        body = expression[1]
        for match in pattern.finditer(body):
            literals = re.finditer(r"'(?:[^']|'')*'|\"(?:[^\"\\]|\\.)*\"", body)
            if any(literal.start() <= match.start() < literal.end() for literal in literals):
                continue
            yield (match[1] or match[2]).upper(), node
    for child in node.children:
        yield from _secrets(child)


def scan_github_workflow(source: str, filename: str = 'ci.yml') -> list[dict]:
    """Report A111 exposures reachable by external pull_request_target forks.

    Findings use one-based source lines and never include credential values.
    Job/step ``if`` restrictions are respected independently; checkout is not
    required because attacker-controlled PR input can also cause paid API use.
    This is a conservative static check, not a complete YAML/Actions validator.
    """
    if not isinstance(source, str) or not source.strip():
        return []
    root = _read(source)
    trigger = root.get('on')
    if trigger is None:
        return []
    events = {_unquote(trigger.value)} | {c.key if c.key != '-' else _unquote(c.value)
                                            for c in trigger.children}
    if 'pull_request_target' not in events:
        return []
    jobs = root.get('jobs')
    if jobs is None:
        return []
    findings, seen = [], set()

    def emit(container: _Node, job: str, step: str = '') -> None:
        for secret, location in _secrets(container):
            identity = (location.line, secret, job, step)
            if identity in seen:
                continue
            seen.add(identity)
            findings.append({
                'rule': 'A111', 'severity': 'HIGH', 'confidence': 'high',
                'file': filename, 'line': location.line, 'end_line': location.line,
                'column': 1, 'job': job, 'step': step, 'secret': secret,
                'message': f'pull_request_target exposes {secret} to a job reachable by external forks.',
                'suggested_fix': 'Require github.event.pull_request.head.repo.full_name == github.repository '
                                 'on the job or every secret-bearing step; keep paid credentials out of untrusted PR execution.',
            })

    for job in jobs.children:
        if not _runnable(job):
            continue
        steps = job.get('steps')
        active = [s for s in steps.children if _runnable(s)] if steps else []
        if steps is not None and not active:
            continue
        env = root.get('env')
        if env:
            emit(env, job.key)
        for field_node in job.children:
            if field_node.key not in ('steps', 'if'):
                emit(field_node, job.key)
        for index, step in enumerate(active, 1):
            name = step.get('name') or step.get('id')
            emit(step, job.key, _unquote(name.value) if name else str(index))
    return sorted(findings, key=lambda f: (f['line'], f['job'], f['step'], f['secret']))
