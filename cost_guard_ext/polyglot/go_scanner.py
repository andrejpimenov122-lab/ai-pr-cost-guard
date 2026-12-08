"""Dependency-free, conservative Go OpenAI/Anthropic FinOps checks.

This is a lexical scanner, not a Go type checker. It follows local assignments
and lexical scopes, but does not infer deadlines supplied by callers or inspect
helper implementations in other files. Findings never include source or keys.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

__all__ = ["scan_go_source"]


@dataclass(frozen=True)
class _Token:
    value: str
    kind: str
    line: int
    column: int


_LEX = re.compile(
    r"(?P<space>\s+)|(?P<comment>//[^\n]*|/\*[\s\S]*?(?:\*/|$))"
    r'|(?P<string>"(?:\\[\s\S]|[^"\\])*"|`[^`]*`|\'(?:\\.|[^\'\\])*\')'
    r"|(?P<ident>[^\W\d]\w*)|(?P<number>\d[\w.]*)"
    r"|(?P<punct>:=|==|!=|<=|>=|\+\+|--|&&|\|\||.)",
    re.UNICODE,
)
_KEY = re.compile(r"\bsk-(?:ant-|proj-|svcacct-)?[A-Za-z0-9_-]{20,}\b")
_CAPS = {"MaxTokens", "MaxCompletionTokens"}


def _tokens(source: str) -> list[_Token]:
    result = []
    line = column = 1
    for match in _LEX.finditer(source):
        value = match.group()
        kind = match.lastgroup
        if kind not in {"space", "comment"}:
            result.append(_Token(value, kind or "punct", line, column))
        lines = value.count("\n")
        if lines:
            line += lines
            column = len(value.rsplit("\n", 1)[1]) + 1
        else:
            column += len(value)
    return result


def _structure(tokens: list[_Token]) -> tuple[dict[int, int], list[tuple[int, ...]]]:
    pairs: dict[int, int] = {}
    stack: list[int] = []
    braces: list[int] = []
    scopes = []
    for i, token in enumerate(tokens):
        scopes.append(tuple(braces))
        if token.kind != "punct":
            continue
        if token.value in {"(", "[", "{"}:
            stack.append(i)
            if token.value == "{":
                braces.append(i)
        elif token.value in {")", "]", "}"}:
            if stack and tokens[stack[-1]].value == {")": "(", "]": "[", "}": "{"}[token.value]:
                start = stack.pop()
                pairs[start] = i
            if token.value == "}" and braces:
                braces.pop()
    return pairs, scopes


def _parts(tokens: list[_Token], pairs: dict[int, int], start: int, end: int) -> list[tuple[int, int]]:
    result = []
    left = i = start
    while i < end:
        if i in pairs:
            i = pairs[i] + 1
            continue
        if tokens[i].value == "," and tokens[i].kind == "punct":
            result.append((left, i))
            left = i + 1
        i += 1
    if left < end:
        result.append((left, end))
    return result


def scan_go_source(source: str, filename: str = "main.go") -> list[dict]:
    """Return COST-001..004 findings, ordered by source location and rule.

    Recognizes ``receiver.CreateChatCompletion(ctx, request)`` and
    ``receiver.Messages.New(ctx, params)``. Reports literal ``for {}`` loops,
    absent/invalid MaxTokens, missing context.WithTimeout on the actual context
    argument, and hardcoded OpenAI/Anthropic keys in Go string literals.
    """
    if not isinstance(source, str) or not source.strip():
        return []
    tokens = _tokens(source)
    pairs, scopes = _structure(tokens)
    findings: list[dict] = []

    def emit(rule: str, index: int, end: int, message: str, fix: str, **extra: str) -> None:
        token = tokens[index]
        findings.append({
            "rule": rule,
            "severity": {"COST-001": "HIGH", "COST-002": "HIGH", "COST-003": "MEDIUM", "COST-004": "LOW"}[rule],
            "confidence": "high", "file": filename,
            "line": token.line, "end_line": tokens[end].line,
            "column": token.column, "message": message,
            "suggested_fix": fix, **extra,
        })

    for i, token in enumerate(tokens):
        if token.kind != "string" or not token.value.startswith(('"', '`')):
            continue
        # Decode Go hexadecimal/Unicode escapes without depending on a Go parser.
        value = token.value[1:-1]
        if token.value.startswith('"'):
            def decode(match: re.Match) -> str:
                try:
                    return chr(int(match.group()[2:], 16))
                except ValueError:
                    return ""
            value = re.sub(r"\\(?:x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8})", decode, value)
        for match in _KEY.finditer(value):
            key = match.group()
            suffix = re.sub(r"^sk-(?:ant-|proj-|svcacct-)?", "", key)
            if set(suffix.lower().strip("-_")) <= {"x", "*"} or any(
                marker in key.upper() for marker in ("YOUR_", "REPLACE_ME", "PLACEHOLDER", "INSERT_", "EXAMPLE_KEY")
            ):
                continue
            provider = "Anthropic" if key.startswith("sk-ant-") else "OpenAI"
            emit("COST-001", i, i, f"Hardcoded {provider} API key detected (redacted).",
                 "Rotate the key and load credentials from an environment variable.", sdk=provider.lower())

    # Assignment records retain declaration scope and source order. Multi-result
    # WithTimeout binds its context to the first name, never to the cancel func.
    bindings: dict[str, list[tuple[int, tuple[int, ...], int, int]]] = {}
    for i, token in enumerate(tokens):
        if token.value not in {"=", ":="} or token.kind != "punct" or i == 0:
            continue
        left = i - 1
        while left > 0 and tokens[left - 1].line == tokens[left].line and tokens[left - 1].value not in {";", "{", "}"}:
            left -= 1
        lhs = tokens[left:i]
        # Only an assignable identifier/member chain (plus optional var/type).
        names = [j for j in range(left, i) if tokens[j].kind == "ident"]
        if not names:
            continue
        if lhs[0].value in {"var", "const"}:
            name = tokens[left + 1].value if left + 1 < i else ""
        elif any(t.value == "," for t in lhs):
            name = tokens[names[0]].value
        else:
            j = i - 1
            if tokens[j].kind != "ident":
                continue
            name = tokens[j].value
            while j >= 2 and tokens[j - 1].value == "." and tokens[j - 2].kind == "ident":
                name = tokens[j - 2].value + "." + name
                j -= 2
        start = end = i + 1
        while end < len(tokens):
            if tokens[end].value in {";", "}"}:
                break
            if end > start and tokens[end].line > tokens[end - 1].line:
                # Go expressions may continue after an operator/comma/dot.
                if tokens[end - 1].value not in {",", ".", "+", "-", "*", "/", "=", ":="}:
                    break
            if end in pairs:
                end = pairs[end] + 1
            else:
                end += 1
        bindings.setdefault(name, []).append((i, scopes[i], start, end))

    def lookup(name: str, at: int) -> tuple[int, int] | None:
        visible = [record for record in bindings.get(name, [])
                   if record[0] < at and scopes[at][:len(record[1])] == record[1]]
        if not visible:
            return None
        record = max(visible, key=lambda item: (len(item[1]), item[0]))
        return record[2], record[3]

    def unwrap(start: int, end: int) -> tuple[int, int]:
        while start < end:
            if tokens[start].value == "&":
                start += 1
            elif tokens[start].value == "(" and pairs.get(start) == end - 1:
                start, end = start + 1, end - 1
            else:
                break
        return start, end

    def positive(start: int, end: int, seen: frozenset[str] = frozenset()) -> bool:
        start, end = unwrap(start, end)
        if start >= end or tokens[start].value in {"-", "nil", "false", "true"}:
            return False
        if end == start + 1:
            token = tokens[start]
            if token.kind == "number":
                try:
                    value = token.value.replace("_", "")
                    return (int(value, 0) if value.startswith(("0x", "0X", "0b", "0B", "0o", "0O")) else float(value)) > 0
                except ValueError:
                    return False
            if token.kind == "ident":
                bound = lookup(token.value, start)
                if bound and token.value not in seen:
                    return positive(*bound, seen | {token.value})
                return True  # A runtime-configured cap cannot be evaluated here.
            return False
        # A zero duration such as 0*time.Second is not a finite positive
        # timeout. The same applies to an output cap multiplied by zero.
        for j in range(start + 1, end):
            if tokens[j].value == "*":
                if not positive(start, j, seen) or not positive(j + 1, end, seen):
                    return False
        # SDKs wrap numeric parameters using openai.Int / anthropic.Int / F.
        for j in range(start, end):
            if tokens[j].value == "(" and pairs.get(j) == end - 1:
                return positive(j + 1, end - 1, seen)
        return True

    context_names = {"context"}
    for i, token in enumerate(tokens):
        if token.kind == "string" and token.value == '"context"' and i and tokens[i - 1].kind == "ident":
            if tokens[i - 1].value != "import":
                context_names.add(tokens[i - 1].value)

    def timed(start: int, end: int, seen: frozenset[str] = frozenset()) -> bool:
        start, end = unwrap(start, end)
        if start >= end:
            return False
        if end == start + 1 and tokens[start].kind == "ident":
            name = tokens[start].value
            bound = lookup(name, start)
            return bool(bound and name not in seen and timed(*bound, seen | {name}))
        if (end > start + 4 and tokens[start].value in context_names
                and tokens[start + 1].value == "." and tokens[start + 2].value in {"WithTimeout", "WithTimeoutCause"}
                and tokens[start + 3].value == "(" and start + 3 in pairs):
            args = _parts(tokens, pairs, start + 4, pairs[start + 3])
            return len(args) >= 2 and positive(*args[1])
        # Deriving a cancellable/value context preserves a parent's deadline.
        if (end > start + 4 and tokens[start].value in context_names
                and tokens[start + 1].value == "." and tokens[start + 2].value in {"WithCancel", "WithCancelCause", "WithValue"}
                and tokens[start + 3].value == "(" and start + 3 in pairs):
            args = _parts(tokens, pairs, start + 4, pairs[start + 3])
            return bool(args and timed(*args[0], seen))
        return False

    def capped(start: int, end: int, seen: frozenset[str] = frozenset()) -> bool:
        start, end = unwrap(start, end)
        if start >= end:
            return False
        if end == start + 1 and tokens[start].kind == "ident":
            name = tokens[start].value
            if name in seen:
                return False
            # Later field assignments override fields in the struct literal.
            for cap in _CAPS:
                field = lookup(name + "." + cap, start)
                if field:
                    return positive(*field)
            bound = lookup(name, start)
            return bool(bound and capped(*bound, seen | {name}))
        # Inspect only direct fields of the request, not nested message structs.
        brace = next((j for j in range(start, end) if tokens[j].value == "{" and tokens[j].kind == "punct"), None)
        if brace is None or brace not in pairs:
            return False
        for left, right in _parts(tokens, pairs, brace + 1, min(pairs[brace], end)):
            if right > left + 2 and tokens[left].value in _CAPS and tokens[left + 1].value == ":":
                if positive(left + 2, right):
                    return True
        return False

    loops = [(i, pairs[i + 1]) for i, token in enumerate(tokens[:-1])
             if token.kind == "ident" and token.value == "for"
             and tokens[i + 1].value == "{" and i + 1 in pairs]
    for i, token in enumerate(tokens):
        if token.kind != "ident":
            continue
        sdk = call = None
        if token.value == "CreateChatCompletion" and i >= 2 and tokens[i - 1].value == ".":
            sdk, call = "openai", "CreateChatCompletion"
        elif (token.value == "New" and i >= 2 and tokens[i - 1].value == "."
              and tokens[i - 2].value == "Messages"):
            sdk, call = "anthropic", "Messages.New"
        if sdk is None or i + 1 >= len(tokens) or tokens[i + 1].value != "(" or i + 1 not in pairs:
            continue
        close = pairs[i + 1]
        args = _parts(tokens, pairs, i + 2, close)
        extra = {"call": call, "sdk": sdk}
        for loop, loop_end in loops:
            if loop < i < loop_end:
                emit("COST-002", i, close, f"{call} runs inside an unbounded Go for loop (line {tokens[loop].line}).",
                     "Bound the iteration count or enforce a request/cost budget.", **extra)
                break
        if len(args) < 2 or not capped(*args[1]):
            emit("COST-003", i, close, f"{call} is missing a positive MaxTokens output cap.",
                 "Set MaxTokens to a positive bounded value in the request parameters.", **extra)
        if not args or not timed(*args[0]):
            emit("COST-004", i, close, f"{call} is missing context.WithTimeout on its request context.",
                 "Create a context.WithTimeout, defer cancel(), and pass that context to the call.", **extra)

    findings.sort(key=lambda item: (item["line"], item["column"], item["rule"]))
    return findings
