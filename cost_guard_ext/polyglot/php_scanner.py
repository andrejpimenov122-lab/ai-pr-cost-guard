"""Conservative, standard-library-only PHP OpenAI / Laravel Prism scanner.

This is a lexical scan, not a PHP interpreter. Dynamic configuration, container
bindings and configuration in other files cannot be resolved. Findings describe
controls visible in the supplied source only.
"""
from __future__ import annotations

import math
import re
from bisect import bisect_right
from dataclasses import dataclass

__all__ = ["scan_php_source"]


@dataclass(frozen=True)
class _Token:
    value: str
    offset: int
    kind: str = "code"


_LEX = re.compile(
    r"(?P<comment>//[^\n]*|/\*[\s\S]*?(?:\*/|$)|\#(?!\[)[^\n]*)"
    r"|(?P<string>'(?:\\[\s\S]|[^'\\])*'|\"(?:\\[\s\S]|[^\"\\])*\"|`(?:\\[\s\S]|[^`\\])*`)"
    r"|(?P<word>\$?[a-zA-Z_\x80-\uffff][\w\x80-\uffff]*)"
    r"|(?P<number>\d[\d_]*(?:\.\d[\d_]*)?(?:[eE][+-]?\d+)?)"
    r"|(?P<operator>\?->|->|::|=>)|(?P<other>\S)"
)
_CAPS = {"maxtokens", "maxoutputtokens", "max_tokens", "max_completion_tokens", "max_output_tokens"}
_TIMEOUTS = {"timeout", "withtimeout", "request_timeout", "http_timeout"}


def _tokens(source: str) -> list[_Token]:
    # Treat heredoc/nowdoc bodies as strings, preserving their source offsets.
    heredoc = re.compile(r"<<<[ \t]*(['\"]?)([A-Za-z_]\w*)\1[^\n]*\n")
    result: list[_Token] = []
    pos = 0
    while pos < len(source):
        match = _LEX.search(source, pos)
        if match is None:
            break
        start = match.start()
        if source.startswith("<<<", start):
            header = heredoc.match(source, start)
            if header:
                end = re.search(r"(?m)^[ \t]*" + re.escape(header[2]) + r"\b", source[header.end():])
                stop = header.end() + end.end() if end else len(source)
                result.append(_Token("", start, "string"))
                pos = stop
                continue
        pos = match.end()
        kind = match.lastgroup
        if kind != "comment":
            value = match[0]
            if kind == "string":
                value = value[1:-1]
            result.append(_Token(value, start, kind or "code"))
    return result


def _positive(value: list[_Token]) -> bool:
    if not value:
        return False
    text = "".join(t.value for t in value).lower().replace("_", "")
    if text in {"null", "false", "true", "inf", "infinity", "nan", ""}:
        return False
    try:
        number = float(text)
    except ValueError:
        # Unknown expressions count as explicit controls, except negative literals.
        return not (text.startswith("-") or value[0].kind == "string")
    return math.isfinite(number) and number > 0


def _controls(tokens: list[_Token], pairs: dict[int, int]) -> tuple[bool, bool]:
    cap = timeout = False
    for i, token in enumerate(tokens):
        key = token.value.lower()
        if key not in _CAPS | _TIMEOUTS:
            continue
        if i + 1 >= len(tokens):
            continue
        sep = tokens[i + 1].value
        # Only array keys, named arguments and fluent methods are controls.
        if sep in {"=>", ":"}:
            j = i + 2
            stop = j
            while stop < len(tokens) and tokens[stop].value not in {",", "]", ")", ";"}:
                stop += 1
            value = tokens[j:stop]
        elif sep == "(" and i and tokens[i - 1].value in {"->", "?->"}:
            end = pairs.get(i + 1)
            if end is None:
                continue
            value = tokens[i + 2:end]
        else:
            continue
        if _positive(value):
            cap |= key in _CAPS
            timeout |= key in _TIMEOUTS
    return cap, timeout


def scan_php_source(source: str, filename: str = 'app.php') -> list[dict]:
    """Return COST-003/004 findings for missing token caps / HTTP timeouts.

    Recognizes OpenAI::client(...) and Prism::text() (also fully qualified),
    chained calls, and subsequent calls on directly assigned client variables.
    Positive literals and explicit dynamic expressions are accepted as controls;
    zero, negative, null and false controls are treated as unbounded.
    """
    if not isinstance(source, str) or not source.strip():
        return []
    tokens = _tokens(source)
    pairs: dict[int, int] = {}
    stack: list[int] = []
    for i, token in enumerate(tokens):
        if token.kind == "string":
            continue
        if token.value in {"(", "[", "{"}:
            stack.append(i)
        elif token.value in {")", "]", "}"}:
            if stack and tokens[stack[-1]].value == {")": "(", "]": "[", "}": "{"}[token.value]:
                pairs[stack.pop()] = i

    def chain_end(i: int) -> int:
        end = pairs.get(i + 3, i + 3)
        while end + 3 < len(tokens) and tokens[end + 1].value in {"->", "?->"} and tokens[end + 3].value == "(":
            closing = pairs.get(end + 3)
            if closing is None:
                break
            end = closing
        return end

    def controls(start: int, end: int) -> tuple[bool, bool]:
        local_pairs = {a - start: b - start for a, b in pairs.items() if start <= a <= b <= end}
        return _controls(tokens[start:end + 1], local_pairs)

    # Each entry is a root call, its safeguards, and whether it was used later.
    roots: list[dict] = []
    bindings: dict[str, dict] = {}
    calls: list[tuple[int, int, str, str, bool, bool]] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.kind == "word" and i + 3 < len(tokens):
            name = token.value.lower()
            is_root = (tokens[i + 1].value == "::" and
                       (name, tokens[i + 2].value.lower()) in {("openai", "client"), ("prism", "text")} and
                       tokens[i + 3].value == "(" and i + 3 in pairs)
            if is_root:
                end = chain_end(i)
                cap, timeout = controls(i, end)
                sdk = "openai" if name == "openai" else "prism"
                root = dict(start=i, end=end, sdk=sdk, cap=cap, timeout=timeout, used=False)
                roots.append(root)
                if i >= 2 and tokens[i - 1].value == "=" and tokens[i - 2].value.startswith("$"):
                    bindings[tokens[i - 2].value] = root
                i = end + 1
                continue
            if name.startswith("$") and i + 1 < len(tokens) and tokens[i + 1].value == "=":
                bindings.pop(token.value, None)
            if token.value in bindings and tokens[i + 1].value in {"->", "?->"} and tokens[i + 3].value == "(" and i + 3 in pairs:
                root = bindings[token.value]
                end = chain_end(i)
                methods = {tokens[j].value.lower() for j in range(i + 2, end) if tokens[j - 1].value in {"->", "?->"}}
                if methods & {"create", "createstreamed", "generate", "astext", "asstream", "asresponse"}:
                    cap, timeout = controls(i, end)
                    calls.append((i, end, root["sdk"], token.value, cap or root["cap"], timeout or root["timeout"]))
                    root["used"] = True
                i = end + 1
                continue
        i += 1
    for root in roots:
        if not root["used"]:
            calls.append((root["start"], root["end"], root["sdk"], "OpenAI::client" if root["sdk"] == "openai" else "Prism::text", root["cap"], root["timeout"]))
    newlines = [-1] + [m.start() for m in re.finditer("\n", source)]
    findings: list[dict] = []
    for start, end, sdk, call, cap, timeout in calls:
        offset = tokens[start].offset
        line = bisect_right(newlines, offset)
        for rule, severity, present, message, fix in (
            ("COST-003", "MEDIUM", cap, "missing a bounded output token limit", "Set maxTokens(...) or a positive max_tokens/max_completion_tokens option."),
            ("COST-004", "LOW", timeout, "missing a finite HTTP timeout", "Configure a positive HTTP timeout, for example withClientOptions(['timeout' => 30])."),
        ):
            if not present:
                findings.append(dict(rule=rule, severity=severity, confidence="high", file=filename,
                                     line=line, end_line=bisect_right(newlines, tokens[end].offset),
                                     column=offset - newlines[line - 1], call=call, sdk=sdk,
                                     message=f"PHP {sdk} call '{call}' is {message}.", suggested_fix=fix))
    return sorted(findings, key=lambda f: (f["line"], f["column"], f["rule"]))
