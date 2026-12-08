"""Dependency-free, conservative Kotlin Koog & OpenAI-Kotlin FinOps scanner.

This is a lexical scanner, not a Kotlin compiler. It inspects local bindings
and lexical scopes in the supplied source, and does not resolve types or
configurations across other files. Findings never include source or API keys.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re

__all__ = ["scan_kotlin_source"]


@dataclass(frozen=True)
class _Token:
    value: str
    kind: str
    line: int
    column: int
    end_line: int


_KEY_RE = re.compile(r"\bsk-(?:ant-|proj-|svcacct-)?[A-Za-z0-9_-]{20,}\b")
_IDENT_RE = re.compile(r"[^\W\d]\w*", re.UNICODE)
_NUMBER_RE = re.compile(
    r"0[xX][0-9a-fA-F_]+[uUlL]*|0[bB][01_]+[uUlL]*"
    r"|\d[\d_]*(?:\.\d[\d_]*)?(?:[eE][+-]?\d+)?[fFdDuUlL]*"
)
_MULTI_OPS = (
    "?.", "!!", "::", "->", "..", "==", "!=", "<=", ">=",
    "&&", "||", "+=", "-=", "*=", "/=", "%=", "++", "--",
)

_CAP_NAMES = {"maxTokens", "maxCompletionTokens", "maxOutputTokens", "max_tokens"}
_TIMEOUT_FIELDS = {"requestTimeoutMillis", "socketTimeoutMillis", "connectTimeoutMillis"}

_OPENAI_CHAT_CALLS = {"chatCompletion", "chatCompletions", "completion", "completions"}
_KOOG_EXEC_CALLS = {"execute", "executeStreaming"}
_KOOG_CLIENTS = {
    "OpenAILLMClient",
    "AnthropicLLMClient",
    "GoogleLLMClient",
    "OllamaClient",
    "SingleLLMPromptExecutor",
    "MultiLLMPromptExecutor",
    "simpleOpenAIExecutor",
    "simpleAnthropicExecutor",
    "simpleGoogleExecutor",
    "simpleOllamaExecutor",
    "AIAgent",
}
_CLIENT_CTORS = {"OpenAI", "OpenAIConfig"} | _KOOG_CLIENTS
_REQUEST_BUILDERS = {
    "chatCompletionRequest",
    "ChatCompletionRequest",
    "completionRequest",
    "CompletionRequest",
    "LLMParams",
    "OpenAIChatParams",
    "prompt",
}


def _advance_pos(text: str, line: int, column: int) -> tuple[int, int]:
    newlines = text.count("\n")
    if newlines:
        line += newlines
        column = len(text.rsplit("\n", 1)[1]) + 1
    else:
        column += len(text)
    return line, column


def _scan_raw_string(source: str, pos: int) -> tuple[int, str]:
    """Scan a Kotlin triple-quoted raw string starting at `pos`."""
    idx = pos + 3
    n = len(source)
    while idx < n:
        close = source.find('"""', idx)
        if close == -1:
            return n, source[pos + 3 :]
        end = close + 3
        # In Kotlin, extra quotes before closing """ belong to the string content.
        while end < n and source[end] == '"':
            end += 1
        return end, source[pos + 3 : end - 3]
    return n, source[pos + 3 :]


def _scan_quoted_string(source: str, pos: int) -> tuple[int, str]:
    """Scan a Kotlin double-quoted string starting at `pos`."""
    idx = pos + 1
    n = len(source)
    while idx < n:
        ch = source[idx]
        if ch == "\\":
            idx += 2
            continue
        if ch == '"':
            return idx + 1, source[pos + 1 : idx]
        if ch == "\n":
            return idx, source[pos + 1 : idx]
        if ch == "$" and idx + 1 < n and source[idx + 1] == "{":
            idx += 2
            depth = 1
            while idx < n and depth > 0:
                c = source[idx]
                if c == '"':
                    idx, _ = _scan_quoted_string(source, idx)
                elif c == "{":
                    depth += 1
                    idx += 1
                elif c == "}":
                    depth -= 1
                    idx += 1
                else:
                    idx += 1
            continue
        idx += 1
    return n, source[pos + 1 :]


def _tokens(source: str) -> list[_Token]:
    """Tokenize Kotlin source while skipping whitespace and nested comments."""
    result: list[_Token] = []
    n = len(source)
    pos = 0
    line = 1
    column = 1

    while pos < n:
        ch = source[pos]

        # Whitespace
        if ch.isspace():
            end = pos + 1
            while end < n and source[end].isspace():
                end += 1
            line, column = _advance_pos(source[pos:end], line, column)
            pos = end
            continue

        # Line comment
        if source.startswith("//", pos):
            end = source.find("\n", pos)
            if end == -1:
                end = n
            line, column = _advance_pos(source[pos:end], line, column)
            pos = end
            continue

        # Nested block comment
        if source.startswith("/*", pos):
            depth = 1
            idx = pos + 2
            while idx < n and depth > 0:
                if source.startswith("/*", idx):
                    depth += 1
                    idx += 2
                elif source.startswith("*/", idx):
                    depth -= 1
                    idx += 2
                else:
                    idx += 1
            line, column = _advance_pos(source[pos:idx], line, column)
            pos = idx
            continue

        # Triple-quoted raw string
        if source.startswith('"""', pos):
            end, raw_val = _scan_raw_string(source, pos)
            end_line, end_col = _advance_pos(source[pos:end], line, column)
            result.append(_Token(raw_val, "string", line, column, end_line))
            line, column = end_line, end_col
            pos = end
            continue

        # Double-quoted string
        if ch == '"':
            end, str_val = _scan_quoted_string(source, pos)
            end_line, end_col = _advance_pos(source[pos:end], line, column)
            result.append(_Token(str_val, "string", line, column, end_line))
            line, column = end_line, end_col
            pos = end
            continue

        # Char literal
        if ch == "'":
            idx = pos + 1
            while idx < n:
                if source[idx] == "\\":
                    idx += 2
                elif source[idx] in ("'", "\n"):
                    if source[idx] == "'":
                        idx += 1
                    break
                else:
                    idx += 1
            end_line, end_col = _advance_pos(source[pos:idx], line, column)
            result.append(_Token(source[pos:idx], "char", line, column, end_line))
            line, column = end_line, end_col
            pos = idx
            continue

        # Backtick-escaped identifier
        if ch == "`":
            end = source.find("`", pos + 1)
            nl = source.find("\n", pos + 1)
            if end == -1 or (nl != -1 and nl < end):
                end = pos + 1
                ident = "`"
            else:
                ident = source[pos + 1 : end]
                end += 1
            end_line, end_col = _advance_pos(source[pos:end], line, column)
            result.append(_Token(ident, "ident", line, column, end_line))
            line, column = end_line, end_col
            pos = end
            continue

        # Numbers
        if ch.isdigit():
            m = _NUMBER_RE.match(source, pos)
            if m:
                val = m.group()
                end = m.end()
                end_line, end_col = _advance_pos(val, line, column)
                result.append(_Token(val, "number", line, column, end_line))
                line, column = end_line, end_col
                pos = end
                continue

        # Identifiers / keywords
        m = _IDENT_RE.match(source, pos)
        if m:
            val = m.group()
            end = m.end()
            end_line, end_col = _advance_pos(val, line, column)
            result.append(_Token(val, "ident", line, column, end_line))
            line, column = end_line, end_col
            pos = end
            continue

        # Multi-character operators
        matched_op = None
        for op in _MULTI_OPS:
            if source.startswith(op, pos):
                matched_op = op
                break
        if matched_op:
            end = pos + len(matched_op)
            end_line, end_col = _advance_pos(matched_op, line, column)
            result.append(_Token(matched_op, "punct", line, column, end_line))
            line, column = end_line, end_col
            pos = end
            continue

        # Single-character punctuation
        end_line, end_col = _advance_pos(ch, line, column)
        result.append(_Token(ch, "punct", line, column, end_line))
        line, column = end_line, end_col
        pos += 1

    return result


def _structure(tokens: list[_Token]) -> dict[int, int]:
    """Build matching index pairs for (), [], and {}."""
    pairs: dict[int, int] = {}
    stack: list[int] = []
    matching = {")": "(", "]": "[", "}": "{"}
    for i, tok in enumerate(tokens):
        if tok.kind != "punct":
            continue
        if tok.value in ("(", "[", "{"):
            stack.append(i)
        elif tok.value in matching:
            if stack and tokens[stack[-1]].value == matching[tok.value]:
                pairs[stack.pop()] = i
    return pairs


def _call_span(tokens: list[_Token], pairs: dict[int, int], idx: int) -> tuple[int, int] | None:
    """Return (open_idx, close_idx) for a call `name(...)`, `name(...) { ... }`, or `name { ... }`."""
    n = len(tokens)
    pos = idx + 1
    # Skip optional type arguments `<...>` conservatively if balanced on the same call
    if pos < n and tokens[pos].value == "<":
        depth = 1
        scan = pos + 1
        while scan < n and depth > 0:
            if tokens[scan].value == "<":
                depth += 1
            elif tokens[scan].value == ">":
                depth -= 1
            elif tokens[scan].value in (";", "{", "}"):
                scan = pos
                break
            scan += 1
        if depth == 0:
            pos = scan

    has_paren = pos < n and tokens[pos].value == "(" and pos in pairs
    if has_paren:
        close_paren = pairs[pos]
        # Trailing lambda `{ ... }` after `(...)`
        after = close_paren + 1
        if after < n and tokens[after].value == "{" and after in pairs:
            return pos, pairs[after]
        return pos, close_paren

    # Trailing lambda only: `chatCompletionRequest { ... }`
    if pos < n and tokens[pos].value == "{" and pos in pairs:
        return pos, pairs[pos]

    return None


def _is_positive_expr(expr: list[_Token]) -> bool:
    """Return True if expression is not an explicitly zero, negative, null, or infinite value."""
    if not expr:
        return False
    # Strip outer parentheses
    while len(expr) >= 2 and expr[0].value == "(" and expr[-1].value == ")":
        expr = expr[1:-1]
    if not expr:
        return False
    joined = "".join(t.value for t in expr).lower()
    if joined in {"null", "false", "true", "int.max_value", "long.max_value", "duration.infinite"}:
        return False
    if expr[0].value == "-" or joined.startswith("-"):
        return False
    if expr[0].kind == "string":
        return False
    if expr[0].kind == "number" and len(expr) == 1:
        raw = expr[0].value.rstrip("fFdDuUlL").replace("_", "")
        try:
            num = float(int(raw, 0)) if raw.startswith(("0x", "0b")) else float(raw)
        except ValueError:
            return True
        return math.isfinite(num) and num > 0
    return True


def _extract_rhs(tokens: list[_Token], pairs: dict[int, int], start: int, limit: int) -> list[_Token]:
    """Extract tokens for an assignment/argument value up to `,`, `;`, or newline."""
    end = start
    start_line = tokens[start].line if start < limit else 0
    while end < limit:
        tok = tokens[end]
        if tok.value in (",", ";", ")", "}", "]") and tok.kind == "punct":
            break
        if end > start and tok.line > start_line and tokens[end - 1].value not in ("=", ":", ".", "?.", "+", "-", "*", "/"):
            break
        if end in pairs:
            end = pairs[end] + 1
        else:
            end += 1
    return tokens[start:end]


def _has_max_tokens(tokens: list[_Token], pairs: dict[int, int], start: int, end: int) -> bool:
    """Return True if a positive token cap is configured in tokens[start:end]."""
    i = start
    while i < end:
        tok = tokens[i]
        if tok.kind == "ident" and tok.value in _CAP_NAMES:
            if i + 1 < end and tokens[i + 1].value in ("=", ":"):
                rhs = _extract_rhs(tokens, pairs, i + 2, end)
                if _is_positive_expr(rhs):
                    return True
            elif i + 1 < end and tokens[i + 1].value == "(" and (i + 1) in pairs:
                close = pairs[i + 1]
                if close < end and _is_positive_expr(tokens[i + 2 : close]):
                    return True
        i += 1
    return False


def _has_http_timeout(tokens: list[_Token], pairs: dict[int, int], start: int, end: int) -> bool:
    """Return True if HttpTimeout or a finite Timeout is configured in tokens[start:end]."""
    i = start
    while i < end:
        tok = tokens[i]
        if tok.kind == "ident" and tok.value == "HttpTimeout":
            # Check if followed by `{ ... }` config block with an explicit zero/infinite timeout.
            block_idx = i + 1
            if block_idx < end and tokens[block_idx].value == ")" and block_idx + 1 < end:
                block_idx += 1
            if block_idx < end and tokens[block_idx].value == "{" and block_idx in pairs:
                b_end = min(pairs[block_idx], end)
                has_bad = False
                has_good = False
                for j in range(block_idx + 1, b_end):
                    if tokens[j].kind == "ident" and tokens[j].value in _TIMEOUT_FIELDS:
                        if j + 1 < b_end and tokens[j + 1].value == "=":
                            rhs = _extract_rhs(tokens, pairs, j + 2, b_end)
                            if _is_positive_expr(rhs):
                                has_good = True
                            else:
                                has_bad = True
                if has_bad and not has_good:
                    return False
            return True

        if tok.kind == "ident" and tok.value == "timeout" and i + 1 < end and tokens[i + 1].value in ("=", ":"):
            rhs = _extract_rhs(tokens, pairs, i + 2, end)
            if _is_positive_expr(rhs):
                return True

        if tok.kind == "ident" and tok.value == "Timeout" and i + 1 < end and tokens[i + 1].value == "(" and (i + 1) in pairs:
            close = min(pairs[i + 1], end)
            if _is_positive_expr(tokens[i + 2 : close]):
                return True

        i += 1
    return False


def _is_true_condition(cond: list[_Token]) -> bool:
    """Return True if condition tokens represent an unconditional `true` literal."""
    while len(cond) >= 2 and cond[0].value == "(" and cond[-1].value == ")":
        cond = cond[1:-1]
    if len(cond) == 1 and cond[0].kind == "ident" and cond[0].value == "true":
        return True
    if len(cond) == 2 and cond[0].value == "!" and cond[1].kind == "ident" and cond[1].value == "false":
        return True
    return False


def _find_unbounded_loops(tokens: list[_Token], pairs: dict[int, int]) -> list[tuple[int, int, int]]:
    """Return (loop_tok_idx, body_start_idx, body_end_idx) for `while (true)` and `do ... while (true)`."""
    loops: list[tuple[int, int, int]] = []
    do_tails: set[int] = set()
    n = len(tokens)

    for i, tok in enumerate(tokens):
        if tok.kind != "ident":
            continue
        if tok.value == "do" and i + 1 < n and tokens[i + 1].value == "{" and (i + 1) in pairs:
            close_brace = pairs[i + 1]
            if (
                close_brace + 2 < n
                and tokens[close_brace + 1].value == "while"
                and tokens[close_brace + 2].value == "("
                and (close_brace + 2) in pairs
            ):
                do_tails.add(close_brace + 1)
                cond_close = pairs[close_brace + 2]
                if _is_true_condition(tokens[close_brace + 3 : cond_close]):
                    loops.append((i, i + 1, close_brace + 1))
        elif tok.value == "while" and i not in do_tails:
            if i + 1 < n and tokens[i + 1].value == "(" and (i + 1) in pairs:
                cond_close = pairs[i + 1]
                if _is_true_condition(tokens[i + 2 : cond_close]):
                    body_start = cond_close + 1
                    if body_start < n and tokens[body_start].value == "{" and body_start in pairs:
                        body_end = pairs[body_start] + 1
                    else:
                        # Single-statement loop body without braces.
                        body_end = body_start
                        stmt_line = tokens[body_start].line if body_start < n else tok.line
                        while body_end < n:
                            if tokens[body_end].value == ";":
                                body_end += 1
                                break
                            if body_end > body_start and tokens[body_end].line > stmt_line and tokens[body_end - 1].value not in (".", "?.", "=", ","):
                                break
                            if body_end in pairs:
                                body_end = pairs[body_end] + 1
                            else:
                                body_end += 1
                    loops.append((i, body_start, body_end))
    return loops


def _assigned_var(tokens: list[_Token], idx: int) -> str | None:
    """Return variable name if tokens immediately before `idx` form `val/var name =` or `name =`."""
    if idx >= 2 and tokens[idx - 1].value == "=" and tokens[idx - 2].kind == "ident":
        return tokens[idx - 2].value
    return None


def _receiver_var(tokens: list[_Token], idx: int) -> str | None:
    """Return receiver identifier if `tokens[idx]` is invoked as `receiver.method(...)`."""
    if idx >= 2 and tokens[idx - 1].value in (".", "?.") and tokens[idx - 2].kind == "ident":
        return tokens[idx - 2].value
    return None


def scan_kotlin_source(source: str, filename: str = "Main.kt") -> list[dict]:
    """Return COST-001..004 findings for Kotlin Koog & OpenAI-Kotlin source.

    Detects:
      - COST-001 (HIGH): Hardcoded OpenAI/Anthropic API keys in string literals.
      - COST-002 (HIGH): `chatCompletion` / Koog `execute` inside `while(true)`.
      - COST-003 (MEDIUM): Missing positive `maxTokens` on completion requests / LLMParams.
      - COST-004 (LOW): Missing `HttpTimeout` / `Timeout` on OpenAI or Ktor/Koog clients.
    """
    if not isinstance(source, str) or not source.strip():
        return []

    tokens = _tokens(source)
    if not tokens:
        return []
    pairs = _structure(tokens)
    loops = _find_unbounded_loops(tokens, pairs)

    has_koog_import = "ai.koog" in source or any(
        tok.kind == "ident" and tok.value in _KOOG_CLIENTS for tok in tokens
    )
    file_has_http_timeout = _has_http_timeout(tokens, pairs, 0, len(tokens))

    findings: list[dict] = []
    seen_keys: set[tuple[int, int]] = set()

    def emit(rule: str, start_idx: int, end_idx: int, message: str, fix: str, **extra: object) -> None:
        tok = tokens[start_idx]
        end_tok = tokens[min(end_idx, len(tokens) - 1)]
        severity = {"COST-001": "HIGH", "COST-002": "HIGH", "COST-003": "MEDIUM", "COST-004": "LOW"}[rule]
        findings.append({
            "rule": rule,
            "severity": severity,
            "confidence": "high",
            "file": filename,
            "line": tok.line,
            "end_line": end_tok.end_line,
            "column": tok.column,
            "message": message,
            "suggested_fix": fix,
            **extra,
        })

    # 1. COST-001: Hardcoded API keys in string literals
    for i, tok in enumerate(tokens):
        if tok.kind == "string" and _KEY_RE.search(tok.value):
            loc = (tok.line, tok.column)
            if loc not in seen_keys:
                seen_keys.add(loc)
                emit(
                    "COST-001",
                    i,
                    i,
                    "Hardcoded LLM API key detected in Kotlin string literal (redacted).",
                    "Load API keys from environment variables or a secret manager.",
                )

    # 2. Track client timeout configs and request/params maxTokens bindings
    client_timeout: dict[str, bool] = {}
    client_nodes: list[dict] = []
    request_cap: dict[str, bool] = {}
    request_nodes: list[dict] = []

    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok.kind != "ident":
            i += 1
            continue

        # Ktor HttpClient(...) { ... }
        if tok.value == "HttpClient":
            span = _call_span(tokens, pairs, i)
            if span is not None:
                var_name = _assigned_var(tokens, i)
                has_to = _has_http_timeout(tokens, pairs, span[0], span[1] + 1)
                if var_name:
                    client_timeout[var_name] = has_to

        # OpenAI / OpenAIConfig / Koog clients
        elif tok.value in _CLIENT_CTORS:
            span = _call_span(tokens, pairs, i)
            if span is not None:
                has_to = _has_http_timeout(tokens, pairs, span[0], span[1] + 1)
                # Inherit timeout from an explicit HttpClient/client variable argument if passed.
                if not has_to:
                    for j in range(span[0] + 1, span[1]):
                        if tokens[j].kind == "ident" and client_timeout.get(tokens[j].value):
                            has_to = True
                            break
                var_name = _assigned_var(tokens, i)
                if var_name:
                    client_timeout[var_name] = has_to
                client_nodes.append({
                    "idx": i,
                    "end": span[1],
                    "name": tok.value,
                    "var": var_name,
                    "has_timeout": has_to,
                    "used": False,
                })

        # Request / LLMParams / prompt builders
        elif tok.value in _REQUEST_BUILDERS:
            span = _call_span(tokens, pairs, i)
            if span is not None:
                has_cap = _has_max_tokens(tokens, pairs, span[0], span[1] + 1)
                if not has_cap:
                    for j in range(span[0] + 1, span[1]):
                        if tokens[j].kind == "ident" and request_cap.get(tokens[j].value):
                            has_cap = True
                            break
                var_name = _assigned_var(tokens, i)
                if var_name:
                    request_cap[var_name] = has_cap
                request_nodes.append({
                    "idx": i,
                    "end": span[1],
                    "name": tok.value,
                    "var": var_name,
                    "has_cap": has_cap,
                    "used": False,
                })

        i += 1

    # 3. Inspect chatCompletion / Koog execute calls
    for i, tok in enumerate(tokens):
        if tok.kind != "ident":
            continue
        is_openai_call = tok.value in _OPENAI_CHAT_CALLS
        is_koog_call = tok.value in _KOOG_EXEC_CALLS and (
            has_koog_import or (_receiver_var(tokens, i) in client_timeout)
        )
        if not (is_openai_call or is_koog_call):
            continue

        span = _call_span(tokens, pairs, i)
        if span is None:
            continue

        call_start = i
        call_end = span[1]
        sdk = "openai-kotlin" if is_openai_call else "koog"

        # COST-002: inside while(true) / do...while(true)
        enclosing_loop = next(
            (lp for lp in reversed(loops) if lp[1] <= i < lp[2]),
            None,
        )
        if enclosing_loop is not None:
            emit(
                "COST-002",
                call_start,
                call_end,
                f"Kotlin {sdk} call '{tok.value}' runs inside an unbounded while(true) loop.",
                "Bound retries or iterations with a finite maxAttempts/break condition.",
                call=tok.value,
                sdk=sdk,
                context_start_line=tokens[enclosing_loop[0]].line,
                context_end_line=tokens[enclosing_loop[2] - 1].end_line,
            )

        # COST-003: missing maxTokens
        has_cap = _has_max_tokens(tokens, pairs, span[0], span[1] + 1)
        for req in request_nodes:
            if span[0] <= req["idx"] <= span[1]:
                req["used"] = True
                has_cap = has_cap or req["has_cap"]
            elif req["var"]:
                for j in range(span[0] + 1, span[1]):
                    if tokens[j].kind == "ident" and tokens[j].value == req["var"]:
                        req["used"] = True
                        has_cap = has_cap or req["has_cap"]
        if not has_cap:
            emit(
                "COST-003",
                call_start,
                call_end,
                f"Kotlin {sdk} call '{tok.value}' is missing a positive maxTokens limit.",
                "Set maxTokens to a positive integer in chatCompletionRequest / ChatCompletionRequest / LLMParams.",
                call=tok.value,
                sdk=sdk,
            )

        # COST-004: missing HttpTimeout
        recv = _receiver_var(tokens, i)
        has_to = file_has_http_timeout
        if recv is not None:
            for cnode in client_nodes:
                if cnode["var"] == recv:
                    cnode["used"] = True
                    has_to = has_to or cnode["has_timeout"]
            if recv in client_timeout:
                has_to = has_to or client_timeout[recv]
        if not has_to:
            emit(
                "COST-004",
                call_start,
                call_end,
                f"Kotlin {sdk} call '{tok.value}' is missing an HttpTimeout or finite Timeout configuration.",
                "Configure install(HttpTimeout) { requestTimeoutMillis = ... } or OpenAI(timeout = Timeout(...)).",
                call=tok.value,
                sdk=sdk,
            )

    # 4. Report unused standalone client / request builders missing safeguards
    for req in request_nodes:
        if not req["used"] and not req["has_cap"]:
            emit(
                "COST-003",
                req["idx"],
                req["end"],
                f"Kotlin {req['name']} is missing a positive maxTokens limit.",
                "Set maxTokens to a positive integer.",
                call=req["name"],
            )

    for cnode in client_nodes:
        if not cnode["used"] and not cnode["has_timeout"] and not file_has_http_timeout:
            emit(
                "COST-004",
                cnode["idx"],
                cnode["end"],
                f"Kotlin {cnode['name']} is missing an HttpTimeout or finite Timeout configuration.",
                "Configure install(HttpTimeout) { requestTimeoutMillis = ... } or Timeout(...).",
                call=cnode["name"],
            )

    return sorted(findings, key=lambda f: (f["line"], f["column"], f["rule"]))
