"""Static scanner for TypeScript Vercel AI SDK and OpenAI SDK LLM calls.

Detects ``generateText``, ``streamText``, and ``chat.completions.create`` calls
that omit output token caps (``maxTokens`` / ``maxOutputTokens`` /
``max_tokens`` / ``max_completion_tokens``) or finite timeouts /
``abortSignal`` controls.

Uses only the Python 3.11+ standard library.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["scan_typescript_llm_calls"]


@dataclass(frozen=True, slots=True)
class _Token:
    kind: str  # "ident", "number", "string", "punct"
    value: str
    line: int
    col: int


_REGEX_PRECEDERS = frozenset(
    {
        "(",
        "[",
        "{",
        ",",
        ";",
        ":",
        "=",
        "!",
        "?",
        "&",
        "|",
        "^",
        "~",
        "+",
        "-",
        "*",
        "/",
        "%",
        "<",
        ">",
        "=>",
        "&&",
        "||",
        "??",
        "==",
        "!=",
        "===",
        "!==",
        "<=",
        ">=",
    }
)

_REGEX_KEYWORDS = frozenset(
    {
        "return",
        "throw",
        "case",
        "in",
        "of",
        "typeof",
        "void",
        "delete",
        "await",
        "yield",
        "new",
        "else",
        "do",
    }
)

_DECL_KEYWORDS = frozenset(
    {
        "function",
        "class",
        "interface",
        "type",
        "declare",
        "import",
    }
)

_MULTI_CHAR_PUNCTS = (
    "===",
    "!==",
    "...",
    "?.",
    "=>",
    "&&",
    "||",
    "??",
    "==",
    "!=",
    "<=",
    ">=",
    "++",
    "--",
    "**",
)

_VERCEL_CALLS = frozenset({"generateText", "streamText"})
_VERCEL_TOKEN_KEYS = frozenset({"maxTokens", "maxOutputTokens"})
_OPENAI_TOKEN_KEYS = frozenset(
    {"max_tokens", "max_completion_tokens", "maxTokens", "maxOutputTokens"}
)
_TIMEOUT_KEYS = frozenset({"abortSignal", "signal", "timeout"})
_NULLISH_LITERALS = frozenset({"undefined", "null"})
_INVALID_NUM_LITERALS = frozenset(
    {"undefined", "null", "false", "true", "NaN", "Infinity"}
)


def _is_ident_start(ch: str) -> bool:
    return ch.isalpha() or ch in ("_", "$")


def _is_ident_part(ch: str) -> bool:
    return ch.isalnum() or ch in ("_", "$")


def _can_start_regex(prev: _Token | None) -> bool:
    if prev is None:
        return True
    if prev.kind == "punct":
        return prev.value in _REGEX_PRECEDERS
    if prev.kind == "ident":
        return prev.value in _REGEX_KEYWORDS
    return False


def _tokenize_ts(source: str) -> list[_Token]:
    """Tokenize TypeScript/JavaScript source while stripping comments and strings."""
    tokens: list[_Token] = []
    n = len(source)
    i = 0
    line = 1
    col = 1
    # Stack of brace depths for active `${ ... }` template interpolations.
    template_brace_stack: list[int] = []

    def advance(count: int = 1) -> None:
        nonlocal i, line, col
        for _ in range(count):
            if i >= n:
                return
            if source[i] == "\n":
                line += 1
                col = 1
            else:
                col += 1
            i += 1

    def scan_template_chunk() -> None:
        """Consume template literal text until closing `` ` `` or ``${``."""
        start_line, start_col = line, col
        buf: list[str] = []
        while i < n:
            ch = source[i]
            if ch == "\\":
                buf.append(ch)
                advance()
                if i < n:
                    buf.append(source[i])
                    advance()
                continue
            if ch == "`":
                advance()
                tokens.append(_Token("string", "".join(buf), start_line, start_col))
                return
            if ch == "$" and i + 1 < n and source[i + 1] == "{":
                tokens.append(_Token("string", "".join(buf), start_line, start_col))
                advance(2)
                template_brace_stack.append(0)
                return
            buf.append(ch)
            advance()
        tokens.append(_Token("string", "".join(buf), start_line, start_col))

    while i < n:
        ch = source[i]

        # Whitespace
        if ch in (" ", "\t", "\r", "\n"):
            advance()
            continue

        # Single-line comment
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            advance(2)
            while i < n and source[i] != "\n":
                advance()
            continue

        # Block comment
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            advance(2)
            while i < n and not (source[i] == "*" and i + 1 < n and source[i + 1] == "/"):
                advance()
            if i < n:
                advance(2)
            continue

        # Regex literal
        if ch == "/" and _can_start_regex(tokens[-1] if tokens else None):
            start_line, start_col = line, col
            advance()  # opening /
            in_class = False
            while i < n and source[i] != "\n":
                cur = source[i]
                if cur == "\\":
                    advance(2 if i + 1 < n else 1)
                    continue
                if cur == "[":
                    in_class = True
                    advance()
                    continue
                if cur == "]":
                    in_class = False
                    advance()
                    continue
                if cur == "/" and not in_class:
                    advance()
                    while i < n and source[i].isalpha():
                        advance()
                    break
                advance()
            tokens.append(_Token("string", "/regex/", start_line, start_col))
            continue

        # Quoted strings
        if ch in ("'", '"'):
            quote = ch
            start_line, start_col = line, col
            advance()
            buf: list[str] = []
            while i < n:
                cur = source[i]
                if cur == "\\":
                    advance()
                    if i < n:
                        buf.append(source[i])
                        advance()
                    continue
                if cur == quote:
                    advance()
                    break
                if cur == "\n":
                    break
                buf.append(cur)
                advance()
            tokens.append(_Token("string", "".join(buf), start_line, start_col))
            continue

        # Template literal
        if ch == "`":
            advance()
            scan_template_chunk()
            continue

        # Closing brace of a `${ ... }` template interpolation
        if ch == "}" and template_brace_stack:
            if template_brace_stack[-1] == 0:
                template_brace_stack.pop()
                advance()
                scan_template_chunk()
                continue
            template_brace_stack[-1] -= 1

        if ch == "{" and template_brace_stack:
            template_brace_stack[-1] += 1

        # Identifier
        if _is_ident_start(ch):
            start_line, start_col = line, col
            start_i = i
            advance()
            while i < n and _is_ident_part(source[i]):
                advance()
            tokens.append(_Token("ident", source[start_i:i], start_line, start_col))
            continue

        # Number literal (supports underscores, hex/bin/oct, decimals, scientific)
        if ch.isdigit() or (ch == "." and i + 1 < n and source[i + 1].isdigit()):
            start_line, start_col = line, col
            start_i = i
            advance()
            while i < n and (
                source[i].isalnum() or source[i] in (".", "_")
            ):
                if source[i] in ("e", "E") and i + 1 < n and source[i + 1] in ("+", "-"):
                    advance(2)
                    continue
                advance()
            tokens.append(_Token("number", source[start_i:i], start_line, start_col))
            continue

        # Multi-character punctuation
        start_line, start_col = line, col
        matched = False
        for punct in _MULTI_CHAR_PUNCTS:
            if source.startswith(punct, i):
                tokens.append(_Token("punct", punct, start_line, start_col))
                advance(len(punct))
                matched = True
                break
        if matched:
            continue

        # Single-character punctuation
        tokens.append(_Token("punct", ch, start_line, start_col))
        advance()

    return tokens


def _find_matching(
    tokens: list[_Token],
    open_idx: int,
    open_ch: str,
    close_ch: str,
) -> int | None:
    """Return index of the matching closing delimiter, or ``None`` if unbalanced."""
    depth = 0
    for idx in range(open_idx, len(tokens)):
        tok = tokens[idx]
        if tok.kind == "punct":
            if tok.value == open_ch:
                depth += 1
            elif tok.value == close_ch:
                depth -= 1
                if depth == 0:
                    return idx
    return None


def _skip_generic_args(tokens: list[_Token], idx: int) -> int:
    """If ``tokens[idx]`` starts a TypeScript ``<...>`` generic list followed by ``(``,
    return the index of ``(``. Otherwise return ``idx``.
    """
    if idx >= len(tokens) or tokens[idx].kind != "punct" or tokens[idx].value != "<":
        return idx
    depth = 0
    j = idx
    while j < len(tokens):
        tok = tokens[j]
        if tok.kind == "punct":
            if tok.value == "<":
                depth += 1
            elif tok.value == ">":
                depth -= 1
                if depth == 0:
                    if (
                        j + 1 < len(tokens)
                        and tokens[j + 1].kind == "punct"
                        and tokens[j + 1].value == "("
                    ):
                        return j + 1
                    return idx
            elif tok.value in (";", "{", "}"):
                return idx
        j += 1
    return idx


def _split_top_level(
    tokens: list[_Token],
    start: int,
    end: int,
    sep: str = ",",
) -> list[list[_Token]]:
    """Split ``tokens[start:end]`` on top-level separator tokens."""
    parts: list[list[_Token]] = []
    current: list[_Token] = []
    paren = brace = bracket = 0
    for idx in range(start, end):
        tok = tokens[idx]
        if tok.kind == "punct":
            if tok.value == "(":
                paren += 1
            elif tok.value == ")":
                paren = max(0, paren - 1)
            elif tok.value == "{":
                brace += 1
            elif tok.value == "}":
                brace = max(0, brace - 1)
            elif tok.value == "[":
                bracket += 1
            elif tok.value == "]":
                bracket = max(0, bracket - 1)
            elif tok.value == sep and paren == 0 and brace == 0 and bracket == 0:
                parts.append(current)
                current = []
                continue
        current.append(tok)
    if current:
        parts.append(current)
    return parts


def _unwrap_expression(expr: list[_Token]) -> list[_Token]:
    """Strip outer parentheses and trailing TypeScript ``as`` / ``satisfies`` assertions."""
    out = list(expr)
    while True:
        changed = False
        if (
            len(out) >= 2
            and out[0].kind == "punct"
            and out[0].value == "("
            and _find_matching(out, 0, "(", ")") == len(out) - 1
        ):
            out = out[1:-1]
            changed = True
        # Strip trailing top-level `as ...` or `satisfies ...`
        paren = brace = bracket = 0
        for i, tok in enumerate(out):
            if tok.kind == "punct":
                if tok.value == "(":
                    paren += 1
                elif tok.value == ")":
                    paren = max(0, paren - 1)
                elif tok.value == "{":
                    brace += 1
                elif tok.value == "}":
                    brace = max(0, brace - 1)
                elif tok.value == "[":
                    bracket += 1
                elif tok.value == "]":
                    bracket = max(0, bracket - 1)
            elif (
                paren == 0
                and brace == 0
                and bracket == 0
                and tok.kind == "ident"
                and tok.value in ("as", "satisfies")
                and i > 0
            ):
                out = out[:i]
                changed = True
                break
        if not changed:
            break
    return out


def _parse_object_literal(
    expr: list[_Token],
    object_bindings: dict[str, dict[str, list[_Token]]],
    _seen: frozenset[str] = frozenset(),
) -> dict[str, list[_Token]] | None:
    """Extract top-level ``key -> value_tokens`` from an object literal or bound identifier."""
    expr = _unwrap_expression(expr)
    if not expr:
        return None

    # Identifier referencing a locally declared object literal
    if len(expr) == 1 and expr[0].kind == "ident":
        name = expr[0].value
        if name in object_bindings and name not in _seen:
            return dict(object_bindings[name])
        return None

    if not (
        expr[0].kind == "punct"
        and expr[0].value == "{"
        and _find_matching(expr, 0, "{", "}") == len(expr) - 1
    ):
        return None

    props: dict[str, list[_Token]] = {}
    entries = _split_top_level(expr, 1, len(expr) - 1, sep=",")
    for entry in entries:
        if not entry:
            continue
        # Spread property: `...baseOptions`
        if entry[0].kind == "punct" and entry[0].value == "...":
            spread_expr = _unwrap_expression(entry[1:])
            if len(spread_expr) == 1 and spread_expr[0].kind == "ident":
                ref = spread_expr[0].value
                if ref in object_bindings and ref not in _seen:
                    props.update(object_bindings[ref])
            else:
                nested = _parse_object_literal(spread_expr, object_bindings, _seen)
                if nested:
                    props.update(nested)
            continue

        # Key: value pair
        if (
            len(entry) >= 3
            and entry[0].kind in ("ident", "string")
            and entry[1].kind == "punct"
            and entry[1].value == ":"
        ):
            props[entry[0].value] = _unwrap_expression(entry[2:])
            continue

        # Shorthand property: `{ maxTokens, abortSignal }`
        if len(entry) == 1 and entry[0].kind == "ident":
            props[entry[0].value] = [entry[0]]
            continue

    return props


def _parse_numeric_value(expr: list[_Token]) -> float | None:
    """Parse a static numeric literal (with optional unary +/-), or return ``None``."""
    expr = _unwrap_expression(expr)
    if not expr:
        return None
    sign = 1.0
    idx = 0
    while idx < len(expr) and expr[idx].kind == "punct" and expr[idx].value in ("+", "-"):
        if expr[idx].value == "-":
            sign = -sign
        idx += 1
    if idx != len(expr) - 1:
        return None
    tok = expr[idx]
    if tok.kind == "ident" and tok.value == "Infinity":
        return sign * float("inf")
    if tok.kind != "number":
        return None
    raw = tok.value.replace("_", "").rstrip("nN")
    try:
        if raw.startswith(("0x", "0X")):
            return sign * float(int(raw, 16))
        if raw.startswith(("0b", "0B")):
            return sign * float(int(raw, 2))
        if raw.startswith(("0o", "0O")):
            return sign * float(int(raw, 8))
        return sign * float(raw)
    except ValueError:
        return None


def _is_valid_positive_number_expr(expr: list[_Token]) -> bool:
    """Return False for nullish, boolean, NaN, Infinity, or non-positive literals."""
    expr = _unwrap_expression(expr)
    if not expr:
        return False
    if len(expr) == 1 and expr[0].kind == "ident" and expr[0].value in _INVALID_NUM_LITERALS:
        return False
    num = _parse_numeric_value(expr)
    if num is not None:
        return num > 0 and num != float("inf")
    return True


def _is_valid_signal_expr(expr: list[_Token]) -> bool:
    """Return False for nullish/empty expressions; True for any non-nullish signal."""
    expr = _unwrap_expression(expr)
    if not expr:
        return False
    if len(expr) == 1 and expr[0].kind == "ident" and expr[0].value in _NULLISH_LITERALS:
        return False
    return True


def _collect_bindings(
    tokens: list[_Token],
) -> tuple[dict[str, dict[str, list[_Token]]], set[str]]:
    """Collect simple ``const/let/var name = { ... }`` object bindings and
    OpenAI client variables constructed with a valid finite ``timeout``.
    """
    object_bindings: dict[str, dict[str, list[_Token]]] = {}
    clients_with_timeout: set[str] = set()
    n = len(tokens)
    i = 0

    while i < n:
        tok = tokens[i]
        if tok.kind == "ident" and tok.value in ("const", "let", "var"):
            if i + 1 < n and tokens[i + 1].kind == "ident":
                var_name = tokens[i + 1].value
                # Skip optional type annotation `: Type` up to `=`
                j = i + 2
                while j < n and not (
                    tokens[j].kind == "punct" and tokens[j].value in ("=", ";", "\n")
                ):
                    if tokens[j].kind == "punct" and tokens[j].value in ("{", "(", "["):
                        close = {"{": "}", "(": ")", "[": "]"}[tokens[j].value]
                        end = _find_matching(tokens, j, tokens[j].value, close)
                        if end is None:
                            break
                        j = end + 1
                        continue
                    j += 1

                if j < n and tokens[j].kind == "punct" and tokens[j].value == "=":
                    rhs_start = j + 1
                    # Case 1: `const opts = { ... }`
                    if (
                        rhs_start < n
                        and tokens[rhs_start].kind == "punct"
                        and tokens[rhs_start].value == "{"
                    ):
                        end_brace = _find_matching(tokens, rhs_start, "{", "}")
                        if end_brace is not None:
                            parsed = _parse_object_literal(
                                tokens[rhs_start : end_brace + 1], object_bindings
                            )
                            if parsed is not None:
                                object_bindings[var_name] = parsed
                    # Case 2: `const openai = new OpenAI({ timeout: 15000, ... })`
                    elif (
                        rhs_start + 1 < n
                        and tokens[rhs_start].kind == "ident"
                        and tokens[rhs_start].value == "new"
                        and tokens[rhs_start + 1].kind == "ident"
                        and tokens[rhs_start + 1].value in ("OpenAI", "AzureOpenAI")
                    ):
                        open_paren = _skip_generic_args(tokens, rhs_start + 2)
                        if (
                            open_paren < n
                            and tokens[open_paren].kind == "punct"
                            and tokens[open_paren].value == "("
                        ):
                            close_paren = _find_matching(tokens, open_paren, "(", ")")
                            if close_paren is not None:
                                args = _split_top_level(tokens, open_paren + 1, close_paren)
                                if args:
                                    cfg = _parse_object_literal(args[0], object_bindings)
                                    if cfg and "timeout" in cfg:
                                        if _is_valid_positive_number_expr(cfg["timeout"]):
                                            clients_with_timeout.add(var_name)
        i += 1

    return object_bindings, clients_with_timeout


def _extract_member_chain(tokens: list[_Token], end_idx: int) -> tuple[list[str], int]:
    """Walk backwards from ``end_idx`` across ``.`` / ``?.`` to return
    ``(chain_parts, start_idx)``.
    """
    parts = [tokens[end_idx].value]
    idx = end_idx
    while idx >= 2:
        sep = tokens[idx - 1]
        prev = tokens[idx - 2]
        if (
            sep.kind == "punct"
            and sep.value in (".", "?.")
            and prev.kind == "ident"
        ):
            parts.append(prev.value)
            idx -= 2
        else:
            break
    parts.reverse()
    return parts, idx


def _is_declaration_or_method_def(
    tokens: list[_Token],
    chain_start: int,
    open_paren: int,
    close_paren: int,
) -> bool:
    """Return True if this looks like a function/method definition rather than a call."""
    if chain_start > 0:
        prev = tokens[chain_start - 1]
        if prev.kind == "ident" and prev.value in _DECL_KEYWORDS:
            return True
    # Method definition: `generateText(opts) { ... }`
    if close_paren + 1 < len(tokens):
        nxt = tokens[close_paren + 1]
        if nxt.kind == "punct" and nxt.value == "{":
            return True
    # Typed parameter list: `generateText(opts: Options)` (ident immediately followed by `:`)
    if open_paren + 2 < close_paren:
        first = tokens[open_paren + 1]
        second = tokens[open_paren + 2]
        if first.kind == "ident" and second.kind == "punct" and second.value == ":":
            return True
    return False


def _has_valid_token_cap(
    props: dict[str, list[_Token]] | None,
    allowed_keys: frozenset[str],
) -> tuple[bool, str | None]:
    """Check whether ``props`` defines a valid positive token cap.

    Returns ``(is_valid, invalid_key_name)``.
    """
    if props is None:
        return False, None
    found_invalid: str | None = None
    for key in allowed_keys:
        if key in props:
            if _is_valid_positive_number_expr(props[key]):
                return True, None
            found_invalid = key
    return False, found_invalid


def _has_valid_timeout(
    prop_dicts: list[dict[str, list[_Token]] | None],
) -> tuple[bool, str | None]:
    """Check whether any options dict defines a valid ``abortSignal``/``signal``/``timeout``."""
    found_invalid: str | None = None
    for props in prop_dicts:
        if props is None:
            continue
        for key in _TIMEOUT_KEYS:
            if key not in props:
                continue
            if key == "timeout":
                if _is_valid_positive_number_expr(props[key]):
                    return True, None
                found_invalid = key
            else:
                if _is_valid_signal_expr(props[key]):
                    return True, None
                found_invalid = key
    return False, found_invalid


def scan_typescript_llm_calls(ts_source: str, filename: str = "app.ts") -> list[dict[str, Any]]:
    """Scan TypeScript/JavaScript source for Vercel AI SDK and OpenAI SDK LLM calls
    missing output token caps or abortSignal/timeout controls.

    Catches:
      - Vercel AI SDK: ``generateText(...)``, ``streamText(...)``
      - OpenAI SDK: ``*.chat.completions.create(...)``

    Rules emitted:
      - ``COST-003`` (MEDIUM): Missing or invalid ``maxTokens`` / ``maxOutputTokens``
        (or ``max_tokens`` / ``max_completion_tokens`` for OpenAI).
      - ``COST-004`` (LOW): Missing or invalid ``abortSignal`` / ``signal`` / ``timeout``.

    Args:
        ts_source: TypeScript or JavaScript source code string.
        filename: Logical file path attached to each finding.

    Returns:
        List of finding dictionaries sorted by ``(line, column, rule)``.
    """
    if not isinstance(ts_source, str) or not ts_source.strip():
        return []

    tokens = _tokenize_ts(ts_source)
    if not tokens:
        return []

    object_bindings, clients_with_timeout = _collect_bindings(tokens)
    findings: list[dict[str, Any]] = []
    n = len(tokens)

    for idx, tok in enumerate(tokens):
        if tok.kind != "ident":
            continue

        # Identify target SDK calls
        sdk: str | None = None
        call_name: str | None = None
        chain: list[str] = []
        chain_start = idx

        if tok.value in _VERCEL_CALLS:
            chain, chain_start = _extract_member_chain(tokens, idx)
            sdk = "vercel-ai"
            call_name = tok.value
        elif tok.value == "create":
            chain, chain_start = _extract_member_chain(tokens, idx)
            if len(chain) >= 3 and chain[-3:] == ["chat", "completions", "create"]:
                sdk = "openai"
                call_name = "chat.completions.create"

        if sdk is None or call_name is None:
            continue

        open_paren = _skip_generic_args(tokens, idx + 1)
        if (
            open_paren >= n
            or tokens[open_paren].kind != "punct"
            or tokens[open_paren].value != "("
        ):
            continue

        close_paren = _find_matching(tokens, open_paren, "(", ")")
        if close_paren is None:
            continue

        if _is_declaration_or_method_def(tokens, chain_start, open_paren, close_paren):
            continue

        args = _split_top_level(tokens, open_paren + 1, close_paren, sep=",")
        first_props = _parse_object_literal(args[0], object_bindings) if args else None
        second_props = (
            _parse_object_literal(args[1], object_bindings) if len(args) >= 2 else None
        )

        start_tok = tokens[chain_start]
        end_tok = tokens[close_paren]

        # 1. Output token cap check (COST-003)
        if sdk == "vercel-ai":
            has_cap, invalid_cap = _has_valid_token_cap(first_props, _VERCEL_TOKEN_KEYS)
            if not has_cap:
                if invalid_cap:
                    msg = (
                        f"Vercel AI SDK call '{call_name}' sets an invalid or unbounded "
                        f"'{invalid_cap}' value; output tokens are uncapped."
                    )
                else:
                    msg = (
                        f"Vercel AI SDK call '{call_name}' is missing 'maxTokens' or "
                        "'maxOutputTokens', leaving output token generation uncapped."
                    )
                findings.append(
                    {
                        "rule": "COST-003",
                        "severity": "MEDIUM",
                        "confidence": "high",
                        "file": filename,
                        "line": start_tok.line,
                        "end_line": end_tok.line,
                        "column": start_tok.col,
                        "call": call_name,
                        "sdk": sdk,
                        "message": msg,
                        "suggested_fix": (
                            f"Set a bounded 'maxOutputTokens' (or 'maxTokens') in {call_name}({{ ... }})."
                        ),
                    }
                )
        else:
            has_cap, invalid_cap = _has_valid_token_cap(first_props, _OPENAI_TOKEN_KEYS)
            if not has_cap:
                if invalid_cap:
                    msg = (
                        f"OpenAI SDK call '{call_name}' sets an invalid or unbounded "
                        f"'{invalid_cap}' value; output tokens are uncapped."
                    )
                else:
                    msg = (
                        f"OpenAI SDK call '{call_name}' is missing 'max_completion_tokens' "
                        "or 'max_tokens' (or 'maxTokens'/'maxOutputTokens'), leaving output "
                        "token generation uncapped."
                    )
                findings.append(
                    {
                        "rule": "COST-003",
                        "severity": "MEDIUM",
                        "confidence": "high",
                        "file": filename,
                        "line": start_tok.line,
                        "end_line": end_tok.line,
                        "column": start_tok.col,
                        "call": call_name,
                        "sdk": sdk,
                        "message": msg,
                        "suggested_fix": (
                            "Set a bounded 'max_completion_tokens' (or 'max_tokens') in "
                            "chat.completions.create({ ... })."
                        ),
                    }
                )

        # 2. Timeout / abortSignal check (COST-004)
        client_has_timeout = False
        if sdk == "openai" and len(chain) >= 4:
            receiver = chain[0]
            if receiver in clients_with_timeout:
                client_has_timeout = True

        option_dicts = [first_props] if sdk == "vercel-ai" else [first_props, second_props]
        has_timeout, invalid_timeout = _has_valid_timeout(option_dicts)

        if not has_timeout and not client_has_timeout:
            if invalid_timeout:
                msg = (
                    f"LLM call '{call_name}' sets an invalid '{invalid_timeout}' value; "
                    "requests may hang indefinitely."
                )
            elif sdk == "vercel-ai":
                msg = (
                    f"Vercel AI SDK call '{call_name}' is missing an 'abortSignal' timeout "
                    "(e.g. abortSignal: AbortSignal.timeout(15_000))."
                )
            else:
                msg = (
                    f"OpenAI SDK call '{call_name}' is missing a finite 'timeout' or "
                    "'signal'/'abortSignal' option."
                )
            suggested_fix = (
                f"Pass 'abortSignal: AbortSignal.timeout(15_000)' in {call_name}({{ ... }})."
                if sdk == "vercel-ai"
                else (
                    "Pass request options with 'timeout' or 'signal: AbortSignal.timeout(15_000)' "
                    "as the second argument to chat.completions.create(body, options), or configure "
                    "'timeout' on new OpenAI({ timeout: ... })."
                )
            )
            findings.append(
                {
                    "rule": "COST-004",
                    "severity": "LOW",
                    "confidence": "high",
                    "file": filename,
                    "line": start_tok.line,
                    "end_line": end_tok.line,
                    "column": start_tok.col,
                    "call": call_name,
                    "sdk": sdk,
                    "message": msg,
                    "suggested_fix": suggested_fix,
                }
            )

    findings.sort(key=lambda item: (item["line"], item["column"], item["rule"]))
    return findings
