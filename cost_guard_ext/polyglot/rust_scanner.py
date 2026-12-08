"""Static scanner for Rust ``async-openai`` and ``rig`` LLM calls.

Detects:
- ``COST-001`` (HIGH): Hardcoded API keys (OpenAI, Anthropic, Google Gemini,
  or literal strings passed to ``with_api_key`` / ``Client::new``).
- ``COST-002`` (HIGH): LLM SDK calls inside Rust ``loop {`` (or
  ``while true {``) blocks, and unbounded ``.retry(...)`` calls.
- ``COST-003`` (MEDIUM): Missing ``.max_tokens(...)`` (or
  ``.max_completion_tokens(...)`` / ``.max_output_tokens(...)``) on
  ``async-openai`` and ``rig`` request/agent builders.

Uses only the Python 3.11+ standard library.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

__all__ = ["scan_rust_source"]


@dataclass(frozen=True, slots=True)
class _Token:
    kind: str  # "ident", "number", "string", "punct", "lifetime"
    value: str
    line: int
    col: int


_SECRET_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "Anthropic",
        "sk-ant-***REDACTED***",
        re.compile(r"\bsk-ant-[A-Za-z0-9\-_]{20,}\b"),
    ),
    (
        "OpenAI",
        "sk-proj-***REDACTED***",
        re.compile(r"\bsk-proj-[A-Za-z0-9\-_]{20,}\b"),
    ),
    (
        "OpenAI",
        "sk-svcacct-***REDACTED***",
        re.compile(r"\bsk-svcacct-[A-Za-z0-9\-_]{20,}\b"),
    ),
    (
        "OpenAI",
        "sk-***REDACTED***",
        re.compile(r"\bsk-(?!ant-|proj-|svcacct-)[A-Za-z0-9]{20,}\b"),
    ),
    (
        "Google Gemini",
        "AIzaSy***REDACTED***",
        re.compile(r"\bAIzaSy[A-Za-z0-9\-_]{20,45}\b"),
    ),
)

_PLACEHOLDER_MARKERS: tuple[str, ...] = (
    "your-api-key",
    "your_api_key",
    "your-key",
    "your_key",
    "example",
    "placeholder",
    "dummy",
    "changeme",
    "replace-me",
    "replace_me",
    "redacted",
    "insert-key",
    "insert_key",
    "test-key",
    "test_key",
    "fake-key",
    "fake_key",
    "sk-...",
)

_MULTI_CHAR_PUNCTS: tuple[str, ...] = (
    "..=",
    "::",
    "->",
    "=>",
    "..",
    "&&",
    "||",
    "==",
    "!=",
    "<=",
    ">=",
)

_OPENAI_BUILDER_TYPES = frozenset(
    {
        "CreateChatCompletionRequestArgs",
        "CreateCompletionRequestArgs",
        "CreateResponseArgs",
    }
)

_OPENAI_STRUCT_TYPES = frozenset(
    {
        "CreateChatCompletionRequest",
        "CreateCompletionRequest",
        "CreateResponse",
    }
)

_MAX_TOKEN_METHODS = frozenset(
    {
        "max_tokens",
        "max_completion_tokens",
        "max_output_tokens",
    }
)

_OPENAI_CLIENT_GROUPS = frozenset({"chat", "completions", "responses"})
_OPENAI_CREATE_METHODS = frozenset({"create", "create_stream", "create_byot"})

_RIG_CALL_METHODS = frozenset(
    {
        "prompt",
        "stream_prompt",
        "chat",
        "stream_chat",
        "extract",
        "completion",
    }
)

_KEY_SETTER_METHODS = frozenset({"with_api_key", "api_key"})
_KEY_CLIENT_NAMES = frozenset({"openai", "anthropic", "gemini", "cohere", "mistral", "groq"})

_UNBOUNDED_RETRY_IDENTS = frozenset(
    {
        "MAX",
        "INFINITY",
        "unbounded",
        "forever",
        "None",
    }
)

_MAX_SAFE_RETRY_COUNT = 5


def _is_placeholder_secret(value: str) -> bool:
    lowered = value.strip().lower()
    if not lowered:
        return True
    if any(marker in lowered for marker in _PLACEHOLDER_MARKERS):
        return True
    stripped = lowered.replace("-", "").replace("_", "")
    if len(set(stripped)) <= 2:
        return True
    return False


def _tokenize_rust(source: str) -> list[_Token]:
    """Tokenize Rust source code, skipping comments and tracking line/col."""
    tokens: list[_Token] = []
    n = len(source)
    i = 0
    line = 1
    col = 1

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

    while i < n:
        ch = source[i]

        # Whitespace
        if ch.isspace():
            advance()
            continue

        # Line comment
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            while i < n and source[i] != "\n":
                advance()
            continue

        # Nested block comment (Rust supports nested /* ... */)
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            depth = 1
            advance(2)
            while i < n and depth > 0:
                if source[i] == "/" and i + 1 < n and source[i + 1] == "*":
                    depth += 1
                    advance(2)
                elif source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    depth -= 1
                    advance(2)
                else:
                    advance()
            continue

        # Raw string literals: r"...", r#"..."#, br#"..."#, cr#"..."#
        raw_prefix_len = 0
        if ch == "r" and i + 1 < n and source[i + 1] in ('"', "#"):
            raw_prefix_len = 1
        elif ch in ("b", "c") and i + 2 < n and source[i + 1] == "r" and source[i + 2] in ('"', "#"):
            raw_prefix_len = 2

        if raw_prefix_len > 0:
            j = i + raw_prefix_len
            hashes = 0
            while j < n and source[j] == "#":
                hashes += 1
                j += 1
            if j < n and source[j] == '"':
                start_line, start_col = line, col
                advance(raw_prefix_len + hashes + 1)
                content_chars: list[str] = []
                closing = '"' + ("#" * hashes)
                while i < n:
                    if source.startswith(closing, i):
                        advance(len(closing))
                        break
                    content_chars.append(source[i])
                    advance()
                tokens.append(
                    _Token("string", "".join(content_chars), start_line, start_col)
                )
                continue

        # Byte/C string prefix: b"...", c"..."
        if ch in ("b", "c") and i + 1 < n and source[i + 1] == '"':
            start_line, start_col = line, col
            advance(2)
            chars: list[str] = []
            while i < n:
                c = source[i]
                if c == "\\":
                    if i + 1 < n:
                        chars.append(source[i + 1])
                        advance(2)
                    else:
                        advance()
                    continue
                if c == '"':
                    advance()
                    break
                chars.append(c)
                advance()
            tokens.append(_Token("string", "".join(chars), start_line, start_col))
            continue

        # Byte char literal: b'...'
        if ch == "b" and i + 1 < n and source[i + 1] == "'":
            start_line, start_col = line, col
            advance(2)
            while i < n and source[i] != "\n":
                if source[i] == "\\":
                    advance(2 if i + 1 < n else 1)
                    continue
                if source[i] == "'":
                    advance()
                    break
                advance()
            tokens.append(_Token("number", "0", start_line, start_col))
            continue

        # Regular string literal "..."
        if ch == '"':
            start_line, start_col = line, col
            advance()
            chars = []
            while i < n:
                c = source[i]
                if c == "\\":
                    if i + 1 < n:
                        chars.append(source[i + 1])
                        advance(2)
                    else:
                        advance()
                    continue
                if c == '"':
                    advance()
                    break
                chars.append(c)
                advance()
            tokens.append(_Token("string", "".join(chars), start_line, start_col))
            continue

        # Char literal vs lifetime/label ('a vs 'a' vs '\n')
        if ch == "'":
            start_line, start_col = line, col
            if i + 1 < n and source[i + 1] == "\\":
                # Escaped char literal
                advance(2)
                while i < n and source[i] != "\n":
                    if source[i] == "'":
                        advance()
                        break
                    advance()
                tokens.append(_Token("number", "0", start_line, start_col))
                continue
            if i + 2 < n and source[i + 2] == "'" and source[i + 1] not in ("'", "\n"):
                advance(3)
                tokens.append(_Token("number", "0", start_line, start_col))
                continue
            # Lifetime or loop label: 'ident
            advance()
            if i < n and (source[i].isalpha() or source[i] == "_"):
                start_id = i
                while i < n and (source[i].isalnum() or source[i] == "_"):
                    advance()
                tokens.append(
                    _Token("lifetime", "'" + source[start_id:i], start_line, start_col)
                )
            else:
                tokens.append(_Token("punct", "'", start_line, start_col))
            continue

        # Identifiers / keywords
        if ch.isalpha() or ch == "_":
            start_line, start_col = line, col
            start_id = i
            while i < n and (source[i].isalnum() or source[i] == "_"):
                advance()
            tokens.append(_Token("ident", source[start_id:i], start_line, start_col))
            continue

        # Numbers
        if ch.isdigit():
            start_line, start_col = line, col
            start_num = i
            while i < n and (source[i].isalnum() or source[i] == "_" or (
                source[i] == "." and i + 1 < n and source[i + 1].isdigit()
            )):
                advance()
            tokens.append(_Token("number", source[start_num:i], start_line, start_col))
            continue

        # Multi-character punctuation
        matched_punct = None
        for mp in _MULTI_CHAR_PUNCTS:
            if source.startswith(mp, i):
                matched_punct = mp
                break
        if matched_punct is not None:
            start_line, start_col = line, col
            advance(len(matched_punct))
            tokens.append(_Token("punct", matched_punct, start_line, start_col))
            continue

        # Single-character punctuation
        start_line, start_col = line, col
        advance()
        tokens.append(_Token("punct", ch, start_line, start_col))

    return tokens


def _find_matching_delim(tokens: list[_Token], open_idx: int) -> int:
    """Return index of matching closing delimiter for `(`, `{`, or `[`."""
    open_val = tokens[open_idx].value
    close_val = {"(": ")", "{": "}", "[": "]"}[open_val]
    depth = 0
    n = len(tokens)
    for idx in range(open_idx, n):
        val = tokens[idx].value
        if tokens[idx].kind == "punct":
            if val == open_val:
                depth += 1
            elif val == close_val:
                depth -= 1
                if depth == 0:
                    return idx
    return n - 1


def _parse_int_literal(tok: _Token) -> int | None:
    """Parse a Rust integer literal token (e.g. `5`, `10_u32`, `0x10`) if valid."""
    if tok.kind != "number":
        return None
    raw = tok.value.replace("_", "")
    for suffix in (
        "usize", "isize", "u128", "i128", "u64", "i64",
        "u32", "i32", "u16", "i16", "u8", "i8",
    ):
        if raw.endswith(suffix):
            raw = raw[: -len(suffix)]
            break
    if not raw or "." in raw:
        return None
    try:
        return int(raw, 0)
    except ValueError:
        return None


def _is_loop_open(tokens: list[_Token], brace_idx: int) -> bool:
    """Return True if `{` at `brace_idx` opens a `loop {` or `while true {`."""
    if brace_idx == 0:
        return False
    prev = tokens[brace_idx - 1]
    if prev.kind == "ident" and prev.value == "loop":
        return True
    # Check `while true {`
    if prev.kind == "ident" and prev.value == "true" and brace_idx >= 2:
        prev2 = tokens[brace_idx - 2]
        if prev2.kind == "ident" and prev2.value == "while":
            return True
    return False


def _scan_secrets(
    source: str,
    tokens: list[_Token],
    filename: str,
) -> list[dict[str, Any]]:
    """Detect hardcoded API keys in raw lines and key-setter calls."""
    findings: list[dict[str, Any]] = []
    flagged_lines: set[int] = set()

    for line_no, line_text in enumerate(source.splitlines(), start=1):
        seen_spans: list[tuple[int, int]] = []
        for provider, redacted_label, pattern in _SECRET_PATTERNS:
            for match in pattern.finditer(line_text):
                span = (match.start(), match.end())
                if any(not (span[1] <= s[0] or span[0] >= s[1]) for s in seen_spans):
                    continue
                if _is_placeholder_secret(match.group(0)):
                    continue
                seen_spans.append(span)
                flagged_lines.add(line_no)
                findings.append(
                    {
                        "rule": "COST-001",
                        "severity": "HIGH",
                        "confidence": "high",
                        "file": filename,
                        "line": line_no,
                        "end_line": line_no,
                        "column": match.start() + 1,
                        "call": "hardcoded_api_key",
                        "sdk": "rust",
                        "message": (
                            f"Exposed {provider} API key ({redacted_label}) detected in Rust source. "
                            "Deleting a committed key does not revoke it."
                        ),
                        "suggested_fix": (
                            f"Rotate/revoke the {provider} key and load it from an environment "
                            "variable (e.g. `std::env::var(...)`) instead of hardcoding it."
                        ),
                    }
                )

    # Also detect literal strings passed to `.with_api_key("...")` or `openai::Client::new("...")`
    n = len(tokens)
    for i, tok in enumerate(tokens):
        if tok.kind != "ident":
            continue
        is_setter = (
            tok.value in _KEY_SETTER_METHODS
            and i > 0
            and tokens[i - 1].value == "."
            and i + 3 < n
            and tokens[i + 1].value == "("
            and tokens[i + 2].kind == "string"
            and tokens[i + 3].value == ")"
        )
        is_client_new = (
            tok.value == "new"
            and i >= 4
            and tokens[i - 1].value == "::"
            and tokens[i - 2].value == "Client"
            and tokens[i - 3].value == "::"
            and tokens[i - 4].value.lower() in _KEY_CLIENT_NAMES
            and i + 3 < n
            and tokens[i + 1].value == "("
            and tokens[i + 2].kind == "string"
            and tokens[i + 3].value == ")"
        )
        if not (is_setter or is_client_new):
            continue

        secret_tok = tokens[i + 2]
        if secret_tok.line in flagged_lines or _is_placeholder_secret(secret_tok.value):
            continue

        flagged_lines.add(secret_tok.line)
        findings.append(
            {
                "rule": "COST-001",
                "severity": "HIGH",
                "confidence": "high",
                "file": filename,
                "line": secret_tok.line,
                "end_line": secret_tok.line,
                "column": secret_tok.col,
                "call": tok.value,
                "sdk": "rust",
                "message": (
                    f"Hardcoded API key literal (***REDACTED***) passed to `{tok.value}(...)`."
                ),
                "suggested_fix": (
                    "Load API credentials from environment variables via `std::env::var(...)` "
                    "instead of passing string literals."
                ),
            }
        )

    return findings


def _is_unbounded_retry(arg_tokens: list[_Token]) -> tuple[bool, str]:
    """Return (is_unbounded, reason) for the argument tokens inside `.retry(...)`."""
    if not arg_tokens:
        return True, "`.retry()` called with no retry bound"

    if len(arg_tokens) == 1:
        only = arg_tokens[0]
        if only.kind == "number":
            val = _parse_int_literal(only)
            if val is not None:
                if val <= _MAX_SAFE_RETRY_COUNT:
                    return False, ""
                return True, f"`.retry({val})` allows excessive retries (>{_MAX_SAFE_RETRY_COUNT})"

    # Check for explicit unbounded markers
    for tok in arg_tokens:
        if tok.kind == "ident" and tok.value in _UNBOUNDED_RETRY_IDENTS:
            return True, f"`.retry(...)` uses unbounded `{tok.value}`"

    # Check for `.take(N)` or `.max_retries(N)` bounding the strategy
    for idx, tok in enumerate(arg_tokens):
        if (
            tok.kind == "ident"
            and tok.value in ("take", "max_retries")
            and idx > 0
            and arg_tokens[idx - 1].value == "."
            and idx + 2 < len(arg_tokens)
            and arg_tokens[idx + 1].value == "("
        ):
            close_idx = _find_matching_delim(arg_tokens, idx + 1)
            inner = arg_tokens[idx + 2 : close_idx]
            if len(inner) == 1:
                bound_val = _parse_int_literal(inner[0])
                if bound_val is not None and bound_val <= _MAX_SAFE_RETRY_COUNT:
                    return False, ""
                if bound_val is not None:
                    return True, f"`.retry(...)` uses `.{tok.value}({bound_val})` (>{_MAX_SAFE_RETRY_COUNT})"
            return False, ""

    return True, "`.retry(...)` has no `.take(N)` or finite retry count bound"


def _chain_has_max_tokens(tokens: list[_Token], start_idx: int, end_idx: int) -> bool:
    """Return True if a builder chain `[start_idx, end_idx]` sets a positive max token cap."""
    i = start_idx
    while i <= end_idx:
        tok = tokens[i]
        if (
            tok.kind == "ident"
            and tok.value in _MAX_TOKEN_METHODS
            and i > start_idx
            and tokens[i - 1].value == "."
            and i + 1 <= end_idx
            and tokens[i + 1].value == "("
        ):
            close_idx = _find_matching_delim(tokens, i + 1)
            inner = tokens[i + 2 : close_idx]
            if not inner:
                i = close_idx + 1
                continue
            if len(inner) == 1:
                if inner[0].kind == "ident" and inner[0].value == "None":
                    i = close_idx + 1
                    continue
                num_val = _parse_int_literal(inner[0])
                if num_val is not None and num_val <= 0:
                    i = close_idx + 1
                    continue
            return True
        i += 1
    return False


def _struct_has_max_tokens(tokens: list[_Token], open_brace_idx: int, close_brace_idx: int) -> bool:
    """Return True if a Rust struct literal `{ ... }` sets a non-None max_tokens field."""
    depth = 0
    i = open_brace_idx + 1
    while i < close_brace_idx:
        tok = tokens[i]
        if tok.kind == "punct":
            if tok.value in ("(", "{", "["):
                depth += 1
            elif tok.value in (")", "}", "]"):
                depth -= 1
            i += 1
            continue
        if (
            depth == 0
            and tok.kind == "ident"
            and tok.value in _MAX_TOKEN_METHODS
            and i + 2 < close_brace_idx
            and tokens[i + 1].value == ":"
        ):
            val_tok = tokens[i + 2]
            if val_tok.kind == "ident" and val_tok.value == "None":
                i += 1
                continue
            return True
        i += 1
    return False


def _find_chain_end(tokens: list[_Token], start_idx: int) -> int:
    """Find the end of a method-call chain starting at `start_idx`."""
    n = len(tokens)
    depth = 0
    i = start_idx
    while i < n:
        tok = tokens[i]
        if tok.kind == "punct":
            if tok.value in ("(", "{", "["):
                depth += 1
            elif tok.value in (")", "}", "]"):
                if depth == 0:
                    return i - 1
                depth -= 1
            elif depth == 0 and tok.value in (";", ","):
                return i - 1
        i += 1
    return n - 1


def _assigned_var_before(tokens: list[_Token], expr_start_idx: int) -> str | None:
    """Return the variable name if `expr_start_idx` is the RHS of `let [mut] var = ...;`."""
    if expr_start_idx >= 3 and tokens[expr_start_idx - 1].value == "=":
        var_tok = tokens[expr_start_idx - 2]
        if var_tok.kind == "ident":
            # Skip optional type annotation? Simple `let [mut] var =`
            if tokens[expr_start_idx - 3].value in ("let", "mut"):
                return var_tok.value
    return None


def scan_rust_source(source: str, filename: str = "main.rs") -> list[dict[str, Any]]:
    """Scan Rust source code for LLM FinOps and secret issues.

    Detects:
      - ``COST-001`` (HIGH): Hardcoded API keys (``sk-...``, ``AIzaSy...``,
        or literal strings passed to ``.with_api_key(...)`` / ``Client::new(...)``).
      - ``COST-002`` (HIGH): LLM calls inside ``loop {`` / ``while true {``,
        and unbounded ``.retry(...)`` calls.
      - ``COST-003`` (MEDIUM): Missing ``.max_tokens(...)`` (or
        ``.max_completion_tokens(...)`` / ``.max_output_tokens(...)``) on
        ``async-openai`` and ``rig`` builders/requests.

    Args:
        source: Rust source code string.
        filename: Logical file path attached to each finding.

    Returns:
        List of finding dictionaries sorted by ``(line, column, rule)``.
    """
    if not isinstance(source, str) or not source.strip():
        return []

    tokens = _tokenize_rust(source)
    findings: list[dict[str, Any]] = _scan_secrets(source, tokens, filename)
    if not tokens:
        findings.sort(key=lambda item: (item["line"], item["column"], item["rule"]))
        return findings

    n = len(tokens)
    scope_stack: list[str] = []
    # Track `(line, rule)` to avoid duplicate findings on the same construct
    seen_findings: set[tuple[int, str, str]] = set()
    # Track request builder variables whose `.max_tokens(...)` was already checked
    checked_vars: set[str] = set()

    def add_finding(finding: dict[str, Any]) -> None:
        key = (finding["line"], finding["rule"], finding["call"])
        if key not in seen_findings:
            seen_findings.add(key)
            findings.append(finding)

    def in_loop() -> bool:
        return "loop" in scope_stack

    i = 0
    while i < n:
        tok = tokens[i]

        # Track brace scopes for `loop {` / `while true {`
        if tok.kind == "punct":
            if tok.value == "{":
                scope_stack.append("loop" if _is_loop_open(tokens, i) else "block")
            elif tok.value == "}" and scope_stack:
                scope_stack.pop()
            i += 1
            continue

        if tok.kind != "ident":
            i += 1
            continue

        # 1. Check unbounded `.retry(...)`
        if (
            tok.value == "retry"
            and i > 0
            and tokens[i - 1].value == "."
            and i + 1 < n
            and tokens[i + 1].value == "("
        ):
            close_idx = _find_matching_delim(tokens, i + 1)
            arg_tokens = tokens[i + 2 : close_idx]
            unbounded, reason = _is_unbounded_retry(arg_tokens)
            if unbounded:
                add_finding(
                    {
                        "rule": "COST-002",
                        "severity": "HIGH",
                        "confidence": "high",
                        "file": filename,
                        "line": tok.line,
                        "end_line": tokens[close_idx].line,
                        "column": tok.col,
                        "call": "retry",
                        "sdk": "rust",
                        "message": f"Unbounded retry detected: {reason}.",
                        "suggested_fix": (
                            "Bound retries with a finite count (e.g. `.take(3)` on the "
                            "backoff strategy or `.retry(3)`)."
                        ),
                    }
                )
            i += 1
            continue

        # 2. Check `async-openai` request builders (`CreateChatCompletionRequestArgs::default()...`)
        if (
            tok.value in _OPENAI_BUILDER_TYPES
            and i + 2 < n
            and tokens[i + 1].value == "::"
            and tokens[i + 2].kind == "ident"
        ):
            chain_end = _find_chain_end(tokens, i)
            var_name = _assigned_var_before(tokens, i)
            if var_name:
                checked_vars.add(var_name)
            has_cap = _chain_has_max_tokens(tokens, i, chain_end)
            # Also check subsequent `var.max_tokens(...)` mutations in same scope
            if not has_cap and var_name:
                scan_limit = min(n - 3, chain_end + 40)
                for k in range(chain_end + 1, scan_limit):
                    if (
                        tokens[k].kind == "ident"
                        and tokens[k].value == var_name
                        and tokens[k + 1].value == "."
                        and tokens[k + 2].kind == "ident"
                        and tokens[k + 2].value in _MAX_TOKEN_METHODS
                    ):
                        has_cap = True
                        break
            if not has_cap:
                add_finding(
                    {
                        "rule": "COST-003",
                        "severity": "MEDIUM",
                        "confidence": "high",
                        "file": filename,
                        "line": tok.line,
                        "end_line": tokens[chain_end].line,
                        "column": tok.col,
                        "call": tok.value,
                        "sdk": "async-openai",
                        "message": (
                            f"`{tok.value}` is missing `.max_tokens(...)` or "
                            "`.max_completion_tokens(...)`, leaving output tokens uncapped."
                        ),
                        "suggested_fix": (
                            f"Add `.max_tokens(1024u32)` (or `.max_completion_tokens(1024u32)`) "
                            f"to `{tok.value}`."
                        ),
                    }
                )
            i += 1
            continue

        # 3. Check `async-openai` struct literals (`CreateChatCompletionRequest { ... }`)
        if (
            tok.value in _OPENAI_STRUCT_TYPES
            and i + 1 < n
            and tokens[i + 1].value == "{"
        ):
            close_idx = _find_matching_delim(tokens, i + 1)
            var_name = _assigned_var_before(tokens, i)
            if var_name:
                checked_vars.add(var_name)
            if not _struct_has_max_tokens(tokens, i + 1, close_idx):
                add_finding(
                    {
                        "rule": "COST-003",
                        "severity": "MEDIUM",
                        "confidence": "high",
                        "file": filename,
                        "line": tok.line,
                        "end_line": tokens[close_idx].line,
                        "column": tok.col,
                        "call": tok.value,
                        "sdk": "async-openai",
                        "message": (
                            f"`{tok.value}` struct literal is missing `max_tokens` or "
                            "`max_completion_tokens`, leaving output tokens uncapped."
                        ),
                        "suggested_fix": (
                            f"Set `max_tokens: Some(1024)` (or `max_completion_tokens: Some(1024)`) "
                            f"in `{tok.value}`."
                        ),
                    }
                )
            i += 1
            continue

        # 4. Check `rig` agent/completion builders (`client.agent(...)` / `completion_request(...)`)
        if (
            tok.value in ("agent", "completion_request")
            and i > 0
            and tokens[i - 1].value == "."
            and i + 1 < n
            and tokens[i + 1].value == "("
        ):
            chain_end = _find_chain_end(tokens, i)
            if not _chain_has_max_tokens(tokens, i, chain_end):
                add_finding(
                    {
                        "rule": "COST-003",
                        "severity": "MEDIUM",
                        "confidence": "high",
                        "file": filename,
                        "line": tok.line,
                        "end_line": tokens[chain_end].line,
                        "column": tok.col,
                        "call": tok.value,
                        "sdk": "rig",
                        "message": (
                            f"`rig` `{tok.value}(...)` builder is missing `.max_tokens(...)`, "
                            "leaving output token generation uncapped."
                        ),
                        "suggested_fix": (
                            f"Chain `.max_tokens(1024)` on the `{tok.value}(...)` builder."
                        ),
                    }
                )
            # Also check if `completion_request(...).send()` is inside `loop {`
            if tok.value == "completion_request" and in_loop():
                add_finding(
                    {
                        "rule": "COST-002",
                        "severity": "HIGH",
                        "confidence": "high",
                        "file": filename,
                        "line": tok.line,
                        "end_line": tokens[chain_end].line,
                        "column": tok.col,
                        "call": "completion_request",
                        "sdk": "rig",
                        "message": (
                            "`rig` `completion_request(...)` LLM call executed inside an "
                            "unbounded `loop {` block."
                        ),
                        "suggested_fix": (
                            "Move the LLM call outside `loop {` or replace with a bounded "
                            "`for _ in 0..MAX_ITERS` loop."
                        ),
                    }
                )
            i += 1
            continue

        # 5. Check `async-openai` LLM call sites inside `loop {`:
        #    `.chat().create(...)`, `.completions().create(...)`, `.responses().create(...)`
        if (
            tok.value in _OPENAI_CLIENT_GROUPS
            and i > 0
            and tokens[i - 1].value == "."
            and i + 5 < n
            and tokens[i + 1].value == "("
            and tokens[i + 2].value == ")"
            and tokens[i + 3].value == "."
            and tokens[i + 4].kind == "ident"
            and tokens[i + 4].value in _OPENAI_CREATE_METHODS
            and tokens[i + 5].value == "("
        ):
            call_name = f"{tok.value}().{tokens[i + 4].value}"
            close_idx = _find_matching_delim(tokens, i + 5)
            if in_loop():
                add_finding(
                    {
                        "rule": "COST-002",
                        "severity": "HIGH",
                        "confidence": "high",
                        "file": filename,
                        "line": tok.line,
                        "end_line": tokens[close_idx].line,
                        "column": tok.col,
                        "call": call_name,
                        "sdk": "async-openai",
                        "message": (
                            f"`async-openai` call `{call_name}(...)` executed inside an "
                            "unbounded `loop {` block."
                        ),
                        "suggested_fix": (
                            "Replace `loop {` with a bounded `for _ in 0..MAX_ITERS` loop "
                            "or enforce a strict iteration counter."
                        ),
                    }
                )
            i += 1
            continue

        # 6. Check `rig` LLM call sites inside `loop {`:
        #    `.prompt(...)`, `.stream_prompt(...)`, `.chat(...)`, `.stream_chat(...)`,
        #    `.extract(...)`, `.completion(...)`
        if (
            tok.value in _RIG_CALL_METHODS
            and i > 0
            and tokens[i - 1].value == "."
            and i + 1 < n
            and tokens[i + 1].value == "("
        ):
            # Avoid matching `.chat().create(...)` which is async-openai
            close_idx = _find_matching_delim(tokens, i + 1)
            is_openai_chat = (
                tok.value == "chat"
                and close_idx + 2 < n
                and tokens[close_idx + 1].value == "."
                and tokens[close_idx + 2].value in _OPENAI_CREATE_METHODS
            )
            if not is_openai_chat and in_loop():
                add_finding(
                    {
                        "rule": "COST-002",
                        "severity": "HIGH",
                        "confidence": "high",
                        "file": filename,
                        "line": tok.line,
                        "end_line": tokens[close_idx].line,
                        "column": tok.col,
                        "call": tok.value,
                        "sdk": "rig",
                        "message": (
                            f"`rig` LLM call `.{tok.value}(...)` executed inside an "
                            "unbounded `loop {` block."
                        ),
                        "suggested_fix": (
                            "Replace `loop {` with a bounded `for _ in 0..MAX_ITERS` loop "
                            "or move the LLM call outside the loop."
                        ),
                    }
                )
            i += 1
            continue

        i += 1

    findings.sort(key=lambda item: (item["line"], item["column"], item["rule"]))
    return findings
