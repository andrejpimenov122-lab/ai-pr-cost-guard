"""Static scanner for Swift OpenAI / LLM SDKs and iOS mobile key-leak / retry risks.

Detects:
- ``COST-001`` (CRITICAL): Client-side mobile API key embedding in Swift source
  (``sk-...``, ``sk-proj-...``, ``sk-svcacct-...``, ``sk-ant-...``, ``sk-or-v1-...``,
  ``AIzaSy...``, Bearer tokens, concatenated/joined key literals, and hardcoded
  string credentials passed to Swift LLM SDK initializers or HTTP headers).
- ``COST-002`` (HIGH): Unbounded retry loops and unbounded LLM loops in Swift
  (``while``, ``repeat { ... } while``, one-sided ``0...`` ranges, Combine
  ``.retry(Int.max)`` / ``.retry(.max)``, excessive retry caps, and unbounded
  recursive retries in ``catch`` / ``.failure`` handlers).

Uses only the Python 3.11+ standard library. Findings never include raw secrets.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import sys
from typing import Any

__all__ = ["scan_swift_source"]

_MAX_SAFE_LOOP_BOUND = 50
_MAX_SAFE_RETRY_COUNT = 10
_INF_INT = sys.maxsize

_SECRET_PATTERNS: tuple[tuple[str, str, str, re.Pattern[str]], ...] = (
    (
        "Anthropic",
        "anthropic",
        "sk-ant-***REDACTED***",
        re.compile(r"\bsk-ant-[A-Za-z0-9\-_]{10,}\b"),
    ),
    (
        "OpenAI",
        "openai",
        "sk-proj-***REDACTED***",
        re.compile(r"\bsk-proj-[A-Za-z0-9\-_]{10,}\b"),
    ),
    (
        "OpenAI",
        "openai",
        "sk-svcacct-***REDACTED***",
        re.compile(r"\bsk-svcacct-[A-Za-z0-9\-_]{10,}\b"),
    ),
    (
        "OpenRouter",
        "openrouter",
        "sk-or-v1-***REDACTED***",
        re.compile(r"\bsk-or-v1-[A-Za-z0-9\-_]{10,}\b"),
    ),
    (
        "OpenAI",
        "openai",
        "sk-***REDACTED***",
        re.compile(r"\bsk-(?:live-|test-)[A-Za-z0-9\-_]{8,}\b"),
    ),
    (
        "OpenAI",
        "openai",
        "sk-***REDACTED***",
        re.compile(r"\bsk-(?!ant-|proj-|svcacct-|or-v1-|live-|test-)[A-Za-z0-9]{16,}\b"),
    ),
    (
        "Google Gemini",
        "gemini",
        "AIzaSy***REDACTED***",
        re.compile(r"\bAIzaSy[A-Za-z0-9\-_]{20,45}\b"),
    ),
)

_BEARER_SK_RE = re.compile(r"(?i)\bBearer\s+(sk-[A-Za-z0-9\-_]{6,})\b")
_SHORT_SK_RE = re.compile(r"\bsk-[A-Za-z0-9\-_]{6,}\b")

_PLACEHOLDER_MARKERS: tuple[str, ...] = (
    "your_api_key",
    "your-api-key",
    "your_key",
    "your-key",
    "your_token",
    "your-token",
    "your_",
    "replace_me",
    "replace-me",
    "changeme",
    "placeholder",
    "insert_key",
    "insert-key",
    "insert_",
    "example_key",
    "example-key",
    "<your",
    "<api",
    "***",
    "redacted",
    "sk-...",
)

_INLINE_SUPPRESS_RE = re.compile(
    r"cost-guard:\s*ignore\s+([A-Za-z0-9_,\-\s]+?)(?:(?:\s+--\s+|\s+reason:\s*)(.+))?$",
    re.IGNORECASE,
)

_MULTI_CHAR_PUNCTS: tuple[str, ...] = (
    "..<",
    "...",
    "===",
    "!==",
    "??",
    "?.",
    "->",
    "==",
    "!=",
    "<=",
    ">=",
    "&&",
    "||",
    "+=",
    "-=",
    "*=",
    "/=",
)

_KEY_EXACT_IDENTS: frozenset[str] = frozenset({"key", "token", "secret", "credential"})

_KEY_IDENT_SUBSTRINGS: tuple[str, ...] = (
    "apikey",
    "apitoken",
    "authkey",
    "authtoken",
    "openaikey",
    "openaitoken",
    "openaisecret",
    "anthropickey",
    "anthropictoken",
    "claudekey",
    "geminikey",
    "bearertoken",
    "secretkey",
    "clientsecret",
    "llmkey",
)

_SDK_CREDENTIAL_CALLS: dict[str, tuple[str, frozenset[str]]] = {
    "OpenAI": ("openai", frozenset({"apiToken", "token", "apiKey"})),
    "SwiftOpenAI": ("openai", frozenset({"apiKey", "apiToken", "token"})),
    "OpenAISwift": ("openai", frozenset({"authToken", "apiKey", "apiToken"})),
    "makeDefaultOpenAI": ("openai", frozenset({"apiKey", "authToken"})),
    "AnthropicClient": ("anthropic", frozenset({"apiKey", "apiToken"})),
    "GenerativeModel": ("gemini", frozenset({"apiKey"})),
}

_FACTORY_CREDENTIAL_PARENTS: dict[str, str] = {
    "OpenAIServiceFactory": "openai",
    "AnthropicServiceFactory": "anthropic",
}

_AUTH_HEADER_NAMES: frozenset[str] = frozenset(
    {"authorization", "x-api-key", "api-key", "openai-api-key"}
)

_LLM_SDK_METHODS: dict[str, str] = {
    # MacPaw/OpenAI
    "chats": "openai",
    "chatsStream": "openai",
    "completions": "openai",
    "completionsStream": "openai",
    "embeddings": "openai",
    "images": "openai",
    "imageEdits": "openai",
    "imageVariations": "openai",
    "audioTranscriptions": "openai",
    "audioTranslations": "openai",
    "audioCreateSpeech": "openai",
    "moderations": "openai",
    # SwiftOpenAI / OpenAISwift / OpenAI responses
    "startChat": "openai",
    "startStreamedChat": "openai",
    "createChatCompletion": "openai",
    "createChatCompletions": "openai",
    "chatCompletion": "openai",
    "chatCompletions": "openai",
    "sendChat": "openai",
    "sendStreamingChat": "openai",
    "sendCompletion": "openai",
    "sendEmbeddings": "openai",
    "sendImages": "openai",
    "createImages": "openai",
    "createEmbeddings": "openai",
    "createResponse": "openai",
    "streamResponse": "openai",
    # SwiftAnthropic
    "createMessage": "anthropic",
    "streamMessage": "anthropic",
    # GoogleGenerativeAI / FirebaseVertexAI
    "generateContent": "gemini",
    "generateContentStream": "gemini",
    "sendMessage": "gemini",
    "sendMessageStream": "gemini",
    "embedContent": "gemini",
    "batchEmbedContents": "gemini",
}

_NETWORK_CALL_METHODS: frozenset[str] = frozenset(
    {"data", "bytes", "upload", "dataTask", "dataTaskPublisher"}
)

_RETRY_CONFIG_LABELS: frozenset[str] = frozenset(
    {
        "maxRetries",
        "retryLimit",
        "maxRetryCount",
        "retryCount",
        "maximumRetries",
        "maxAttempts",
    }
)

_GUARD_IDENT_SUBSTRINGS: tuple[str, ...] = (
    "attempt",
    "retr",
    "tries",
    "trycount",
    "remaining",
    "step",
    "turn",
    "iter",
    "depth",
    "budget",
    "deadline",
    "quota",
    "maxretries",
    "maxattempts",
    "maxsteps",
)

_CLOCK_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "Date",
        "ContinuousClock",
        "SuspendingClock",
        "DispatchTime",
        "DispatchWallTime",
        "CFAbsoluteTimeGetCurrent",
        "ProcessInfo",
    }
)

_BINARY_CONTINUATION_PUNCTS: frozenset[str] = frozenset(
    {"&&", "||", "==", "!=", "<", "<=", ">", ">=", "+", "-", "*", "/", "??", ","}
)


@dataclass(frozen=True, slots=True)
class _Token:
    kind: str  # "ident", "number", "string", "punct"
    value: str
    line: int
    col: int
    end_line: int


@dataclass(frozen=True, slots=True)
class _LoopInfo:
    kind: str  # "while", "repeat-while", "for"
    keyword_idx: int
    body_open: int
    body_close: int
    end_idx: int
    bounded: bool
    reason: str


def _is_placeholder_secret(raw_value: str) -> bool:
    """Return True for empty strings, redacted masks, or obvious doc placeholders."""
    stripped_raw = raw_value.strip()
    if not stripped_raw:
        return True
    lowered = stripped_raw.lower()
    if lowered.endswith("..."):
        return True
    for marker in _PLACEHOLDER_MARKERS:
        if marker in lowered:
            return True

    suffix = stripped_raw
    if lowered.startswith("bearer "):
        suffix = stripped_raw[7:].strip()
    for prefix in ("sk-ant-", "sk-proj-", "sk-svcacct-", "sk-or-v1-", "sk-live-", "sk-test-", "sk-", "AIzaSy"):
        if suffix.startswith(prefix):
            suffix = suffix[len(prefix) :]
            break
    cleaned = suffix.strip("-_")
    if not cleaned:
        return True
    if set(cleaned.lower()) <= {"x", "*"}:
        return True
    return False


def _extract_suppressions(source: str) -> dict[int, set[str]]:
    """Parse `// cost-guard: ignore RULE -- reason` inline suppressions."""
    suppressed: dict[int, set[str]] = {}
    for line_no, line_text in enumerate(source.splitlines(), start=1):
        match = _INLINE_SUPPRESS_RE.search(line_text)
        if not match:
            continue
        raw_rules = match.group(1)
        reason = (match.group(2) or "").strip()
        if not reason:
            continue
        rules = {
            part.strip().upper()
            for part in re.split(r"[,\s]+", raw_rules)
            if part.strip()
        }
        if rules:
            suppressed.setdefault(line_no, set()).update(rules)
            # Comment-only line also suppresses the immediately following statement line.
            stripped = line_text.lstrip()
            if stripped.startswith("//"):
                suppressed.setdefault(line_no + 1, set()).update(rules)
    return suppressed


def _is_suppressed(suppressions: dict[int, set[str]], line_no: int, rule: str) -> bool:
    active = suppressions.get(line_no)
    if not active:
        return False
    return rule.upper() in active or "ALL" in active or "*" in active


def _tokenize_swift(source: str) -> list[_Token]:
    """Tokenize Swift source, handling nested comments, raw/multiline strings, and `\\(...)`."""
    tokens: list[_Token] = []
    n = len(source)
    i = 0
    line = 1
    col = 1
    # Stack of active string interpolations: (hashes, multiline, inner_paren_depth)
    interp_stack: list[list[Any]] = []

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

    def read_string_segment(hashes: int, multiline: bool, start_line: int, start_col: int) -> None:
        """Scan Swift string characters until closing quotes or `\\#*( ` interpolation."""
        chars: list[str] = []
        closing = ('"""' if multiline else '"') + ("#" * hashes)
        escape_prefix = "\\" + ("#" * hashes)

        while i < n:
            if source.startswith(closing, i):
                if multiline:
                    # Handle up to two literal quotes immediately before closing `"""`
                    extra_quotes = 0
                    while (
                        i + extra_quotes + len(closing) <= n
                        and source[i + extra_quotes] == '"'
                        and source.startswith(closing, i + extra_quotes + 1)
                        and extra_quotes < 2
                    ):
                        extra_quotes += 1
                    if extra_quotes:
                        chars.append('"' * extra_quotes)
                        advance(extra_quotes)
                advance(len(closing))
                tokens.append(_Token("string", "".join(chars), start_line, start_col, line))
                return

            if not multiline and source[i] == "\n":
                # Unterminated single-line string literal
                tokens.append(_Token("string", "".join(chars), start_line, start_col, line))
                return

            if source.startswith(escape_prefix, i):
                esc_after = i + len(escape_prefix)
                if esc_after < n:
                    esc_ch = source[esc_after]
                    if esc_ch == "(":
                        # String interpolation segment boundary
                        tokens.append(_Token("string", "".join(chars), start_line, start_col, line))
                        interp_line, interp_col = line, col
                        advance(len(escape_prefix) + 1)
                        tokens.append(_Token("punct", "\\(", interp_line, interp_col, line))
                        interp_stack.append([hashes, multiline, 0])
                        return
                    if esc_ch == "u" and esc_after + 1 < n and source[esc_after + 1] == "{":
                        brace_end = source.find("}", esc_after + 2)
                        if brace_end != -1 and brace_end - (esc_after + 2) <= 8:
                            hex_digits = source[esc_after + 2 : brace_end]
                            if hex_digits and all(c in "0123456789abcdefABCDEF" for c in hex_digits):
                                try:
                                    codepoint = int(hex_digits, 16)
                                    if 0 <= codepoint <= 0x10FFFF:
                                        chars.append(chr(codepoint))
                                        advance(brace_end + 1 - i)
                                        continue
                                except ValueError:
                                    pass
                    escape_map = {
                        "n": "\n",
                        "r": "\r",
                        "t": "\t",
                        "0": "\0",
                        '"': '"',
                        "'": "'",
                        "\\": "\\",
                    }
                    chars.append(escape_map.get(esc_ch, esc_ch))
                    advance(len(escape_prefix) + 1)
                    continue

            chars.append(source[i])
            advance()

        tokens.append(_Token("string", "".join(chars), start_line, start_col, line))

    while i < n:
        ch = source[i]

        # Whitespace
        if ch.isspace():
            advance()
            continue

        # Single-line comment
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            while i < n and source[i] != "\n":
                advance()
            continue

        # Nested block comment `/* ... /* ... */ ... */`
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

        # Closing `)` of an active string interpolation
        if ch == ")" and interp_stack and interp_stack[-1][2] == 0:
            close_line, close_col = line, col
            advance()
            tokens.append(_Token("punct", ")", close_line, close_col, line))
            hashes, multiline, _ = interp_stack.pop()
            seg_line, seg_col = line, col
            read_string_segment(hashes, multiline, seg_line, seg_col)
            continue

        # Extended raw string `#+"..."#+` or raw regex `#+/.../#+`
        if ch == "#":
            j = i
            while j < n and source[j] == "#":
                j += 1
            hashes = j - i
            if j < n and source[j] == '"':
                start_line, start_col = line, col
                multiline = source.startswith('"""', j)
                advance(hashes + (3 if multiline else 1))
                read_string_segment(hashes, multiline, start_line, start_col)
                continue
            if j < n and source[j] == "/":
                # Swift extended regex literal `#/.../#`
                closing_regex = "/" + ("#" * hashes)
                end_rx = source.find(closing_regex, j + 1)
                if end_rx != -1:
                    start_line, start_col = line, col
                    advance(end_rx + len(closing_regex) - i)
                    tokens.append(_Token("punct", "<regex>", start_line, start_col, line))
                    continue

        # Standard / multiline string literal `"..."` or `"""..."""`
        if ch == '"':
            start_line, start_col = line, col
            multiline = source.startswith('"""', i)
            advance(3 if multiline else 1)
            read_string_segment(0, multiline, start_line, start_col)
            continue

        # Backtick-escaped Swift identifier `` `default` ``
        if ch == "`":
            end_bt = source.find("`", i + 1)
            if end_bt != -1 and "\n" not in source[i + 1 : end_bt]:
                start_line, start_col = line, col
                ident_val = source[i + 1 : end_bt]
                advance(end_bt + 1 - i)
                tokens.append(_Token("ident", ident_val, start_line, start_col, line))
                continue

        # Identifiers / keywords / `$0` closure args
        if ch.isalpha() or ch in ("_", "$"):
            start_line, start_col = line, col
            start_idx = i
            advance()
            while i < n and (source[i].isalnum() or source[i] == "_"):
                advance()
            tokens.append(_Token("ident", source[start_idx:i], start_line, start_col, line))
            continue

        # Numeric literals (decimal, hex, binary, octal, floats, underscores)
        if ch.isdigit():
            start_line, start_col = line, col
            start_idx = i
            advance()
            while i < n:
                c = source[i]
                if c.isalnum() or c == "_":
                    advance()
                elif c == "." and i + 1 < n and source[i + 1].isdigit():
                    advance(2)
                else:
                    break
            tokens.append(_Token("number", source[start_idx:i], start_line, start_col, line))
            continue

        # Multi-character punctuation
        matched_punct: str | None = None
        for mp in _MULTI_CHAR_PUNCTS:
            if source.startswith(mp, i):
                matched_punct = mp
                break
        if matched_punct is not None:
            start_line, start_col = line, col
            advance(len(matched_punct))
            tokens.append(_Token("punct", matched_punct, start_line, start_col, line))
            continue

        # Single-character punctuation (track nested parens inside interpolation)
        start_line, start_col = line, col
        if ch == "(" and interp_stack:
            interp_stack[-1][2] += 1
        elif ch == ")" and interp_stack and interp_stack[-1][2] > 0:
            interp_stack[-1][2] -= 1
        advance()
        tokens.append(_Token("punct", ch, start_line, start_col, line))

    return tokens


def _matching_pairs(tokens: list[_Token]) -> dict[int, int]:
    """Map opening `(`, `\\(`, `[`, `{` token indices to their matching closing token index."""
    open_to_close = {"(": ")", "\\(": ")", "[": "]", "{": "}"}
    stack: list[tuple[int, str]] = []
    pairs: dict[int, int] = {}
    for idx, tok in enumerate(tokens):
        if tok.kind != "punct":
            continue
        expected = open_to_close.get(tok.value)
        if expected is not None:
            stack.append((idx, expected))
        elif tok.value in {")", "]", "}"}:
            if stack and stack[-1][1] == tok.value:
                open_idx, _ = stack.pop()
                pairs[open_idx] = idx
    return pairs


def _split_top_level(
    tokens: list[_Token],
    pairs: dict[int, int],
    start: int,
    end: int,
    sep: str,
) -> list[tuple[int, int]]:
    """Split `[start, end)` by top-level punctuation `sep`, skipping nested delimiters."""
    parts: list[tuple[int, int]] = []
    cur = idx = start
    while idx < end:
        if idx in pairs:
            idx = pairs[idx] + 1
            continue
        if tokens[idx].kind == "punct" and tokens[idx].value == sep:
            parts.append((cur, idx))
            cur = idx + 1
        idx += 1
    if cur <= end:
        parts.append((cur, end))
    return parts


def _parse_int_literal(tok: _Token) -> int | None:
    if tok.kind != "number":
        return None
    cleaned = tok.value.replace("_", "")
    if "." in cleaned:
        return None
    try:
        return int(cleaned, 0)
    except ValueError:
        return None


def _expr_end(tokens: list[_Token], pairs: dict[int, int], start: int) -> int:
    """Find the end of a Swift RHS expression starting at `start`."""
    n = len(tokens)
    idx = start
    while idx < n:
        tok = tokens[idx]
        if tok.kind == "punct" and tok.value in {";", ",", "}", ")", "]"}:
            break
        if idx > start and tok.line > tokens[idx - 1].line:
            prev = tokens[idx - 1]
            cur_continues = tok.kind == "punct" and (
                tok.value in _BINARY_CONTINUATION_PUNCTS or tok.value == "."
            )
            prev_continues = prev.kind == "punct" and (
                prev.value in _BINARY_CONTINUATION_PUNCTS or prev.value == "."
            )
            if not (cur_continues or prev_continues):
                break
        if idx in pairs:
            idx = pairs[idx] + 1
        else:
            idx += 1
    return idx


def _eval_int_expr(
    tokens: list[_Token],
    pairs: dict[int, int],
    start: int,
    end: int,
    int_bindings: list[dict[str, int]],
) -> int | None:
    """Evaluate static Swift integer literals, `.max`, `Int.max`, and constant `let` bindings."""
    while start < end and tokens[start].value == "(" and pairs.get(start) == end - 1:
        start += 1
        end -= 1
    if start >= end:
        return None

    # `.max`
    if (
        end - start == 2
        and tokens[start].kind == "punct"
        and tokens[start].value == "."
        and tokens[start + 1].kind == "ident"
        and tokens[start + 1].value == "max"
    ):
        return _INF_INT

    # `Int.max`, `UInt.max`, `Int64.max`
    if (
        end - start == 3
        and tokens[start].kind == "ident"
        and tokens[start].value in {"Int", "UInt", "Int64", "UInt64", "Int32", "UInt32"}
        and tokens[start + 1].value == "."
        and tokens[start + 2].value == "max"
    ):
        return _INF_INT

    # `Double.infinity` / `.infinity`
    if tokens[end - 1].kind == "ident" and tokens[end - 1].value == "infinity":
        return _INF_INT

    if end - start == 1:
        only = tokens[start]
        num = _parse_int_literal(only)
        if num is not None:
            return num
        if only.kind == "ident":
            for scope in reversed(int_bindings):
                if only.value in scope:
                    return scope[only.value]
        return None

    if end - start == 2 and tokens[start].value == "-" and tokens[start + 1].kind == "number":
        num = _parse_int_literal(tokens[start + 1])
        return -num if num is not None else None

    return None


def _eval_string_expr(
    tokens: list[_Token],
    pairs: dict[int, int],
    start: int,
    end: int,
    str_bindings: list[dict[str, tuple[str, int]]],
) -> tuple[str, int] | None:
    """Evaluate a static Swift string expression, returning `(resolved_text, origin_tok_idx)`."""
    while start < end and tokens[start].value == "(" and pairs.get(start) == end - 1:
        start += 1
        end -= 1
    if start >= end:
        return None

    # `["sk", "proj", "..."].joined(separator: "-")` or `.joined()`
    if (
        tokens[start].kind == "punct"
        and tokens[start].value == "["
        and start in pairs
    ):
        arr_close = pairs[start]
        if (
            arr_close + 3 < end
            and tokens[arr_close + 1].value == "."
            and tokens[arr_close + 2].kind == "ident"
            and tokens[arr_close + 2].value == "joined"
            and tokens[arr_close + 3].value == "("
            and pairs.get(arr_close + 3) == end - 1
        ):
            sep = ""
            join_args = tokens[arr_close + 4 : end - 1]
            if join_args:
                if (
                    len(join_args) == 3
                    and join_args[0].value == "separator"
                    and join_args[1].value == ":"
                    and join_args[2].kind == "string"
                ):
                    sep = join_args[2].value
                else:
                    return None
            elem_ranges = _split_top_level(tokens, pairs, start + 1, arr_close, ",")
            elem_strs: list[str] = []
            origin = start
            for e_start, e_end in elem_ranges:
                if e_start == e_end:
                    continue
                resolved = _eval_string_expr(tokens, pairs, e_start, e_end, str_bindings)
                if resolved is None:
                    return None
                if not elem_strs:
                    origin = resolved[1]
                elem_strs.append(resolved[0])
            return sep.join(elem_strs), origin

    # Top-level `+` concatenation
    plus_parts = _split_top_level(tokens, pairs, start, end, "+")
    if len(plus_parts) > 1:
        pieces: list[str] = []
        origin_idx: int | None = None
        for p_start, p_end in plus_parts:
            if p_start >= p_end:
                return None
            sub = _eval_string_expr(tokens, pairs, p_start, p_end, str_bindings)
            if sub is None:
                return None
            if origin_idx is None:
                origin_idx = sub[1]
            pieces.append(sub[0])
        return "".join(pieces), (origin_idx if origin_idx is not None else start)

    # Single identifier lookup
    if end - start == 1 and tokens[start].kind == "ident":
        name = tokens[start].value
        for scope in reversed(str_bindings):
            if name in scope:
                return scope[name]
        return None

    # Contiguous string / interpolated-string sequence: `"prefix " \(expr) " suffix"`
    idx = start
    chunks: list[str] = []
    origin_tok = start
    while idx < end:
        tok = tokens[idx]
        if tok.kind == "string":
            chunks.append(tok.value)
            idx += 1
        elif tok.kind == "punct" and tok.value == "\\(" and idx in pairs:
            close_interp = pairs[idx]
            inner = _eval_string_expr(tokens, pairs, idx + 1, close_interp, str_bindings)
            if inner is None:
                return None
            chunks.append(inner[0])
            idx = close_interp + 1
        else:
            return None
    return "".join(chunks), origin_tok


def _match_secret_in_text(text: str) -> tuple[str, str, str] | None:
    """Return `(provider_label, sdk_slug, redacted_label)` if `text` contains an API key."""
    for provider, sdk_slug, redacted_label, pattern in _SECRET_PATTERNS:
        for match in pattern.finditer(text):
            raw = match.group(0)
            if not _is_placeholder_secret(raw):
                return provider, sdk_slug, redacted_label

    bearer_match = _BEARER_SK_RE.search(text)
    if bearer_match:
        raw_sk = bearer_match.group(1)
        if not _is_placeholder_secret(raw_sk):
            if raw_sk.startswith("sk-ant-"):
                return "Anthropic", "anthropic", "sk-ant-***REDACTED***"
            if raw_sk.startswith("sk-proj-"):
                return "OpenAI", "openai", "sk-proj-***REDACTED***"
            return "OpenAI", "openai", "sk-***REDACTED***"

    return None


def _parse_call_args(
    tokens: list[_Token],
    pairs: dict[int, int],
    open_paren: int,
) -> list[tuple[str | None, int, int]]:
    """Return `[(label_or_None, val_start, val_end), ...]` for `(` at `open_paren`."""
    close_paren = pairs.get(open_paren)
    if close_paren is None or close_paren <= open_paren + 1:
        return []
    result: list[tuple[str | None, int, int]] = []
    for a_start, a_end in _split_top_level(tokens, pairs, open_paren + 1, close_paren, ","):
        if a_start >= a_end:
            continue
        if (
            a_end - a_start >= 2
            and tokens[a_start].kind == "ident"
            and tokens[a_start + 1].kind == "punct"
            and tokens[a_start + 1].value == ":"
        ):
            result.append((tokens[a_start].value, a_start + 2, a_end))
        else:
            result.append((None, a_start, a_end))
    return result


def _collect_mutated_identifiers(
    tokens: list[_Token],
    pairs: dict[int, int],
    body_start: int,
    body_end: int,
) -> set[str]:
    """Collect identifiers mutated inside `[body_start, body_end)` outside throwing `do` tails."""
    mutated: set[str] = set()
    idx = body_start
    while idx < body_end:
        tok = tokens[idx]
        # Inside `do { ... } catch { ... }`, mutations placed *after* a `try` inside `do`
        # are skipped whenever `try` throws; inspect `do` only up to its first `try`.
        if (
            tok.kind == "ident"
            and tok.value == "do"
            and idx + 1 < body_end
            and tokens[idx + 1].value == "{"
            and idx + 1 in pairs
        ):
            do_close = pairs[idx + 1]
            has_catch = do_close + 1 < len(tokens) and tokens[do_close + 1].value == "catch"
            if has_catch:
                first_try = next(
                    (
                        k
                        for k in range(idx + 2, do_close)
                        if tokens[k].kind == "ident" and tokens[k].value == "try"
                    ),
                    do_close,
                )
                mutated.update(_collect_mutated_identifiers(tokens, pairs, idx + 2, first_try))
                idx = do_close + 1
                continue

        if tok.kind == "ident" and idx + 1 < body_end:
            nxt = tokens[idx + 1]
            if nxt.kind == "punct" and nxt.value in {"+=", "-="}:
                mutated.add(tok.value)
            elif nxt.kind == "punct" and nxt.value == "=" and idx + 2 < body_end:
                # Check `x = x + 1` or `x = x - 1`
                rhs_end = min(body_end, _expr_end(tokens, pairs, idx + 2))
                rhs_vals = [t.value for t in tokens[idx + 2 : rhs_end]]
                if tok.value in rhs_vals and ("+" in rhs_vals or "-" in rhs_vals):
                    mutated.add(tok.value)
        idx += 1
    return mutated


def _expr_uses_clock(tokens: list[_Token], start: int, end: int) -> bool:
    for idx in range(start, end):
        tok = tokens[idx]
        if tok.kind == "ident" and tok.value in _CLOCK_IDENTIFIERS:
            return True
    return False


def _condition_is_bounded(
    tokens: list[_Token],
    pairs: dict[int, int],
    start: int,
    end: int,
    mutated: set[str],
    int_bindings: list[dict[str, int]],
) -> bool:
    """Return True if a Swift `while` / `repeat-while` condition bounds loop iterations."""
    while start < end and tokens[start].value == "(" and pairs.get(start) == end - 1:
        start += 1
        end -= 1
    if start >= end:
        return False

    if end - start == 1 and tokens[start].kind == "ident" and tokens[start].value == "false":
        return True

    if _expr_uses_clock(tokens, start, end):
        return True

    or_terms = _split_top_level(tokens, pairs, start, end, "||")
    if len(or_terms) > 1:
        return all(
            _condition_is_bounded(tokens, pairs, a, b, mutated, int_bindings)
            for a, b in or_terms
        )

    and_terms = _split_top_level(tokens, pairs, start, end, "&&")
    if len(and_terms) > 1:
        return any(
            _condition_is_bounded(tokens, pairs, a, b, mutated, int_bindings)
            for a, b in and_terms
        )

    # Relational comparison `<`, `<=`, `>`, `>=`
    op_idx = -1
    idx = start
    while idx < end:
        if idx in pairs:
            idx = pairs[idx] + 1
            continue
        if tokens[idx].kind == "punct" and tokens[idx].value in {"<", "<=", ">", ">="}:
            op_idx = idx
            break
        idx += 1

    if op_idx <= start or op_idx >= end - 1:
        return False

    op = tokens[op_idx].value
    lhs_start, lhs_end = start, op_idx
    rhs_start, rhs_end = op_idx + 1, end

    lhs_int = _eval_int_expr(tokens, pairs, lhs_start, lhs_end, int_bindings)
    rhs_int = _eval_int_expr(tokens, pairs, rhs_start, rhs_end, int_bindings)

    # Reject `.max` / `Int.max` or excessive static bounds (unless token/budget named)
    cond_idents = {
        tokens[k].value.lower()
        for k in range(start, end)
        if tokens[k].kind == "ident"
    }
    is_budget_named = any(
        kw in ident for ident in cond_idents for kw in ("token", "budget", "cost", "char")
    )
    for bound_val in (lhs_int, rhs_int):
        if bound_val is not None:
            if bound_val >= _INF_INT:
                return False
            if bound_val > _MAX_SAFE_LOOP_BOUND and not is_budget_named:
                return False

    # Reject monotonic non-terminating checks such as `while attempt >= 0` when `attempt` starts >= 0
    if op in {">", ">="} and rhs_int == 0:
        # Bounded only for countdown counters such as `retriesLeft > 0`
        lhs_names = {tokens[k].value for k in range(lhs_start, lhs_end) if tokens[k].kind == "ident"}
        if not (lhs_names & mutated):
            return False
        if not any(
            kw in name.lower() for name in lhs_names for kw in ("left", "remain", "retr", "budget")
        ):
            return False
        return True

    compared_idents = {
        tokens[k].value
        for k in range(start, end)
        if tokens[k].kind == "ident"
    }
    return bool(compared_idents & mutated)


def _block_exits_loop(tokens: list[_Token], pairs: dict[int, int], open_brace: int) -> bool:
    """Return True if `{ ... }` at `open_brace` contains a top-level `break`, `return`, or `throw`."""
    close_brace = pairs.get(open_brace)
    if close_brace is None:
        return False
    idx = open_brace + 1
    while idx < close_brace:
        tok = tokens[idx]
        if tok.kind == "ident" and tok.value in {"break", "return", "throw"}:
            return True
        if idx in pairs:
            idx = pairs[idx] + 1
        else:
            idx += 1
    return False


def _is_guard_or_if_cap(
    tokens: list[_Token],
    pairs: dict[int, int],
    cond_start: int,
    cond_end: int,
    mutated: set[str],
    int_bindings: list[dict[str, int]],
) -> bool:
    """Return True if an `if`/`guard` test checks an attempt, retry, budget, or deadline cap."""
    if cond_start >= cond_end:
        return False
    if _expr_uses_clock(tokens, cond_start, cond_end):
        return True

    # Reject string equality checks like `finishReason == "stop"`
    if any(tokens[k].kind == "string" for k in range(cond_start, cond_end)):
        return False

    idents = [tokens[k].value for k in range(cond_start, cond_end) if tokens[k].kind == "ident"]
    lowered_idents = {name.lower() for name in idents}

    # Reject `.max` / `Int.max` or huge static thresholds
    has_rel_op = False
    for k in range(cond_start, cond_end):
        if tokens[k].kind == "punct" and tokens[k].value in {"<", "<=", ">", ">=", "==", "!="}:
            has_rel_op = True
        if (
            tokens[k].kind == "ident"
            and tokens[k].value == "max"
            and k > cond_start
            and tokens[k - 1].value == "."
        ):
            return False

    is_budget = any(
        kw in ident for ident in lowered_idents for kw in ("token", "budget", "cost", "deadline", "quota")
    )
    for k in range(cond_start, cond_end):
        val = _parse_int_literal(tokens[k])
        if val is not None and val > _MAX_SAFE_LOOP_BOUND and not is_budget:
            return False

    if has_rel_op and (set(idents) & mutated):
        return True

    if any(sub in ident for ident in lowered_idents for sub in _GUARD_IDENT_SUBSTRINGS):
        # Exclude `let x = ...` optional bindings without relational/boolean cap
        if "let" in idents and not has_rel_op:
            return False
        return True

    return False


def _body_has_attempt_or_budget_exit(
    tokens: list[_Token],
    pairs: dict[int, int],
    body_open: int,
    body_close: int,
    mutated: set[str],
    int_bindings: list[dict[str, int]],
) -> bool:
    """Inspect loop body (including `catch` blocks, excluding nested funcs/loops) for finite guards."""
    idx = body_open + 1
    while idx < body_close:
        tok = tokens[idx]
        # Do not descend into nested `func`, `while`, `repeat`, or `for` declarations
        if tok.kind == "ident" and tok.value in {"func", "while", "repeat", "for"}:
            brace = next(
                (
                    b
                    for b in range(idx + 1, body_close)
                    if tokens[b].kind == "punct" and tokens[b].value == "{"
                ),
                None,
            )
            if brace is not None and brace in pairs:
                idx = pairs[brace] + 1
                continue

        # Swift `guard <cond> else { break / return / throw }`
        if tok.kind == "ident" and tok.value == "guard":
            else_idx = None
            scan = idx + 1
            while scan < body_close:
                if scan in pairs and tokens[scan].value != "{":
                    scan = pairs[scan] + 1
                    continue
                if tokens[scan].kind == "ident" and tokens[scan].value == "else":
                    else_idx = scan
                    break
                scan += 1
            if (
                else_idx is not None
                and else_idx + 1 < body_close
                and tokens[else_idx + 1].value == "{"
                and _block_exits_loop(tokens, pairs, else_idx + 1)
                and _is_guard_or_if_cap(tokens, pairs, idx + 1, else_idx, mutated, int_bindings)
            ):
                return True

        # Swift `if <cond> { break / return / throw }`
        if tok.kind == "ident" and tok.value == "if":
            brace_idx = None
            scan = idx + 1
            while scan < body_close:
                if scan in pairs and tokens[scan].value in {"(", "\\(", "["}:
                    scan = pairs[scan] + 1
                    continue
                if tokens[scan].kind == "punct" and tokens[scan].value == "{":
                    brace_idx = scan
                    break
                scan += 1
            if (
                brace_idx is not None
                and _block_exits_loop(tokens, pairs, brace_idx)
                and _is_guard_or_if_cap(tokens, pairs, idx + 1, brace_idx, mutated, int_bindings)
            ):
                return True

        idx += 1
    return False


def _classify_for_sequence(
    tokens: list[_Token],
    pairs: dict[int, int],
    seq_start: int,
    seq_end: int,
    int_bindings: list[dict[str, int]],
) -> tuple[bool | None, str]:
    """Classify `for ... in <seq>` sequence.

    Returns `(True, "")` if finitely bounded, `(False, reason)` if explicitly unbounded
    (e.g. `0...` or `0..<Int.max`), or `(None, reason)` if iterating an unsliced collection.
    """
    while seq_start < seq_end and tokens[seq_start].value == "(" and pairs.get(seq_start) == seq_end - 1:
        seq_start += 1
        seq_end -= 1
    if seq_start >= seq_end:
        return True, ""

    # Strip optional `where ...` clause
    for k in range(seq_start, seq_end):
        if tokens[k].kind == "ident" and tokens[k].value == "where":
            seq_end = k
            break

    # Check `.prefix(N)`
    for k in range(seq_start, seq_end):
        if (
            tokens[k].kind == "ident"
            and tokens[k].value == "prefix"
            and k > seq_start
            and tokens[k - 1].value == "."
            and k + 1 < seq_end
            and tokens[k + 1].value == "("
            and k + 1 in pairs
        ):
            close_p = pairs[k + 1]
            bound_val = _eval_int_expr(tokens, pairs, k + 2, close_p, int_bindings)
            if bound_val is not None and bound_val >= _INF_INT:
                return False, "`for` loop with `.prefix(Int.max)`"
            if bound_val is not None and bound_val > _MAX_SAFE_LOOP_BOUND:
                return False, f"`for` loop with `.prefix({bound_val})` (> {_MAX_SAFE_LOOP_BOUND})"
            return True, ""

    # Check `stride(from: ..., to:/through: ..., by: ...)`
    if (
        tokens[seq_start].kind == "ident"
        and tokens[seq_start].value == "stride"
        and seq_start + 1 < seq_end
        and tokens[seq_start + 1].value == "("
        and pairs.get(seq_start + 1) == seq_end - 1
    ):
        for label, a_start, a_end in _parse_call_args(tokens, pairs, seq_start + 1):
            if label in {"to", "through"}:
                bound_val = _eval_int_expr(tokens, pairs, a_start, a_end, int_bindings)
                if bound_val is not None and bound_val >= _INF_INT:
                    return False, "`stride` to `Int.max`"
                if bound_val is not None and bound_val > _MAX_SAFE_LOOP_BOUND:
                    return False, f"`stride` to `{bound_val}` (> {_MAX_SAFE_LOOP_BOUND})"
                return True, ""

    # Array literal `[a, b, c]`
    if tokens[seq_start].value == "[" and pairs.get(seq_start) == seq_end - 1:
        elems = [
            part
            for part in _split_top_level(tokens, pairs, seq_start + 1, seq_end - 1, ",")
            if part[0] < part[1]
        ]
        if len(elems) <= _MAX_SAFE_LOOP_BOUND:
            return True, ""
        return False, f"array literal of {len(elems)} items"

    # Range operators `..<` and `...`
    range_idx = -1
    idx = seq_start
    while idx < seq_end:
        if idx in pairs:
            idx = pairs[idx] + 1
            continue
        if tokens[idx].kind == "punct" and tokens[idx].value in {"..<", "..."}:
            range_idx = idx
            break
        idx += 1

    if range_idx != -1:
        op = tokens[range_idx].value
        # Postfix one-sided infinite range `0...` or `1...`
        if op == "..." and range_idx == seq_end - 1:
            return False, "one-sided infinite Swift range (`...`)"
        upper = _eval_int_expr(tokens, pairs, range_idx + 1, seq_end, int_bindings)
        lower = _eval_int_expr(tokens, pairs, seq_start, range_idx, int_bindings) or 0
        if upper is not None:
            if upper >= _INF_INT:
                return False, f"range `{op}Int.max`"
            span = (upper - lower + 1) if op == "..." else (upper - lower)
            if span > _MAX_SAFE_LOOP_BOUND:
                return False, f"range of {span} iterations (> {_MAX_SAFE_LOOP_BOUND})"
        return True, ""

    return None, "unsliced `for ... in` sequence"


def _loop_has_uncapped_catch_or_try_retry(
    tokens: list[_Token],
    pairs: dict[int, int],
    body_open: int,
    body_close: int,
) -> int | None:
    """Return token index of retry `try` inside `[body_open, body_close)` if errors retry endlessly."""
    idx = body_open + 1
    while idx < body_close:
        tok = tokens[idx]
        # Skip nested functions
        if tok.kind == "ident" and tok.value == "func":
            brace = next(
                (b for b in range(idx + 1, body_close) if tokens[b].value == "{"),
                None,
            )
            if brace is not None and brace in pairs:
                idx = pairs[brace] + 1
                continue

        # `do { ... try ... } catch ... { ... }`
        if (
            tok.kind == "ident"
            and tok.value == "do"
            and idx + 1 < body_close
            and tokens[idx + 1].value == "{"
            and idx + 1 in pairs
        ):
            do_close = pairs[idx + 1]
            try_tok_idx = next(
                (
                    k
                    for k in range(idx + 2, do_close)
                    if tokens[k].kind == "ident" and tokens[k].value == "try"
                ),
                None,
            )
            # Inspect all chained `catch` clauses following `do { ... }`
            scan = do_close + 1
            saw_catch = False
            any_catch_continues = False
            while scan < body_close and tokens[scan].kind == "ident" and tokens[scan].value == "catch":
                saw_catch = True
                catch_brace = next(
                    (
                        b
                        for b in range(scan + 1, body_close)
                        if tokens[b].kind == "punct" and tokens[b].value == "{"
                    ),
                    None,
                )
                if catch_brace is None or catch_brace not in pairs:
                    break
                if not _block_exits_loop(tokens, pairs, catch_brace):
                    any_catch_continues = True
                scan = pairs[catch_brace] + 1
            if saw_catch and any_catch_continues and try_tok_idx is not None:
                return try_tok_idx
            idx = scan
            continue

        # `try?` inside an unbounded loop (swallows failure to `nil` and retries next iteration)
        if (
            tok.kind == "ident"
            and tok.value == "try"
            and idx + 1 < body_close
            and tokens[idx + 1].kind == "punct"
            and tokens[idx + 1].value == "?"
        ):
            return idx

        idx += 1
    return None


def scan_swift_source(source: str, filename: str = 'App.swift') -> list[dict]:
    """Scan Swift source for client-side mobile API key leaks and unbounded retry loops.

    Args:
        source: Swift source code text.
        filename: Logical file path attached to each finding (defaults to ``'App.swift'``).

    Returns:
        List of finding dicts sorted by ``(line, column, rule)``.
    """
    if not isinstance(source, str) or not source.strip():
        return []

    suppressions = _extract_suppressions(source)
    tokens = _tokenize_swift(source)
    if not tokens:
        return []

    pairs = _matching_pairs(tokens)
    n = len(tokens)
    findings: list[dict[str, Any]] = []
    flagged_key_lines: set[int] = set()
    flagged_key_origins: set[int] = set()
    seen_cost002: set[tuple[int, str]] = set()

    def emit_key_finding(
        tok_idx: int,
        end_tok_idx: int,
        provider: str,
        sdk_slug: str,
        redacted_label: str,
        call_name: str,
        detail: str,
    ) -> None:
        tok = tokens[tok_idx]
        if _is_suppressed(suppressions, tok.line, "COST-001"):
            return
        if tok.line in flagged_key_lines or tok_idx in flagged_key_origins:
            return
        flagged_key_lines.add(tok.line)
        flagged_key_origins.add(tok_idx)
        findings.append(
            {
                "rule": "COST-001",
                "severity": "CRITICAL",
                "confidence": "high",
                "file": filename,
                "line": tok.line,
                "end_line": max(tok.end_line, tokens[end_tok_idx].end_line),
                "column": tok.col,
                "sdk": sdk_slug,
                "call": call_name,
                "message": (
                    f"Client-side {provider} API key ({redacted_label}) {detail} in Swift mobile source. "
                    "Keys compiled into iOS/macOS app binaries can be trivially extracted from the IPA bundle."
                ),
                "suggested_fix": (
                    f"Revoke/rotate the {provider} credential immediately and route LLM requests through "
                    "an authenticated backend proxy using short-lived tokens or App Attest instead of "
                    "embedding provider secrets in client-side Swift code."
                ),
            }
        )

    def emit_retry_finding(
        tok_idx: int,
        end_tok_idx: int,
        sdk_slug: str,
        call_name: str,
        message: str,
        fix: str,
        ctx_start_line: int | None = None,
        ctx_end_line: int | None = None,
    ) -> None:
        tok = tokens[tok_idx]
        if _is_suppressed(suppressions, tok.line, "COST-002"):
            return
        dedup_key = (tok.line, call_name)
        if dedup_key in seen_cost002:
            return
        seen_cost002.add(dedup_key)
        entry: dict[str, Any] = {
            "rule": "COST-002",
            "severity": "HIGH",
            "confidence": "high",
            "file": filename,
            "line": tok.line,
            "end_line": max(tok.end_line, tokens[end_tok_idx].end_line),
            "column": tok.col,
            "sdk": sdk_slug,
            "call": call_name,
            "message": message,
            "suggested_fix": fix,
        }
        if ctx_start_line is not None:
            entry["context_start_line"] = ctx_start_line
        if ctx_end_line is not None:
            entry["context_end_line"] = ctx_end_line
        findings.append(entry)

    # ------------------------------------------------------------------
    # Pass 1: Direct secret scan across decoded Swift string tokens
    # ------------------------------------------------------------------
    for idx, tok in enumerate(tokens):
        if tok.kind != "string":
            continue
        matched = _match_secret_in_text(tok.value)
        if matched is not None:
            provider, sdk_slug, redacted_label = matched
            emit_key_finding(
                idx,
                idx,
                provider,
                sdk_slug,
                redacted_label,
                "hardcoded_api_key",
                "embedded directly",
            )

    # ------------------------------------------------------------------
    # Pass 2: Lexical bindings, constant-folded keys, SDK credentials,
    #         loops, Combine `.retry(...)`, retry configs, and recursion
    # ------------------------------------------------------------------
    str_bindings: list[dict[str, tuple[str, int]]] = [{}]
    int_bindings: list[dict[str, int]] = [{}]
    loops: list[_LoopInfo] = []
    for_header_spans: list[tuple[int, int]] = []
    repeat_while_indices: set[int] = set()
    functions: list[tuple[str, int, int]] = []  # (func_name, body_open, body_close)

    idx = 0
    while idx < n:
        tok = tokens[idx]

        # Scope tracking on `{` and `}`
        if tok.kind == "punct":
            if tok.value == "{":
                str_bindings.append({})
                int_bindings.append({})
            elif tok.value == "}" and len(str_bindings) > 1:
                str_bindings.pop()
                int_bindings.pop()

            # Check dictionary literal entries `["Authorization": "Bearer ..."]` / `["x-api-key": "..."]`
            if tok.value == "[" and idx in pairs:
                close_bracket = pairs[idx]
                for e_start, e_end in _split_top_level(tokens, pairs, idx + 1, close_bracket, ","):
                    colon_parts = _split_top_level(tokens, pairs, e_start, e_end, ":")
                    if len(colon_parts) == 2:
                        k_start, k_end = colon_parts[0]
                        v_start, v_end = colon_parts[1]
                        key_eval = _eval_string_expr(tokens, pairs, k_start, k_end, str_bindings)
                        val_eval = _eval_string_expr(tokens, pairs, v_start, v_end, str_bindings)
                        if (
                            key_eval is not None
                            and val_eval is not None
                            and key_eval[0].strip().lower() in _AUTH_HEADER_NAMES
                        ):
                            raw_hdr = val_eval[0].strip()
                            if raw_hdr.lower().startswith("bearer "):
                                raw_hdr = raw_hdr[7:].strip()
                            if not _is_placeholder_secret(raw_hdr):
                                matched = _match_secret_in_text(val_eval[0])
                                prov, slug, red = matched or ("OpenAI", "openai", "***REDACTED***")
                                emit_key_finding(
                                    val_eval[1],
                                    v_end - 1,
                                    prov,
                                    slug,
                                    red,
                                    "HTTPHeaderDictionary",
                                    f"hardcoded in `{key_eval[0]}` header dictionary",
                                )

            idx += 1
            continue

        if tok.kind != "ident":
            idx += 1
            continue

        # Record `func <name>(...) ... { ... }`
        if tok.value == "func" and idx + 1 < n and tokens[idx + 1].kind == "ident":
            fn_name = tokens[idx + 1].value
            scan = idx + 2
            while scan < n:
                if scan in pairs and tokens[scan].value in {"(", "["}:
                    scan = pairs[scan] + 1
                    continue
                if tokens[scan].kind == "punct" and tokens[scan].value == "{":
                    if scan in pairs:
                        functions.append((fn_name, scan, pairs[scan]))
                    break
                if tokens[scan].kind == "ident" and tokens[scan].value in {"func", "class", "struct", "enum"}:
                    break
                scan += 1

        # Track `let` / `var` assignments (with optional `: Type` annotation)
        if tok.value in {"let", "var"} and idx + 1 < n and tokens[idx + 1].kind == "ident":
            var_name = tokens[idx + 1].value
            eq_idx: int | None = None
            scan = idx + 2
            if scan < n and tokens[scan].kind == "punct" and tokens[scan].value == ":":
                scan += 1
                while scan < n and tokens[scan].line == tok.line:
                    if tokens[scan].kind == "punct" and tokens[scan].value == "=":
                        eq_idx = scan
                        break
                    if tokens[scan].kind == "punct" and tokens[scan].value in {"{", ";"}:
                        break
                    scan = pairs[scan] + 1 if scan in pairs else scan + 1
            elif scan < n and tokens[scan].kind == "punct" and tokens[scan].value == "=":
                eq_idx = scan

            if eq_idx is not None and eq_idx + 1 < n:
                rhs_start = eq_idx + 1
                rhs_end = _expr_end(tokens, pairs, rhs_start)
                str_eval = _eval_string_expr(tokens, pairs, rhs_start, rhs_end, str_bindings)
                if str_eval is not None:
                    resolved_str, origin_idx = str_eval
                    str_bindings[-1][var_name] = (resolved_str, origin_idx)
                    matched = _match_secret_in_text(resolved_str)
                    if matched is not None:
                        prov, slug, red = matched
                        emit_key_finding(
                            idx + 1,
                            rhs_end - 1,
                            prov,
                            slug,
                            red,
                            var_name,
                            f"assigned to `{var_name}`",
                        )
                    else:
                        norm_name = var_name.replace("_", "").lower()
                        if (
                            (norm_name in _KEY_EXACT_IDENTS or any(sub in norm_name for sub in _KEY_IDENT_SUBSTRINGS))
                            and _SHORT_SK_RE.search(resolved_str)
                            and not _is_placeholder_secret(resolved_str)
                        ):
                            emit_key_finding(
                                idx + 1,
                                rhs_end - 1,
                                "OpenAI",
                                "openai",
                                "sk-***REDACTED***",
                                var_name,
                                f"assigned to `{var_name}`",
                            )
                else:
                    str_bindings[-1].pop(var_name, None)

                int_eval = _eval_int_expr(tokens, pairs, rhs_start, rhs_end, int_bindings)
                if int_eval is not None:
                    int_bindings[-1][var_name] = int_eval
                    if var_name in _RETRY_CONFIG_LABELS and (
                        int_eval >= _INF_INT or int_eval > _MAX_SAFE_RETRY_COUNT
                    ):
                        bound_desc = "Int.max" if int_eval >= _INF_INT else str(int_eval)
                        emit_retry_finding(
                            idx + 1,
                            rhs_end - 1,
                            "swift",
                            var_name,
                            f"Retry limit `{var_name}` is set to `{bound_desc}`, enabling unbounded or excessive retries.",
                            f"Cap `{var_name}` to a small finite retry count (<= {_MAX_SAFE_RETRY_COUNT}, e.g. `3`).",
                        )
                else:
                    int_bindings[-1].pop(var_name, None)

        # Reassignment / property assignment `varName = ...` or `self.apiKey = ...`
        elif idx + 1 < n and tokens[idx + 1].kind == "punct" and tokens[idx + 1].value == "=":
            rhs_start = idx + 2
            rhs_end = _expr_end(tokens, pairs, rhs_start)
            str_eval = _eval_string_expr(tokens, pairs, rhs_start, rhs_end, str_bindings)
            if str_eval is not None:
                resolved_str, _ = str_eval
                matched = _match_secret_in_text(resolved_str)
                if matched is not None:
                    prov, slug, red = matched
                    emit_key_finding(
                        idx,
                        rhs_end - 1,
                        prov,
                        slug,
                        red,
                        tok.value,
                        f"assigned to `{tok.value}`",
                    )
                else:
                    norm_name = tok.value.replace("_", "").lower()
                    if (
                        (norm_name in _KEY_EXACT_IDENTS or any(sub in norm_name for sub in _KEY_IDENT_SUBSTRINGS))
                        and _SHORT_SK_RE.search(resolved_str)
                        and not _is_placeholder_secret(resolved_str)
                    ):
                        emit_key_finding(
                            idx,
                            rhs_end - 1,
                            "OpenAI",
                            "openai",
                            "sk-***REDACTED***",
                            tok.value,
                            f"assigned to `{tok.value}`",
                        )
            for scope in reversed(str_bindings):
                if tok.value in scope:
                    if str_eval is not None:
                        scope[tok.value] = str_eval
                    else:
                        scope.pop(tok.value, None)
                    break

        # Record Swift loops: `repeat { ... } while <cond>`, `while <cond> { ... }`, `for ... in <seq> { ... }`
        if (
            tok.value == "repeat"
            and idx + 1 < n
            and tokens[idx + 1].kind == "punct"
            and tokens[idx + 1].value == "{"
            and idx + 1 in pairs
        ):
            body_open = idx + 1
            body_close = pairs[body_open]
            if body_close + 1 < n and tokens[body_close + 1].kind == "ident" and tokens[body_close + 1].value == "while":
                while_idx = body_close + 1
                repeat_while_indices.add(while_idx)
                cond_start = while_idx + 1
                cond_end = _expr_end(tokens, pairs, cond_start)
                mutated = _collect_mutated_identifiers(tokens, pairs, body_open + 1, body_close)
                bounded = _condition_is_bounded(
                    tokens, pairs, cond_start, cond_end, mutated, int_bindings
                ) or _body_has_attempt_or_budget_exit(
                    tokens, pairs, body_open, body_close, mutated, int_bindings
                )
                loops.append(
                    _LoopInfo(
                        kind="repeat-while",
                        keyword_idx=idx,
                        body_open=body_open,
                        body_close=body_close,
                        end_idx=max(body_close, cond_end - 1),
                        bounded=bounded,
                        reason="`repeat { ... } while` loop",
                    )
                )

        elif tok.value == "while" and idx not in repeat_while_indices:
            brace_idx = None
            scan = idx + 1
            while scan < n:
                if scan in pairs and tokens[scan].value in {"(", "\\(", "["}:
                    scan = pairs[scan] + 1
                    continue
                if tokens[scan].kind == "punct" and tokens[scan].value == "{":
                    brace_idx = scan
                    break
                if tokens[scan].kind == "punct" and tokens[scan].value in {";", "}"}:
                    break
                scan += 1
            if brace_idx is not None and brace_idx in pairs:
                body_close = pairs[brace_idx]
                mutated = _collect_mutated_identifiers(tokens, pairs, brace_idx + 1, body_close)
                bounded = _condition_is_bounded(
                    tokens, pairs, idx + 1, brace_idx, mutated, int_bindings
                ) or _body_has_attempt_or_budget_exit(
                    tokens, pairs, brace_idx, body_close, mutated, int_bindings
                )
                loops.append(
                    _LoopInfo(
                        kind="while",
                        keyword_idx=idx,
                        body_open=brace_idx,
                        body_close=body_close,
                        end_idx=body_close,
                        bounded=bounded,
                        reason="`while` loop",
                    )
                )

        elif tok.value == "for":
            # Detect `for await` / `for try await` stream consumers vs iteration loops
            is_async_stream = False
            in_idx = None
            brace_idx = None
            scan = idx + 1
            while scan < n:
                if scan in pairs and tokens[scan].value in {"(", "\\(", "["}:
                    scan = pairs[scan] + 1
                    continue
                if tokens[scan].kind == "ident" and tokens[scan].value == "await" and in_idx is None:
                    is_async_stream = True
                elif tokens[scan].kind == "ident" and tokens[scan].value == "in" and in_idx is None:
                    in_idx = scan
                elif tokens[scan].kind == "punct" and tokens[scan].value == "{":
                    brace_idx = scan
                    break
                elif tokens[scan].kind == "punct" and tokens[scan].value in {";", "}"}:
                    break
                scan += 1
            if in_idx is not None and brace_idx is not None and brace_idx in pairs:
                for_header_spans.append((in_idx + 1, brace_idx))
                body_close = pairs[brace_idx]
                if not is_async_stream:
                    seq_kind, seq_reason = _classify_for_sequence(
                        tokens, pairs, in_idx + 1, brace_idx, int_bindings
                    )
                    mutated = _collect_mutated_identifiers(tokens, pairs, brace_idx + 1, body_close)
                    has_guard = _body_has_attempt_or_budget_exit(
                        tokens, pairs, brace_idx, body_close, mutated, int_bindings
                    )
                    if seq_kind is True or has_guard:
                        bounded = True
                        reason = ""
                    elif seq_kind is False:
                        bounded = False
                        reason = seq_reason
                    else:
                        # Unsliced collection: flag only when an explicit LLM SDK call runs inside
                        bounded = False
                        reason = "unsliced-for"
                    loops.append(
                        _LoopInfo(
                            kind="for",
                            keyword_idx=idx,
                            body_open=brace_idx,
                            body_close=body_close,
                            end_idx=body_close,
                            bounded=bounded,
                            reason=reason,
                        )
                    )

        # Check SDK credential initializers, HTTP auth headers, Combine `.retry(...)`, & retry config args
        if idx + 1 < n and tokens[idx + 1].kind == "punct" and tokens[idx + 1].value == "(" and idx + 1 in pairs:
            open_p = idx + 1
            close_p = pairs[open_p]
            call_args = _parse_call_args(tokens, pairs, open_p)

            # 1) Direct SDK constructors: `OpenAI(apiToken: "...")`, `SwiftOpenAI(apiKey: "...")`, etc.
            if tok.value in _SDK_CREDENTIAL_CALLS:
                sdk_slug, cred_labels = _SDK_CREDENTIAL_CALLS[tok.value]
                provider_title = {
                    "openai": "OpenAI",
                    "anthropic": "Anthropic",
                    "gemini": "Google Gemini",
                }.get(sdk_slug, "LLM")
                for label, a_start, a_end in call_args:
                    if label in cred_labels:
                        resolved = _eval_string_expr(tokens, pairs, a_start, a_end, str_bindings)
                        if resolved is not None and not _is_placeholder_secret(resolved[0]):
                            matched = _match_secret_in_text(resolved[0])
                            prov, slug, red = matched or (provider_title, sdk_slug, "***REDACTED***")
                            emit_key_finding(
                                resolved[1],
                                a_end - 1,
                                prov,
                                slug,
                                red,
                                tok.value,
                                f"passed to `{tok.value}({label}:)`",
                            )

            # 2) `OpenAI.Configuration(token: ...)` / `.init(token: ...)`
            if tok.value in {"Configuration", "init"}:
                is_openai_cfg = (
                    idx >= 2
                    and tokens[idx - 1].value == "."
                    and tokens[idx - 2].value == "OpenAI"
                )
                arg_labels = {lbl for lbl, _, _ in call_args if lbl is not None}
                has_cfg_peer = bool(
                    arg_labels & {"organizationIdentifier", "timeoutInterval", "host", "port", "scheme"}
                )
                for label, a_start, a_end in call_args:
                    if label in {"token", "apiToken", "apiKey"}:
                        resolved = _eval_string_expr(tokens, pairs, a_start, a_end, str_bindings)
                        if resolved is not None and not _is_placeholder_secret(resolved[0]):
                            matched = _match_secret_in_text(resolved[0])
                            if matched is not None or is_openai_cfg or has_cfg_peer or label in {"apiToken", "apiKey"}:
                                prov, slug, red = matched or ("OpenAI", "openai", "***REDACTED***")
                                emit_key_finding(
                                    resolved[1],
                                    a_end - 1,
                                    prov,
                                    slug,
                                    red,
                                    tok.value,
                                    f"passed to `{tok.value}({label}:)`",
                                )

            # 3) `OpenAIServiceFactory.service(apiKey: ...)` / `AnthropicServiceFactory.service(apiKey: ...)`
            if (
                tok.value == "service"
                and idx >= 2
                and tokens[idx - 1].value == "."
                and tokens[idx - 2].value in _FACTORY_CREDENTIAL_PARENTS
            ):
                sdk_slug = _FACTORY_CREDENTIAL_PARENTS[tokens[idx - 2].value]
                prov_title = "Anthropic" if sdk_slug == "anthropic" else "OpenAI"
                for label, a_start, a_end in call_args:
                    if label in {"apiKey", "apiToken", "token"}:
                        resolved = _eval_string_expr(tokens, pairs, a_start, a_end, str_bindings)
                        if resolved is not None and not _is_placeholder_secret(resolved[0]):
                            matched = _match_secret_in_text(resolved[0])
                            prov, slug, red = matched or (prov_title, sdk_slug, "***REDACTED***")
                            emit_key_finding(
                                resolved[1],
                                a_end - 1,
                                prov,
                                slug,
                                red,
                                f"{tokens[idx - 2].value}.service",
                                f"passed to `{tokens[idx - 2].value}.service({label}:)`",
                            )

            # 4) `request.setValue("Bearer ...", forHTTPHeaderField: "Authorization")` / `addValue(...)`
            if tok.value in {"setValue", "addValue"} and idx > 0 and tokens[idx - 1].value == ".":
                if len(call_args) >= 2:
                    _, v_start, v_end = call_args[0]
                    hdr_label, h_start, h_end = call_args[1]
                    if hdr_label in {"forHTTPHeaderField", None}:
                        hdr_eval = _eval_string_expr(tokens, pairs, h_start, h_end, str_bindings)
                        val_eval = _eval_string_expr(tokens, pairs, v_start, v_end, str_bindings)
                        if (
                            hdr_eval is not None
                            and val_eval is not None
                            and hdr_eval[0].strip().lower() in _AUTH_HEADER_NAMES
                        ):
                            raw_cred = val_eval[0].strip()
                            if raw_cred.lower().startswith("bearer "):
                                raw_cred = raw_cred[7:].strip()
                            if not _is_placeholder_secret(raw_cred):
                                matched = _match_secret_in_text(val_eval[0])
                                prov, slug, red = matched or ("OpenAI", "openai", "***REDACTED***")
                                emit_key_finding(
                                    val_eval[1],
                                    v_end - 1,
                                    prov,
                                    slug,
                                    red,
                                    tok.value,
                                    f"hardcoded in `{hdr_eval[0]}` HTTP header",
                                )

            # 5) Combine `.retry(...)` operator
            if tok.value == "retry" and idx > 0 and tokens[idx - 1].value == ".":
                if not call_args:
                    emit_retry_finding(
                        idx,
                        close_p,
                        "combine",
                        "retry",
                        "Unbounded `.retry()` call has no finite maximum retry count.",
                        "Pass a small finite retry bound such as `.retry(3)` with backoff.",
                    )
                elif len(call_args) == 1 and call_args[0][0] in {None, "count", "retries", "maxRetries"}:
                    _, r_start, r_end = call_args[0]
                    retry_bound = _eval_int_expr(tokens, pairs, r_start, r_end, int_bindings)
                    if retry_bound is not None and (
                        retry_bound >= _INF_INT or retry_bound > _MAX_SAFE_RETRY_COUNT
                    ):
                        desc = "Int.max" if retry_bound >= _INF_INT else str(retry_bound)
                        emit_retry_finding(
                            idx,
                            close_p,
                            "combine",
                            "retry",
                            f"Combine/publisher `.retry({desc})` allows unbounded or excessive automatic retries.",
                            f"Bound `.retry(...)` to <= {_MAX_SAFE_RETRY_COUNT} attempts (e.g. `.retry(3)`).",
                        )

            # 6) Retry policy / configuration arguments (`maxRetries: Int.max`, `retryLimit: .max`, etc.)
            for label, a_start, a_end in call_args:
                if label in _RETRY_CONFIG_LABELS:
                    bound_val = _eval_int_expr(tokens, pairs, a_start, a_end, int_bindings)
                    if bound_val is not None and (
                        bound_val >= _INF_INT or bound_val > _MAX_SAFE_RETRY_COUNT
                    ):
                        desc = "Int.max" if bound_val >= _INF_INT else str(bound_val)
                        emit_retry_finding(
                            idx,
                            close_p,
                            "swift",
                            tok.value,
                            f"`{tok.value}` configures `{label}: {desc}`, allowing unbounded or excessive retries.",
                            f"Set `{label}` to a finite bound <= {_MAX_SAFE_RETRY_COUNT} (e.g. `3`).",
                        )

        idx += 1

    # ------------------------------------------------------------------
    # Pass 3: Flag LLM / network / generic retry calls inside unbounded loops
    # ------------------------------------------------------------------
    def in_for_header(tok_index: int) -> bool:
        return any(h_start <= tok_index < h_end for h_start, h_end in for_header_spans)

    unbounded_loops = [lp for lp in loops if not lp.bounded]
    loops_with_findings: set[int] = set()

    # Identify local Swift helper functions that wrap an LLM SDK method call
    llm_helper_funcs: dict[str, str] = {}
    for fn_name, fn_open, fn_close in functions:
        for k in range(fn_open + 1, fn_close):
            if (
                tokens[k].kind == "ident"
                and tokens[k].value in _LLM_SDK_METHODS
                and k > fn_open
                and tokens[k - 1].value == "."
                and k + 1 < fn_close
                and tokens[k + 1].value == "("
            ):
                llm_helper_funcs[fn_name] = _LLM_SDK_METHODS[tokens[k].value]
                break

    for idx, tok in enumerate(tokens):
        if tok.kind != "ident" or in_for_header(idx):
            continue
        if idx + 1 >= n or tokens[idx + 1].kind != "punct" or tokens[idx + 1].value != "(" or idx + 1 not in pairs:
            continue
        if idx > 0 and tokens[idx - 1].kind == "ident" and tokens[idx - 1].value == "func":
            continue

        is_member_call = idx > 0 and tokens[idx - 1].kind == "punct" and tokens[idx - 1].value == "."
        open_p = idx + 1
        close_p = pairs[open_p]

        sdk_slug: str | None = None
        call_name: str | None = None
        is_explicit_llm = False

        if tok.value in _LLM_SDK_METHODS and is_member_call:
            sdk_slug = _LLM_SDK_METHODS[tok.value]
            call_name = tok.value
            is_explicit_llm = True
        elif tok.value in llm_helper_funcs:
            sdk_slug = llm_helper_funcs[tok.value]
            call_name = tok.value
            is_explicit_llm = True
        elif (
            tok.value == "request"
            and is_member_call
            and idx >= 2
            and tokens[idx - 2].value in {"AF", "Session", "Alamofire"}
        ):
            sdk_slug = "alamofire"
            call_name = f"{tokens[idx - 2].value}.request"
        elif tok.value in _NETWORK_CALL_METHODS and is_member_call:
            sdk_slug = "urlsession"
            call_name = f"URLSession.{tok.value}"

        if sdk_slug is None or call_name is None:
            continue

        for lp in unbounded_loops:
            if not (lp.body_open < idx < lp.body_close):
                continue
            if lp.reason == "unsliced-for" and not is_explicit_llm:
                continue
            loops_with_findings.add(lp.keyword_idx)
            loop_line = tokens[lp.keyword_idx].line
            loop_end_line = tokens[lp.end_idx].end_line
            reason_desc = (
                "unsliced `for ... in` loop"
                if lp.reason == "unsliced-for"
                else f"unbounded {lp.reason}"
            )
            emit_retry_finding(
                idx,
                close_p,
                sdk_slug,
                call_name,
                (
                    f"Swift call `{call_name}(...)` runs inside an {reason_desc} "
                    f"(starting line {loop_line}) without a finite attempt, retry, or deadline cap."
                ),
                (
                    "Bound retries with a finite range (`for attempt in 0..<3`) or guard "
                    "(`guard attempt < maxRetries else { throw error }`) with exponential backoff."
                ),
                ctx_start_line=loop_line,
                ctx_end_line=loop_end_line,
            )
            break

    # Generic unbounded async/throwing retry wrappers (e.g. `while true { do { return try await op() } catch { ... } }`)
    for lp in unbounded_loops:
        if lp.keyword_idx in loops_with_findings or lp.reason == "unsliced-for":
            continue
        retry_try_idx = _loop_has_uncapped_catch_or_try_retry(
            tokens, pairs, lp.body_open, lp.body_close
        )
        if retry_try_idx is not None:
            loop_line = tokens[lp.keyword_idx].line
            loop_end_line = tokens[lp.end_idx].end_line
            emit_retry_finding(
                retry_try_idx,
                retry_try_idx,
                "swift",
                lp.kind,
                (
                    f"Unbounded Swift retry loop ({lp.reason} at line {loop_line}) catches or suppresses "
                    "errors and retries indefinitely without a `maxRetries` or deadline guard."
                ),
                (
                    "Track an `attempt` counter and exit via `guard attempt < maxRetries else { throw error }` "
                    "or replace the loop with `for attempt in 0..<maxRetries`."
                ),
                ctx_start_line=loop_line,
                ctx_end_line=loop_end_line,
            )

    # ------------------------------------------------------------------
    # Pass 4: Unbounded recursive retries inside `catch` / `.failure` handlers
    # ------------------------------------------------------------------
    for fn_name, fn_open, fn_close in functions:
        # Check if function already guards on any retry/attempt/depth/deadline identifier
        fn_mutated = _collect_mutated_identifiers(tokens, pairs, fn_open + 1, fn_close)
        if _body_has_attempt_or_budget_exit(tokens, pairs, fn_open, fn_close, fn_mutated, int_bindings):
            continue

        # Collect error-handler token spans inside this function (`catch { ... }` and `case .failure...:`)
        error_spans: list[tuple[int, int]] = []
        scan = fn_open + 1
        while scan < fn_close:
            t = tokens[scan]
            # Skip nested function bodies
            if t.kind == "ident" and t.value == "func":
                nested_brace = next(
                    (b for b in range(scan + 1, fn_close) if tokens[b].value == "{"),
                    None,
                )
                if nested_brace is not None and nested_brace in pairs:
                    scan = pairs[nested_brace] + 1
                    continue

            if t.kind == "ident" and t.value == "catch":
                c_brace = next(
                    (b for b in range(scan + 1, fn_close) if tokens[b].kind == "punct" and tokens[b].value == "{"),
                    None,
                )
                if c_brace is not None and c_brace in pairs:
                    error_spans.append((c_brace + 1, pairs[c_brace]))
                    scan = pairs[c_brace] + 1
                    continue

            if (
                t.kind == "ident"
                and t.value == "failure"
                and scan > fn_open
                and tokens[scan - 1].value == "."
            ):
                # Span until next `case` / `default` at same switch level or closing `}`
                end_case = scan + 1
                while end_case < fn_close:
                    if end_case in pairs:
                        end_case = pairs[end_case] + 1
                        continue
                    if tokens[end_case].kind == "ident" and tokens[end_case].value in {"case", "default"}:
                        break
                    if tokens[end_case].kind == "punct" and tokens[end_case].value == "}":
                        break
                    end_case += 1
                error_spans.append((scan + 1, end_case))

            scan += 1

        for e_start, e_end in error_spans:
            for k in range(e_start, e_end):
                if (
                    tokens[k].kind == "ident"
                    and tokens[k].value == fn_name
                    and k + 1 < n
                    and tokens[k + 1].kind == "punct"
                    and tokens[k + 1].value == "("
                    and k + 1 in pairs
                ):
                    # Avoid nested declaration `func fn_name(...)`
                    if k > 0 and tokens[k - 1].kind == "ident" and tokens[k - 1].value == "func":
                        continue
                    rec_close = pairs[k + 1]
                    # Check if recursive call progresses a counter (`+ 1` / `- 1`)
                    arg_vals = [t.value for t in tokens[k + 2 : rec_close]]
                    has_step = "+" in arg_vals or "-" in arg_vals
                    if not has_step:
                        emit_retry_finding(
                            k,
                            rec_close,
                            "swift",
                            fn_name,
                            (
                                f"Function `{fn_name}` recursively retries itself on failure without "
                                "a finite retry counter or attempt limit."
                            ),
                            (
                                f"Add a `retriesLeft: Int = 3` parameter to `{fn_name}` and guard with "
                                "`guard retriesLeft > 0 else { throw error }` before recursing."
                            ),
                            ctx_start_line=tokens[fn_open].line,
                            ctx_end_line=tokens[fn_close].end_line,
                        )

    findings.sort(key=lambda item: (item["line"], item["column"], item["rule"]))
    return findings
