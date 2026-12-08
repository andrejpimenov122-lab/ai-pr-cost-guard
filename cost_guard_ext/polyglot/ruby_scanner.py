"""Static scanner for Ruby OpenAI and Anthropic SDK LLM calls.

Detects:
- ``COST-002`` (HIGH): LLM calls inside unbounded Ruby loops (``loop do``,
  ``loop { ... }``, ``while``, ``until``, ``for``).
- ``COST-003`` (MEDIUM): Missing or invalid ``max_tokens`` /
  ``max_completion_tokens`` output token caps on ``.chat(parameters: ...)``,
  ``.completions(parameters: ...)``, ``.responses(parameters: ...)``,
  ``.messages(parameters: ...)``, ``.chat.completions.create(...)``, and
  ``.messages.create(...)`` calls.
- ``COST-004`` (LOW): Missing or invalid ``request_timeout`` / ``timeout`` on
  SDK configuration (``OpenAI.configure`` / ``Anthropic.configure``), client
  constructors (``OpenAI::Client.new`` / ``Anthropic::Client.new``), or
  per-request call options.

Uses only the Python 3.11+ standard library.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

__all__ = ["scan_ruby_source"]


@dataclass(frozen=True, slots=True)
class _Token:
    kind: str  # "ident", "symbol", "number", "string", "punct", "keyword_key"
    value: str
    line: int
    col: int


_MULTI_CHAR_PUNCTS = (
    "...",
    "..",
    "::",
    "=>",
    "&.",
    "==",
    "!=",
    "<=",
    ">=",
    "&&",
    "||",
    "**",
)

_TOKEN_CAP_KEYS = frozenset({"max_tokens", "max_completion_tokens"})
_TIMEOUT_KEYS = frozenset({"request_timeout", "timeout"})
_INVALID_LITERALS = frozenset({"nil", "false", "true"})

# Ruby keywords that open a block closed by `end` when used at statement position.
_END_BLOCK_KEYWORDS = frozenset(
    {
        "def",
        "class",
        "module",
        "if",
        "unless",
        "case",
        "while",
        "until",
        "for",
        "begin",
    }
)

# Keywords that can appear as postfix statement modifiers (e.g. `break if done`).
_MODIFIER_KEYWORDS = frozenset({"if", "unless", "while", "until"})

# Token kinds/values after which `if`/`unless`/`while`/`until` on the same line
# is a postfix modifier rather than a block opener.
_EXPRESSION_END_PUNCTS = frozenset({")", "]", "}"})
_EXPRESSION_END_KEYWORDS = frozenset(
    {"break", "next", "return", "redo", "retry", "true", "false", "nil", "self"}
)

_STATEMENT_BREAK_PUNCTS = frozenset({";", "(", "[", "{", ",", "=", "=>", "&&", "||", "?"})
_STATEMENT_BREAK_KEYWORDS = frozenset(
    {
        "then",
        "else",
        "elsif",
        "do",
        "and",
        "or",
        "not",
        "return",
        "when",
        "in",
        "rescue",
        "ensure",
    }
)

_OPENAI_PARAM_METHODS = frozenset({"chat", "completions", "responses"})
_ANTHROPIC_PARAM_METHODS = frozenset({"messages"})

_HEREDOC_RE = re.compile(r"<<([-~]?)(['\"`]?)([A-Za-z_][A-Za-z0-9_]*)\2")


def _is_ident_start(ch: str) -> bool:
    return ch.isalpha() or ch in ("_", "@", "$")


def _is_ident_part(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _tokenize_ruby(source: str) -> list[_Token]:
    """Tokenize Ruby source while stripping comments, strings, and heredocs."""
    tokens: list[_Token] = []
    n = len(source)
    i = 0
    line = 1
    col = 1
    pending_heredocs: list[tuple[str, bool]] = []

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

    def consume_heredocs() -> None:
        nonlocal pending_heredocs
        if not pending_heredocs:
            return
        queue = pending_heredocs
        pending_heredocs = []
        for delimiter, allow_indent in queue:
            while i < n:
                line_end = source.find("\n", i)
                if line_end == -1:
                    raw_line = source[i:]
                    advance(len(raw_line))
                else:
                    raw_line = source[i:line_end]
                    advance(line_end - i + 1)
                candidate = raw_line.strip() if allow_indent else raw_line.rstrip("\r")
                if candidate == delimiter:
                    break

    def skip_double_quoted(quote: str) -> str:
        start_idx = i
        advance(1)  # opening quote
        while i < n:
            ch = source[i]
            if ch == "\\":
                advance(2 if i + 1 < n else 1)
                continue
            if ch == "#" and i + 1 < n and source[i + 1] == "{":
                # Skip interpolated expression inside double-quoted string.
                advance(2)
                depth = 1
                while i < n and depth > 0:
                    c = source[i]
                    if c == "\\":
                        advance(2 if i + 1 < n else 1)
                    elif c == "{":
                        depth += 1
                        advance(1)
                    elif c == "}":
                        depth -= 1
                        advance(1)
                    elif c in ('"', "'"):
                        skip_quoted_inner(c)
                    else:
                        advance(1)
                continue
            if ch == quote:
                advance(1)
                break
            advance(1)
        return source[start_idx:i]

    def skip_quoted_inner(quote: str) -> None:
        advance(1)
        while i < n:
            ch = source[i]
            if ch == "\\":
                advance(2 if i + 1 < n else 1)
            elif ch == quote:
                advance(1)
                return
            else:
                advance(1)

    def skip_single_quoted() -> str:
        start_idx = i
        advance(1)  # opening '
        while i < n:
            ch = source[i]
            if ch == "\\" and i + 1 < n and source[i + 1] in ("'", "\\"):
                advance(2)
            elif ch == "'":
                advance(1)
                break
            else:
                advance(1)
        return source[start_idx:i]

    while i < n:
        ch = source[i]

        # Newline: flush any pending heredoc bodies on subsequent lines.
        if ch == "\n":
            advance(1)
            consume_heredocs()
            continue

        # Whitespace (non-newline)
        if ch in (" ", "\t", "\r", "\f"):
            advance(1)
            continue

        # Embedded documentation: =begin ... =end at column 1
        if col == 1 and source.startswith("=begin", i):
            after = i + 6
            if after >= n or source[after].isspace():
                while i < n:
                    if col == 1 and source.startswith("=end", i):
                        after_end = i + 4
                        if after_end >= n or source[after_end].isspace():
                            nl = source.find("\n", i)
                            advance(n - i if nl == -1 else nl - i + 1)
                            break
                    nl = source.find("\n", i)
                    advance(n - i if nl == -1 else nl - i + 1)
                continue

        # Line comments
        if ch == "#":
            nl = source.find("\n", i)
            advance(n - i if nl == -1 else nl - i)
            continue

        tok_line, tok_col = line, col

        # Heredoc opener: <<EOF, <<-EOF, <<~EOF, <<'EOF', <<"EOF"
        if ch == "<" and i + 1 < n and source[i + 1] == "<":
            m = _HEREDOC_RE.match(source, i)
            if m:
                prev = tokens[-1] if tokens else None
                # Avoid mistaking array push `arr << item` for a heredoc when
                # preceded by a value expression (unless preceded by operator/punct/keyword).
                is_heredoc = (
                    prev is None
                    or prev.line != tok_line
                    or (prev.kind == "punct" and prev.value not in _EXPRESSION_END_PUNCTS)
                    or (prev.kind == "ident" and prev.value in _STATEMENT_BREAK_KEYWORDS)
                    or prev.kind == "keyword_key"
                )
                if is_heredoc:
                    allow_indent = m.group(1) in ("-", "~")
                    delimiter = m.group(3)
                    pending_heredocs.append((delimiter, allow_indent))
                    advance(m.end() - i)
                    tokens.append(_Token("string", m.group(0), tok_line, tok_col))
                    continue

        # Strings
        if ch == '"':
            raw = skip_double_quoted('"')
            tokens.append(_Token("string", raw, tok_line, tok_col))
            continue
        if ch == "'":
            raw = skip_single_quoted()
            tokens.append(_Token("string", raw, tok_line, tok_col))
            continue
        if ch == "`":
            raw = skip_double_quoted("`")
            tokens.append(_Token("string", raw, tok_line, tok_col))
            continue

        # Symbols: :foo, :"foo", :'foo' (but NOT ::)
        if ch == ":" and (i + 1 < n and source[i + 1] != ":"):
            nxt = source[i + 1]
            if nxt == '"':
                advance(1)
                raw = skip_double_quoted('"')
                tokens.append(_Token("symbol", raw[1:-1], tok_line, tok_col))
                continue
            if nxt == "'":
                advance(1)
                raw = skip_single_quoted()
                tokens.append(_Token("symbol", raw[1:-1], tok_line, tok_col))
                continue
            if nxt.isalpha() or nxt == "_":
                advance(1)
                start = i
                while i < n and _is_ident_part(source[i]):
                    advance(1)
                if i < n and source[i] in ("?", "!"):
                    advance(1)
                tokens.append(_Token("symbol", source[start:i], tok_line, tok_col))
                continue

        # Numbers
        if ch.isdigit():
            start = i
            while i < n and (source[i].isalnum() or source[i] == "_"):
                advance(1)
            if (
                i + 1 < n
                and source[i] == "."
                and source[i + 1].isdigit()
            ):
                advance(1)
                while i < n and (source[i].isdigit() or source[i] == "_"):
                    advance(1)
            tokens.append(_Token("number", source[start:i], tok_line, tok_col))
            continue

        # Identifiers / instance vars / class vars / global vars / keyword hash keys
        if _is_ident_start(ch):
            start = i
            if ch == "@" and i + 1 < n and source[i + 1] == "@":
                advance(2)
            else:
                advance(1)
            while i < n and _is_ident_part(source[i]):
                advance(1)
            if i < n and source[i] in ("?", "!") and not (
                source[i] == "!" and i + 1 < n and source[i + 1] == "="
            ):
                advance(1)
            ident = source[start:i]
            # Ruby keyword hash key syntax: `max_tokens: 512` (not `Foo::Bar`)
            if (
                i < n
                and source[i] == ":"
                and (i + 1 >= n or source[i + 1] != ":")
                and not ident.startswith(("@", "$"))
            ):
                advance(1)
                tokens.append(_Token("keyword_key", ident, tok_line, tok_col))
            else:
                tokens.append(_Token("ident", ident, tok_line, tok_col))
            continue

        # Multi-character punctuation
        matched_multi = False
        for punct in _MULTI_CHAR_PUNCTS:
            if source.startswith(punct, i):
                advance(len(punct))
                tokens.append(_Token("punct", punct, tok_line, tok_col))
                matched_multi = True
                break
        if matched_multi:
            continue

        # Single-character punctuation
        advance(1)
        tokens.append(_Token("punct", ch, tok_line, tok_col))

    return tokens


def _find_matching_delim(tokens: list[_Token], open_idx: int) -> int | None:
    """Find matching closing delimiter for `(`, `{`, or `[` at `open_idx`."""
    open_val = tokens[open_idx].value
    pairs = {"(": ")", "{": "}", "[": "]"}
    close_val = pairs.get(open_val)
    if close_val is None:
        return None
    depth = 0
    for idx in range(open_idx, len(tokens)):
        tok = tokens[idx]
        if tok.kind == "punct":
            if tok.value == open_val:
                depth += 1
            elif tok.value == close_val:
                depth -= 1
                if depth == 0:
                    return idx
    return None


def _split_top_level_commas(
    tokens: list[_Token], start: int, end: int
) -> list[tuple[int, int]]:
    """Split token slice [start, end) on top-level commas."""
    segments: list[tuple[int, int]] = []
    depth_paren = 0
    depth_brace = 0
    depth_bracket = 0
    seg_start = start

    for idx in range(start, end):
        tok = tokens[idx]
        if tok.kind == "punct":
            if tok.value == "(":
                depth_paren += 1
            elif tok.value == ")":
                depth_paren = max(0, depth_paren - 1)
            elif tok.value == "{":
                depth_brace += 1
            elif tok.value == "}":
                depth_brace = max(0, depth_brace - 1)
            elif tok.value == "[":
                depth_bracket += 1
            elif tok.value == "]":
                depth_bracket = max(0, depth_bracket - 1)
            elif (
                tok.value == ","
                and depth_paren == 0
                and depth_brace == 0
                and depth_bracket == 0
            ):
                if seg_start < idx:
                    segments.append((seg_start, idx))
                seg_start = idx + 1

    if seg_start < end:
        segments.append((seg_start, end))
    return segments


def _unquote_string(raw: str) -> str | None:
    if len(raw) >= 2 and raw[0] in ('"', "'") and raw[-1] == raw[0]:
        return raw[1:-1]
    return None


def _parse_hash_entries(
    tokens: list[_Token], start: int, end: int
) -> dict[str, list[_Token]]:
    """Extract key -> value tokens from a Ruby hash or keyword argument list."""
    props: dict[str, list[_Token]] = {}
    for seg_start, seg_end in _split_top_level_commas(tokens, start, end):
        if seg_start >= seg_end:
            continue
        first = tokens[seg_start]

        # `key: value`
        if first.kind == "keyword_key":
            props[first.value] = tokens[seg_start + 1 : seg_end]
            continue

        # `:key => value` or `"key" => value` or `'key' => value`
        if (
            seg_start + 1 < seg_end
            and tokens[seg_start + 1].kind == "punct"
            and tokens[seg_start + 1].value == "=>"
        ):
            key: str | None = None
            if first.kind == "symbol":
                key = first.value
            elif first.kind == "string":
                key = _unquote_string(first.value)
            if key is not None:
                props[key] = tokens[seg_start + 2 : seg_end]
            continue

        # Bare hash literal passed as a single positional argument `{ ... }`
        if (
            first.kind == "punct"
            and first.value == "{"
            and seg_end - 1 > seg_start
            and tokens[seg_end - 1].kind == "punct"
            and tokens[seg_end - 1].value == "}"
        ):
            nested = _parse_hash_entries(tokens, seg_start + 1, seg_end - 1)
            props.update(nested)

    return props


def _parse_positive_number(val_tokens: list[_Token]) -> float | None:
    """Return numeric value if `val_tokens` is a simple numeric literal, else None."""
    if not val_tokens:
        return None
    if len(val_tokens) == 1 and val_tokens[0].kind == "number":
        try:
            return float(val_tokens[0].value.replace("_", ""))
        except ValueError:
            return None
    if (
        len(val_tokens) == 2
        and val_tokens[0].kind == "punct"
        and val_tokens[0].value in ("-", "+")
        and val_tokens[1].kind == "number"
    ):
        try:
            num = float(val_tokens[1].value.replace("_", ""))
            return -num if val_tokens[0].value == "-" else num
        except ValueError:
            return None
    return None


def _is_valid_positive_value(val_tokens: list[_Token]) -> bool:
    """Check whether a token sequence represents a valid bounded positive value."""
    if not val_tokens:
        return False
    if len(val_tokens) == 1:
        tok = val_tokens[0]
        if tok.kind == "ident" and tok.value in _INVALID_LITERALS:
            return False
    # Check for Float::INFINITY / Float::NAN
    joined = "".join(t.value for t in val_tokens)
    if "INFINITY" in joined or "NAN" in joined:
        return False
    num = _parse_positive_number(val_tokens)
    if num is not None:
        return num > 0
    # Dynamic expression (variable, constant, ENV.fetch(...), etc.) is treated as valid.
    return True


def _check_keys_valid(
    prop_dicts: list[dict[str, list[_Token]]],
    allowed_keys: frozenset[str],
) -> tuple[bool, str | None]:
    """Check if any dict contains a valid key in `allowed_keys`.

    Returns ``(has_valid, invalid_key_name)``.
    """
    invalid_key: str | None = None
    for props in prop_dicts:
        for key in allowed_keys:
            if key in props:
                if _is_valid_positive_value(props[key]):
                    return True, None
                invalid_key = key
    return False, invalid_key


def _extract_nested_hash(
    val_tokens: list[_Token],
    local_hashes: dict[str, dict[str, list[_Token]]],
) -> dict[str, list[_Token]]:
    """Extract hash entries from `{ ... }` or a local variable holding a hash."""
    if not val_tokens:
        return {}
    if (
        val_tokens[0].kind == "punct"
        and val_tokens[0].value == "{"
        and val_tokens[-1].kind == "punct"
        and val_tokens[-1].value == "}"
    ):
        return _parse_hash_entries(val_tokens, 1, len(val_tokens) - 1)
    if len(val_tokens) == 1 and val_tokens[0].kind == "ident":
        return local_hashes.get(val_tokens[0].value, {})
    return {}


def _is_postfix_modifier(tokens: list[_Token], idx: int) -> bool:
    """Return True if `if`/`unless`/`while`/`until` at `idx` is a postfix modifier."""
    if idx == 0:
        return False
    tok = tokens[idx]
    prev = tokens[idx - 1]
    if prev.line != tok.line:
        return False
    if prev.kind in ("number", "string", "symbol"):
        return True
    if prev.kind == "punct":
        return prev.value in _EXPRESSION_END_PUNCTS
    if prev.kind == "ident":
        if prev.value in _STATEMENT_BREAK_KEYWORDS or prev.value in _END_BLOCK_KEYWORDS:
            return False
        if prev.value in _EXPRESSION_END_KEYWORDS:
            return True
        return True
    return False


def _compute_loop_enclosures(tokens: list[_Token]) -> list[tuple[str, int] | None]:
    """For each token index, return enclosing loop info `(loop_kind, loop_line)` or None."""
    enclosing: list[tuple[str, int] | None] = [None] * len(tokens)
    # Stack entries: (kind, line, is_loop, header_line_for_optional_do)
    # kind is e.g. "loop do", "loop { ... }", "while", "until", "for", "block", "brace"
    stack: list[tuple[str, int, bool, int | None]] = []

    def current_loop() -> tuple[str, int] | None:
        for kind, ln, is_loop, _ in reversed(stack):
            if is_loop:
                return (kind, ln)
        return None

    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        enclosing[i] = current_loop()

        if tok.kind == "ident":
            val = tok.value

            # `end` closes the most recent non-brace block on the stack.
            if val == "end":
                for s_idx in range(len(stack) - 1, -1, -1):
                    if stack[s_idx][0] not in ("brace", "loop { ... }"):
                        del stack[s_idx:]
                        break
                i += 1
                continue

            # `loop do` or `loop { ... }`
            if val == "loop" and i + 1 < n:
                nxt = tokens[i + 1]
                # Ensure `loop` is not a method call on an object (e.g. `obj.loop`)
                prev = tokens[i - 1] if i > 0 else None
                is_method_on_obj = (
                    prev is not None
                    and prev.kind == "punct"
                    and prev.value in (".", "&.", "::")
                )
                if not is_method_on_obj:
                    if nxt.kind == "ident" and nxt.value == "do":
                        stack.append(("loop do", tok.line, True, None))
                        enclosing[i + 1] = current_loop()
                        i += 2
                        continue
                    if nxt.kind == "punct" and nxt.value == "{":
                        stack.append(("loop { ... }", tok.line, True, None))
                        enclosing[i + 1] = current_loop()
                        i += 2
                        continue

            # Standalone `do` (e.g. `items.each do |x|`, `OpenAI.configure do |c|`)
            if val == "do":
                # If this `do` belongs to a `while`/`until`/`for` header on the same line,
                # do NOT push a second block frame.
                if (
                    stack
                    and stack[-1][3] is not None
                    and stack[-1][3] == tok.line
                ):
                    top_kind, top_ln, top_loop, _ = stack[-1]
                    stack[-1] = (top_kind, top_ln, top_loop, None)
                else:
                    stack.append(("do", tok.line, False, None))
                i += 1
                continue

            # Keywords that open `... end` blocks
            if val in _END_BLOCK_KEYWORDS:
                # Skip method names like `obj.class` or `obj.begin`
                prev = tokens[i - 1] if i > 0 else None
                if (
                    prev is not None
                    and prev.kind == "punct"
                    and prev.value in (".", "&.", "::")
                ):
                    i += 1
                    continue

                if val in _MODIFIER_KEYWORDS and _is_postfix_modifier(tokens, i):
                    i += 1
                    continue

                if val in ("while", "until", "for"):
                    stack.append((val, tok.line, True, tok.line))
                else:
                    stack.append((val, tok.line, False, None))
                i += 1
                continue

        elif tok.kind == "punct":
            if tok.value == "{":
                stack.append(("brace", tok.line, False, None))
            elif tok.value == "}":
                for s_idx in range(len(stack) - 1, -1, -1):
                    if stack[s_idx][0] in ("brace", "loop { ... }"):
                        del stack[s_idx:]
                        break

        i += 1

    return enclosing


def _has_postfix_loop_on_line(tokens: list[_Token], end_idx: int) -> tuple[str, int] | None:
    """Check if the statement ending at `end_idx` has a postfix `while`/`until` on the same line."""
    end_line = tokens[end_idx].line
    idx = end_idx + 1
    while idx < len(tokens) and tokens[idx].line == end_line:
        tok = tokens[idx]
        if tok.kind == "punct" and tok.value == ";":
            break
        if tok.kind == "ident" and tok.value in ("while", "until"):
            return (f"postfix {tok.value}", tok.line)
        idx += 1
    return None


@dataclass
class _ClientInfo:
    sdk: str  # "openai" | "anthropic"
    has_timeout: bool
    invalid_timeout_key: str | None
    line: int
    end_line: int
    col: int
    call_name: str
    used_in_llm_call: bool = False


def _collect_sdk_context(
    tokens: list[_Token],
) -> tuple[
    dict[str, bool],
    dict[str, _ClientInfo],
    list[_ClientInfo],
    dict[str, dict[str, list[_Token]]],
]:
    """Scan global `.configure` blocks, `Client.new` assignments, and local hash vars."""
    global_timeout: dict[str, bool] = {"openai": False, "anthropic": False}
    clients_by_var: dict[str, _ClientInfo] = {}
    all_clients: list[_ClientInfo] = []
    local_hashes: dict[str, dict[str, list[_Token]]] = {}

    n = len(tokens)
    i = 0
    while i < n:
        tok = tokens[i]

        # 1. Global configure blocks:
        #    OpenAI.configure do |config|
        #      config.request_timeout = 30
        #    end
        if (
            tok.kind == "ident"
            and tok.value in ("OpenAI", "Anthropic")
            and i + 2 < n
            and tokens[i + 1].kind == "punct"
            and tokens[i + 1].value == "."
            and tokens[i + 2].kind == "ident"
            and tokens[i + 2].value == "configure"
        ):
            sdk = tok.value.lower()
            # Scan forward until matching `end` or `}`
            j = i + 3
            block_end = n
            if j < n and tokens[j].kind == "ident" and tokens[j].value == "do":
                depth = 1
                j += 1
                while j < n and depth > 0:
                    if tokens[j].kind == "ident" and tokens[j].value == "do":
                        depth += 1
                    elif tokens[j].kind == "ident" and tokens[j].value == "end":
                        depth -= 1
                    j += 1
                block_end = j
            elif j < n and tokens[j].kind == "punct" and tokens[j].value == "{":
                close_b = _find_matching_delim(tokens, j)
                block_end = (close_b + 1) if close_b is not None else n

            # Inspect assignments inside the configure block: `<var>.request_timeout = <val>`
            k = i + 3
            while k + 3 < block_end:
                if (
                    tokens[k].kind == "punct"
                    and tokens[k].value == "."
                    and tokens[k + 1].kind == "ident"
                    and tokens[k + 1].value in _TIMEOUT_KEYS
                    and tokens[k + 2].kind == "punct"
                    and tokens[k + 2].value == "="
                ):
                    val_line = tokens[k + 3].line
                    val_end = k + 3
                    while (
                        val_end < block_end
                        and tokens[val_end].line == val_line
                        and not (
                            tokens[val_end].kind == "punct"
                            and tokens[val_end].value in (";", "}")
                        )
                    ):
                        val_end += 1
                    if _is_valid_positive_value(tokens[k + 3 : val_end]):
                        global_timeout[sdk] = True
                k += 1
            i = block_end
            continue

        # 2. Local hash variable assignments: `params = { ... }`
        if (
            tok.kind == "ident"
            and i + 2 < n
            and tokens[i + 1].kind == "punct"
            and tokens[i + 1].value == "="
            and tokens[i + 2].kind == "punct"
            and tokens[i + 2].value == "{"
        ):
            close_b = _find_matching_delim(tokens, i + 2)
            if close_b is not None:
                local_hashes[tok.value] = _parse_hash_entries(tokens, i + 3, close_b)

        # 3. Client constructors: `OpenAI::Client.new(...)` or `Anthropic::Client.new(...)`
        if (
            tok.kind == "ident"
            and tok.value in ("OpenAI", "Anthropic")
            and i + 4 < n
            and tokens[i + 1].kind == "punct"
            and tokens[i + 1].value == "::"
            and tokens[i + 2].kind == "ident"
            and tokens[i + 2].value == "Client"
            and tokens[i + 3].kind == "punct"
            and tokens[i + 3].value == "."
            and tokens[i + 4].kind == "ident"
            and tokens[i + 4].value == "new"
        ):
            sdk = tok.value.lower()
            call_name = f"{tok.value}::Client.new"
            props: dict[str, list[_Token]] = {}
            end_idx = i + 4
            if (
                i + 5 < n
                and tokens[i + 5].kind == "punct"
                and tokens[i + 5].value == "("
            ):
                close_p = _find_matching_delim(tokens, i + 5)
                if close_p is not None:
                    props = _parse_hash_entries(tokens, i + 6, close_p)
                    end_idx = close_p
            has_t, invalid_t = _check_keys_valid([props], _TIMEOUT_KEYS)
            info = _ClientInfo(
                sdk=sdk,
                has_timeout=has_t,
                invalid_timeout_key=invalid_t,
                line=tok.line,
                end_line=tokens[end_idx].line,
                col=tok.col,
                call_name=call_name,
            )
            all_clients.append(info)

            # Check if assigned to a variable: `client = OpenAI::Client.new(...)`
            if (
                i >= 2
                and tokens[i - 1].kind == "punct"
                and tokens[i - 1].value == "="
                and tokens[i - 2].kind == "ident"
            ):
                clients_by_var[tokens[i - 2].value] = info

            i = end_idx + 1
            continue

        i += 1

    return global_timeout, clients_by_var, all_clients, local_hashes


def _parse_call_arguments(
    tokens: list[_Token], method_idx: int
) -> tuple[dict[str, list[_Token]], int] | None:
    """Parse arguments of a Ruby method call starting right after `method_idx`.

    Supports both parenthesized `call(...)` and unparenthesized `call parameters: { ... }`.
    Returns ``(props_dict, end_token_idx)`` or ``None`` if no arguments are present.
    """
    n = len(tokens)
    next_idx = method_idx + 1
    if next_idx >= n:
        return None

    nxt = tokens[next_idx]
    # Parenthesized call: `.chat(...)`
    if nxt.kind == "punct" and nxt.value == "(":
        close_p = _find_matching_delim(tokens, next_idx)
        if close_p is None:
            return None
        return _parse_hash_entries(tokens, next_idx + 1, close_p), close_p

    # Unparenthesized call on the same line: `.chat parameters: { ... }`
    if nxt.line == tokens[method_idx].line and (
        nxt.kind == "keyword_key"
        or (
            nxt.kind in ("symbol", "string")
            and next_idx + 1 < n
            and tokens[next_idx + 1].kind == "punct"
            and tokens[next_idx + 1].value == "=>"
        )
        or (nxt.kind == "punct" and nxt.value == "{")
    ):
        # Consume balanced delimiters until end of statement (newline at depth 0 or `;`)
        idx = next_idx
        depth_p = 0
        depth_b = 0
        depth_br = 0
        while idx < n:
            t = tokens[idx]
            if (
                depth_p == 0
                and depth_b == 0
                and depth_br == 0
                and idx > next_idx
                and t.line != tokens[idx - 1].line
            ):
                # Continue across lines only if previous token was `,` or `=>` or `keyword_key`
                prev = tokens[idx - 1]
                if not (
                    (prev.kind == "punct" and prev.value in (",", "=>"))
                    or prev.kind == "keyword_key"
                ):
                    break
            if (
                depth_p == 0
                and depth_b == 0
                and depth_br == 0
                and t.kind == "punct"
                and t.value == ";"
            ):
                break
            if (
                depth_p == 0
                and depth_b == 0
                and depth_br == 0
                and t.kind == "ident"
                and t.value in _MODIFIER_KEYWORDS
            ):
                break
            if t.kind == "punct":
                if t.value == "(":
                    depth_p += 1
                elif t.value == ")":
                    depth_p = max(0, depth_p - 1)
                elif t.value == "{":
                    depth_b += 1
                elif t.value == "}":
                    depth_b = max(0, depth_b - 1)
                elif t.value == "[":
                    depth_br += 1
                elif t.value == "]":
                    depth_br = max(0, depth_br - 1)
            idx += 1
        end_idx = max(next_idx, idx - 1)
        return _parse_hash_entries(tokens, next_idx, end_idx + 1), end_idx

    return None


def _resolve_inline_client_timeout(
    tokens: list[_Token], dot_idx: int
) -> tuple[str | None, bool, str | None, tuple[int, int] | None]:
    """Check if the receiver immediately before `dot_idx` is `OpenAI::Client.new(...)`
    or `Anthropic::Client.new(...)`.

    Returns ``(sdk, has_timeout, invalid_timeout_key, (line, col))``.
    """
    if dot_idx < 5:
        return None, False, None, None

    # Case 1: `OpenAI::Client.new(...).chat(...)`
    if tokens[dot_idx - 1].kind == "punct" and tokens[dot_idx - 1].value == ")":
        depth = 0
        open_p: int | None = None
        for idx in range(dot_idx - 1, -1, -1):
            t = tokens[idx]
            if t.kind == "punct":
                if t.value == ")":
                    depth += 1
                elif t.value == "(":
                    depth -= 1
                    if depth == 0:
                        open_p = idx
                        break
        if open_p is not None and open_p >= 5:
            if (
                tokens[open_p - 5].kind == "ident"
                and tokens[open_p - 5].value in ("OpenAI", "Anthropic")
                and tokens[open_p - 4].kind == "punct"
                and tokens[open_p - 4].value == "::"
                and tokens[open_p - 3].kind == "ident"
                and tokens[open_p - 3].value == "Client"
                and tokens[open_p - 2].kind == "punct"
                and tokens[open_p - 2].value == "."
                and tokens[open_p - 1].kind == "ident"
                and tokens[open_p - 1].value == "new"
            ):
                sdk_tok = tokens[open_p - 5]
                sdk = sdk_tok.value.lower()
                props = _parse_hash_entries(tokens, open_p + 1, dot_idx - 1)
                has_t, invalid_t = _check_keys_valid([props], _TIMEOUT_KEYS)
                return sdk, has_t, invalid_t, (sdk_tok.line, sdk_tok.col)

    # Case 2: `OpenAI::Client.new.chat(...)`
    if (
        tokens[dot_idx - 5].kind == "ident"
        and tokens[dot_idx - 5].value in ("OpenAI", "Anthropic")
        and tokens[dot_idx - 4].kind == "punct"
        and tokens[dot_idx - 4].value == "::"
        and tokens[dot_idx - 3].kind == "ident"
        and tokens[dot_idx - 3].value == "Client"
        and tokens[dot_idx - 2].kind == "punct"
        and tokens[dot_idx - 2].value == "."
        and tokens[dot_idx - 1].kind == "ident"
        and tokens[dot_idx - 1].value == "new"
    ):
        sdk_tok = tokens[dot_idx - 5]
        return sdk_tok.value.lower(), False, None, (sdk_tok.line, sdk_tok.col)

    return None, False, None, None


def scan_ruby_source(source: str, filename: str = "app.rb") -> list[dict[str, Any]]:
    """Scan Ruby source code for OpenAI & Anthropic cost/reliability risks.

    Detects:
    - ``COST-002`` (HIGH): ``loop do`` (or ``loop { ... }``, ``while``, ``until``,
      ``for``) enclosing LLM calls such as ``.chat(parameters: ...)`` or
      ``.messages(parameters: ...)``.
    - ``COST-003`` (MEDIUM): Missing or invalid ``max_tokens`` (or
      ``max_completion_tokens``) on LLM calls.
    - ``COST-004`` (LOW): Missing or invalid ``request_timeout`` (or ``timeout``)
      on SDK configuration, client initialization, or per-request options.

    Args:
        source: Ruby source code string.
        filename: Logical filename attached to each finding dict.

    Returns:
        A list of finding dictionaries sorted by ``(line, column, rule)``.
    """
    if not source or not source.strip():
        return []

    tokens = _tokenize_ruby(source)
    if not tokens:
        return []

    loop_enclosures = _compute_loop_enclosures(tokens)
    global_timeout, clients_by_var, all_clients, local_hashes = _collect_sdk_context(
        tokens
    )
    clients_by_loc = {(c.line, c.col): c for c in all_clients}

    findings: list[dict[str, Any]] = []
    n = len(tokens)
    i = 0

    while i < n:
        tok = tokens[i]
        if tok.kind != "punct" or tok.value not in (".", "&."):
            i += 1
            continue

        if i + 1 >= n or tokens[i + 1].kind != "ident":
            i += 1
            continue

        method_tok = tokens[i + 1]
        method_name = method_tok.value

        # Check multi-segment official SDK chains first:
        #   client.chat.completions.create(...)
        #   client.messages.create(...)
        sdk: str | None = None
        call_method_idx: int | None = None
        call_suffix: str | None = None
        receiver_dot_idx = i

        if (
            method_name == "chat"
            and i + 5 < n
            and tokens[i + 2].kind == "punct"
            and tokens[i + 2].value in (".", "&.")
            and tokens[i + 3].kind == "ident"
            and tokens[i + 3].value == "completions"
            and tokens[i + 4].kind == "punct"
            and tokens[i + 4].value in (".", "&.")
            and tokens[i + 5].kind == "ident"
            and tokens[i + 5].value == "create"
        ):
            sdk = "openai"
            call_method_idx = i + 5
            call_suffix = "chat.completions.create"
        elif (
            method_name == "messages"
            and i + 3 < n
            and tokens[i + 2].kind == "punct"
            and tokens[i + 2].value in (".", "&.")
            and tokens[i + 3].kind == "ident"
            and tokens[i + 3].value == "create"
        ):
            sdk = "anthropic"
            call_method_idx = i + 3
            call_suffix = "messages.create"
        elif method_name in _OPENAI_PARAM_METHODS or method_name in _ANTHROPIC_PARAM_METHODS:
            call_method_idx = i + 1
            call_suffix = method_name

        if call_method_idx is None or call_suffix is None:
            i += 1
            continue

        parsed_args = _parse_call_arguments(tokens, call_method_idx)
        if parsed_args is None:
            i += 1
            continue

        top_props, end_idx = parsed_args

        # Identify receiver info (variable or inline Client.new)
        receiver_var: str | None = None
        client_info: _ClientInfo | None = None
        if receiver_dot_idx > 0 and tokens[receiver_dot_idx - 1].kind == "ident":
            receiver_var = tokens[receiver_dot_idx - 1].value
            client_info = clients_by_var.get(receiver_var)

        inline_sdk, inline_has_timeout, inline_invalid_timeout, inline_client_loc = (
            _resolve_inline_client_timeout(tokens, receiver_dot_idx)
        )

        # For single-segment `.chat(...)` / `.messages(...)`, require either
        # `parameters:` argument OR a known OpenAI/Anthropic client receiver to
        # avoid false positives on unrelated domain methods.
        is_single_segment = call_method_idx == i + 1
        has_parameters_arg = "parameters" in top_props

        if is_single_segment:
            if not has_parameters_arg and client_info is None and inline_sdk is None:
                i += 1
                continue

        # Determine SDK
        if sdk is None:
            if client_info is not None:
                sdk = client_info.sdk
            elif inline_sdk is not None:
                sdk = inline_sdk
            elif method_name in _ANTHROPIC_PARAM_METHODS:
                sdk = "anthropic"
            else:
                sdk = "openai"

        if client_info is not None:
            client_info.used_in_llm_call = True
        if inline_client_loc is not None and inline_client_loc in clients_by_loc:
            clients_by_loc[inline_client_loc].used_in_llm_call = True

        # Build human-readable call name
        if receiver_var:
            call_name = f"{receiver_var}.{call_suffix}"
            start_tok = tokens[receiver_dot_idx - 1]
        elif inline_sdk is not None:
            prefix = "OpenAI" if inline_sdk == "openai" else "Anthropic"
            call_name = f"{prefix}::Client.new.{call_suffix}"
            start_tok = method_tok
        else:
            call_name = f".{call_suffix}"
            start_tok = method_tok

        end_tok = tokens[end_idx]

        # Extract nested `parameters: { ... }` and `request_options: { ... }`
        param_props: dict[str, list[_Token]] = {}
        if has_parameters_arg:
            param_props = _extract_nested_hash(top_props["parameters"], local_hashes)

        request_opt_props: dict[str, list[_Token]] = {}
        if "request_options" in top_props:
            request_opt_props = _extract_nested_hash(
                top_props["request_options"], local_hashes
            )

        # ------------------------------------------------------------------
        # 1. COST-002: Enclosing loop (`loop do`, `loop { ... }`, `while`, ...)
        # ------------------------------------------------------------------
        loop_info = loop_enclosures[call_method_idx]
        if loop_info is None:
            loop_info = _has_postfix_loop_on_line(tokens, end_idx)

        if loop_info is not None:
            loop_kind, loop_line = loop_info
            findings.append(
                {
                    "rule": "COST-002",
                    "severity": "HIGH",
                    "confidence": "high",
                    "file": filename,
                    "line": start_tok.line,
                    "end_line": end_tok.line,
                    "column": start_tok.col,
                    "call": call_name,
                    "sdk": sdk,
                    "language": "ruby",
                    "message": (
                        f"Ruby {sdk.capitalize()} LLM call '{call_name}' is executed inside "
                        f"an unbounded '{loop_kind}' loop (started at line {loop_line}), "
                        "risking runaway API spend."
                    ),
                    "suggested_fix": (
                        f"Replace '{loop_kind}' with a bounded iteration cap (e.g. "
                        "`max_steps.times do ... end` or an explicit `break if attempts >= MAX_ATTEMPTS` "
                        "guard) around the LLM call."
                    ),
                }
            )

        # ------------------------------------------------------------------
        # 2. COST-003: Output token cap (`max_tokens` / `max_completion_tokens`)
        # ------------------------------------------------------------------
        token_prop_dicts = [param_props, top_props] if has_parameters_arg else [top_props]
        has_cap, invalid_cap = _check_keys_valid(token_prop_dicts, _TOKEN_CAP_KEYS)

        if not has_cap:
            if invalid_cap:
                msg = (
                    f"Ruby {sdk.capitalize()} call '{call_name}' sets an invalid or unbounded "
                    f"'{invalid_cap}' value; output tokens are uncapped."
                )
            else:
                msg = (
                    f"Ruby {sdk.capitalize()} call '{call_name}' is missing 'max_tokens' "
                    "(or 'max_completion_tokens'), leaving output token generation uncapped."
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
                    "language": "ruby",
                    "message": msg,
                    "suggested_fix": (
                        f"Set a bounded `max_tokens:` (e.g. `max_tokens: 1024`) inside "
                        f"`{call_name}(parameters: {{ ... }})`."
                        if has_parameters_arg
                        else f"Set a bounded `max_tokens:` (e.g. `max_tokens: 1024`) in `{call_name}(...)`."
                    ),
                }
            )

        # ------------------------------------------------------------------
        # 3. COST-004: Finite timeout (`request_timeout` / `timeout`)
        # ------------------------------------------------------------------
        timeout_prop_dicts = [top_props, param_props, request_opt_props]
        req_has_timeout, req_invalid_timeout = _check_keys_valid(
            timeout_prop_dicts, _TIMEOUT_KEYS
        )

        client_has_timeout = (
            (client_info is not None and client_info.has_timeout)
            or inline_has_timeout
            or global_timeout.get(sdk, False)
        )
        invalid_timeout = (
            req_invalid_timeout
            or (client_info.invalid_timeout_key if client_info is not None else None)
            or inline_invalid_timeout
        )

        if not req_has_timeout and not client_has_timeout:
            if invalid_timeout:
                msg = (
                    f"Ruby {sdk.capitalize()} call '{call_name}' uses an invalid "
                    f"'{invalid_timeout}' value; requests may hang indefinitely."
                )
            else:
                msg = (
                    f"Ruby {sdk.capitalize()} call '{call_name}' is missing a finite "
                    "'request_timeout' (or 'timeout') on the client, SDK configure block, "
                    "or per-request options."
                )
            sdk_class = "Anthropic" if sdk == "anthropic" else "OpenAI"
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
                    "language": "ruby",
                    "message": msg,
                    "suggested_fix": (
                        f"Configure `request_timeout: 30` in `{sdk_class}::Client.new(...)`, "
                        f"`{sdk_class}.configure {{ |c| c.request_timeout = 30 }}`, or per-request options."
                    ),
                }
            )

        i = end_idx + 1

    # Also flag standalone `OpenAI::Client.new(...)` / `Anthropic::Client.new(...)`
    # constructors that omit `request_timeout` when no LLM call in the file used them.
    for client_info in all_clients:
        if client_info.used_in_llm_call:
            continue
        if client_info.has_timeout or global_timeout.get(client_info.sdk, False):
            continue
        if client_info.invalid_timeout_key:
            msg = (
                f"Ruby {client_info.sdk.capitalize()} client '{client_info.call_name}' "
                f"sets an invalid '{client_info.invalid_timeout_key}' value; requests "
                "may hang indefinitely."
            )
        else:
            msg = (
                f"Ruby {client_info.sdk.capitalize()} client '{client_info.call_name}' "
                "is missing a finite 'request_timeout' (or 'timeout') option."
            )
        findings.append(
            {
                "rule": "COST-004",
                "severity": "LOW",
                "confidence": "high",
                "file": filename,
                "line": client_info.line,
                "end_line": client_info.end_line,
                "column": client_info.col,
                "call": client_info.call_name,
                "sdk": client_info.sdk,
                "language": "ruby",
                "message": msg,
                "suggested_fix": (
                    f"Pass `request_timeout: 30` to `{client_info.call_name}(...)`."
                ),
            }
        )

    findings.sort(key=lambda item: (item["line"], item["column"], item["rule"]))
    return findings
