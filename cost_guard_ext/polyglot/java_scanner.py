"""Static FinOps scanner for Java Spring AI and LangChain4j LLM calls.

Detects:
- ``COST-002`` (HIGH): Unbounded ``ChatClient`` / ``ChatLanguageModel`` calls
  nested inside ``while`` / ``for`` / ``do-while`` loops without an explicit
  small iteration cap, attempt guard, budget check, or deadline guard.
- ``COST-003`` (MEDIUM): Missing or invalid ``maxTokens`` (or equivalent
  ``maxCompletionTokens`` / ``maxOutputTokens`` / ``numPredict`` / ``maxNewTokens``)
  output token cap on Spring AI ``ChatClient`` / ``ChatOptions`` or LangChain4j
  ``ChatLanguageModel`` / ``ChatRequest``.
- ``COST-004`` (LOW): Missing or invalid ``timeout`` (or HTTP client / reactive
  read/response/block timeout) on Spring AI or LangChain4j model/client calls.

Uses 100% Python 3.11+ standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

__all__ = ["scan_java_source"]

MAX_SAFE_LOOP_ITERATIONS = 20

_INLINE_SUPPRESS_RE = re.compile(
    r"cost-guard:\s*ignore\s+([A-Za-z0-9_,\-\s]+?)(?:(?:\s+--\s+|\s+reason:\s*).*)?$",
    re.IGNORECASE,
)

_MULTI_CHAR_PUNCTS: tuple[str, ...] = (
    "...",
    ">>>=",
    ">>=",
    "<<=",
    ">>>",
    "->",
    "::",
    "==",
    "!=",
    "<=",
    ">=",
    "&&",
    "||",
    "++",
    "--",
    "+=",
    "-=",
    "*=",
    "/=",
    "%=",
    "&=",
    "|=",
    "^=",
    "<<",
    ">>",
)

# Spring AI types
_SPRING_CLIENT_TYPES = frozenset(
    {
        "ChatClient",
        "StreamingChatClient",
        "OpenAiChatClient",
        "AzureOpenAiChatClient",
        "AnthropicChatClient",
        "VertexAiGeminiChatClient",
        "OllamaChatClient",
        "MistralAiChatClient",
        "BedrockAnthropicChatClient",
    }
)

_SPRING_BUILDER_TYPES = frozenset(
    {
        "ChatClient.Builder",
    }
)

_SPRING_REQUEST_SPEC_TYPES = frozenset(
    {
        "ChatClientRequestSpec",
        "ChatClient.ChatClientRequestSpec",
        "CallResponseSpec",
        "ChatClient.CallResponseSpec",
        "StreamResponseSpec",
        "ChatClient.StreamResponseSpec",
    }
)

# LangChain4j explicit interface/class types
_LANGCHAIN4J_MODEL_TYPES = frozenset(
    {
        "ChatLanguageModel",
        "StreamingChatLanguageModel",
        "OpenAiStreamingChatModel",
        "AnthropicStreamingChatModel",
        "GoogleAiGeminiChatModel",
        "GoogleAiGeminiStreamingChatModel",
        "BedrockAnthropicMessageChatModel",
        "BedrockAnthropicStreamingChatModel",
        "BedrockChatModel",
        "HuggingFaceChatModel",
        "LocalAiChatModel",
        "LocalAiStreamingChatModel",
        "QianfanChatModel",
        "DashScopeChatModel",
        "WatsonxChatModel",
        "JlamaChatModel",
    }
)

# Shared model class names that exist in both Spring AI and LangChain4j
_SHARED_CHAT_MODEL_TYPES = frozenset(
    {
        "ChatModel",
        "StreamingChatModel",
        "OpenAiChatModel",
        "AnthropicChatModel",
        "VertexAiGeminiChatModel",
        "AzureOpenAiChatModel",
        "OllamaChatModel",
        "MistralAiChatModel",
        "BedrockAnthropicChatModel",
    }
)

_STDLIB_NON_LLM_RECEIVERS = frozenset(
    {
        "Stream",
        "IntStream",
        "LongStream",
        "DoubleStream",
        "BaseStream",
        "Arrays",
        "Collections",
        "Optional",
        "Random",
        "SecureRandom",
        "ThreadLocalRandom",
        "KeyGenerator",
        "KeyPairGenerator",
        "UUID",
        "Executors",
        "CompletableFuture",
        "Future",
        "Callable",
        "System",
        "Math",
    }
)

_OBJECT_METHODS = frozenset(
    {
        "toString",
        "hashCode",
        "equals",
        "getClass",
        "notify",
        "notifyAll",
        "wait",
        "clone",
    }
)

_MAX_TOKENS_METHODS = frozenset(
    {
        "maxTokens",
        "withMaxTokens",
        "setMaxTokens",
        "maxCompletionTokens",
        "withMaxCompletionTokens",
        "setMaxCompletionTokens",
        "maxOutputTokens",
        "withMaxOutputTokens",
        "setMaxOutputTokens",
        "numPredict",
        "withNumPredict",
        "setNumPredict",
        "maxNewTokens",
        "withMaxNewTokens",
        "setMaxNewTokens",
    }
)

_TIMEOUT_METHODS = frozenset(
    {
        "timeout",
        "withTimeout",
        "setTimeout",
        "readTimeout",
        "withReadTimeout",
        "setReadTimeout",
        "responseTimeout",
        "withResponseTimeout",
        "setResponseTimeout",
        "callTimeout",
        "withCallTimeout",
        "setCallTimeout",
        "connectTimeout",
        "withConnectTimeout",
        "setConnectTimeout",
        "requestTimeout",
        "withRequestTimeout",
        "setRequestTimeout",
        "orTimeout",
        "completeOnTimeout",
    }
)

_BLOCK_TIMEOUT_METHODS = frozenset(
    {
        "block",
        "blockFirst",
        "blockLast",
    }
)

_DURATION_FACTORY_METHODS = frozenset(
    {
        "ofSeconds",
        "ofMillis",
        "ofMinutes",
        "ofHours",
        "ofDays",
        "ofNanos",
        "of",
    }
)

_GUARD_SUBSTRINGS: tuple[str, ...] = (
    "attempt",
    "retr",
    "tries",
    "trycount",
    "step",
    "turn",
    "iter",
    "count",
    "budget",
    "cost",
    "spend",
    "spent",
    "token",
    "limit",
    "max",
    "cap",
    "deadline",
    "timeout",
    "elapsed",
    "remaining",
    "quota",
)

_TIME_IDENTIFIERS = frozenset(
    {
        "currentTimeMillis",
        "nanoTime",
        "Instant",
        "LocalDateTime",
        "ZonedDateTime",
        "OffsetDateTime",
        "Deadline",
    }
)

_CONTROL_PARENS = frozenset(
    {
        "if",
        "for",
        "while",
        "switch",
        "catch",
        "synchronized",
        "try",
    }
)

_MODIFIERS = frozenset(
    {
        "public",
        "private",
        "protected",
        "static",
        "final",
        "transient",
        "volatile",
        "synchronized",
        "abstract",
        "default",
        "native",
        "strictfp",
        "sealed",
        "non",
    }
)


@dataclass(frozen=True, slots=True)
class _Token:
    kind: str  # "ident" | "number" | "string" | "punct"
    value: str
    line: int
    col: int
    idx: int


@dataclass(slots=True)
class _VarState:
    sdk: str | None = None  # "spring-ai" | "langchain4j" | "ambiguous-chat-model"
    role: str | None = None  # "client" | "builder" | "request_spec" | "ai_service"
    has_max_tokens: bool = False
    invalid_max_tokens: str | None = None
    has_timeout: bool = False
    invalid_timeout: str | None = None
    deps: set[tuple[int, str]] = field(default_factory=set)


@dataclass(frozen=True, slots=True)
class _ChainSegment:
    method_name: str
    name_idx: int
    open_paren: int
    close_paren: int
    args: list[list[_Token]]


@dataclass(slots=True)
class _CallChain:
    root_tokens: list[_Token]
    root_dotted: str
    root_simple: str
    is_new_expr: bool
    new_args: list[list[_Token]]
    segments: list[_ChainSegment]
    start_idx: int
    end_idx: int
    scope_id: int


@dataclass(frozen=True, slots=True)
class _LoopInfo:
    kind: str  # "while" | "for" | "do-while"
    start_idx: int
    end_idx: int
    start_line: int
    end_line: int
    bounded: bool


def _is_ident_start(ch: str) -> bool:
    return ch.isalpha() or ch in ("_", "$")


def _is_ident_part(ch: str) -> bool:
    return ch.isalnum() or ch in ("_", "$")


def _record_suppression(
    comment_text: str,
    line_no: int,
    suppressions: dict[int, set[str]],
) -> None:
    for raw_line in comment_text.splitlines():
        match = _INLINE_SUPPRESS_RE.search(raw_line)
        if match:
            rules_part = match.group(1)
            bucket = suppressions.setdefault(line_no, set())
            for token in re.split(r"[,\s]+", rules_part.strip()):
                cleaned = token.strip().upper()
                if cleaned:
                    bucket.add(cleaned)
        line_no += 1


def _tokenize_java(source: str) -> tuple[list[_Token], dict[int, set[str]]]:
    """Tokenize Java source while stripping comments, strings, char literals, and text blocks."""
    tokens: list[_Token] = []
    suppressions: dict[int, set[str]] = {}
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
        if ch in (" ", "\t", "\r", "\n", "\f"):
            advance()
            continue

        # Single-line comment //
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            comment_line = line
            start_c = i + 2
            advance(2)
            while i < n and source[i] != "\n":
                advance()
            _record_suppression(source[start_c:i], comment_line, suppressions)
            continue

        # Multi-line or Javadoc comment /* ... */
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            comment_line = line
            start_c = i + 2
            advance(2)
            while i < n and not (source[i] == "*" and i + 1 < n and source[i + 1] == "/"):
                advance()
            _record_suppression(source[start_c:i], comment_line, suppressions)
            if i < n:
                advance(2)
            continue

        # Java 15+ text block """ ... """
        if ch == '"' and source.startswith('"""', i):
            start_line, start_col = line, col
            advance(3)
            buf: list[str] = []
            while i < n:
                if source[i] == "\\":
                    advance()
                    if i < n:
                        buf.append(source[i])
                        advance()
                    continue
                if source.startswith('"""', i):
                    advance(3)
                    break
                buf.append(source[i])
                advance()
            tokens.append(_Token("string", "".join(buf), start_line, start_col, len(tokens)))
            continue

        # Standard string or char literal
        if ch in ('"', "'"):
            quote = ch
            start_line, start_col = line, col
            advance()
            buf = []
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
            tokens.append(_Token("string", "".join(buf), start_line, start_col, len(tokens)))
            continue

        # Identifier / keyword
        if _is_ident_start(ch):
            start_line, start_col = line, col
            start_i = i
            advance()
            while i < n and _is_ident_part(source[i]):
                advance()
            tokens.append(
                _Token("ident", source[start_i:i], start_line, start_col, len(tokens))
            )
            continue

        # Numeric literal
        if ch.isdigit() or (ch == "." and i + 1 < n and source[i + 1].isdigit()):
            start_line, start_col = line, col
            start_i = i
            advance()
            while i < n and (source[i].isalnum() or source[i] in (".", "_")):
                if source[i] in ("e", "E", "p", "P") and i + 1 < n and source[i + 1] in ("+", "-"):
                    advance(2)
                    continue
                advance()
            tokens.append(
                _Token("number", source[start_i:i], start_line, start_col, len(tokens))
            )
            continue

        # Multi-character punctuation
        start_line, start_col = line, col
        matched = False
        for punct in _MULTI_CHAR_PUNCTS:
            if source.startswith(punct, i):
                tokens.append(_Token("punct", punct, start_line, start_col, len(tokens)))
                advance(len(punct))
                matched = True
                break
        if matched:
            continue

        # Single-character punctuation
        tokens.append(_Token("punct", ch, start_line, start_col, len(tokens)))
        advance()

    return tokens, suppressions


def _is_suppressed(suppressions: dict[int, set[str]], line_no: int, rule_id: str) -> bool:
    for candidate_line in (line_no, line_no - 1):
        rules = suppressions.get(candidate_line)
        if rules and (rule_id in rules or "ALL" in rules):
            return True
    return False


def _find_matching(
    tokens: list[_Token],
    open_idx: int,
    open_val: str,
    close_val: str,
) -> int | None:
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


def _skip_generic_angle_brackets(tokens: list[_Token], idx: int) -> int | None:
    """If ``tokens[idx]`` starts a ``<...>`` type-argument list, return index after ``>``."""
    if idx >= len(tokens) or tokens[idx].kind != "punct" or tokens[idx].value != "<":
        return None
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
                    return j + 1
            elif tok.value == ">>":
                depth -= 2
                if depth <= 0:
                    return j + 1 if depth == 0 else None
            elif tok.value == ">>>":
                depth -= 3
                if depth <= 0:
                    return j + 1 if depth == 0 else None
            elif tok.value in (";", "{", "}", "(", ")"):
                return None
        j += 1
    return None


def _split_top_level(
    tokens: list[_Token],
    start: int,
    end: int,
    sep: str = ",",
    keep_empty: bool = False,
) -> list[list[_Token]]:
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
                if current or keep_empty:
                    parts.append(current)
                current = []
                continue
        current.append(tok)
    if current or (keep_empty and parts):
        parts.append(current)
    return parts


def _unwrap_parens(expr: list[_Token]) -> list[_Token]:
    out = list(expr)
    while (
        len(out) >= 2
        and out[0].kind == "punct"
        and out[0].value == "("
        and _find_matching(out, 0, "(", ")") == len(out) - 1
    ):
        out = out[1:-1]
    return out


def _parse_numeric_token(raw: str) -> float | None:
    cleaned = raw.replace("_", "")
    if not cleaned:
        return None
    if cleaned.startswith(("0x", "0X")):
        cleaned = cleaned.rstrip("lL")
        try:
            return float(int(cleaned, 16))
        except ValueError:
            return None
    if cleaned.startswith(("0b", "0B")):
        cleaned = cleaned.rstrip("lL")
        try:
            return float(int(cleaned, 2))
        except ValueError:
            return None
    cleaned = cleaned.rstrip("lLfFdD")
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_static_number(
    expr: list[_Token],
    const_ints: dict[tuple[int, str], int] | None = None,
    scope_id: int = 0,
    parent_scope: dict[int, int] | None = None,
) -> float | None:
    expr = _unwrap_parens(expr)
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
    if tok.kind == "number":
        parsed = _parse_numeric_token(tok.value)
        return sign * parsed if parsed is not None else None
    if tok.kind == "ident" and const_ints is not None:
        val = _lookup_scoped(const_ints, scope_id, tok.value, parent_scope or {})
        if val is not None:
            return sign * float(val)
    return None


def _lookup_scoped(
    mapping: dict[tuple[int, str], Any],
    scope_id: int,
    name: str,
    parent_scope: dict[int, int],
) -> Any:
    cur: int | None = scope_id
    visited: set[int] = set()
    while cur is not None and cur not in visited:
        visited.add(cur)
        if (cur, name) in mapping:
            return mapping[(cur, name)]
        cur = parent_scope.get(cur)
    if (0, name) in mapping:
        return mapping[(0, name)]
    return None


def _detect_imports(tokens: list[_Token]) -> tuple[bool, bool]:
    """Return ``(has_spring_ai_import, has_langchain4j_import)``."""
    has_spring = False
    has_lc4j = False
    n = len(tokens)
    i = 0
    while i < n:
        tok = tokens[i]
        if tok.kind == "ident" and tok.value == "import":
            j = i + 1
            parts: list[str] = []
            while j < n and not (tokens[j].kind == "punct" and tokens[j].value == ";"):
                parts.append(tokens[j].value)
                j += 1
            joined = "".join(parts)
            if "org.springframework.ai" in joined:
                has_spring = True
            if "dev.langchain4j" in joined:
                has_lc4j = True
            i = j + 1
            continue
        i += 1
    return has_spring, has_lc4j


def _build_scope_map(tokens: list[_Token]) -> tuple[list[int], dict[int, int], set[int]]:
    """Assign each token index a lexical scope id (root=0, class scopes, method scopes).

    Returns ``(token_scope_ids, parent_scope, class_scope_ids)``.
    """
    n = len(tokens)
    token_scopes = [0] * n
    parent_scope: dict[int, int] = {}
    class_scopes: set[int] = {0}
    next_scope_id = 1

    # Stack of (close_brace_idx, scope_id)
    active_stack: list[tuple[int, int]] = []
    # Pre-assigned parameter-list ranges: start_idx -> (end_idx, scope_id)
    param_ranges: dict[int, tuple[int, int]] = {}

    # Pass 1: discover class/record/interface/enum bodies and method/constructor bodies
    i = 0
    while i < n:
        while active_stack and i > active_stack[-1][0]:
            active_stack.pop()
        cur_scope = active_stack[-1][1] if active_stack else 0

        tok = tokens[i]
        if tok.kind == "ident" and tok.value in ("class", "record", "interface", "enum"):
            # Scan forward to the opening `{` of this type body
            j = i + 1
            while j < n:
                if tokens[j].kind == "punct" and tokens[j].value == "(":
                    end_p = _find_matching(tokens, j, "(", ")")
                    if end_p is None:
                        break
                    # Record header parameters belong to the new class scope
                    j = end_p + 1
                    continue
                if tokens[j].kind == "punct" and tokens[j].value == "{":
                    close_b = _find_matching(tokens, j, "{", "}")
                    if close_b is not None:
                        cls_scope = next_scope_id
                        next_scope_id += 1
                        parent_scope[cls_scope] = cur_scope
                        class_scopes.add(cls_scope)
                        # Also bind record header `(...)` if present right before `{`
                        for k in range(i + 1, j):
                            if tokens[k].kind == "punct" and tokens[k].value == "(":
                                end_rec = _find_matching(tokens, k, "(", ")")
                                if end_rec is not None and end_rec < j:
                                    param_ranges[k] = (end_rec, cls_scope)
                                break
                        active_stack.append((close_b, cls_scope))
                        i = j
                    break
                if tokens[j].kind == "punct" and tokens[j].value == ";":
                    break
                j += 1
            i += 1
            continue

        # Detect method or constructor header: `<ident> ( ... ) [throws ...] { ... }`
        if (
            cur_scope in class_scopes
            and tok.kind == "ident"
            and tok.value not in _CONTROL_PARENS
            and tok.value != "new"
            and i + 1 < n
            and tokens[i + 1].kind == "punct"
            and tokens[i + 1].value == "("
        ):
            # Ensure not preceded by `.` or `::` or `new`
            prev_tok = tokens[i - 1] if i > 0 else None
            if not (
                prev_tok is not None
                and (
                    (prev_tok.kind == "punct" and prev_tok.value in (".", "::"))
                    or (prev_tok.kind == "ident" and prev_tok.value == "new")
                )
            ):
                close_p = _find_matching(tokens, i + 1, "(", ")")
                if close_p is not None:
                    k = close_p + 1
                    # Optional `throws ExceptionType, ...`
                    if k < n and tokens[k].kind == "ident" and tokens[k].value == "throws":
                        k += 1
                        while k < n and not (
                            tokens[k].kind == "punct" and tokens[k].value in ("{", ";")
                        ):
                            k += 1
                    if k < n and tokens[k].kind == "punct" and tokens[k].value == "{":
                        close_b = _find_matching(tokens, k, "{", "}")
                        if close_b is not None:
                            fn_scope = next_scope_id
                            next_scope_id += 1
                            parent_scope[fn_scope] = cur_scope
                            param_ranges[i + 1] = (close_p, fn_scope)
                            active_stack.append((close_b, fn_scope))
                            i = k
                            i += 1
                            continue

        i += 1

    # Pass 2: materialize scope id per token index
    active_stack.clear()
    # Rebuild stack boundaries cleanly
    # Re-scan using discovered boundaries
    scope_spans: list[tuple[int, int, int]] = []
    # Collect spans from a second lightweight walk
    next_id_check = 1
    active_walk: list[tuple[int, int]] = []
    i = 0
    while i < n:
        while active_walk and i > active_walk[-1][0]:
            active_walk.pop()
        cur_s = active_walk[-1][1] if active_walk else 0
        tok = tokens[i]

        if tok.kind == "ident" and tok.value in ("class", "record", "interface", "enum"):
            j = i + 1
            while j < n:
                if tokens[j].kind == "punct" and tokens[j].value == "(":
                    end_p = _find_matching(tokens, j, "(", ")")
                    if end_p is None:
                        break
                    j = end_p + 1
                    continue
                if tokens[j].kind == "punct" and tokens[j].value == "{":
                    close_b = _find_matching(tokens, j, "{", "}")
                    if close_b is not None:
                        sid = next_id_check
                        next_id_check += 1
                        scope_spans.append((j, close_b, sid))
                        active_walk.append((close_b, sid))
                        i = j
                    break
                if tokens[j].kind == "punct" and tokens[j].value == ";":
                    break
                j += 1
            i += 1
            continue

        if (
            cur_s in class_scopes
            and tok.kind == "ident"
            and tok.value not in _CONTROL_PARENS
            and tok.value != "new"
            and i + 1 < n
            and tokens[i + 1].kind == "punct"
            and tokens[i + 1].value == "("
        ):
            prev_tok = tokens[i - 1] if i > 0 else None
            if not (
                prev_tok is not None
                and (
                    (prev_tok.kind == "punct" and prev_tok.value in (".", "::"))
                    or (prev_tok.kind == "ident" and prev_tok.value == "new")
                )
            ):
                close_p = _find_matching(tokens, i + 1, "(", ")")
                if close_p is not None:
                    k = close_p + 1
                    if k < n and tokens[k].kind == "ident" and tokens[k].value == "throws":
                        k += 1
                        while k < n and not (
                            tokens[k].kind == "punct" and tokens[k].value in ("{", ";")
                        ):
                            k += 1
                    if k < n and tokens[k].kind == "punct" and tokens[k].value == "{":
                        close_b = _find_matching(tokens, k, "{", "}")
                        if close_b is not None:
                            sid = next_id_check
                            next_id_check += 1
                            scope_spans.append((k, close_b, sid))
                            active_walk.append((close_b, sid))
                            i = k + 1
                            continue
        i += 1

    for start_i, end_i, sid in scope_spans:
        for pos in range(start_i, end_i + 1):
            token_scopes[pos] = sid
    for start_p, (end_p, sid) in param_ranges.items():
        for pos in range(start_p, end_p + 1):
            token_scopes[pos] = sid

    return token_scopes, parent_scope, class_scopes


def _classify_declared_type(
    dotted_type: str,
    has_spring_import: bool,
    has_lc4j_import: bool,
) -> tuple[str | None, str | None]:
    """Map a Java type name to ``(sdk, role)`` if it is a Spring AI or LangChain4j type."""
    if dotted_type.startswith("org.springframework.ai."):
        simple = dotted_type.rsplit(".", 1)[-1]
        if simple == "Builder" and "ChatClient" in dotted_type:
            return "spring-ai", "builder"
        if simple in _SPRING_REQUEST_SPEC_TYPES:
            return "spring-ai", "request_spec"
        if "ChatClient" in simple or "ChatModel" in simple:
            return "spring-ai", "client"

    if dotted_type.startswith("dev.langchain4j."):
        simple = dotted_type.rsplit(".", 1)[-1]
        if "ChatModel" in simple or "LanguageModel" in simple:
            return "langchain4j", "client"

    if dotted_type in _SPRING_BUILDER_TYPES:
        return "spring-ai", "builder"
    if dotted_type in _SPRING_REQUEST_SPEC_TYPES:
        return "spring-ai", "request_spec"

    simple = dotted_type.rsplit(".", 1)[-1]
    if simple in _SPRING_CLIENT_TYPES:
        return "spring-ai", "client"
    if simple in _LANGCHAIN4J_MODEL_TYPES:
        return "langchain4j", "client"
    if simple in _SHARED_CHAT_MODEL_TYPES:
        if has_lc4j_import and not has_spring_import:
            return "langchain4j", "client"
        if has_spring_import and not has_lc4j_import:
            return "spring-ai", "client"
        return "ambiguous-chat-model", "client"

    return None, None


def _collect_constants_and_types(
    tokens: list[_Token],
    token_scopes: list[int],
    parent_scope: dict[int, int],
    has_spring_import: bool,
    has_lc4j_import: bool,
) -> tuple[dict[tuple[int, str], int], dict[tuple[int, str], _VarState]]:
    """Collect local/field integer constants and declared SDK variable types."""
    const_ints: dict[tuple[int, str], int] = {}
    mutated_vars: set[tuple[int, str]] = set()
    var_states: dict[tuple[int, str], _VarState] = {}
    n = len(tokens)

    # First mark variables mutated via ++, --, +=, -=, or reassignment
    assign_counts: dict[tuple[int, str], int] = {}
    for idx, tok in enumerate(tokens):
        if tok.kind != "ident":
            continue
        scope_id = token_scopes[idx]
        nxt = tokens[idx + 1] if idx + 1 < n else None
        prev = tokens[idx - 1] if idx > 0 else None
        if nxt and nxt.kind == "punct" and nxt.value in ("++", "--", "+=", "-=", "*=", "/="):
            mutated_vars.add((scope_id, tok.value))
        elif prev and prev.kind == "punct" and prev.value in ("++", "--"):
            mutated_vars.add((scope_id, tok.value))
        elif nxt and nxt.kind == "punct" and nxt.value == "=":
            key = (scope_id, tok.value)
            assign_counts[key] = assign_counts.get(key, 0) + 1
            if assign_counts[key] > 1:
                mutated_vars.add(key)

    # Scan type declarations: `<DottedType> [<...> | []] <varName> (= | ; | , | ) | :)`
    i = 0
    while i < n:
        tok = tokens[i]
        if tok.kind == "ident" and tok.value not in _MODIFIERS and tok.value not in (
            "return",
            "new",
            "throw",
            "package",
            "import",
            "class",
            "interface",
            "record",
            "enum",
            "extends",
            "implements",
        ):
            # Build dotted type name `A.B.C`
            j = i
            type_parts = [tokens[j].value]
            while (
                j + 2 < n
                and tokens[j + 1].kind == "punct"
                and tokens[j + 1].value == "."
                and tokens[j + 2].kind == "ident"
            ):
                type_parts.append(tokens[j + 2].value)
                j += 2
            after_type = j + 1

            # Optional generic `<...>`
            if after_type < n and tokens[after_type].kind == "punct" and tokens[after_type].value == "<":
                skipped = _skip_generic_angle_brackets(tokens, after_type)
                if skipped is not None:
                    after_type = skipped

            # Optional array `[]` or varargs `...`
            while (
                after_type + 1 < n
                and tokens[after_type].kind == "punct"
                and tokens[after_type].value == "["
                and tokens[after_type + 1].kind == "punct"
                and tokens[after_type + 1].value == "]"
            ):
                after_type += 2
            if after_type < n and tokens[after_type].kind == "punct" and tokens[after_type].value == "...":
                after_type += 1

            if after_type < n and tokens[after_type].kind == "ident":
                var_tok = tokens[after_type]
                follow = tokens[after_type + 1] if after_type + 1 < n else None
                if follow and follow.kind == "punct" and follow.value in ("=", ";", ",", ")", ":"):
                    dotted_type = ".".join(type_parts)
                    scope_id = token_scopes[after_type]

                    # 1. Integer constant check (`int MAX = 5;`)
                    if dotted_type in ("int", "long", "short", "byte", "Integer", "Long", "var"):
                        if follow.value == "=":
                            semi = after_type + 2
                            while semi < n and not (
                                tokens[semi].kind == "punct" and tokens[semi].value in (";", ",", ")")
                            ):
                                if tokens[semi].kind == "punct" and tokens[semi].value in ("(", "{", "["):
                                    close_ch = {"(": ")", "{": "}", "[": "]"}[tokens[semi].value]
                                    matched_end = _find_matching(tokens, semi, tokens[semi].value, close_ch)
                                    if matched_end is None:
                                        break
                                    semi = matched_end + 1
                                    continue
                                semi += 1
                            rhs = tokens[after_type + 2 : semi]
                            num = _parse_static_number(rhs, const_ints, scope_id, parent_scope)
                            is_final = i > 0 and tokens[i - 1].kind == "ident" and tokens[i - 1].value == "final"
                            if (
                                num is not None
                                and float(num).is_integer()
                                and (is_final or (scope_id, var_tok.value) not in mutated_vars)
                            ):
                                const_ints[(scope_id, var_tok.value)] = int(num)

                    # 2. SDK client / model / builder type check
                    sdk, role = _classify_declared_type(
                        dotted_type, has_spring_import, has_lc4j_import
                    )
                    if sdk is not None:
                        state = var_states.setdefault((scope_id, var_tok.value), _VarState())
                        state.sdk = sdk
                        state.role = role

        i += 1

    return const_ints, var_states


def _extract_call_chains(
    tokens: list[_Token],
    start: int,
    end: int,
    token_scopes: list[int],
) -> list[_CallChain]:
    """Extract maximal postfix call/constructor chains within ``tokens[start:end]``,
    recursing into parenthesized arguments, blocks, and array initializers.
    """
    chains: list[_CallChain] = []
    i = start

    while i < end:
        tok = tokens[i]

        # Skip preceding `.` if any (already consumed as part of an earlier chain)
        if tok.kind == "punct":
            if tok.value in ("(", "{", "["):
                close_ch = {"(": ")", "{": "}", "[": "]"}[tok.value]
                close_idx = _find_matching(tokens, i, tok.value, close_ch)
                if close_idx is not None and close_idx < end:
                    # Check whether `(expr)` is immediately followed by `.method(...)`
                    if (
                        tok.value == "("
                        and close_idx + 2 < end
                        and tokens[close_idx + 1].kind == "punct"
                        and tokens[close_idx + 1].value == "."
                    ):
                        chains.extend(_extract_call_chains(tokens, i + 1, close_idx, token_scopes))
                        root_toks = tokens[i : close_idx + 1]
                        chain, next_i = _consume_postfix_segments(
                            tokens,
                            end,
                            root_toks=root_toks,
                            root_dotted="",
                            root_simple="",
                            is_new_expr=False,
                            new_args=[],
                            start_idx=i,
                            cursor=close_idx + 1,
                            token_scopes=token_scopes,
                            nested_out=chains,
                        )
                        if chain.segments:
                            chains.append(chain)
                        i = next_i
                        continue

                    chains.extend(_extract_call_chains(tokens, i + 1, close_idx, token_scopes))
                    i = close_idx + 1
                    continue
            i += 1
            continue

        # Case A: `new <DottedType>[<...>](<args>)[.method(<args>)...]`
        if tok.kind == "ident" and tok.value == "new" and i + 1 < end and tokens[i + 1].kind == "ident":
            j = i + 1
            type_parts = [tokens[j].value]
            while (
                j + 2 < end
                and tokens[j + 1].kind == "punct"
                and tokens[j + 1].value == "."
                and tokens[j + 2].kind == "ident"
            ):
                type_parts.append(tokens[j + 2].value)
                j += 2
            after_type = j + 1
            if after_type < end and tokens[after_type].kind == "punct" and tokens[after_type].value == "<":
                skipped = _skip_generic_angle_brackets(tokens, after_type)
                if skipped is not None and skipped <= end:
                    after_type = skipped
            if after_type < end and tokens[after_type].kind == "punct" and tokens[after_type].value == "(":
                close_p = _find_matching(tokens, after_type, "(", ")")
                if close_p is not None and close_p < end:
                    chains.extend(
                        _extract_call_chains(tokens, after_type + 1, close_p, token_scopes)
                    )
                    new_args = _split_top_level(tokens, after_type + 1, close_p, sep=",")
                    cursor = close_p + 1
                    # Skip anonymous class body `{ ... }` if present right after `new Foo(...)`
                    if cursor < end and tokens[cursor].kind == "punct" and tokens[cursor].value == "{":
                        close_anon = _find_matching(tokens, cursor, "{", "}")
                        if close_anon is not None and close_anon < end:
                            chains.extend(
                                _extract_call_chains(tokens, cursor + 1, close_anon, token_scopes)
                            )
                            cursor = close_anon + 1
                    dotted = ".".join(type_parts)
                    simple = type_parts[-1]
                    chain, next_i = _consume_postfix_segments(
                        tokens,
                        end,
                        root_toks=tokens[i:cursor],
                        root_dotted=dotted,
                        root_simple=simple,
                        is_new_expr=True,
                        new_args=new_args,
                        start_idx=i,
                        cursor=cursor,
                        token_scopes=token_scopes,
                        nested_out=chains,
                    )
                    chains.append(chain)
                    i = next_i
                    continue

        # Case B: `<ident>[.<ident>...] .method(<args>)[.method2(<args>)...]`
        # or bare `<ident>(<args>).method(<args>)...`
        if tok.kind == "ident" and tok.value not in ("import", "package"):
            j = i
            ident_parts = [tokens[j].value]
            ident_indices = [j]
            while (
                j + 2 < end
                and tokens[j + 1].kind == "punct"
                and tokens[j + 1].value == "."
                and tokens[j + 2].kind == "ident"
            ):
                # Stop before `.method(` or `.<T>method(` so the method becomes a segment!
                cand_idx = j + 2
                after_cand = cand_idx + 1
                if (
                    after_cand < end
                    and tokens[after_cand].kind == "punct"
                    and tokens[after_cand].value == "<"
                ):
                    skipped = _skip_generic_angle_brackets(tokens, after_cand)
                    if skipped is not None and skipped <= end:
                        after_cand = skipped
                if (
                    after_cand < end
                    and tokens[after_cand].kind == "punct"
                    and tokens[after_cand].value == "("
                ):
                    break
                ident_parts.append(tokens[cand_idx].value)
                ident_indices.append(cand_idx)
                j = cand_idx

            cursor = j + 1
            # Bare call `foo(args)` (only single ident before `(`)
            if (
                len(ident_parts) == 1
                and cursor < end
                and tokens[cursor].kind == "punct"
                and tokens[cursor].value == "("
            ):
                close_p = _find_matching(tokens, cursor, "(", ")")
                if close_p is not None and close_p < end:
                    chains.extend(_extract_call_chains(tokens, cursor + 1, close_p, token_scopes))
                    first_seg = _ChainSegment(
                        method_name=ident_parts[0],
                        name_idx=i,
                        open_paren=cursor,
                        close_paren=close_p,
                        args=_split_top_level(tokens, cursor + 1, close_p, sep=","),
                    )
                    chain, next_i = _consume_postfix_segments(
                        tokens,
                        end,
                        root_toks=[],
                        root_dotted="",
                        root_simple="",
                        is_new_expr=False,
                        new_args=[],
                        start_idx=i,
                        cursor=close_p + 1,
                        token_scopes=token_scopes,
                        nested_out=chains,
                        initial_segments=[first_seg],
                    )
                    if len(chain.segments) >= 2:
                        # Only record receiverless chains if chained further (e.g. `getClient().prompt().call()`)
                        chains.append(chain)
                    i = next_i
                    continue

            # Receiver `a` or `this.a` or `pkg.Cls` followed by `.method(...)` or `.<T>method(...)`
            if cursor < end and tokens[cursor].kind == "punct" and tokens[cursor].value == ".":
                dotted = ".".join(ident_parts)
                simple = ident_parts[-1]
                chain, next_i = _consume_postfix_segments(
                    tokens,
                    end,
                    root_toks=tokens[i:cursor],
                    root_dotted=dotted,
                    root_simple=simple,
                    is_new_expr=False,
                    new_args=[],
                    start_idx=i,
                    cursor=cursor,
                    token_scopes=token_scopes,
                    nested_out=chains,
                )
                if chain.segments:
                    chains.append(chain)
                    i = next_i
                    continue

            i = cursor
            continue

        i += 1

    return chains


def _consume_postfix_segments(
    tokens: list[_Token],
    end: int,
    *,
    root_toks: list[_Token],
    root_dotted: str,
    root_simple: str,
    is_new_expr: bool,
    new_args: list[list[_Token]],
    start_idx: int,
    cursor: int,
    token_scopes: list[int],
    nested_out: list[_CallChain],
    initial_segments: list[_ChainSegment] | None = None,
) -> tuple[_CallChain, int]:
    segments: list[_ChainSegment] = list(initial_segments) if initial_segments else []
    end_idx = segments[-1].close_paren if segments else (cursor - 1)
    cur = cursor

    while cur < end:
        if tokens[cur].kind != "punct" or tokens[cur].value != ".":
            break
        nxt = cur + 1
        if nxt < end and tokens[nxt].kind == "punct" and tokens[nxt].value == "<":
            skipped = _skip_generic_angle_brackets(tokens, nxt)
            if skipped is not None and skipped <= end:
                nxt = skipped
        if nxt >= end or tokens[nxt].kind != "ident":
            break
        method_tok = tokens[nxt]
        after_name = nxt + 1
        if after_name < end and tokens[after_name].kind == "punct" and tokens[after_name].value == "<":
            skipped = _skip_generic_angle_brackets(tokens, after_name)
            if skipped is not None and skipped <= end:
                after_name = skipped
        if after_name < end and tokens[after_name].kind == "punct" and tokens[after_name].value == "(":
            close_p = _find_matching(tokens, after_name, "(", ")")
            if close_p is None or close_p >= end:
                break
            nested_out.extend(
                _extract_call_chains(tokens, after_name + 1, close_p, token_scopes)
            )
            args = _split_top_level(tokens, after_name + 1, close_p, sep=",")
            segments.append(
                _ChainSegment(
                    method_name=method_tok.value,
                    name_idx=nxt,
                    open_paren=after_name,
                    close_paren=close_p,
                    args=args,
                )
            )
            end_idx = close_p
            cur = close_p + 1
            continue
        # Intermediate field access after a call, e.g. `holder.getClient().field.call()`
        cur = after_name

    scope_id = token_scopes[start_idx] if start_idx < len(token_scopes) else 0
    return (
        _CallChain(
            root_tokens=root_toks,
            root_dotted=root_dotted,
            root_simple=root_simple,
            is_new_expr=is_new_expr,
            new_args=new_args,
            segments=segments,
            start_idx=start_idx,
            end_idx=max(start_idx, end_idx),
            scope_id=scope_id,
        ),
        cur,
    )


def _inspect_config_tokens(
    tok_slice: list[_Token],
    const_ints: dict[tuple[int, str], int],
    scope_id: int,
    parent_scope: dict[int, int],
) -> tuple[bool, str | None, bool, str | None]:
    """Inspect a token slice for ``maxTokens`` and ``timeout`` calls.

    Returns ``(has_max_tokens, invalid_max_tokens, has_timeout, invalid_timeout)``.
    """
    has_max = False
    invalid_max: str | None = None
    has_timeout = False
    invalid_timeout: str | None = None

    m = len(tok_slice)
    i = 0
    while i < m:
        tok = tok_slice[i]
        if tok.kind == "ident" and i + 1 < m and tok_slice[i + 1].kind == "punct" and tok_slice[i + 1].value == "(":
            close_p = _find_matching(tok_slice, i + 1, "(", ")")
            if close_p is not None:
                name = tok.value
                args = _split_top_level(tok_slice, i + 2, close_p, sep=",")

                if name in _MAX_TOKENS_METHODS and args:
                    ok = _validate_max_tokens_arg(args[0], const_ints, scope_id, parent_scope)
                    if ok:
                        has_max = True
                    else:
                        invalid_max = name

                elif name in _TIMEOUT_METHODS and args:
                    ok = _validate_timeout_arg(args[0], const_ints, scope_id, parent_scope)
                    if ok:
                        has_timeout = True
                    else:
                        invalid_timeout = name

                elif name in _BLOCK_TIMEOUT_METHODS and args:
                    # `.block(Duration.ofSeconds(20))` has >=1 arg; `.block()` has 0 args
                    ok = _validate_timeout_arg(args[0], const_ints, scope_id, parent_scope)
                    if ok:
                        has_timeout = True
                    else:
                        invalid_timeout = name

                elif name == "get" and len(args) == 2:
                    # `future.get(30, TimeUnit.SECONDS)`
                    second_idents = {t.value for t in args[1] if t.kind == "ident"}
                    if second_idents & {
                        "TimeUnit",
                        "SECONDS",
                        "MILLISECONDS",
                        "MINUTES",
                        "MICROSECONDS",
                        "NANOSECONDS",
                    }:
                        ok = _validate_max_tokens_arg(args[0], const_ints, scope_id, parent_scope)
                        if ok:
                            has_timeout = True
                        else:
                            invalid_timeout = "get"
        i += 1

    if has_max:
        invalid_max = None
    if has_timeout:
        invalid_timeout = None
    return has_max, invalid_max, has_timeout, invalid_timeout


def _validate_max_tokens_arg(
    arg: list[_Token],
    const_ints: dict[tuple[int, str], int],
    scope_id: int,
    parent_scope: dict[int, int],
) -> bool:
    expr = _unwrap_parens(arg)
    if not expr:
        return False
    if len(expr) == 1 and expr[0].kind == "ident" and expr[0].value in ("null", "false", "true"):
        return False
    joined = "".join(t.value for t in expr)
    if joined in ("Integer.MAX_VALUE", "Long.MAX_VALUE"):
        return False
    num = _parse_static_number(expr, const_ints, scope_id, parent_scope)
    if num is not None:
        return num > 0
    return True


def _validate_timeout_arg(
    arg: list[_Token],
    const_ints: dict[tuple[int, str], int],
    scope_id: int,
    parent_scope: dict[int, int],
) -> bool:
    expr = _unwrap_parens(arg)
    if not expr:
        return False
    if len(expr) == 1 and expr[0].kind == "ident" and expr[0].value in ("null", "ZERO", "false", "true"):
        return False
    joined = "".join(t.value for t in expr)
    if joined in ("Duration.ZERO", "Integer.MAX_VALUE", "Long.MAX_VALUE"):
        return False

    # Check `Duration.ofSeconds(X)` / `ofSeconds(X)`
    for idx, tok in enumerate(expr):
        if (
            tok.kind == "ident"
            and tok.value in _DURATION_FACTORY_METHODS
            and idx + 1 < len(expr)
            and expr[idx + 1].kind == "punct"
            and expr[idx + 1].value == "("
        ):
            close_p = _find_matching(expr, idx + 1, "(", ")")
            if close_p is not None:
                d_args = _split_top_level(expr, idx + 2, close_p, sep=",")
                if not d_args:
                    return False
                d_num = _parse_static_number(d_args[0], const_ints, scope_id, parent_scope)
                if d_num is not None:
                    return d_num > 0
                return True

    num = _parse_static_number(expr, const_ints, scope_id, parent_scope)
    if num is not None:
        return num > 0
    return True


def _infer_rhs_sdk_and_role(
    rhs_tokens: list[_Token],
    var_states: dict[tuple[int, str], _VarState],
    scope_id: int,
    parent_scope: dict[int, int],
    has_spring_import: bool,
    has_lc4j_import: bool,
) -> tuple[str | None, str | None]:
    """Infer ``(sdk, role)`` from a right-hand-side initializer/assignment expression."""
    idents = [t.value for t in rhs_tokens if t.kind == "ident"]
    if not idents:
        return None, None

    if "AiServices" in idents and ("create" in idents or "build" in idents):
        return "langchain4j", "ai_service"

    if "ChatClient" in idents:
        if "build" in idents or "create" in idents:
            return "spring-ai", "client"
        if "builder" in idents:
            return "spring-ai", "builder"

    # `<client>.prompt(...)` without terminal `.call()`/`.stream()` creates a request spec
    if "prompt" in idents and "call" not in idents and "stream" not in idents:
        first_ident = idents[0] if idents[0] != "this" else (idents[1] if len(idents) > 1 else "")
        st = _lookup_scoped(var_states, scope_id, first_ident, parent_scope)
        if (st and st.sdk == "spring-ai") or _looks_like_spring_client_name(first_ident):
            return "spring-ai", "request_spec"

    # `<builder>.build()` where `<builder>` is a known Spring AI ChatClient.Builder
    if "build" in idents:
        first_ident = idents[0] if idents[0] != "this" else (idents[1] if len(idents) > 1 else "")
        st = _lookup_scoped(var_states, scope_id, first_ident, parent_scope)
        if st and st.sdk == "spring-ai" and st.role == "builder":
            return "spring-ai", "client"

    for name in idents:
        if name in _SPRING_CLIENT_TYPES:
            return "spring-ai", "client"
        if name in _LANGCHAIN4J_MODEL_TYPES:
            return "langchain4j", "client"
        if name in _SHARED_CHAT_MODEL_TYPES:
            if has_lc4j_import and not has_spring_import:
                return "langchain4j", "client"
            if has_spring_import and not has_lc4j_import:
                return "spring-ai", "client"
            if any(k in idents for k in ("defaultOptions", "openAiApi", "anthropicApi", "restClientBuilder")):
                return "spring-ai", "client"
            if any(k in idents for k in ("modelName", "apiKey", "withApiKey", "logRequests", "logResponses")):
                return "langchain4j", "client"
            return "ambiguous-chat-model", "client"

    return None, None


def _resolve_target_var_key(
    lhs_name: str,
    is_this_qualified: bool,
    scope_id: int,
    parent_scope: dict[int, int],
    class_scopes: set[int],
    var_states: dict[tuple[int, str], _VarState],
) -> tuple[int, str]:
    """Resolve the ``(scope_id, var_name)`` key for an assignment or mutator receiver."""
    if is_this_qualified:
        # Walk up to nearest enclosing class scope
        cur: int | None = scope_id
        while cur is not None and cur not in class_scopes:
            cur = parent_scope.get(cur)
        return (cur if cur is not None else 0, lhs_name)

    if (scope_id, lhs_name) in var_states:
        return (scope_id, lhs_name)

    cur = parent_scope.get(scope_id)
    while cur is not None:
        if (cur, lhs_name) in var_states:
            return (cur, lhs_name)
        cur = parent_scope.get(cur)

    return (scope_id, lhs_name)


def _populate_and_propagate_var_states(
    tokens: list[_Token],
    token_scopes: list[int],
    parent_scope: dict[int, int],
    class_scopes: set[int],
    const_ints: dict[tuple[int, str], int],
    var_states: dict[tuple[int, str], _VarState],
    chains: list[_CallChain],
    has_spring_import: bool,
    has_lc4j_import: bool,
) -> None:
    """Collect config flags from variable initializers, assignments, and mutator calls,
    then propagate configuration one-way along variable dependency edges.
    """
    n = len(tokens)

    # 1. Scan all `<var> = <rhs>;` and `this.<var> = <rhs>;` assignments/initializers
    i = 0
    while i < n:
        tok = tokens[i]
        if tok.kind == "punct" and tok.value == "=":
            lhs_name: str | None = None
            is_this = False
            if i >= 1 and tokens[i - 1].kind == "ident":
                lhs_name = tokens[i - 1].value
                if (
                    i >= 3
                    and tokens[i - 2].kind == "punct"
                    and tokens[i - 2].value == "."
                    and tokens[i - 3].kind == "ident"
                    and tokens[i - 3].value == "this"
                ):
                    is_this = True

            if lhs_name is not None:
                # Find end of RHS expression (`;`, or `,` / `)` at depth 0)
                j = i + 1
                while j < n:
                    t = tokens[j]
                    if t.kind == "punct":
                        if t.value in ("(", "{", "["):
                            close_ch = {"(": ")", "{": "}", "[": "]"}[t.value]
                            end_d = _find_matching(tokens, j, t.value, close_ch)
                            if end_d is None:
                                break
                            j = end_d + 1
                            continue
                        if t.value in (";", ",", ")"):
                            break
                    j += 1

                rhs = tokens[i + 1 : j]
                scope_id = token_scopes[i]
                target_key = _resolve_target_var_key(
                    lhs_name, is_this, scope_id, parent_scope, class_scopes, var_states
                )
                st = var_states.setdefault(target_key, _VarState())

                inferred_sdk, inferred_role = _infer_rhs_sdk_and_role(
                    rhs, var_states, scope_id, parent_scope, has_spring_import, has_lc4j_import
                )
                if st.sdk is None and inferred_sdk is not None:
                    st.sdk = inferred_sdk
                elif st.sdk == "ambiguous-chat-model" and inferred_sdk in ("spring-ai", "langchain4j"):
                    st.sdk = inferred_sdk
                if st.role is None and inferred_role is not None:
                    st.role = inferred_role

                h_max, inv_max, h_to, inv_to = _inspect_config_tokens(
                    rhs, const_ints, scope_id, parent_scope
                )
                if h_max:
                    st.has_max_tokens = True
                    st.invalid_max_tokens = None
                elif inv_max and not st.has_max_tokens:
                    st.invalid_max_tokens = inv_max

                if h_to:
                    st.has_timeout = True
                    st.invalid_timeout = None
                elif inv_to and not st.has_timeout:
                    st.invalid_timeout = inv_to

                # Record referenced identifier dependencies in RHS
                for rt in rhs:
                    if rt.kind == "ident" and rt.value != "this" and rt.value != lhs_name:
                        dep_key = _find_existing_var_key(rt.value, scope_id, parent_scope, var_states)
                        if dep_key is not None and dep_key != target_key:
                            st.deps.add(dep_key)

                i = j + 1
                continue
        i += 1

    # 2. Scan mutator calls on existing variables, e.g. `factory.setReadTimeout(...)` or `builder.defaultOptions(...)`
    for chain in chains:
        if not chain.root_simple or not chain.segments:
            continue
        is_this = chain.root_dotted.startswith("this.")
        dep_key = _find_existing_var_key(
            chain.root_simple,
            chain.scope_id,
            parent_scope,
            var_states,
            force_class_scope=is_this,
            class_scopes=class_scopes,
        )
        if dep_key is None:
            continue
        # Do not attach per-call options from a `.prompt(...)` execution back onto the shared client!
        seg_names = {s.method_name for s in chain.segments}
        if seg_names & {"prompt", "call", "stream", "generate", "chat"}:
            continue

        span = tokens[chain.start_idx : chain.end_idx + 1]
        h_max, inv_max, h_to, inv_to = _inspect_config_tokens(
            span, const_ints, chain.scope_id, parent_scope
        )
        st = var_states[dep_key]
        if h_max:
            st.has_max_tokens = True
            st.invalid_max_tokens = None
        elif inv_max and not st.has_max_tokens:
            st.invalid_max_tokens = inv_max
        if h_to:
            st.has_timeout = True
            st.invalid_timeout = None
        elif inv_to and not st.has_timeout:
            st.invalid_timeout = inv_to

        for seg in chain.segments:
            for arg in seg.args:
                for rt in arg:
                    if rt.kind == "ident" and rt.value != "this":
                        arg_dep = _find_existing_var_key(
                            rt.value, chain.scope_id, parent_scope, var_states
                        )
                        if arg_dep is not None and arg_dep != dep_key:
                            st.deps.add(arg_dep)

    # 3. Fixed-point one-way propagation along `st.deps`
    changed = True
    while changed:
        changed = False
        for key, st in var_states.items():
            for dep_key in st.deps:
                dep = var_states.get(dep_key)
                if dep is None:
                    continue
                if dep.has_max_tokens and not st.has_max_tokens:
                    st.has_max_tokens = True
                    st.invalid_max_tokens = None
                    changed = True
                elif dep.invalid_max_tokens and not st.has_max_tokens and not st.invalid_max_tokens:
                    st.invalid_max_tokens = dep.invalid_max_tokens
                    changed = True

                if dep.has_timeout and not st.has_timeout:
                    st.has_timeout = True
                    st.invalid_timeout = None
                    changed = True
                elif dep.invalid_timeout and not st.has_timeout and not st.invalid_timeout:
                    st.invalid_timeout = dep.invalid_timeout
                    changed = True


def _find_existing_var_key(
    name: str,
    scope_id: int,
    parent_scope: dict[int, int],
    var_states: dict[tuple[int, str], _VarState],
    *,
    force_class_scope: bool = False,
    class_scopes: set[int] | None = None,
) -> tuple[int, str] | None:
    if force_class_scope and class_scopes is not None:
        cur: int | None = scope_id
        while cur is not None and cur not in class_scopes:
            cur = parent_scope.get(cur)
        cand = (cur if cur is not None else 0, name)
        return cand if cand in var_states else None

    cur = scope_id
    visited: set[int] = set()
    while cur is not None and cur not in visited:
        visited.add(cur)
        if (cur, name) in var_states:
            return (cur, name)
        cur = parent_scope.get(cur)  # type: ignore[assignment]
    if (0, name) in var_states:
        return (0, name)
    return None


def _find_statement_end(tokens: list[_Token], start_idx: int) -> int:
    """Return inclusive ending token index of the Java statement starting at ``start_idx``."""
    n = len(tokens)
    if start_idx >= n:
        return max(0, n - 1)

    tok = tokens[start_idx]
    if tok.kind == "punct" and tok.value == "{":
        close_b = _find_matching(tokens, start_idx, "{", "}")
        return close_b if close_b is not None else n - 1

    if tok.kind == "ident" and tok.value in ("for", "while", "if", "synchronized"):
        if start_idx + 1 < n and tokens[start_idx + 1].kind == "punct" and tokens[start_idx + 1].value == "(":
            close_p = _find_matching(tokens, start_idx + 1, "(", ")")
            if close_p is not None:
                body_end = _find_statement_end(tokens, close_p + 1)
                if (
                    tok.value == "if"
                    and body_end + 1 < n
                    and tokens[body_end + 1].kind == "ident"
                    and tokens[body_end + 1].value == "else"
                ):
                    return _find_statement_end(tokens, body_end + 2)
                return body_end

    if tok.kind == "ident" and tok.value == "do":
        body_end = _find_statement_end(tokens, start_idx + 1)
        k = body_end + 1
        if k < n and tokens[k].kind == "ident" and tokens[k].value == "while":
            if k + 1 < n and tokens[k + 1].kind == "punct" and tokens[k + 1].value == "(":
                close_p = _find_matching(tokens, k + 1, "(", ")")
                if close_p is not None:
                    if close_p + 1 < n and tokens[close_p + 1].kind == "punct" and tokens[close_p + 1].value == ";":
                        return close_p + 1
                    return close_p
        return body_end

    if tok.kind == "ident" and tok.value == "try":
        k = start_idx + 1
        if k < n and tokens[k].kind == "punct" and tokens[k].value == "(":
            close_res = _find_matching(tokens, k, "(", ")")
            if close_res is not None:
                k = close_res + 1
        end_try = _find_statement_end(tokens, k)
        cur = end_try + 1
        while cur < n and tokens[cur].kind == "ident" and tokens[cur].value in ("catch", "finally"):
            if tokens[cur].value == "catch":
                cur += 1
                if cur < n and tokens[cur].kind == "punct" and tokens[cur].value == "(":
                    close_c = _find_matching(tokens, cur, "(", ")")
                    if close_c is not None:
                        cur = close_c + 1
                end_try = _find_statement_end(tokens, cur)
                cur = end_try + 1
            else:
                end_try = _find_statement_end(tokens, cur + 1)
                cur = end_try + 1
        return end_try

    j = start_idx
    while j < n:
        cur_tok = tokens[j]
        if cur_tok.kind == "punct":
            if cur_tok.value in ("(", "{", "["):
                close_ch = {"(": ")", "{": "}", "[": "]"}[cur_tok.value]
                end_d = _find_matching(tokens, j, cur_tok.value, close_ch)
                if end_d is None:
                    return n - 1
                j = end_d + 1
                continue
            if cur_tok.value == ";":
                return j
        j += 1
    return n - 1


def _resolve_int_bound(
    expr: list[_Token],
    const_ints: dict[tuple[int, str], int],
    scope_id: int,
    parent_scope: dict[int, int],
) -> int | None:
    expr = _unwrap_parens(expr)
    if not expr:
        return None
    num = _parse_static_number(expr, const_ints, scope_id, parent_scope)
    if num is not None and float(num).is_integer():
        return int(num)

    # Support `Math.min(a, b)` or `Integer.min(a, b)`
    for idx, tok in enumerate(expr):
        if (
            tok.kind == "ident"
            and tok.value == "min"
            and idx + 1 < len(expr)
            and expr[idx + 1].kind == "punct"
            and expr[idx + 1].value == "("
        ):
            close_p = _find_matching(expr, idx + 1, "(", ")")
            if close_p == len(expr) - 1:
                args = _split_top_level(expr, idx + 2, close_p, sep=",")
                bounds = [
                    b
                    for a in args
                    if (b := _resolve_int_bound(a, const_ints, scope_id, parent_scope)) is not None
                ]
                if bounds:
                    return min(bounds)
    return None


def _tokens_have_counter_progress(tok_slice: list[_Token], var_name: str) -> bool:
    m = len(tok_slice)
    for idx, tok in enumerate(tok_slice):
        if tok.kind != "ident" or tok.value != var_name:
            continue
        prev = tok_slice[idx - 1] if idx > 0 else None
        nxt = tok_slice[idx + 1] if idx + 1 < m else None
        if prev and prev.kind == "punct" and prev.value in ("++", "--"):
            return True
        if nxt and nxt.kind == "punct" and nxt.value in ("++", "--", "+=", "-="):
            return True
        if (
            nxt
            and nxt.kind == "punct"
            and nxt.value == "="
            and idx + 3 < m
            and tok_slice[idx + 2].kind == "ident"
            and tok_slice[idx + 2].value == var_name
            and tok_slice[idx + 3].kind == "punct"
            and tok_slice[idx + 3].value in ("+", "-")
        ):
            return True
    return False


def _condition_has_time_deadline(cond_tokens: list[_Token]) -> bool:
    idents = {t.value for t in cond_tokens if t.kind == "ident"}
    return bool(idents & _TIME_IDENTIFIERS)


def _extract_upper_bound_comparison(
    cond_tokens: list[_Token],
    const_ints: dict[tuple[int, str], int],
    scope_id: int,
    parent_scope: dict[int, int],
) -> tuple[str, int] | None:
    """Match ``<var>[++] (< | <=) <bound>`` or ``<bound> (> | >=) <var>``,
    including inside ``&&`` conjunctions (when no top-level ``||`` is present).
    """
    cond = _unwrap_parens(cond_tokens)
    if not cond:
        return None

    # If top-level `||` is present, a single bounded branch does not bound the loop
    or_parts = _split_top_level(cond, 0, len(cond), sep="||")
    if len(or_parts) > 1:
        return None

    and_clauses = _split_top_level(cond, 0, len(cond), sep="&&")
    if len(and_clauses) > 1:
        for clause in and_clauses:
            res = _extract_upper_bound_comparison(clause, const_ints, scope_id, parent_scope)
            if res is not None:
                return res
        return None

    for idx, tok in enumerate(cond):
        if tok.kind == "punct" and tok.value in ("<", "<=", ">", ">="):
            lhs = cond[:idx]
            rhs = cond[idx + 1 :]
            if tok.value in ("<", "<="):
                var_side, bound_side = lhs, rhs
                inclusive = tok.value == "<="
            else:
                var_side, bound_side = rhs, lhs
                inclusive = tok.value == ">="

            var_idents = [t.value for t in var_side if t.kind == "ident"]
            if len(var_idents) == 1:
                bound = _resolve_int_bound(bound_side, const_ints, scope_id, parent_scope)
                if bound is not None and bound >= 0:
                    effective = bound + (1 if inclusive else 0)
                    return var_idents[0], effective
    return None


def _extract_countdown_bound(
    init_tokens: list[_Token],
    cond_tokens: list[_Token],
    const_ints: dict[tuple[int, str], int],
    scope_id: int,
    parent_scope: dict[int, int],
) -> tuple[str, int] | None:
    """Match countdown ``for (int i = N; i > 0; i--)`` where ``0 < N <= MAX_SAFE_LOOP_ITERATIONS``."""
    eq_idx = next(
        (idx for idx, t in enumerate(init_tokens) if t.kind == "punct" and t.value == "="),
        None,
    )
    if eq_idx is None or eq_idx < 1:
        return None
    if init_tokens[eq_idx - 1].kind != "ident":
        return None
    var_name = init_tokens[eq_idx - 1].value
    start_val = _resolve_int_bound(init_tokens[eq_idx + 1 :], const_ints, scope_id, parent_scope)
    if start_val is None or start_val <= 0:
        return None

    cond = _unwrap_parens(cond_tokens)
    if len(_split_top_level(cond, 0, len(cond), sep="||")) > 1:
        return None
    for clause in _split_top_level(cond, 0, len(cond), sep="&&"):
        clause = _unwrap_parens(clause)
        for idx, tok in enumerate(clause):
            if tok.kind == "punct" and tok.value in (">", ">="):
                lhs_idents = [t.value for t in clause[:idx] if t.kind == "ident"]
                low_val = _resolve_int_bound(clause[idx + 1 :], const_ints, scope_id, parent_scope)
                if lhs_idents == [var_name] and low_val is not None and low_val >= 0:
                    iters = start_val - low_val + (1 if tok.value == ">=" else 0)
                    return var_name, max(0, iters)
    return None


def _body_has_explicit_guard(
    body_tokens: list[_Token],
    const_ints: dict[tuple[int, str], int],
    scope_id: int,
    parent_scope: dict[int, int],
) -> bool:
    """Return True if loop body contains an ``if (<attempt/budget/deadline>) { break|return|throw }``."""
    m = len(body_tokens)
    i = 0
    while i < m:
        tok = body_tokens[i]
        if (
            tok.kind == "ident"
            and tok.value == "if"
            and i + 1 < m
            and body_tokens[i + 1].kind == "punct"
            and body_tokens[i + 1].value == "("
        ):
            close_p = _find_matching(body_tokens, i + 1, "(", ")")
            if close_p is not None and close_p + 1 < m:
                cond = body_tokens[i + 2 : close_p]
                if_end = _find_statement_end(body_tokens, close_p + 1)
                if_body = body_tokens[close_p + 1 : if_end + 1]
                exit_keywords = {
                    t.value for t in if_body if t.kind == "ident" and t.value in ("break", "return", "throw")
                }
                if exit_keywords:
                    if _condition_has_time_deadline(cond):
                        return True
                    cond_idents = [t.value for t in cond if t.kind == "ident"]
                    has_guard_name = any(
                        any(sub in name.lower() for sub in _GUARD_SUBSTRINGS)
                        for name in cond_idents
                    )
                    if has_guard_name:
                        # Reject explicitly excessive numeric caps like `if (attempts >= 500) break;`
                        nums = [
                            _parse_numeric_token(t.value)
                            for t in cond
                            if t.kind == "number"
                        ]
                        valid_nums = [x for x in nums if x is not None]
                        if valid_nums and max(valid_nums) > MAX_SAFE_LOOP_ITERATIONS:
                            return False
                        return True
        i += 1
    return False


def _is_for_loop_bounded(
    header_tokens: list[_Token],
    body_tokens: list[_Token],
    const_ints: dict[tuple[int, str], int],
    scope_id: int,
    parent_scope: dict[int, int],
) -> bool:
    # 1. Enhanced for-each loop: `for (Type item : iterable)`
    colon_parts = _split_top_level(header_tokens, 0, len(header_tokens), sep=":")
    if len(colon_parts) == 2:
        iterable = colon_parts[1]
        # `.subList(0, N)` or `.limit(N)`
        for idx, tok in enumerate(iterable):
            if (
                tok.kind == "ident"
                and tok.value in ("subList", "limit")
                and idx + 1 < len(iterable)
                and iterable[idx + 1].kind == "punct"
                and iterable[idx + 1].value == "("
            ):
                close_p = _find_matching(iterable, idx + 1, "(", ")")
                if close_p is not None:
                    args = _split_top_level(iterable, idx + 2, close_p, sep=",")
                    if tok.value == "limit" and len(args) == 1:
                        b = _resolve_int_bound(args[0], const_ints, scope_id, parent_scope)
                        if b is not None and 0 < b <= MAX_SAFE_LOOP_ITERATIONS:
                            return True
                    elif tok.value == "subList" and len(args) == 2:
                        lo = _resolve_int_bound(args[0], const_ints, scope_id, parent_scope)
                        hi = _resolve_int_bound(args[1], const_ints, scope_id, parent_scope)
                        if lo is not None and hi is not None and 0 <= hi - lo <= MAX_SAFE_LOOP_ITERATIONS:
                            return True

        # Inline fixed small literal list `List.of("a", "b")` / `Set.of(...)` / `Arrays.asList(...)`
        for idx, tok in enumerate(iterable):
            if (
                tok.kind == "ident"
                and tok.value in ("of", "asList")
                and idx >= 2
                and iterable[idx - 1].kind == "punct"
                and iterable[idx - 1].value == "."
                and iterable[idx - 2].kind == "ident"
                and iterable[idx - 2].value in ("List", "Set", "Arrays")
                and idx + 1 < len(iterable)
                and iterable[idx + 1].kind == "punct"
                and iterable[idx + 1].value == "("
            ):
                close_p = _find_matching(iterable, idx + 1, "(", ")")
                if close_p == len(iterable) - 1:
                    elems = _split_top_level(iterable, idx + 2, close_p, sep=",")
                    if len(elems) <= MAX_SAFE_LOOP_ITERATIONS:
                        return True

        return _body_has_explicit_guard(body_tokens, const_ints, scope_id, parent_scope)

    # 2. Classic C-style `for (init; cond; update)`
    semi_parts = _split_top_level(
        header_tokens, 0, len(header_tokens), sep=";", keep_empty=True
    )
    if len(semi_parts) == 3:
        init_toks, cond_toks, update_toks = semi_parts
        if cond_toks:
            if not (len(cond_toks) == 1 and cond_toks[0].kind == "ident" and cond_toks[0].value == "true"):
                if _condition_has_time_deadline(cond_toks):
                    return True
                cmp_res = _extract_upper_bound_comparison(
                    cond_toks, const_ints, scope_id, parent_scope
                )
                if cmp_res is None:
                    cmp_res = _extract_countdown_bound(
                        init_toks, cond_toks, const_ints, scope_id, parent_scope
                    )
                if cmp_res is not None:
                    var_name, bound = cmp_res
                    if bound <= MAX_SAFE_LOOP_ITERATIONS and (
                        _tokens_have_counter_progress(update_toks, var_name)
                        or _tokens_have_counter_progress(body_tokens, var_name)
                        or _tokens_have_counter_progress(cond_toks, var_name)
                    ):
                        return True

    return _body_has_explicit_guard(body_tokens, const_ints, scope_id, parent_scope)


def _is_while_loop_bounded(
    cond_tokens: list[_Token],
    body_tokens: list[_Token],
    const_ints: dict[tuple[int, str], int],
    scope_id: int,
    parent_scope: dict[int, int],
) -> bool:
    if _condition_has_time_deadline(cond_tokens):
        return True
    cmp_res = _extract_upper_bound_comparison(
        cond_tokens, const_ints, scope_id, parent_scope
    )
    if cmp_res is not None:
        var_name, bound = cmp_res
        if bound <= MAX_SAFE_LOOP_ITERATIONS and (
            _tokens_have_counter_progress(cond_tokens, var_name)
            or _tokens_have_counter_progress(body_tokens, var_name)
        ):
            return True
    return _body_has_explicit_guard(body_tokens, const_ints, scope_id, parent_scope)


def _collect_loops(
    tokens: list[_Token],
    token_scopes: list[int],
    parent_scope: dict[int, int],
    const_ints: dict[tuple[int, str], int],
) -> list[_LoopInfo]:
    loops: list[_LoopInfo] = []
    consumed_do_whiles: set[int] = set()
    n = len(tokens)

    for idx, tok in enumerate(tokens):
        if tok.kind != "ident":
            continue
        scope_id = token_scopes[idx]

        # 1. `do <body> while (<cond>);`
        if tok.value == "do" and idx + 1 < n:
            body_end = _find_statement_end(tokens, idx + 1)
            w_idx = body_end + 1
            if (
                w_idx + 1 < n
                and tokens[w_idx].kind == "ident"
                and tokens[w_idx].value == "while"
                and tokens[w_idx + 1].kind == "punct"
                and tokens[w_idx + 1].value == "("
            ):
                consumed_do_whiles.add(w_idx)
                close_p = _find_matching(tokens, w_idx + 1, "(", ")")
                if close_p is not None:
                    end_stmt = (
                        close_p + 1
                        if (
                            close_p + 1 < n
                            and tokens[close_p + 1].kind == "punct"
                            and tokens[close_p + 1].value == ";"
                        )
                        else close_p
                    )
                    cond_toks = tokens[w_idx + 2 : close_p]
                    body_toks = tokens[idx + 1 : body_end + 1]
                    bounded = _is_while_loop_bounded(
                        cond_toks, body_toks, const_ints, scope_id, parent_scope
                    )
                    loops.append(
                        _LoopInfo(
                            kind="do-while",
                            start_idx=idx,
                            end_idx=end_stmt,
                            start_line=tok.line,
                            end_line=tokens[end_stmt].line,
                            bounded=bounded,
                        )
                    )
            continue

        # 2. `while (<cond>) <body>`
        if tok.value == "while" and idx not in consumed_do_whiles:
            if idx + 1 < n and tokens[idx + 1].kind == "punct" and tokens[idx + 1].value == "(":
                close_p = _find_matching(tokens, idx + 1, "(", ")")
                if close_p is not None and close_p + 1 < n:
                    body_end = _find_statement_end(tokens, close_p + 1)
                    cond_toks = tokens[idx + 2 : close_p]
                    body_toks = tokens[close_p + 1 : body_end + 1]
                    bounded = _is_while_loop_bounded(
                        cond_toks, body_toks, const_ints, scope_id, parent_scope
                    )
                    loops.append(
                        _LoopInfo(
                            kind="while",
                            start_idx=idx,
                            end_idx=body_end,
                            start_line=tok.line,
                            end_line=tokens[body_end].line,
                            bounded=bounded,
                        )
                    )
            continue

        # 3. `for (<header>) <body>`
        if tok.value == "for":
            if idx + 1 < n and tokens[idx + 1].kind == "punct" and tokens[idx + 1].value == "(":
                close_p = _find_matching(tokens, idx + 1, "(", ")")
                if close_p is not None and close_p + 1 < n:
                    body_end = _find_statement_end(tokens, close_p + 1)
                    header_toks = tokens[idx + 2 : close_p]
                    body_toks = tokens[close_p + 1 : body_end + 1]
                    bounded = _is_for_loop_bounded(
                        header_toks, body_toks, const_ints, scope_id, parent_scope
                    )
                    loops.append(
                        _LoopInfo(
                            kind="for",
                            start_idx=idx,
                            end_idx=body_end,
                            start_line=tok.line,
                            end_line=tokens[body_end].line,
                            bounded=bounded,
                        )
                    )

    return loops


def _looks_like_spring_client_name(name: str) -> bool:
    if not name:
        return False
    lower = name.lower()
    return (
        lower in ("chatclient", "streamingchatclient")
        or lower.endswith("chatclient")
    )


def _looks_like_langchain4j_model_name(name: str) -> bool:
    if not name or name in _STDLIB_NON_LLM_RECEIVERS:
        return False
    lower = name.lower()
    return (
        lower
        in (
            "chatlanguagemodel",
            "streamingchatlanguagemodel",
            "languagemodel",
            "chatmodel",
            "streamingchatmodel",
            "llm",
            "llmmodel",
        )
        or lower.endswith("chatlanguagemodel")
        or lower.endswith("languagemodel")
        or lower.endswith("chatmodel")
    )


def _classify_execution_chain(
    chain: _CallChain,
    var_states: dict[tuple[int, str], _VarState],
    parent_scope: dict[int, int],
    class_scopes: set[int],
) -> tuple[str, str] | None:
    """If ``chain`` executes an LLM request, return ``(sdk, call_label)``, else ``None``."""
    if not chain.segments:
        return None

    seg_names = [s.method_name for s in chain.segments]
    is_this = chain.root_dotted.startswith("this.")
    receiver_key = (
        _find_existing_var_key(
            chain.root_simple,
            chain.scope_id,
            parent_scope,
            var_states,
            force_class_scope=is_this,
            class_scopes=class_scopes,
        )
        if chain.root_simple
        else None
    )
    receiver_state = var_states.get(receiver_key) if receiver_key is not None else None

    # 1. Spring AI fluent `ChatClient`: `...prompt(...)....call()` or `...prompt(...)....stream()`
    if "prompt" in seg_names:
        prompt_pos = seg_names.index("prompt")
        after_prompt = seg_names[prompt_pos + 1 :]
        if "call" in after_prompt:
            return "spring-ai", "ChatClient.prompt.call"
        if "stream" in after_prompt:
            return "spring-ai", "ChatClient.prompt.stream"

    # Fluent continuation on a stored `ChatClientRequestSpec`: `reqSpec.call().content()`
    if receiver_state and receiver_state.sdk == "spring-ai" and receiver_state.role == "request_spec":
        if "call" in seg_names:
            return "spring-ai", "ChatClient.call"
        if "stream" in seg_names:
            return "spring-ai", "ChatClient.stream"

    # 2. Direct Spring AI `.call(arg)` or `.stream(arg)` on ChatClient / ChatModel
    for seg in chain.segments:
        if seg.method_name in ("call", "stream") and len(seg.args) >= 1:
            inline_spring = (
                chain.root_simple in _SPRING_CLIENT_TYPES
                or (chain.root_simple == "ChatClient" and ("create" in seg_names or "build" in seg_names))
                or (
                    chain.is_new_expr
                    and (
                        chain.root_simple in _SPRING_CLIENT_TYPES
                        or chain.root_simple in _SHARED_CHAT_MODEL_TYPES
                    )
                )
            )
            known_spring = receiver_state is not None and receiver_state.sdk in (
                "spring-ai",
                "ambiguous-chat-model",
            )
            if inline_spring or known_spring or _looks_like_spring_client_name(chain.root_simple):
                return "spring-ai", f"ChatClient.{seg.method_name}"

    # 3. LangChain4j `.generate(...)` or `.chat(...)` on ChatLanguageModel / *ChatModel
    if chain.root_simple not in _STDLIB_NON_LLM_RECEIVERS:
        for seg in chain.segments:
            if seg.method_name in ("generate", "chat") and len(seg.args) >= 1:
                inline_lc4j = (
                    chain.root_simple in _LANGCHAIN4J_MODEL_TYPES
                    or chain.root_simple in _SHARED_CHAT_MODEL_TYPES
                    or chain.root_dotted.startswith("dev.langchain4j.")
                    or (chain.root_simple == "AiServices" and ("create" in seg_names or "build" in seg_names))
                )
                known_lc4j = receiver_state is not None and receiver_state.sdk in (
                    "langchain4j",
                    "ambiguous-chat-model",
                )
                if inline_lc4j or known_lc4j or _looks_like_langchain4j_model_name(chain.root_simple):
                    return "langchain4j", f"ChatLanguageModel.{seg.method_name}"

    # 4. LangChain4j `AiServices` proxy method invocation (`assistant.summarize(doc)`)
    if receiver_state is not None and receiver_state.sdk == "langchain4j" and receiver_state.role == "ai_service":
        first_seg = chain.segments[0]
        if first_seg.method_name not in _OBJECT_METHODS and len(first_seg.args) >= 1:
            return "langchain4j", f"AiServices.{first_seg.method_name}"

    return None


def _classify_standalone_builder(
    chain: _CallChain,
    var_states: dict[tuple[int, str], _VarState],
    parent_scope: dict[int, int],
    class_scopes: set[int],
    has_spring_import: bool,
    has_lc4j_import: bool,
) -> tuple[str, str] | None:
    """Identify standalone client/model construction chains (e.g. ``@Bean`` factory methods)."""
    seg_names = [s.method_name for s in chain.segments]

    # Constructor `new OpenAiChatModel(...)`
    if chain.is_new_expr and not chain.segments:
        sdk, _role = _classify_declared_type(
            chain.root_dotted or chain.root_simple, has_spring_import, has_lc4j_import
        )
        if sdk == "ambiguous-chat-model":
            sdk = "langchain4j" if has_lc4j_import and not has_spring_import else "spring-ai"
        if sdk in ("spring-ai", "langchain4j"):
            return sdk, f"new {chain.root_simple}"

    if not chain.segments:
        return None

    # `ChatClient.create(...)` or `ChatClient.builder(...)...build()`
    if chain.root_simple == "ChatClient" or chain.root_dotted.endswith(".ChatClient"):
        if "create" in seg_names:
            return "spring-ai", "ChatClient.create"
        if "build" in seg_names:
            return "spring-ai", "ChatClient.Builder.build"

    # `<builderVar>.build()` where `<builderVar>` is `ChatClient.Builder`
    if "build" in seg_names and chain.root_simple:
        is_this = chain.root_dotted.startswith("this.")
        b_key = _find_existing_var_key(
            chain.root_simple,
            chain.scope_id,
            parent_scope,
            var_states,
            force_class_scope=is_this,
            class_scopes=class_scopes,
        )
        if b_key is not None and var_states[b_key].sdk == "spring-ai" and var_states[b_key].role == "builder":
            return "spring-ai", "ChatClient.Builder.build"

    # `<ModelClass>.builder()...build()` or `<ModelClass>.withApiKey(...)`
    if "build" in seg_names or "withApiKey" in seg_names:
        sdk, _role = _classify_declared_type(
            chain.root_dotted or chain.root_simple, has_spring_import, has_lc4j_import
        )
        if sdk == "ambiguous-chat-model":
            if any(k in seg_names for k in ("defaultOptions", "openAiApi", "anthropicApi", "restClientBuilder")):
                sdk = "spring-ai"
            else:
                sdk = "langchain4j"
        if sdk in ("spring-ai", "langchain4j"):
            suffix = "withApiKey" if "withApiKey" in seg_names else "builder.build"
            return sdk, f"{chain.root_simple}.{suffix}"

    return None


def _evaluate_chain_guards(
    chain: _CallChain,
    tokens: list[_Token],
    const_ints: dict[tuple[int, str], int],
    var_states: dict[tuple[int, str], _VarState],
    parent_scope: dict[int, int],
    class_scopes: set[int],
    excluded_spans: list[tuple[int, int]],
) -> tuple[bool, str | None, bool, str | None]:
    """Combine inline chain tokens and referenced variable states to check ``maxTokens`` and ``timeout``."""
    chain_tokens = [
        tok
        for pos in range(chain.start_idx, chain.end_idx + 1)
        if not any(ex_s <= pos <= ex_e for ex_s, ex_e in excluded_spans)
        for tok in (tokens[pos],)
    ]

    has_max, inv_max, has_to, inv_to = _inspect_config_tokens(
        chain_tokens, const_ints, chain.scope_id, parent_scope
    )

    # Check receiver variable state and all identifier arguments referenced in the chain
    is_this = chain.root_dotted.startswith("this.")
    if chain.root_simple:
        r_key = _find_existing_var_key(
            chain.root_simple,
            chain.scope_id,
            parent_scope,
            var_states,
            force_class_scope=is_this,
            class_scopes=class_scopes,
        )
        if r_key is not None:
            st = var_states[r_key]
            if st.has_max_tokens:
                has_max = True
                inv_max = None
            elif st.invalid_max_tokens and not has_max:
                inv_max = st.invalid_max_tokens
            if st.has_timeout:
                has_to = True
                inv_to = None
            elif st.invalid_timeout and not has_to:
                inv_to = st.invalid_timeout

    for tok in chain_tokens:
        if tok.kind != "ident" or tok.value == "this":
            continue
        v_key = _find_existing_var_key(tok.value, chain.scope_id, parent_scope, var_states)
        if v_key is None:
            continue
        st = var_states[v_key]
        if st.has_max_tokens:
            has_max = True
            inv_max = None
        elif st.invalid_max_tokens and not has_max:
            inv_max = st.invalid_max_tokens
        if st.has_timeout:
            has_to = True
            inv_to = None
        elif st.invalid_timeout and not has_to:
            inv_to = st.invalid_timeout

    return has_max, inv_max, has_to, inv_to


def _find_assigned_lhs_var_key(
    chain: _CallChain,
    tokens: list[_Token],
    token_scopes: list[int],
    parent_scope: dict[int, int],
    class_scopes: set[int],
    var_states: dict[tuple[int, str], _VarState],
) -> tuple[int, str] | None:
    """If ``chain`` is the RHS of ``[this.]var = <chain>``, return that variable's key."""
    eq_idx = chain.start_idx - 1
    if eq_idx < 1 or tokens[eq_idx].kind != "punct" or tokens[eq_idx].value != "=":
        return None
    if tokens[eq_idx - 1].kind != "ident":
        return None
    lhs_name = tokens[eq_idx - 1].value
    is_this = (
        eq_idx >= 3
        and tokens[eq_idx - 2].kind == "punct"
        and tokens[eq_idx - 2].value == "."
        and tokens[eq_idx - 3].kind == "ident"
        and tokens[eq_idx - 3].value == "this"
    )
    return _resolve_target_var_key(
        lhs_name, is_this, token_scopes[eq_idx], parent_scope, class_scopes, var_states
    )


def scan_java_source(source: str, filename: str = "App.java") -> list[dict]:
    """Scan Java source for unbounded Spring AI ``ChatClient`` and LangChain4j
    ``ChatLanguageModel`` calls inside ``while``/``for`` loops and missing
    ``maxTokens`` or ``timeout`` controls.

    Rules emitted:
      - ``COST-002`` (HIGH): Unbounded ``ChatClient`` / ``ChatLanguageModel`` call
        inside a ``while`` / ``for`` / ``do-while`` loop.
      - ``COST-003`` (MEDIUM): Missing or invalid ``maxTokens`` output cap.
      - ``COST-004`` (LOW): Missing or invalid ``timeout`` configuration.

    Args:
        source: Java source code text.
        filename: Logical file path attached to each finding (defaults to ``'App.java'``).

    Returns:
        List of finding dictionaries sorted deterministically by ``(line, column, rule)``.
    """
    if not isinstance(source, str) or not source.strip():
        return []

    tokens, suppressions = _tokenize_java(source)
    if not tokens:
        return []

    has_spring_import, has_lc4j_import = _detect_imports(tokens)
    token_scopes, parent_scope, class_scopes = _build_scope_map(tokens)
    const_ints, var_states = _collect_constants_and_types(
        tokens, token_scopes, parent_scope, has_spring_import, has_lc4j_import
    )
    chains = _extract_call_chains(tokens, 0, len(tokens), token_scopes)
    _populate_and_propagate_var_states(
        tokens,
        token_scopes,
        parent_scope,
        class_scopes,
        const_ints,
        var_states,
        chains,
        has_spring_import,
        has_lc4j_import,
    )
    loops = _collect_loops(tokens, token_scopes, parent_scope, const_ints)

    # Identify all LLM execution chains first
    exec_entries: list[tuple[_CallChain, str, str]] = []
    exec_spans: list[tuple[int, int]] = []
    consumed_var_keys: set[tuple[int, str]] = set()

    for chain in chains:
        classified = _classify_execution_chain(chain, var_states, parent_scope, class_scopes)
        if classified is None:
            continue
        sdk, call_label = classified
        exec_entries.append((chain, sdk, call_label))
        exec_spans.append((chain.start_idx, chain.end_idx))

        # Mark any variables referenced in this execution chain (and their upstream deps) as consumed
        for pos in range(chain.start_idx, chain.end_idx + 1):
            tok = tokens[pos]
            if tok.kind == "ident" and tok.value != "this":
                v_key = _find_existing_var_key(tok.value, chain.scope_id, parent_scope, var_states)
                if v_key is not None:
                    _mark_var_and_deps_consumed(v_key, var_states, consumed_var_keys)
        if chain.root_simple and chain.root_dotted.startswith("this."):
            this_key = _find_existing_var_key(
                chain.root_simple,
                chain.scope_id,
                parent_scope,
                var_states,
                force_class_scope=True,
                class_scopes=class_scopes,
            )
            if this_key is not None:
                _mark_var_and_deps_consumed(this_key, var_states, consumed_var_keys)

    # Also mark upstream dependencies of any variable so intermediate builders are not double-flagged
    upstream_var_keys: set[tuple[int, str]] = set()
    for st in var_states.values():
        upstream_var_keys.update(st.deps)

    findings: list[dict[str, Any]] = []

    # 1. Evaluate all LLM execution calls (COST-002, COST-003, COST-004)
    for chain, sdk, call_label in exec_entries:
        start_tok = tokens[chain.start_idx]
        end_tok = tokens[chain.end_idx]

        nested_exec_spans = [
            (s, e)
            for s, e in exec_spans
            if (s, e) != (chain.start_idx, chain.end_idx)
            and chain.start_idx <= s
            and e <= chain.end_idx
        ]

        # COST-002: Enclosing unbounded while/for/do-while loop
        enclosing_unbounded = [
            lp
            for lp in loops
            if not lp.bounded and lp.start_idx <= chain.start_idx and chain.end_idx <= lp.end_idx
        ]
        if enclosing_unbounded:
            # Report innermost unbounded loop
            inner_lp = min(enclosing_unbounded, key=lambda lp: lp.end_idx - lp.start_idx)
            if not (
                _is_suppressed(suppressions, start_tok.line, "COST-002")
                or _is_suppressed(suppressions, inner_lp.start_line, "COST-002")
            ):
                sdk_title = "Spring AI ChatClient" if sdk == "spring-ai" else "LangChain4j ChatLanguageModel"
                findings.append(
                    {
                        "rule": "COST-002",
                        "rule_id": "COST-002",
                        "severity": "HIGH",
                        "confidence": "high",
                        "file": filename,
                        "line": start_tok.line,
                        "end_line": end_tok.line,
                        "column": start_tok.col,
                        "context_start_line": inner_lp.start_line,
                        "context_end_line": inner_lp.end_line,
                        "sdk": sdk,
                        "language": "java",
                        "call": call_label,
                        "message": (
                            f"{sdk_title} call '{call_label}' is inside an unbounded `{inner_lp.kind}` "
                            f"loop (line {inner_lp.start_line}) without an explicit iteration cap, "
                            "attempt limit, budget check, or deadline guard."
                        ),
                        "suggested_fix": (
                            "Bound loop iterations explicitly (e.g. `for (int attempt = 0; attempt < 3; attempt++)`, "
                            "`items.subList(0, Math.min(items.size(), MAX_ITEMS))`, or an explicit attempt/deadline `break`)."
                        ),
                    }
                )

        has_max, inv_max, has_to, inv_to = _evaluate_chain_guards(
            chain,
            tokens,
            const_ints,
            var_states,
            parent_scope,
            class_scopes,
            nested_exec_spans,
        )

        # COST-003: Missing or invalid maxTokens
        if not has_max and not _is_suppressed(suppressions, start_tok.line, "COST-003"):
            findings.append(
                _build_max_tokens_finding(
                    filename=filename,
                    start_tok=start_tok,
                    end_tok=end_tok,
                    sdk=sdk,
                    call_label=call_label,
                    invalid_method=inv_max,
                )
            )

        # COST-004: Missing or invalid timeout
        if not has_to and not _is_suppressed(suppressions, start_tok.line, "COST-004"):
            findings.append(
                _build_timeout_finding(
                    filename=filename,
                    start_tok=start_tok,
                    end_tok=end_tok,
                    sdk=sdk,
                    call_label=call_label,
                    invalid_method=inv_to,
                )
            )

    # 2. Evaluate standalone (uncalled) Spring AI / LangChain4j builders (e.g. @Bean methods)
    for chain in chains:
        if any(s <= chain.start_idx and chain.end_idx <= e for s, e in exec_spans):
            continue
        standalone = _classify_standalone_builder(
            chain,
            var_states,
            parent_scope,
            class_scopes,
            has_spring_import,
            has_lc4j_import,
        )
        if standalone is None:
            continue
        assigned_key = _find_assigned_lhs_var_key(
            chain, tokens, token_scopes, parent_scope, class_scopes, var_states
        )
        if assigned_key is not None and (
            assigned_key in consumed_var_keys or assigned_key in upstream_var_keys
        ):
            continue

        # Also skip if nested inside another standalone builder chain (e.g. `ChatClient.create(OpenAiChatModel.builder()...build())`)
        if any(
            other is not chain
            and other.start_idx <= chain.start_idx
            and chain.end_idx <= other.end_idx
            and _classify_standalone_builder(
                other, var_states, parent_scope, class_scopes, has_spring_import, has_lc4j_import
            )
            is not None
            for other in chains
        ):
            continue

        sdk, call_label = standalone
        start_tok = tokens[chain.start_idx]
        end_tok = tokens[chain.end_idx]
        has_max, inv_max, has_to, inv_to = _evaluate_chain_guards(
            chain,
            tokens,
            const_ints,
            var_states,
            parent_scope,
            class_scopes,
            [],
        )
        if assigned_key is not None and assigned_key in var_states:
            st = var_states[assigned_key]
            has_max = has_max or st.has_max_tokens
            has_to = has_to or st.has_timeout

        if not has_max and not _is_suppressed(suppressions, start_tok.line, "COST-003"):
            findings.append(
                _build_max_tokens_finding(
                    filename=filename,
                    start_tok=start_tok,
                    end_tok=end_tok,
                    sdk=sdk,
                    call_label=call_label,
                    invalid_method=inv_max,
                )
            )
        if not has_to and not _is_suppressed(suppressions, start_tok.line, "COST-004"):
            findings.append(
                _build_timeout_finding(
                    filename=filename,
                    start_tok=start_tok,
                    end_tok=end_tok,
                    sdk=sdk,
                    call_label=call_label,
                    invalid_method=inv_to,
                )
            )

    findings.sort(key=lambda item: (item["line"], item["column"], item["rule"]))
    return findings


def _mark_var_and_deps_consumed(
    start_key: tuple[int, str],
    var_states: dict[tuple[int, str], _VarState],
    consumed: set[tuple[int, str]],
) -> None:
    stack = [start_key]
    while stack:
        cur = stack.pop()
        if cur in consumed:
            continue
        consumed.add(cur)
        st = var_states.get(cur)
        if st is not None:
            for dep in st.deps:
                if dep not in consumed:
                    stack.append(dep)


def _build_max_tokens_finding(
    *,
    filename: str,
    start_tok: _Token,
    end_tok: _Token,
    sdk: str,
    call_label: str,
    invalid_method: str | None,
) -> dict[str, Any]:
    if sdk == "spring-ai":
        if invalid_method:
            msg = (
                f"Spring AI ChatClient call '{call_label}' sets an invalid or unbounded "
                f"`{invalid_method}` value; output tokens are uncapped."
            )
        else:
            msg = (
                f"Spring AI ChatClient call '{call_label}' is missing `maxTokens` "
                "(e.g. `ChatOptions.builder().maxTokens(512).build()`), leaving output token spend uncapped."
            )
        fix = (
            "Configure `.options(ChatOptions.builder().maxTokens(512).build())` on the request "
            "or `.defaultOptions(...)` on `ChatClient.Builder`."
        )
    else:
        if invalid_method:
            msg = (
                f"LangChain4j ChatLanguageModel call '{call_label}' sets an invalid or unbounded "
                f"`{invalid_method}` value; output tokens are uncapped."
            )
        else:
            msg = (
                f"LangChain4j ChatLanguageModel call '{call_label}' is missing `maxTokens` / "
                "`maxOutputTokens`, leaving output token generation uncapped."
            )
        fix = (
            "Configure `.maxTokens(512)` (or `.maxOutputTokens(512)`) on the `*ChatModel.builder()` "
            "or per-request `ChatRequestParameters`."
        )

    return {
        "rule": "COST-003",
        "rule_id": "COST-003",
        "severity": "MEDIUM",
        "confidence": "high",
        "file": filename,
        "line": start_tok.line,
        "end_line": end_tok.line,
        "column": start_tok.col,
        "sdk": sdk,
        "language": "java",
        "call": call_label,
        "message": msg,
        "suggested_fix": fix,
    }


def _build_timeout_finding(
    *,
    filename: str,
    start_tok: _Token,
    end_tok: _Token,
    sdk: str,
    call_label: str,
    invalid_method: str | None,
) -> dict[str, Any]:
    if sdk == "spring-ai":
        if invalid_method:
            msg = (
                f"Spring AI ChatClient call '{call_label}' sets an invalid `{invalid_method}` "
                "timeout value; requests may hang indefinitely."
            )
        else:
            msg = (
                f"Spring AI ChatClient call '{call_label}' is missing a finite `timeout` / "
                "`readTimeout` configuration."
            )
        fix = (
            "Configure a finite HTTP `readTimeout(Duration.ofSeconds(30))` on `ClientHttpRequestFactory` / "
            "`WebClient`, or apply `.timeout(Duration.ofSeconds(30))` on reactive streams."
        )
    else:
        if invalid_method:
            msg = (
                f"LangChain4j ChatLanguageModel call '{call_label}' sets an invalid `{invalid_method}` "
                "timeout value; requests may hang indefinitely."
            )
        else:
            msg = (
                f"LangChain4j ChatLanguageModel call '{call_label}' is missing a finite `timeout` "
                "(e.g. `.timeout(Duration.ofSeconds(30))`)."
            )
        fix = "Configure `.timeout(Duration.ofSeconds(30))` on the `*ChatModel.builder()`."

    return {
        "rule": "COST-004",
        "rule_id": "COST-004",
        "severity": "LOW",
        "confidence": "high",
        "file": filename,
        "line": start_tok.line,
        "end_line": end_tok.line,
        "column": start_tok.col,
        "sdk": sdk,
        "language": "java",
        "call": call_label,
        "message": msg,
        "suggested_fix": fix,
    }
