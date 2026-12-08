"""Dependency-free PostgreSQL ``pgvector`` FinOps & unindexed scan detector.

Performs lexical and structural SQL analysis using only the Python 3.11+ standard
library to detect costly ``pgvector`` anti-patterns in schemas, migrations,
stored functions, and queries:

- ``COST-PGV-001``: Vector distance queries (``<->``, ``<=>``, ``<#>``, ``<+>``)
  missing a bounded ``LIMIT`` (or ``FETCH FIRST`` / ``FETCH NEXT``) clause,
  preventing ANN index usage and forcing full-table sequential vector scans.
- ``COST-PGV-002``: ``vector`` / ``halfvec`` / ``sparsevec`` columns (or explicit
  non-ANN indexes on vector columns) missing an ``HNSW`` or ``IVFFlat`` index
  definition.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import re

__all__ = ["scan_sql_pgvector"]

_VECTOR_TYPES = frozenset({"vector", "halfvec", "sparsevec"})
_ANN_INDEX_METHODS = frozenset({"hnsw", "ivfflat"})
_VECTOR_DISTANCE_OPS = frozenset({"<->", "<=>", "<#>", "<+>"})
_SQL_ROUTINE_LANGUAGES = frozenset({"sql", "plpgsql"})

_TABLE_CONSTRAINT_STARTERS = frozenset(
    {"CONSTRAINT", "PRIMARY", "UNIQUE", "CHECK", "FOREIGN", "EXCLUDE", "LIKE"}
)
_SET_OPERATORS = frozenset({"UNION", "INTERSECT", "EXCEPT"})
_LIMIT_STOP_WORDS = frozenset(
    {"OFFSET", "FETCH", "FOR", "UNION", "INTERSECT", "EXCEPT", "INTO", "LOOP", "END"}
)
_EXPR_IGNORE_IDENTS = frozenset(
    {
        "cast",
        "as",
        "vector",
        "halfvec",
        "sparsevec",
        "bit",
        "varbit",
        "real",
        "float4",
        "float8",
        "int",
        "int4",
        "int8",
        "integer",
        "bigint",
        "null",
        "true",
        "false",
        "asc",
        "desc",
        "nulls",
        "first",
        "last",
        "extensions",
        "public",
        "pg_catalog",
    }
)

_DOLLAR_TAG_RE = re.compile(r"\$(?:[A-Za-z_\x80-\uffff][A-Za-z0-9_\x80-\uffff]*)?\$")
_NUMBER_RE = re.compile(
    r"(?:0[xX][0-9a-fA-F_]+|0[bB][01_]+|0[oO][0-7_]+"
    r"|\d[\d_]*(?:\.\d[\d_]*)?(?:[eE][+-]?\d+)?|\.\d[\d_]*(?:[eE][+-]?\d+)?)"
)
_WORD_RE = re.compile(r"[A-Za-z_\x80-\uffff][A-Za-z0-9_$\x80-\uffff]*")
_POS_PARAM_RE = re.compile(r"\$\d+")
_COLON_PARAM_RE = re.compile(r":[A-Za-z_][A-Za-z0-9_]*")
_AT_PARAM_RE = re.compile(r"@[A-Za-z_][A-Za-z0-9_]*")
_PYFORMAT_PARAM_RE = re.compile(r"%(?:\([A-Za-z_][A-Za-z0-9_]*\))?s")
_PSQL_META_RE = re.compile(r"[ \t]*\\[A-Za-z?@!][^\n]*")

_MULTI_PUNCT = (
    "::",
    ":=",
    "<>",
    "!=",
    "<=",
    ">=",
    "->>",
    "->",
    "#>>",
    "#>",
    "@>",
    "<@",
    "||",
)


@dataclass(frozen=True)
class _Token:
    value: str
    upper: str
    ident: str
    kind: str
    line: int
    end_line: int
    column: int
    raw_start: int
    raw_end: int
    body_text: str | None = None
    body_offsets: tuple[int, ...] | int | None = None


@dataclass(frozen=True)
class _VectorColumn:
    schema: str | None
    table: str
    table_display: str
    column_name: str
    type_name: str
    line: int
    end_line: int
    column: int


@dataclass(frozen=True)
class _IndexDef:
    schema: str | None
    table: str
    table_display: str
    method: str
    columns: frozenset[str]
    line: int
    end_line: int
    column: int


class _LineTracker:
    """Maps character offsets in the root SQL source to 1-based (line, column)."""

    def __init__(self, root_source: str) -> None:
        self._newlines = [-1] + [m.start() for m in re.finditer("\n", root_source)]

    def loc(self, offset: int) -> tuple[int, int]:
        line = bisect_right(self._newlines, offset)
        col = offset - self._newlines[line - 1]
        return line, col


def _map_offset(mapping: tuple[int, ...] | int, local_offset: int) -> int:
    if isinstance(mapping, int):
        return mapping + local_offset
    if not mapping:
        return 0
    if local_offset < len(mapping):
        return mapping[local_offset]
    return mapping[-1] + (local_offset - len(mapping) + 1)


def _scan_single_quoted(
    text: str, start: int, is_escape: bool
) -> tuple[int, str, tuple[int, ...] | int]:
    """Scan a single-quoted or E'...' SQL literal starting at ``start``."""
    quote_idx = start + (1 if is_escape else 0)
    i = quote_idx + 1
    n = len(text)
    body_start = i
    has_escapes = False
    chars: list[str] = []
    offsets: list[int] = []

    while i < n:
        ch = text[i]
        if is_escape and ch == "\\" and i + 1 < n:
            has_escapes = True
            chars.append(text[i + 1])
            offsets.append(i + 1)
            i += 2
            continue
        if ch == "'":
            if i + 1 < n and text[i + 1] == "'":
                has_escapes = True
                chars.append("'")
                offsets.append(i)
                i += 2
                continue
            end_pos = i + 1
            if not has_escapes:
                return end_pos, text[body_start:i], body_start
            return end_pos, "".join(chars), tuple(offsets)
        chars.append(ch)
        offsets.append(i)
        i += 1

    if not has_escapes:
        return n, text[body_start:n], body_start
    return n, "".join(chars), tuple(offsets)


def _tokenize(
    text: str,
    tracker: _LineTracker,
    offset_mapping: tuple[int, ...] | int = 0,
) -> list[_Token]:
    """Tokenize PostgreSQL SQL while preserving exact source line and column spans."""
    tokens: list[_Token] = []
    pos = 0
    n = len(text)

    def make_token(
        value: str,
        upper: str,
        ident: str,
        kind: str,
        local_start: int,
        local_end: int,
        body_text: str | None = None,
        body_offsets: tuple[int, ...] | int | None = None,
    ) -> _Token:
        root_start = _map_offset(offset_mapping, local_start)
        root_end_inclusive = _map_offset(offset_mapping, max(local_start, local_end - 1))
        line, col = tracker.loc(root_start)
        end_line, _ = tracker.loc(root_end_inclusive)
        return _Token(
            value=value,
            upper=upper,
            ident=ident,
            kind=kind,
            line=line,
            end_line=end_line,
            column=col,
            raw_start=root_start,
            raw_end=root_end_inclusive + 1,
            body_text=body_text,
            body_offsets=body_offsets,
        )

    while pos < n:
        ch = text[pos]

        # Skip whitespace
        if ch.isspace():
            pos += 1
            continue

        # Skip psql meta-commands at the start of a line (e.g., \connect, \restrict)
        if ch == "\\" and (pos == 0 or text[pos - 1] == "\n"):
            meta_match = _PSQL_META_RE.match(text, pos)
            if meta_match:
                pos = meta_match.end()
                continue

        # Single-line SQL comment: -- ...
        if ch == "-" and pos + 1 < n and text[pos + 1] == "-":
            nl = text.find("\n", pos + 2)
            pos = n if nl == -1 else nl + 1
            continue

        # Nested PostgreSQL block comment: /* ... /* ... */ ... */
        if ch == "/" and pos + 1 < n and text[pos + 1] == "*":
            depth = 1
            pos += 2
            while pos < n and depth > 0:
                if text[pos] == "/" and pos + 1 < n and text[pos + 1] == "*":
                    depth += 1
                    pos += 2
                elif text[pos] == "*" and pos + 1 < n and text[pos + 1] == "/":
                    depth -= 1
                    pos += 2
                else:
                    pos += 1
            continue

        # Escape/typed string literals: E'...', B'...', X'...'
        if ch in "eEbBxX" and pos + 1 < n and text[pos + 1] == "'":
            is_escape = ch in "eE"
            end_pos, body, local_body_map = _scan_single_quoted(text, pos, is_escape=is_escape)
            if isinstance(local_body_map, int):
                mapped_body: tuple[int, ...] | int = _map_offset(offset_mapping, local_body_map)
            else:
                mapped_body = tuple(_map_offset(offset_mapping, idx) for idx in local_body_map)
            tokens.append(
                make_token(
                    text[pos:end_pos],
                    "",
                    "",
                    "string",
                    pos,
                    end_pos,
                    body_text=body,
                    body_offsets=mapped_body,
                )
            )
            pos = end_pos
            continue

        # Standard single-quoted string literal: '...'
        if ch == "'":
            end_pos, body, local_body_map = _scan_single_quoted(text, pos, is_escape=False)
            if isinstance(local_body_map, int):
                mapped_body = _map_offset(offset_mapping, local_body_map)
            else:
                mapped_body = tuple(_map_offset(offset_mapping, idx) for idx in local_body_map)
            tokens.append(
                make_token(
                    text[pos:end_pos],
                    "",
                    "",
                    "string",
                    pos,
                    end_pos,
                    body_text=body,
                    body_offsets=mapped_body,
                )
            )
            pos = end_pos
            continue

        # Positional parameters ($1) or dollar-quoted strings ($$...$$, $tag$...$tag$)
        if ch == "$":
            param_match = _POS_PARAM_RE.match(text, pos)
            if param_match:
                end_pos = param_match.end()
                raw = param_match.group(0)
                tokens.append(make_token(raw, raw, "", "param", pos, end_pos))
                pos = end_pos
                continue

            tag_match = _DOLLAR_TAG_RE.match(text, pos)
            if tag_match:
                delim = tag_match.group(0)
                body_start = tag_match.end()
                close_idx = text.find(delim, body_start)
                if close_idx == -1:
                    body_end = n
                    end_pos = n
                else:
                    body_end = close_idx
                    end_pos = close_idx + len(delim)
                body = text[body_start:body_end]
                if isinstance(offset_mapping, int):
                    mapped_body = offset_mapping + body_start
                else:
                    mapped_body = tuple(
                        _map_offset(offset_mapping, idx) for idx in range(body_start, body_end)
                    )
                tokens.append(
                    make_token(
                        text[pos:end_pos],
                        "",
                        "",
                        "dollar_string",
                        pos,
                        end_pos,
                        body_text=body,
                        body_offsets=mapped_body,
                    )
                )
                pos = end_pos
                continue

        # Double-quoted SQL identifier: "my_table"
        if ch == '"':
            i = pos + 1
            chars: list[str] = []
            while i < n:
                if text[i] == '"':
                    if i + 1 < n and text[i + 1] == '"':
                        chars.append('"')
                        i += 2
                        continue
                    i += 1
                    break
                chars.append(text[i])
                i += 1
            ident_val = "".join(chars)
            tokens.append(
                make_token(
                    text[pos:i],
                    "",
                    ident_val.lower(),
                    "quoted_ident",
                    pos,
                    i,
                )
            )
            pos = i
            continue

        # pgvector distance operators: <->, <=>, <#>, <+>
        if ch == "<" and pos + 2 < n and text[pos : pos + 3] in _VECTOR_DISTANCE_OPS:
            op = text[pos : pos + 3]
            tokens.append(make_token(op, op, "", "vec_op", pos, pos + 3))
            pos += 3
            continue

        # Bind parameters: :name, @name, %s, %(name)s, ?
        if ch == ":" and (pos + 1 >= n or text[pos + 1] not in ":="):
            colon_match = _COLON_PARAM_RE.match(text, pos)
            if colon_match:
                raw = colon_match.group(0)
                tokens.append(make_token(raw, raw.upper(), "", "param", pos, colon_match.end()))
                pos = colon_match.end()
                continue

        if ch == "@":
            at_match = _AT_PARAM_RE.match(text, pos)
            if at_match and (pos == 0 or text[pos - 1] != "<"):
                raw = at_match.group(0)
                tokens.append(make_token(raw, raw.upper(), "", "param", pos, at_match.end()))
                pos = at_match.end()
                continue

        if ch == "%":
            py_match = _PYFORMAT_PARAM_RE.match(text, pos)
            if py_match:
                raw = py_match.group(0)
                tokens.append(make_token(raw, raw.upper(), "", "param", pos, py_match.end()))
                pos = py_match.end()
                continue

        if ch == "?":
            tokens.append(make_token("?", "?", "", "param", pos, pos + 1))
            pos += 1
            continue

        # Numeric literals
        if ch.isdigit() or (ch == "." and pos + 1 < n and text[pos + 1].isdigit()):
            num_match = _NUMBER_RE.match(text, pos)
            if num_match:
                raw = num_match.group(0)
                tokens.append(make_token(raw, raw.upper(), "", "number", pos, num_match.end()))
                pos = num_match.end()
                continue

        # Identifiers and SQL keywords
        word_match = _WORD_RE.match(text, pos)
        if word_match:
            raw = word_match.group(0)
            tokens.append(make_token(raw, raw.upper(), raw.lower(), "word", pos, word_match.end()))
            pos = word_match.end()
            continue

        # Multi-character punctuation / operators
        matched_punct = None
        for candidate in _MULTI_PUNCT:
            if text.startswith(candidate, pos):
                matched_punct = candidate
                break
        if matched_punct is not None:
            tokens.append(
                make_token(
                    matched_punct,
                    matched_punct,
                    "",
                    "punct",
                    pos,
                    pos + len(matched_punct),
                )
            )
            pos += len(matched_punct)
            continue

        # Single-character punctuation / operator
        tokens.append(make_token(ch, ch, "", "punct", pos, pos + 1))
        pos += 1

    return tokens


def _split_statements(tokens: list[_Token]) -> list[list[_Token]]:
    """Split a token list into top-level semicolon-terminated SQL statements."""
    statements: list[list[_Token]] = []
    current: list[_Token] = []
    depth = 0
    for tok in tokens:
        if tok.kind == "punct":
            if tok.value == "(":
                depth += 1
            elif tok.value == ")" and depth > 0:
                depth -= 1
            elif tok.value == ";" and depth == 0:
                if current:
                    statements.append(current)
                    current = []
                continue
        current.append(tok)
    if current:
        statements.append(current)
    return statements


def _paren_pairs(tokens: list[_Token]) -> dict[int, int]:
    pairs: dict[int, int] = {}
    stack: list[int] = []
    for i, tok in enumerate(tokens):
        if tok.kind != "punct":
            continue
        if tok.value == "(":
            stack.append(i)
        elif tok.value == ")" and stack:
            pairs[stack.pop()] = i
    return pairs


def _split_top_level_commas(
    tokens: list[_Token], pairs: dict[int, int], start: int, end: int
) -> list[tuple[int, int]]:
    parts: list[tuple[int, int]] = []
    seg_start = start
    i = start
    while i < end:
        if i in pairs:
            i = pairs[i] + 1
            continue
        if tokens[i].kind == "punct" and tokens[i].value == ",":
            if seg_start < i:
                parts.append((seg_start, i))
            seg_start = i + 1
        i += 1
    if seg_start < end:
        parts.append((seg_start, end))
    return parts


def _is_ident(tok: _Token) -> bool:
    return tok.kind in {"word", "quoted_ident"}


def _display_ident(tok: _Token) -> str:
    if tok.kind == "quoted_ident":
        return tok.value[1:-1].replace('""', '"')
    return tok.value


def _parse_qualified_name(
    tokens: list[_Token], idx: int, end: int
) -> tuple[str | None, str, str, int] | None:
    """Parse ``[schema.]name`` starting at ``idx`` and return ``(schema, name, display, next_idx)``."""
    if idx >= end or not _is_ident(tokens[idx]):
        return None
    first = tokens[idx]
    if (
        idx + 2 < end
        and tokens[idx + 1].kind == "punct"
        and tokens[idx + 1].value == "."
        and _is_ident(tokens[idx + 2])
    ):
        second = tokens[idx + 2]
        disp = f"{_display_ident(first)}.{_display_ident(second)}"
        return first.ident, second.ident, disp, idx + 3
    return None, first.ident, _display_ident(first), idx + 1


def _tables_match(
    schema_a: str | None, table_a: str, schema_b: str | None, table_b: str
) -> bool:
    if table_a != table_b:
        return False
    norm_a = schema_a or "public"
    norm_b = schema_b or "public"
    return norm_a == norm_b


def _parse_vector_type(
    tokens: list[_Token], pairs: dict[int, int], idx: int, end: int
) -> tuple[str, int] | None:
    """If tokens at ``idx`` specify a pgvector type, return ``(type_name, last_token_idx)``."""
    parsed = _parse_qualified_name(tokens, idx, end)
    if parsed is None:
        return None
    _, type_name, _, next_idx = parsed
    if type_name not in _VECTOR_TYPES:
        return None
    last_idx = next_idx - 1
    if next_idx < end and tokens[next_idx].kind == "punct" and tokens[next_idx].value == "(":
        last_idx = pairs.get(next_idx, next_idx)
    return type_name, last_idx


def _extract_create_table_vectors(
    stmt: list[_Token], pairs: dict[int, int]
) -> list[_VectorColumn]:
    """Extract vector columns defined in a ``CREATE TABLE`` statement."""
    n = len(stmt)
    if n < 4 or stmt[0].upper != "CREATE":
        return []

    i = 1
    while i < n and stmt[i].upper in {"GLOBAL", "LOCAL", "TEMP", "TEMPORARY", "UNLOGGED"}:
        i += 1
    if i >= n or stmt[i].upper != "TABLE":
        return []
    i += 1

    if (
        i + 2 < n
        and stmt[i].upper == "IF"
        and stmt[i + 1].upper == "NOT"
        and stmt[i + 2].upper == "EXISTS"
    ):
        i += 3

    table_info = _parse_qualified_name(stmt, i, n)
    if table_info is None:
        return []
    schema, table, table_display, i = table_info

    # Find the column definition list (...) unless this is CREATE TABLE ... AS SELECT / PARTITION OF
    if i >= n or stmt[i].kind != "punct" or stmt[i].value != "(":
        return []
    close_idx = pairs.get(i)
    if close_idx is None:
        return []

    cols: list[_VectorColumn] = []
    for seg_start, seg_end in _split_top_level_commas(stmt, pairs, i + 1, close_idx):
        first = stmt[seg_start]
        if first.kind == "word" and first.upper in _TABLE_CONSTRAINT_STARTERS:
            continue
        if not _is_ident(first) or seg_start + 1 >= seg_end:
            continue
        vec_type = _parse_vector_type(stmt, pairs, seg_start + 1, seg_end)
        if vec_type is None:
            continue
        type_name, type_end_idx = vec_type
        cols.append(
            _VectorColumn(
                schema=schema,
                table=table,
                table_display=table_display,
                column_name=first.ident,
                type_name=type_name,
                line=first.line,
                end_line=stmt[type_end_idx].end_line,
                column=first.column,
            )
        )
    return cols


def _apply_alter_or_drop_table(
    stmt: list[_Token],
    pairs: dict[int, int],
    vector_cols: list[_VectorColumn],
) -> None:
    """Update tracked ``vector_cols`` for ``DROP TABLE`` and ``ALTER TABLE`` statements."""
    n = len(stmt)
    if n < 3:
        return

    if stmt[0].upper == "DROP" and stmt[1].upper == "TABLE":
        i = 2
        if i + 1 < n and stmt[i].upper == "IF" and stmt[i + 1].upper == "EXISTS":
            i += 2
        for seg_start, seg_end in _split_top_level_commas(stmt, pairs, i, n):
            table_info = _parse_qualified_name(stmt, seg_start, seg_end)
            if table_info is None:
                continue
            schema, table, _, _ = table_info
            vector_cols[:] = [
                col
                for col in vector_cols
                if not _tables_match(col.schema, col.table, schema, table)
            ]
        return

    if stmt[0].upper != "ALTER" or stmt[1].upper != "TABLE":
        return

    i = 2
    if i + 1 < n and stmt[i].upper == "IF" and stmt[i + 1].upper == "EXISTS":
        i += 2
    if i < n and stmt[i].upper == "ONLY":
        i += 1

    table_info = _parse_qualified_name(stmt, i, n)
    if table_info is None:
        return
    schema, table, table_display, i = table_info
    if i < n and stmt[i].value == "*":
        i += 1

    for seg_start, seg_end in _split_top_level_commas(stmt, pairs, i, n):
        j = seg_start
        if j >= seg_end:
            continue
        action = stmt[j].upper
        if action == "ADD":
            j += 1
            if j < seg_end and stmt[j].upper == "COLUMN":
                j += 1
            elif j < seg_end and stmt[j].kind == "word" and stmt[j].upper in _TABLE_CONSTRAINT_STARTERS:
                continue
            if (
                j + 2 < seg_end
                and stmt[j].upper == "IF"
                and stmt[j + 1].upper == "NOT"
                and stmt[j + 2].upper == "EXISTS"
            ):
                j += 3
            if j + 1 >= seg_end or not _is_ident(stmt[j]):
                continue
            col_tok = stmt[j]
            vec_type = _parse_vector_type(stmt, pairs, j + 1, seg_end)
            if vec_type is not None:
                type_name, type_end_idx = vec_type
                vector_cols.append(
                    _VectorColumn(
                        schema=schema,
                        table=table,
                        table_display=table_display,
                        column_name=col_tok.ident,
                        type_name=type_name,
                        line=col_tok.line,
                        end_line=stmt[type_end_idx].end_line,
                        column=col_tok.column,
                    )
                )
        elif action == "ALTER":
            j += 1
            if j < seg_end and stmt[j].upper == "COLUMN":
                j += 1
            if j >= seg_end or not _is_ident(stmt[j]):
                continue
            col_tok = stmt[j]
            j += 1
            if j + 1 < seg_end and stmt[j].upper == "SET" and stmt[j + 1].upper == "DATA":
                j += 2
            if j < seg_end and stmt[j].upper == "TYPE":
                j += 1
                vec_type = _parse_vector_type(stmt, pairs, j, seg_end)
                if vec_type is not None:
                    type_name, type_end_idx = vec_type
                    vector_cols[:] = [
                        col
                        for col in vector_cols
                        if not (
                            _tables_match(col.schema, col.table, schema, table)
                            and col.column_name == col_tok.ident
                        )
                    ]
                    vector_cols.append(
                        _VectorColumn(
                            schema=schema,
                            table=table,
                            table_display=table_display,
                            column_name=col_tok.ident,
                            type_name=type_name,
                            line=col_tok.line,
                            end_line=stmt[type_end_idx].end_line,
                            column=col_tok.column,
                        )
                    )
        elif action == "DROP":
            j += 1
            if j < seg_end and stmt[j].upper == "COLUMN":
                j += 1
            elif j < seg_end and stmt[j].upper == "CONSTRAINT":
                continue
            if j + 1 < seg_end and stmt[j].upper == "IF" and stmt[j + 1].upper == "EXISTS":
                j += 2
            if j < seg_end and _is_ident(stmt[j]):
                dropped = stmt[j].ident
                vector_cols[:] = [
                    col
                    for col in vector_cols
                    if not (
                        _tables_match(col.schema, col.table, schema, table)
                        and col.column_name == dropped
                    )
                ]


def _extract_index_columns(
    stmt: list[_Token], pairs: dict[int, int], open_paren: int, close_paren: int
) -> frozenset[str]:
    """Extract indexed column identifiers from a ``CREATE INDEX (...)`` key list."""
    cols: set[str] = set()
    for seg_start, seg_end in _split_top_level_commas(stmt, pairs, open_paren + 1, close_paren):
        if seg_start >= seg_end:
            continue
        first = stmt[seg_start]
        # Simple column reference: (embedding vector_cosine_ops)
        if _is_ident(first) and (
            seg_start + 1 >= seg_end
            or stmt[seg_start + 1].kind != "punct"
            or stmt[seg_start + 1].value != "("
        ):
            cols.add(first.ident)
            continue

        # Functional or cast expression: ((embedding::halfvec(1536)) halfvec_cosine_ops)
        expr_end = seg_end
        if first.kind == "punct" and first.value == "(" and seg_start in pairs:
            expr_end = min(seg_end, pairs[seg_start] + 1)
        elif seg_start + 1 < seg_end and stmt[seg_start + 1].value == "(":
            expr_end = min(seg_end, pairs.get(seg_start + 1, seg_end) + 1)

        k = seg_start
        while k < expr_end:
            tok = stmt[k]
            if _is_ident(tok):
                # Skip schema/table prefix before '.'
                if k + 1 < expr_end and stmt[k + 1].value == ".":
                    k += 2
                    continue
                # Skip function call names immediately followed by '('
                if k + 1 < expr_end and stmt[k + 1].value == "(":
                    k += 1
                    continue
                # Skip cast target types after '::'
                if k > seg_start and stmt[k - 1].value == "::":
                    k += 1
                    continue
                ident = tok.ident
                if not ident.endswith("_ops") and (
                    tok.kind == "quoted_ident" or ident not in _EXPR_IGNORE_IDENTS
                ):
                    cols.add(ident)
            k += 1
    return frozenset(cols)


def _extract_create_index(stmt: list[_Token], pairs: dict[int, int]) -> _IndexDef | None:
    """Parse ``CREATE [UNIQUE] INDEX ... ON table [USING method] (...)``."""
    n = len(stmt)
    if n < 5 or stmt[0].upper != "CREATE":
        return None
    i = 1
    if i < n and stmt[i].upper == "UNIQUE":
        i += 1
    if i >= n or stmt[i].upper != "INDEX":
        return None
    i += 1

    if i < n and stmt[i].upper == "CONCURRENTLY":
        i += 1
    if (
        i + 2 < n
        and stmt[i].upper == "IF"
        and stmt[i + 1].upper == "NOT"
        and stmt[i + 2].upper == "EXISTS"
    ):
        i += 3

    # Optional index name before ON
    if i < n and stmt[i].upper != "ON":
        idx_name = _parse_qualified_name(stmt, i, n)
        if idx_name is not None:
            i = idx_name[3]

    if i >= n or stmt[i].upper != "ON":
        return None
    i += 1

    if i < n and stmt[i].upper == "ONLY":
        i += 1

    table_info = _parse_qualified_name(stmt, i, n)
    if table_info is None:
        return None
    schema, table, table_display, i = table_info

    method = "btree"
    if i + 1 < n and stmt[i].upper == "USING" and _is_ident(stmt[i + 1]):
        method = stmt[i + 1].ident.lower()
        i += 2

    if i >= n or stmt[i].kind != "punct" or stmt[i].value != "(":
        return None
    close_paren = pairs.get(i)
    if close_paren is None:
        return None

    columns = _extract_index_columns(stmt, pairs, i, close_paren)
    return _IndexDef(
        schema=schema,
        table=table,
        table_display=table_display,
        method=method,
        columns=columns,
        line=stmt[0].line,
        end_line=stmt[-1].end_line,
        column=stmt[0].column,
    )


def _is_subquery_paren(
    tokens: list[_Token], open_idx: int, close_idx: int
) -> bool:
    """Return True if ``( ... )`` wraps a nested SQL query rather than a scalar expression."""
    k = open_idx + 1
    while k < close_idx and tokens[k].kind == "punct" and tokens[k].value == "(":
        k += 1
    if k >= close_idx:
        return False
    first = tokens[k]
    return first.kind == "word" and first.upper in {"SELECT", "WITH", "VALUES", "TABLE"}


def _is_positive_limit_expr(
    tokens: list[_Token], pairs: dict[int, int], start: int, end: int
) -> bool:
    """Return True if tokens in ``[start, end)`` represent a valid finite positive row bound."""
    if start >= end:
        return False

    first = tokens[start]
    if first.kind == "word" and first.upper in ({"ALL", "NULL"} | _LIMIT_STOP_WORDS):
        return False
    if first.kind == "punct" and first.value == "-":
        return False
    if first.kind == "punct" and first.value == "+":
        return _is_positive_limit_expr(tokens, pairs, start + 1, end)

    # Unwrap parenthesized limit expressions such as LIMIT (10) or LIMIT ($2)
    if first.kind == "punct" and first.value == "(" and start in pairs:
        close_idx = pairs[start]
        return _is_positive_limit_expr(tokens, pairs, start + 1, close_idx)

    if first.kind == "number":
        cleaned = first.value.replace("_", "")
        try:
            value = float(cleaned)
        except ValueError:
            return False
        return value > 0

    if first.kind in {"param", "word", "quoted_ident"}:
        return True

    return False


def _range_has_valid_limit(
    tokens: list[_Token], pairs: dict[int, int], start: int, end: int
) -> bool:
    """Check whether top-level tokens in ``[start, end)`` contain a valid ``LIMIT`` or ``FETCH`` bound."""
    i = start
    while i < end:
        if i in pairs:
            i = pairs[i] + 1
            continue
        tok = tokens[i]
        if tok.kind == "word":
            if tok.upper == "LIMIT":
                expr_end = i + 1
                while expr_end < end:
                    if expr_end in pairs:
                        expr_end = pairs[expr_end] + 1
                        continue
                    if tokens[expr_end].kind == "word" and tokens[expr_end].upper in _LIMIT_STOP_WORDS:
                        break
                    expr_end += 1
                if _is_positive_limit_expr(tokens, pairs, i + 1, expr_end):
                    return True
            elif (
                tok.upper == "FETCH"
                and i + 2 < end
                and tokens[i + 1].kind == "word"
                and tokens[i + 1].upper in {"FIRST", "NEXT"}
            ):
                j = i + 2
                # FETCH FIRST ROW ONLY (implicit count of 1)
                if tokens[j].kind == "word" and tokens[j].upper in {"ROW", "ROWS"}:
                    return True
                count_end = j
                while count_end < end:
                    if count_end in pairs:
                        count_end = pairs[count_end] + 1
                        continue
                    if tokens[count_end].kind == "word" and tokens[count_end].upper in {"ROW", "ROWS"}:
                        break
                    count_end += 1
                if (
                    count_end < end
                    and tokens[count_end].kind == "word"
                    and tokens[count_end].upper in {"ROW", "ROWS"}
                    and _is_positive_limit_expr(tokens, pairs, j, count_end)
                ):
                    return True
        i += 1
    return False


def _collect_direct_vec_ops(
    tokens: list[_Token], pairs: dict[int, int], start: int, end: int
) -> list[_Token]:
    """Collect vector distance operators in ``[start, end)``, skipping nested subqueries."""
    ops: list[_Token] = []
    i = start
    while i < end:
        tok = tokens[i]
        if i in pairs:
            close_idx = pairs[i]
            if not _is_subquery_paren(tokens, i, close_idx):
                ops.extend(_collect_direct_vec_ops(tokens, pairs, i + 1, close_idx))
            i = close_idx + 1
            continue
        if tok.kind == "vec_op":
            ops.append(tok)
        i += 1
    return ops


def _extract_queried_table_columns(
    tokens: list[_Token], pairs: dict[int, int], start: int, end: int
) -> list[tuple[str | None, str, str]]:
    """Best-effort extraction of ``(schema, table, col)`` used with a distance operator in a SELECT."""
    # Collect FROM / JOIN table and optional alias bindings at this SELECT depth
    tables: list[tuple[str | None, str]] = []
    aliases: dict[str, tuple[str | None, str]] = {}
    i = start
    while i < end:
        if i in pairs:
            i = pairs[i] + 1
            continue
        if tokens[i].kind == "word" and tokens[i].upper in {"FROM", "JOIN"}:
            t_idx = i + 1
            if t_idx < end and tokens[t_idx].upper == "ONLY":
                t_idx += 1
            table_info = _parse_qualified_name(tokens, t_idx, end)
            if table_info is not None:
                schema, tbl, _, next_i = table_info
                tables.append((schema, tbl))
                aliases[tbl] = (schema, tbl)
                if next_i < end and tokens[next_i].upper == "AS":
                    next_i += 1
                if (
                    next_i < end
                    and _is_ident(tokens[next_i])
                    and tokens[next_i].upper
                    not in {
                        "ON",
                        "USING",
                        "WHERE",
                        "ORDER",
                        "GROUP",
                        "LIMIT",
                        "FETCH",
                        "OFFSET",
                        "INNER",
                        "LEFT",
                        "RIGHT",
                        "FULL",
                        "CROSS",
                        "JOIN",
                        "LATERAL",
                    }
                ):
                    aliases[tokens[next_i].ident] = (schema, tbl)
        i += 1

    results: list[tuple[str | None, str, str]] = []
    for k in range(start, end):
        if tokens[k].kind != "vec_op":
            continue
        # Inspect immediate operand before or after operator for [alias.]col
        if k >= 1 and _is_ident(tokens[k - 1]):
            col_name = tokens[k - 1].ident
            if k >= 3 and tokens[k - 2].value == "." and _is_ident(tokens[k - 3]):
                qual = tokens[k - 3].ident
                if qual in aliases:
                    sch, tbl = aliases[qual]
                    results.append((sch, tbl, col_name))
            elif len(tables) == 1:
                sch, tbl = tables[0]
                results.append((sch, tbl, col_name))
        if k + 1 < end and _is_ident(tokens[k + 1]):
            if k + 3 < end and tokens[k + 2].value == "." and _is_ident(tokens[k + 3]):
                qual = tokens[k + 1].ident
                col_name = tokens[k + 3].ident
                if qual in aliases:
                    sch, tbl = aliases[qual]
                    results.append((sch, tbl, col_name))
            elif len(tables) == 1:
                sch, tbl = tables[0]
                results.append((sch, tbl, tokens[k + 1].ident))
    return results


def _scan_query_range(
    tokens: list[_Token],
    pairs: dict[int, int],
    start: int,
    end: int,
    filename: str,
    findings: list[dict],
    queried_cols: list[tuple[str | None, str, str]],
    inherited_limit: bool = False,
) -> None:
    """Recursively inspect query scopes in ``[start, end)`` for unbounded vector scans."""
    if start >= end:
        return

    # Skip CREATE/ALTER/DROP/COMMENT ON OPERATOR definitions
    if tokens[start].kind == "word" and tokens[start].upper in {"CREATE", "ALTER", "DROP", "COMMENT"}:
        limit_probe = min(end, start + 5)
        if any(t.kind == "word" and t.upper == "OPERATOR" for t in tokens[start:limit_probe]):
            return

    # Check if this range is a parenthesized subquery followed by a trailing outer LIMIT:
    # e.g. (SELECT id FROM items ORDER BY embedding <=> $1) LIMIT 10;
    has_top_select = False
    has_top_set_op = False
    top_subqueries: list[tuple[int, int]] = []
    p = start
    while p < end:
        if p in pairs:
            close_p = pairs[p]
            if _is_subquery_paren(tokens, p, close_p):
                top_subqueries.append((p, close_p))
            p = close_p + 1
            continue
        if tokens[p].kind == "word":
            if tokens[p].upper == "SELECT":
                has_top_select = True
            elif tokens[p].upper in _SET_OPERATORS:
                has_top_set_op = True
        p += 1

    outer_trailing_limit = False
    if not has_top_select and not has_top_set_op and len(top_subqueries) == 1:
        sub_open, sub_close = top_subqueries[0]
        outer_trailing_limit = inherited_limit or _range_has_valid_limit(
            tokens, pairs, sub_close + 1, end
        )
        # Only propagate into the subquery if it has no internal UNION/INTERSECT/EXCEPT
        inner_has_set_op = False
        q = sub_open + 1
        while q < sub_close:
            if q in pairs:
                q = pairs[q] + 1
                continue
            if tokens[q].kind == "word" and tokens[q].upper in _SET_OPERATORS:
                inner_has_set_op = True
                break
            q += 1
        if inner_has_set_op:
            outer_trailing_limit = False

    # Inspect top-level SELECT blocks in [start, end)
    if has_top_select:
        select_starts: list[int] = []
        k = start
        while k < end:
            if k in pairs:
                k = pairs[k] + 1
                continue
            if tokens[k].kind == "word" and tokens[k].upper == "SELECT":
                select_starts.append(k)
            k += 1

        for idx_pos, sel_start in enumerate(select_starts):
            max_bound = select_starts[idx_pos + 1] if idx_pos + 1 < len(select_starts) else end
            sel_end = sel_start + 1
            case_depth = 0
            while sel_end < max_bound:
                if sel_end in pairs:
                    sel_end = pairs[sel_end] + 1
                    continue
                word = tokens[sel_end].upper if tokens[sel_end].kind == "word" else ""
                if word == "CASE":
                    case_depth += 1
                elif word == "END":
                    if case_depth > 0:
                        case_depth -= 1
                    else:
                        break
                elif word in _SET_OPERATORS or word == "LOOP":
                    break
                sel_end += 1

            vec_ops = _collect_direct_vec_ops(tokens, pairs, sel_start, sel_end)
            if vec_ops:
                queried_cols.extend(
                    _extract_queried_table_columns(tokens, pairs, sel_start, sel_end)
                )
                can_inherit = inherited_limit and len(select_starts) == 1 and not has_top_set_op
                has_limit = can_inherit or _range_has_valid_limit(
                    tokens, pairs, sel_start, sel_end
                )
                if not has_limit:
                    first_op = vec_ops[0]
                    start_tok = tokens[sel_start]
                    end_tok = tokens[sel_end - 1]
                    findings.append(
                        {
                            "rule": "COST-PGV-001",
                            "severity": "HIGH",
                            "confidence": "high",
                            "file": filename,
                            "line": start_tok.line,
                            "end_line": end_tok.end_line,
                            "column": start_tok.column,
                            "operator": first_op.value,
                            "message": (
                                f"pgvector distance query using `{first_op.value}` has no bounded "
                                "`LIMIT` clause, preventing HNSW/IVFFlat ANN index usage and forcing "
                                "a full-table sequential vector scan."
                            ),
                            "suggested_fix": (
                                f"Add `ORDER BY <embedding_col> {first_op.value} <query_vec> LIMIT <k>` "
                                "(or `FETCH FIRST <k> ROWS ONLY`) to cap returned rows and enable ANN index scans."
                            ),
                        }
                    )
    else:
        # Check non-SELECT query/DML forms (e.g., UPDATE, DELETE, TABLE shorthand,
        # or parenthesized UNION ALL with outer ORDER BY embedding <=> $1)
        direct_ops = _collect_direct_vec_ops(tokens, pairs, start, end)
        is_pure_ddl = (
            tokens[start].kind == "word"
            and tokens[start].upper in {"CREATE", "ALTER", "DROP", "COMMENT"}
            and not any(t.kind == "word" and t.upper == "TABLE" for t in tokens[start + 2 : end])
        )
        if direct_ops and not is_pure_ddl:
            has_limit = inherited_limit or _range_has_valid_limit(tokens, pairs, start, end)
            if not has_limit:
                first_op = direct_ops[0]
                findings.append(
                    {
                        "rule": "COST-PGV-001",
                        "severity": "HIGH",
                        "confidence": "high",
                        "file": filename,
                        "line": tokens[start].line,
                        "end_line": tokens[end - 1].end_line,
                        "column": tokens[start].column,
                        "operator": first_op.value,
                        "message": (
                            f"pgvector distance query using `{first_op.value}` has no bounded "
                            "`LIMIT` clause, preventing HNSW/IVFFlat ANN index usage and forcing "
                            "a full-table sequential vector scan."
                        ),
                        "suggested_fix": (
                            f"Add `ORDER BY <embedding_col> {first_op.value} <query_vec> LIMIT <k>` "
                            "(or `FETCH FIRST <k> ROWS ONLY`) to cap returned rows and enable ANN index scans."
                        ),
                    }
                )

    # Recurse into all parenthesized subqueries (CTEs, derived tables, scalar/EXISTS/IN subqueries)
    r = start
    while r < end:
        if r in pairs:
            close_r = pairs[r]
            if _is_subquery_paren(tokens, r, close_r):
                prop_limit = outer_trailing_limit and len(top_subqueries) == 1 and (r, close_r) == top_subqueries[0]
                _scan_query_range(
                    tokens,
                    pairs,
                    r + 1,
                    close_r,
                    filename,
                    findings,
                    queried_cols,
                    inherited_limit=prop_limit,
                )
            else:
                # Expression parentheses might still contain nested scalar subqueries inside them
                _scan_nested_subqueries_in_expr(
                    tokens, pairs, r + 1, close_r, filename, findings, queried_cols
                )
            r = close_r + 1
            continue
        r += 1


def _scan_nested_subqueries_in_expr(
    tokens: list[_Token],
    pairs: dict[int, int],
    start: int,
    end: int,
    filename: str,
    findings: list[dict],
    queried_cols: list[tuple[str | None, str, str]],
) -> None:
    i = start
    while i < end:
        if i in pairs:
            close_i = pairs[i]
            if _is_subquery_paren(tokens, i, close_i):
                _scan_query_range(
                    tokens, pairs, i + 1, close_i, filename, findings, queried_cols
                )
            else:
                _scan_nested_subqueries_in_expr(
                    tokens, pairs, i + 1, close_i, filename, findings, queried_cols
                )
            i = close_i + 1
            continue
        i += 1


def _extract_routine_sql_bodies(stmt: list[_Token]) -> list[_Token]:
    """Return string/dollar-quoted routine body tokens for SQL/PLpgSQL functions & DO blocks."""
    n = len(stmt)
    if n < 2:
        return []

    is_do = stmt[0].upper == "DO"
    is_routine = False
    if stmt[0].upper == "CREATE":
        idx = 1
        if idx + 1 < n and stmt[idx].upper == "OR" and stmt[idx + 1].upper == "REPLACE":
            idx += 2
        if idx < n and stmt[idx].upper in {"FUNCTION", "PROCEDURE"}:
            is_routine = True

    if not is_do and not is_routine:
        return []

    lang: str | None = "plpgsql" if is_do else None
    for i in range(n - 1):
        if stmt[i].kind == "word" and stmt[i].upper == "LANGUAGE":
            nxt = stmt[i + 1]
            if _is_ident(nxt):
                lang = nxt.ident.lower()
            elif nxt.kind in {"string", "dollar_string"} and nxt.body_text is not None:
                lang = nxt.body_text.strip().lower()

    if lang is not None and lang not in _SQL_ROUTINE_LANGUAGES:
        return []

    bodies: list[_Token] = []
    if is_do:
        for tok in stmt[1:]:
            if tok.kind in {"dollar_string", "string"} and tok.body_text:
                bodies.append(tok)
                break
    else:
        for i in range(n - 1):
            if stmt[i].kind == "word" and stmt[i].upper == "AS":
                cand = stmt[i + 1]
                if cand.kind in {"dollar_string", "string"} and cand.body_text:
                    bodies.append(cand)
    return bodies


def scan_sql_pgvector(source: str, filename: str = "schema.sql") -> list[dict]:
    """Scan PostgreSQL ``pgvector`` SQL for unbounded vector scans and missing ANN indexes.

    Detects:
    - ``COST-PGV-001``: ``<->``, ``<=>``, ``<#>``, or ``<+>`` vector distance queries
      without a finite ``LIMIT`` or ``FETCH FIRST/NEXT`` clause.
    - ``COST-PGV-002``: ``vector`` / ``halfvec`` / ``sparsevec`` columns (or non-ANN
      indexes on vector-queried columns) lacking an ``HNSW`` or ``IVFFlat`` index.
    """
    if not isinstance(source, str) or not source.strip():
        return []

    tracker = _LineTracker(source)
    tokens = _tokenize(source, tracker, offset_mapping=0)
    if not tokens:
        return []

    findings: list[dict] = []
    vector_cols: list[_VectorColumn] = []
    indexes: list[_IndexDef] = []
    queried_cols: list[tuple[str | None, str, str]] = []

    def process_statements(stmts: list[list[_Token]]) -> None:
        for stmt in stmts:
            if not stmt:
                continue
            pairs = _paren_pairs(stmt)
            created_cols = _extract_create_table_vectors(stmt, pairs)
            if created_cols:
                vector_cols.extend(created_cols)
            _apply_alter_or_drop_table(stmt, pairs, vector_cols)

            idx_def = _extract_create_index(stmt, pairs)
            if idx_def is not None:
                indexes.append(idx_def)

            _scan_query_range(stmt, pairs, 0, len(stmt), filename, findings, queried_cols)

            for body_tok in _extract_routine_sql_bodies(stmt):
                if body_tok.body_text and body_tok.body_offsets is not None:
                    sub_tokens = _tokenize(
                        body_tok.body_text,
                        tracker,
                        offset_mapping=body_tok.body_offsets,
                    )
                    if sub_tokens:
                        process_statements(_split_statements(sub_tokens))

    process_statements(_split_statements(tokens))

    # Evaluate COST-PGV-002 for declared vector columns lacking HNSW / IVFFlat indexes
    covered_table_cols: set[tuple[str, str]] = set()
    for col in vector_cols:
        matching_indexes = [
            idx
            for idx in indexes
            if _tables_match(col.schema, col.table, idx.schema, idx.table)
            and col.column_name in idx.columns
        ]
        has_ann = any(idx.method in _ANN_INDEX_METHODS for idx in matching_indexes)
        covered_table_cols.add((col.schema or "public", col.table))
        if has_ann:
            continue

        non_ann = [idx.method for idx in matching_indexes if idx.method not in _ANN_INDEX_METHODS]
        if non_ann:
            reason = (
                f"is indexed with `{non_ann[0]}` instead of an `HNSW` or `IVFFlat` ANN index"
            )
        else:
            reason = "is missing an `HNSW` or `IVFFlat` index definition"

        findings.append(
            {
                "rule": "COST-PGV-002",
                "severity": "HIGH",
                "confidence": "high",
                "file": filename,
                "line": col.line,
                "end_line": col.end_line,
                "column": col.column,
                "table": col.table_display,
                "column_name": col.column_name,
                "message": (
                    f"pgvector column `{col.table_display}.{col.column_name}` (`{col.type_name}`) "
                    f"{reason}, causing full sequential scans on similarity queries."
                ),
                "suggested_fix": (
                    f"Create an ANN index such as "
                    f"`CREATE INDEX ON {col.table_display} USING hnsw ({col.column_name} vector_cosine_ops);` "
                    "(or `USING ivfflat`)."
                ),
            }
        )

    # Also catch explicit non-ANN indexes (e.g. btree/gist/gin) on vector-queried columns
    # when CREATE TABLE is defined in a separate file.
    for idx in indexes:
        if idx.method in _ANN_INDEX_METHODS:
            continue
        if (idx.schema or "public", idx.table) in covered_table_cols:
            continue
        for q_schema, q_table, q_col in queried_cols:
            if not _tables_match(idx.schema, idx.table, q_schema, q_table):
                continue
            if q_col not in idx.columns:
                continue
            has_other_ann = any(
                other.method in _ANN_INDEX_METHODS
                and _tables_match(other.schema, other.table, q_schema, q_table)
                and q_col in other.columns
                for other in indexes
            )
            if not has_other_ann:
                findings.append(
                    {
                        "rule": "COST-PGV-002",
                        "severity": "HIGH",
                        "confidence": "high",
                        "file": filename,
                        "line": idx.line,
                        "end_line": idx.end_line,
                        "column": idx.column,
                        "table": idx.table_display,
                        "column_name": q_col,
                        "message": (
                            f"Index on vector-queried column `{idx.table_display}.{q_col}` uses "
                            f"`{idx.method}` instead of an `HNSW` or `IVFFlat` ANN index."
                        ),
                        "suggested_fix": (
                            f"Replace with `CREATE INDEX ON {idx.table_display} USING hnsw "
                            f"({q_col} vector_cosine_ops);` (or `USING ivfflat`)."
                        ),
                    }
                )
                break

    findings.sort(key=lambda item: (item["line"], item["column"], item["rule"]))
    return findings
