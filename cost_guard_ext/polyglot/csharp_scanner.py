"""Token-based FinOps checks for C# Semantic Kernel source."""

import re
from bisect import bisect_right
from typing import NamedTuple


_LEXEME = re.compile(
    r'\s+|//[^\r\n]*|/\*[\s\S]*?(?:\*/|\Z)'
    r'|\$*"{3,}|(?:\$@|@\$|\$|@)?"|\''
    r'|@?(?:[^\W\d]|_)\w*|\d[\w.]*'
    r'|::|\?\.|=>|\+\+|--|\+=|-=|==|!=|<=|>=|&&|\|\||[^\s]'
)
_NEWLINE = re.compile(r"\r\n|\r|\n")
_PAIRS = {"(": ")", "[": "]", "{": "}"}
_SETTINGS = "OpenAIPromptExecutionSettings"
_AZURE_SERVICES = {
    "AddAzureOpenAIChatCompletion",
    "AddAzureOpenAITextEmbeddingGeneration",
    "AzureOpenAIChatCompletionService",
    "AzureOpenAITextEmbeddingGenerationService",
}
_KEY_WRAPPERS = {"ApiKeyCredential", "AzureKeyCredential"}


class _Token(NamedTuple):
    value: str
    start: int
    end: int
    literal: str | None = None


class _Loop(NamedTuple):
    start: int
    end: int
    tail: int | None
    unbounded: bool


def _quoted_end(source: str, start: int, prefix: str) -> int:
    quotes = prefix.count('"')
    index = start + len(prefix)
    if quotes >= 3:
        end = source.find('"' * quotes, index)
        return len(source) if end == -1 else end + quotes

    quote = prefix[-1]
    verbatim = "@" in prefix
    interpolated = "$" in prefix
    while index < len(source):
        char = source[index]
        pair = source[index:index + 2]
        if (verbatim and pair == '""') or (interpolated and pair in ("{{", "}}")):
            index += 2
        elif char == quote:
            return index + 1
        elif not verbatim and char == "\\":
            index += 2
        elif not verbatim and char in "\r\n":
            return index
        elif interpolated and char == "{":
            index += 1
            depth = 1
            while index < len(source) and depth:
                match = _LEXEME.match(source, index)
                part = match[0]
                index = match.end()
                if part.endswith(('"', "'")) and not part.startswith(("//", "/*")):
                    index = _quoted_end(source, match.start(), part)
                elif part == "{":
                    depth += 1
                elif part == "}":
                    depth -= 1
        else:
            index += 1
    return len(source)


def _tokenize(source: str) -> list[_Token]:
    tokens = []
    index = 0
    while index < len(source):
        match = _LEXEME.match(source, index)
        part = match[0]
        end = match.end()
        if part.isspace() or part.startswith(("//", "/*")):
            index = end
            continue
        if part.endswith(('"', "'")):
            end = _quoted_end(source, index, part)
            literal = None
            if part.endswith('"') and "$" not in part:
                literal = source[match.end():end - part.count('"')]
            tokens.append(_Token("<string>", index, end, literal))
        else:
            tokens.append(_Token(part.lstrip("@"), index, end))
        index = end
    return tokens


def _matching_groups(values: list[str]) -> dict[int, int]:
    stack = []
    groups = {}
    for index, value in enumerate(values):
        if value in _PAIRS:
            stack.append(index)
        elif stack and value == _PAIRS[values[stack[-1]]]:
            groups[stack.pop()] = index
    return groups


def _split(
    values: list[str], groups: dict[int, int], start: int, end: int, separator: str
) -> list[tuple[int, int]]:
    parts = []
    index = start
    while index < end:
        if values[index] == separator:
            parts.append((start, index))
            start = index + 1
        index = groups.get(index, index) + 1
    parts.append((start, end))
    return parts


def _statement_end(values: list[str], groups: dict[int, int], start: int) -> int:
    if start >= len(values):
        return start
    if values[start] == "{" and start in groups:
        return groups[start] + 1
    if values[start:start + 2] == ["await", "foreach"]:
        return _statement_end(values, groups, start + 1)
    if values[start] in {"if", "for", "foreach", "while", "lock", "using", "fixed"}:
        if values[start + 1:start + 2] == ["("] and start + 1 in groups:
            end = _statement_end(values, groups, groups[start + 1] + 1)
            if values[start] == "if" and values[end:end + 1] == ["else"]:
                return _statement_end(values, groups, end + 1)
            return end
    if values[start] == "do":
        end = _statement_end(values, groups, start + 1)
        if values[end:end + 2] == ["while", "("] and end + 1 in groups:
            return min(groups[end + 1] + 2, len(values))
        return end

    index = start
    while index < len(values) and values[index] != "}":
        if values[index] == ";":
            return index + 1
        index = groups.get(index, index) + 1
    return index


def _counter_bound(condition: list[str], updates: list[list[str]]) -> bool:
    """Recognize a relational stop condition and a matching counter update."""
    groups = _matching_groups(condition)
    if condition[:1] == ["("] and groups.get(0) == len(condition) - 1:
        return _counter_bound(condition[1:-1], updates)
    if len(_split(condition, groups, 0, len(condition), "||")) > 1:
        return False
    terms = _split(condition, groups, 0, len(condition), "&&")
    if len(terms) > 1:
        return any(_counter_bound(condition[start:end], updates) for start, end in terms)
    index = 0
    while index < len(condition):
        operator = condition[index]
        if operator in {"<", "<=", ">", ">="}:
            break
        index = groups.get(index, index) + 1
    if not 0 < index < len(condition) - 1:
        return False

    forward = operator in {"<", "<="}
    for operand, increasing in ((condition[:index], forward), (condition[index + 1:], not forward)):
        step = "++" if increasing else "--"
        assign = "+=" if increasing else "-="
        if len(operand) == 2 and step in operand and any(word.isidentifier() for word in operand):
            return True
        if len(operand) != 1 or not operand[0].isidentifier():
            continue
        counter = operand[0]
        if any(
            update in ([counter, step], [step, counter])
            or (
                len(update) == 3 and update[:2] == [counter, assign]
                and re.fullmatch(r"[1-9][0-9_]*", update[2])
            )
            for update in updates
        ):
            return True
    return False


def _find_loop(values: list[str], groups: dict[int, int], start: int) -> _Loop | None:
    kind = values[start]
    tail = None
    header_updates = []
    if kind == "do":
        body = start + 1
        body_end = _statement_end(values, groups, body)
        if values[body_end:body_end + 2] != ["while", "("] or body_end + 1 not in groups:
            return None
        tail = body_end
        close = groups[tail + 1]
        condition = values[tail + 2:close]
        end = min(close + 2, len(values))
    else:
        if values[start + 1:start + 2] != ["("] or start + 1 not in groups:
            return None
        close = groups[start + 1]
        body = close + 1
        end = body_end = _statement_end(values, groups, body)
        condition = values[start + 2:close]
        if kind == "for":
            clauses = _split(values, groups, start + 2, close, ";")
            if len(clauses) != 3:
                return None
            condition = values[slice(*clauses[1])]
            header_updates = [values[a:b] for a, b in _split(values, groups, *clauses[2], ",")]

    if values[body:body + 1] == ["{"] and groups.get(body) == body_end - 1:
        body, body_end = body + 1, body_end - 1
    statements = []
    while body < body_end:
        next_statement = _statement_end(values, groups, body)
        if next_statement <= body:
            break
        stop = min(next_statement, body_end)
        statements.append(values[body:stop - (values[stop - 1] == ";")])
        body = next_statement
    # A continue can bypass a counter update or exit in the loop body.
    can_continue = any("continue" in statement for statement in statements)
    finite = condition == ["false"] or _counter_bound(condition, header_updates)
    if not finite and not can_continue:
        finite = any(statement[:1] in (["break"], ["return"], ["throw"])
                     for statement in statements) or _counter_bound(condition, statements)
    return _Loop(start, end, tail, not finite)


def _settings_end(values: list[str], groups: dict[int, int], index: int) -> int | None:
    """Return the construction end when no MaxTokens initializer is present."""
    end = index + 1
    if values[end:end + 1] == ["("]:
        if end not in groups:
            return None
        end = groups[end] + 1
    if values[end:end + 1] == ["{"]:
        if end not in groups:
            return None
        fields = _split(values, groups, end + 1, groups[end], ",")
        if any(values[start:min(start + 2, stop)] == ["MaxTokens", "="]
               for start, stop in fields):
            return None
        end = groups[end] + 1
    return end


def _sets_token_cap(values: list[str], groups: dict[int, int], start: int, end: int) -> bool:
    """Check for a straight-line property assignment immediately after construction."""
    if start < 2 or values[start - 1] != "=" or values[end:end + 1] != [";"]:
        return False
    variable = values[start - 2]
    start = end + 1
    while values[start:start + 2] == [variable, "."] and values[start + 3:start + 4] == ["="]:
        if values[start + 2] == "MaxTokens":
            return True
        start = _statement_end(values, groups, start)
    return False


def _literal_key(
    tokens: list[_Token],
    values: list[str],
    groups: dict[int, int],
    start: int,
    end: int,
    bindings: list[dict[str, int | None]],
) -> int | None:
    if start >= end:
        return None
    parts = _split(values, groups, start, end, "+")
    if all(stop == begin + 1 and tokens[begin].literal is not None
           for begin, stop in parts):
        return start if any(tokens[begin].literal.strip() for begin, _ in parts) else None
    if end == start + 1:
        for scope in reversed(bindings):
            if values[start] in scope:
                return scope[values[start]]
    if values[start] == "new":
        opening = start + 1
        while opening < end and (values[opening].isidentifier()
                                 or values[opening] in {".", "::"}):
            opening += 1
        if values[opening - 1] in _KEY_WRAPPERS and groups.get(opening) == end - 1:
            start = opening + 1
            if values[start:start + 2] == ["key", ":"]:
                start += 2
            return _literal_key(tokens, values, groups, start, end - 1, bindings)
    return None


def _call_open(values: list[str], index: int) -> int:
    opening = index + 1
    if values[opening:opening + 1] == ["<"]:
        depth = 1
        opening += 1
        while opening < len(values) and depth:
            value = values[opening]
            if value == "<":
                depth += 1
            elif value == ">":
                depth -= 1
            elif value not in {".", "::", ",", "?", "[", "]"} and not value.isidentifier():
                break
            opening += 1
    return opening


def scan_csharp_source(source: str, filename: str = "Program.cs") -> list[dict]:
    """Return COST-001, COST-002, and COST-003 findings in source order."""
    tokens = _tokenize(source)
    values = [token.value for token in tokens]
    groups = _matching_groups(values)
    line_starts = [0] + [match.end() for match in _NEWLINE.finditer(source)]
    findings = []
    reported_keys = set()
    bindings: list[dict[str, int | None]] = [{}]
    loops: list[_Loop] = []
    do_tails = set()

    def line_at(offset: int) -> int:
        return bisect_right(line_starts, offset)

    def finding(rule, severity, start, end, call, message, fix, **context):
        token = tokens[start]
        line = line_at(token.start)
        findings.append({
            "rule": rule,
            "severity": severity,
            "confidence": "high",
            "file": filename,
            "line": line,
            "end_line": line_at(tokens[end - 1].end - 1),
            "column": token.start - line_starts[line - 1] + 1,
            "sdk": "semantic-kernel",
            "call": call,
            "message": message,
            "suggested_fix": fix,
            **context,
        })

    def report_key(key, call):
        if key is not None and key not in reported_keys:
            reported_keys.add(key)
            finding(
                "COST-001", "HIGH", key, key + 1, call,
                "Hardcoded Azure OpenAI API key (redacted).",
                "Load the key from a secret store or use an Azure identity credential.",
            )

    for index, value in enumerate(values):
        while loops and index >= loops[-1].end:
            loops.pop()
        if value in {"while", "for", "do"} and index not in do_tails:
            loop = _find_loop(values, groups, index)
            if loop is not None:
                loops.append(loop)
                if loop.tail is not None:
                    do_tails.add(loop.tail)

        if value == "{":
            bindings.append({})
        elif value == "}" and len(bindings) > 1:
            bindings.pop()

        if value.isidentifier() and values[index + 1:index + 2] == ["="]:
            start = index + 2
            # Stop at this expression's delimiter, skipping nested expressions.
            end = start
            while end < len(values) and values[end] not in {";", ",", "}", ")", "]"}:
                end = groups.get(end, end) + 1
            key = _literal_key(tokens, values, groups, start, end, bindings)
            normalized = value.replace("_", "").lower()
            explicit_key = normalized in {"azureopenaikey", "azureopenaiapikey"}
            azure_property = (
                normalized in {"apikey", "key"}
                and values[max(0, index - 2):index] == ["AzureOpenAI", "."]
            )
            if explicit_key or azure_property:
                report_key(key, "Azure OpenAI API key")
            bindings[-1][value] = key

        new_index = index
        if value == _SETTINGS and index > 0:
            new_index = index - 1
            while new_index > 0 and values[new_index] in {".", "::"}:
                new_index -= 2
        typed_new = (
            value == "new" and index >= 3 and values[index - 3] == _SETTINGS
            and values[index - 1] == "=" and values[index + 1:index + 2] == ["("]
        )
        if (value == _SETTINGS and values[new_index] == "new") or typed_new:
            end = _settings_end(values, groups, index)
            if end is not None and not _sets_token_cap(values, groups, new_index, end):
                finding(
                    "COST-003", "MEDIUM", index, end, _SETTINGS,
                    "OpenAIPromptExecutionSettings is missing MaxTokens.",
                    "Set MaxTokens to a positive output token limit in the initializer.",
                )

        if value == "InvokePromptAsync":
            opening = _call_open(values, index)
            close = groups.get(opening)
            loop = next((item for item in reversed(loops) if item.unbounded), None)
            if (loop is not None and values[opening:opening + 1] == ["("]
                    and close is not None and values[close + 1:close + 2] not in (["{"], ["=>"])):
                finding(
                    "COST-002", "HIGH", index, close + 1, value,
                    "InvokePromptAsync runs inside a loop without an explicit iteration bound.",
                    "Limit the number of prompt calls with a finite iteration or retry cap.",
                    context_start_line=line_at(tokens[loop.start].start),
                    context_end_line=line_at(tokens[loop.end - 1].end - 1),
                )

        if value not in _AZURE_SERVICES and value != "AzureOpenAIClient":
            continue
        opening = index + 1
        if values[opening:opening + 1] != ["("] or opening not in groups:
            continue
        args = _split(values, groups, opening + 1, groups[opening], ",")
        position = 1 if value == "AzureOpenAIClient" else 2
        if index >= 2 and values[index - 2].endswith("Extensions"):
            position += 1
        for arg_index, (start, end) in enumerate(args):
            named = values[start + 1:min(start + 2, end)] == [":"]
            if named and values[start] in {"apiKey", "credential", "credentials"}:
                report_key(_literal_key(tokens, values, groups, start + 2, end, bindings), value)
            elif not named and arg_index == position:
                report_key(_literal_key(tokens, values, groups, start, end, bindings), value)

    return sorted(findings, key=lambda item: (item["line"], item["column"], item["rule"]))
