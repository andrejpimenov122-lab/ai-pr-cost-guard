"""Prompt template unescaped injection linter (A115).

Statically inspects Python source using ``ast`` (stdlib only) to flag raw
f-string interpolation of untrusted inputs (``user_input``, ``untrusted_*``,
and common aliases) directly inside system-role prompts without delimiter
spotlighting or explicit escaping/encoding.

Rule emitted:
- ``PROMPT-001``: Unescaped / unspotlighted interpolation of untrusted input
  inside a system-role prompt template.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import re

__all__ = ["lint_prompt_templates"]

_SYSTEM_ROLES = frozenset({"system", "developer"})

_SYSTEM_KWARGS = frozenset(
    {
        "system",
        "system_prompt",
        "system_message",
        "system_msg",
        "system_instruction",
        "system_instructions",
        "developer_prompt",
        "developer_message",
    }
)

_SYSTEM_CALL_NAMES = frozenset(
    {
        "SystemMessage",
        "SystemMessagePromptTemplate",
        "SystemPrompt",
        "DeveloperMessage",
    }
)

_SYSTEM_VAR_RE = re.compile(
    r"^(?:sys|system|developer)_"
    r"(?:prompt|msg|message|instruction|instructions|template|role(?:_prompt)?)"
    r"(?:_[a-z0-9_]+)?$",
    re.IGNORECASE,
)

_SYSTEM_FUNC_RE = re.compile(
    r"(?:^|_)(?:sys|system|developer)_"
    r"(?:prompt|msg|message|instruction|instructions|template)(?:$|_)",
    re.IGNORECASE,
)

_UNTRUSTED_EXACT = frozenset(
    {
        "user_input",
        "untrusted",
        "user_prompt",
        "user_query",
        "user_message",
        "user_msg",
        "user_text",
        "user_content",
        "user_data",
        "raw_user_input",
        "raw_input",
        "external_input",
        "external_data",
    }
)

_UNTRUSTED_PREFIXES = ("untrusted_", "user_input_")

_SAFE_WRAPPER_NAMES = frozenset(
    {
        "spotlight",
        "datamark",
        "delimit",
        "fence",
        "fence_untrusted",
        "wrap_untrusted",
        "wrap_user_input",
        "isolate",
        "isolate_untrusted",
        "quote_untrusted",
        "escape",
        "html_escape",
        "xml_escape",
        "escape_xml",
        "escape_html",
        "escape_prompt",
        "escape_delimiters",
        "escape_input",
        "sanitize",
        "sanitize_prompt",
        "sanitize_input",
        "sanitize_user_input",
        "redact",
        "b64encode",
        "urlsafe_b64encode",
        "base64_encode",
        "encode_base64",
    }
)

_SAFE_WRAPPER_SUBSTRINGS = (
    "spotlight",
    "datamark",
    "delimit",
    "escape_",
    "_escape",
    "sanitize_",
    "_sanitize",
    "wrap_untrusted",
    "fence_untrusted",
)

_HTML_VOID_TAGS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)

_TAG_RE = re.compile(
    r"<(?P<close>/)?(?P<name>[A-Za-z][A-Za-z0-9_.:-]*)(?:\s[^<>]*?)?(?P<self>/)?>"
)
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|\n<>]{1,64}\|>")
_BEGIN_MARKER_RE = re.compile(
    r"(?:---+|===+|###+|\[|<)?\s*(?:BEGIN|START)(?:[_\s-]+(?:OF[_\s-]+)?"
    r"[A-Z0-9_ -]{1,40})?\s*(?:---+|===+|###+|\]|>)?",
    re.IGNORECASE,
)
_END_MARKER_RE = re.compile(
    r"(?:---+|===+|###+|\[|<)?\s*END(?:[_\s-]+(?:OF[_\s-]+)?"
    r"[A-Z0-9_ -]{1,40})?\s*(?:---+|===+|###+|\]|>)?",
    re.IGNORECASE,
)
_FENCE_LINE_RE = re.compile(r"(?m)^[ \t]*(?:---+|===+|~~~+)[ \t]*$")


@dataclass(frozen=True)
class _UntrustedMatch:
    variable: str
    expression: str


def _is_untrusted_name(name: str) -> bool:
    lowered = name.lower()
    if lowered in _UNTRUSTED_EXACT:
        return True
    return lowered.startswith(_UNTRUSTED_PREFIXES)


def _is_safe_call(call: ast.Call) -> bool:
    func = call.func
    if isinstance(func, ast.Name):
        name = func.id.lower()
        if name in _SAFE_WRAPPER_NAMES:
            return True
        return any(sub in name for sub in _SAFE_WRAPPER_SUBSTRINGS)
    if isinstance(func, ast.Attribute):
        attr = func.attr.lower()
        if attr in _SAFE_WRAPPER_NAMES:
            return True
        if any(sub in attr for sub in _SAFE_WRAPPER_SUBSTRINGS):
            return True
        if attr == "dumps" and isinstance(func.value, ast.Name) and func.value.id.lower() in {"json", "orjson", "ujson"}:
            return True
    return False


def _expr_source(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return "<expression>"


def _find_untrusted_in_expr(
    node: ast.AST,
    tainted_vars: dict[str, str],
) -> _UntrustedMatch | None:
    """Return the first raw untrusted source referenced by *node*, or None."""
    if isinstance(node, ast.FormattedValue):
        return _find_untrusted_in_expr(node.value, tainted_vars)

    if isinstance(node, ast.Call):
        if _is_safe_call(node):
            return None
        if isinstance(node.func, ast.Attribute):
            recv = _find_untrusted_in_expr(node.func.value, tainted_vars)
            if recv is not None:
                return _UntrustedMatch(recv.variable, _expr_source(node))
        for arg in node.args:
            found = _find_untrusted_in_expr(arg, tainted_vars)
            if found is not None:
                return _UntrustedMatch(found.variable, _expr_source(node))
        for kw in node.keywords:
            found = _find_untrusted_in_expr(kw.value, tainted_vars)
            if found is not None:
                return _UntrustedMatch(found.variable, _expr_source(node))
        return None

    if isinstance(node, ast.Name):
        if _is_untrusted_name(node.id):
            return _UntrustedMatch(node.id, node.id)
        if node.id in tainted_vars:
            return _UntrustedMatch(tainted_vars[node.id], node.id)
        return None

    if isinstance(node, ast.Attribute):
        if _is_untrusted_name(node.attr):
            return _UntrustedMatch(node.attr, _expr_source(node))
        found = _find_untrusted_in_expr(node.value, tainted_vars)
        if found is not None:
            return _UntrustedMatch(found.variable, _expr_source(node))
        return None

    if isinstance(node, ast.Subscript):
        if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            if _is_untrusted_name(node.slice.value):
                return _UntrustedMatch(node.slice.value, _expr_source(node))
        found = _find_untrusted_in_expr(node.value, tainted_vars)
        if found is not None:
            return _UntrustedMatch(found.variable, _expr_source(node))
        return None

    if isinstance(node, ast.JoinedStr):
        # Nested f-string: only tainted if it has an unspotlighted untrusted interpolation.
        nested = _find_unspotlighted_interpolations(node, tainted_vars)
        if nested:
            _, match = nested[0]
            return match
        return None

    if isinstance(node, ast.BinOp):
        for child in (node.left, node.right):
            found = _find_untrusted_in_expr(child, tainted_vars)
            if found is not None:
                return _UntrustedMatch(found.variable, _expr_source(node))
        return None

    if isinstance(node, ast.IfExp):
        for child in (node.body, node.orelse):
            found = _find_untrusted_in_expr(child, tainted_vars)
            if found is not None:
                return _UntrustedMatch(found.variable, _expr_source(node))
        return None

    if isinstance(node, ast.BoolOp):
        for child in node.values:
            found = _find_untrusted_in_expr(child, tainted_vars)
            if found is not None:
                return _UntrustedMatch(found.variable, _expr_source(node))
        return None

    if isinstance(node, ast.UnaryOp):
        return _find_untrusted_in_expr(node.operand, tainted_vars)

    return None


def _flatten_template_parts(node: ast.AST) -> list[str | ast.FormattedValue]:
    """Flatten JoinedStr and string-addition BinOp trees into ordered parts."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.JoinedStr):
        parts: list[str | ast.FormattedValue] = []
        for item in node.values:
            if isinstance(item, ast.Constant) and isinstance(item.value, str):
                parts.append(item.value)
            elif isinstance(item, ast.FormattedValue):
                parts.append(item)
        return parts
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _flatten_template_parts(node.left) + _flatten_template_parts(node.right)
    return []


def _has_unclosed_xml_tag_wrapping(before: str, after: str) -> bool:
    """Return True if an XML-style tag opened in *before* is closed in *after*."""
    stack: list[str] = []
    for match in _TAG_RE.finditer(before):
        tag = match.group("name").lower()
        is_close = bool(match.group("close"))
        is_self = bool(match.group("self"))
        if is_self or tag in _HTML_VOID_TAGS:
            continue
        if is_close:
            for idx in range(len(stack) - 1, -1, -1):
                if stack[idx] == tag:
                    del stack[idx:]
                    break
        else:
            stack.append(tag)

    if not stack:
        return False

    after_closes = {
        match.group("name").lower()
        for match in _TAG_RE.finditer(after)
        if match.group("close")
    }
    return any(tag in after_closes for tag in stack)


def _has_balanced_pair_wrapping(before: str, after: str, opener: str, closer: str) -> bool:
    if opener == closer:
        return (before.count(opener) % 2 == 1) and (closer in after)
    depth = before.count(opener) - before.count(closer)
    return depth > 0 and (closer in after)


def _has_begin_end_wrapping(before: str, after: str) -> bool:
    begins = list(_BEGIN_MARKER_RE.finditer(before))
    if not begins:
        return False
    last_begin_end = begins[-1].end()
    # Ensure no END marker already closed this BEGIN block before the interpolation.
    if _END_MARKER_RE.search(before[last_begin_end:]):
        return False
    return bool(_END_MARKER_RE.search(after))


def _is_spotlighted(before: str, after: str) -> bool:
    """Check whether *before* and *after* enclose the interpolation with spotlighting delimiters."""
    if _has_unclosed_xml_tag_wrapping(before, after):
        return True

    # Fenced code blocks / triple delimiters.
    if _has_balanced_pair_wrapping(before, after, "```", "```"):
        return True
    if _has_balanced_pair_wrapping(before, after, '"""', '"""'):
        return True
    if _has_balanced_pair_wrapping(before, after, "'''", "'''"):
        return True
    if _has_balanced_pair_wrapping(before, after, "<<<", ">>>"):
        return True
    if _has_balanced_pair_wrapping(before, after, "[[[", "]]]"):
        return True
    if _has_balanced_pair_wrapping(before, after, "{{{", "}}}"):
        return True

    # Special model control tokens like <|user_input|> ... <|/user_input|>.
    before_specials = _SPECIAL_TOKEN_RE.findall(before)
    if len(before_specials) % 2 == 1 and _SPECIAL_TOKEN_RE.search(after):
        return True

    # Explicit BEGIN / END boundary markers.
    if _has_begin_end_wrapping(before, after):
        return True

    # Standalone horizontal fence lines (---, ===, ~~~).
    if len(_FENCE_LINE_RE.findall(before)) % 2 == 1 and _FENCE_LINE_RE.search(after):
        return True

    return False


def _find_unspotlighted_interpolations(
    node: ast.AST,
    tainted_vars: dict[str, str],
) -> list[tuple[ast.FormattedValue, _UntrustedMatch]]:
    """Return unspotlighted untrusted FormattedValues within *node*."""
    parts = _flatten_template_parts(node)
    if not any(isinstance(p, ast.FormattedValue) for p in parts):
        return []

    # Build a flat string with unique sentinels for each FormattedValue so
    # multi-variable spotlighted blocks (e.g. <data>{a} {b}</data>) work cleanly.
    rendered_segments: list[str] = []
    fv_positions: list[tuple[int, int, ast.FormattedValue]] = []
    cursor = 0
    for idx, part in enumerate(parts):
        if isinstance(part, str):
            rendered_segments.append(part)
            cursor += len(part)
        else:
            sentinel = f"\x00FV_{idx}\x00"
            rendered_segments.append(sentinel)
            fv_positions.append((cursor, cursor + len(sentinel), part))
            cursor += len(sentinel)

    full_text = "".join(rendered_segments)
    flagged: list[tuple[ast.FormattedValue, _UntrustedMatch]] = []
    for start, end, fv in fv_positions:
        match = _find_untrusted_in_expr(fv.value, tainted_vars)
        if match is None:
            continue
        before = full_text[:start]
        after = full_text[end:]
        if not _is_spotlighted(before, after):
            flagged.append((fv, match))
    return flagged


def _const_str(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _is_system_role_value(node: ast.AST | None) -> bool:
    val = _const_str(node)
    return val is not None and val.strip().lower() in _SYSTEM_ROLES


def _call_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return ""


def _call_base_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
        return call.func.value.id
    return ""


class _PromptTemplateVisitor(ast.NodeVisitor):
    """Scoped AST walker detecting unspotlighted system-prompt f-strings."""

    def __init__(self, filename: str) -> None:
        self.filename = filename
        self.findings: list[dict] = []
        self._seen: set[tuple[int, int, str]] = set()
        # Scope stacks: variable -> latest assigned expression, variable -> taint source name
        self._expr_scopes: list[dict[str, ast.AST]] = [{}]
        self._taint_scopes: list[dict[str, str]] = [{}]
        self._in_system_func: list[bool] = [False]

    def _lookup_expr(self, name: str) -> ast.AST | None:
        for scope in reversed(self._expr_scopes):
            if name in scope:
                return scope[name]
        return None

    def _current_taints(self) -> dict[str, str]:
        merged: dict[str, str] = {}
        for scope in self._taint_scopes:
            merged.update(scope)
        return merged

    def _record_assignment(self, target: ast.AST, value: ast.AST | None) -> None:
        if value is None or not isinstance(target, ast.Name):
            return
        name = target.id
        self._expr_scopes[-1][name] = value

        taints = self._current_taints()
        match = _find_untrusted_in_expr(value, taints)
        if match is not None:
            self._taint_scopes[-1][name] = match.variable
        else:
            self._taint_scopes[-1].pop(name, None)

        if _SYSTEM_VAR_RE.match(name):
            self._inspect_system_prompt_expr(value, context="system_prompt_variable")

    def _emit_finding(
        self,
        fv: ast.FormattedValue,
        match: _UntrustedMatch,
        context: str,
    ) -> None:
        line = getattr(fv, "lineno", 1)
        end_line = getattr(fv, "end_lineno", line)
        col = getattr(fv, "col_offset", 0) + 1
        key = (line, col, match.variable)
        if key in self._seen:
            return
        self._seen.add(key)

        self.findings.append(
            {
                "rule": "PROMPT-001",
                "severity": "HIGH",
                "confidence": "high",
                "file": self.filename,
                "line": line,
                "end_line": end_line,
                "column": col,
                "variable": match.variable,
                "expression": match.expression,
                "context": context,
                "message": (
                    f"Raw f-string interpolation of untrusted input `{match.expression}` "
                    f"(source `{match.variable}`) directly inside a system-role prompt "
                    f"({context}) without delimiter spotlighting."
                ),
                "suggested_fix": (
                    "Separate untrusted input into a dedicated `user` role message, or apply "
                    "delimiter spotlighting (e.g., `<user_input>{...}</user_input>` or fenced "
                    "delimiters with escaping/encoding) and instruct the model to treat delimited "
                    "content strictly as data."
                ),
            }
        )

    def _inspect_system_prompt_expr(
        self,
        expr: ast.AST,
        context: str,
        _visited_vars: frozenset[str] = frozenset(),
    ) -> None:
        taints = self._current_taints()

        if isinstance(expr, (ast.JoinedStr, ast.BinOp)):
            for fv, match in _find_unspotlighted_interpolations(expr, taints):
                self._emit_finding(fv, match, context)
            return

        if isinstance(expr, ast.Name) and expr.id not in _visited_vars:
            resolved = self._lookup_expr(expr.id)
            if resolved is not None:
                self._inspect_system_prompt_expr(
                    resolved,
                    context=context,
                    _visited_vars=_visited_vars | {expr.id},
                )
            return

        # Content block lists: [{"type": "text", "text": f"..."}] or [f"..."]
        if isinstance(expr, (ast.List, ast.Tuple)):
            for elt in expr.elts:
                self._inspect_system_prompt_expr(elt, context=context, _visited_vars=_visited_vars)
            return

        if isinstance(expr, ast.Dict):
            for k, v in zip(expr.keys, expr.values):
                if v is not None and _const_str(k) in {"text", "content", "prompt", "value"}:
                    self._inspect_system_prompt_expr(v, context=context, _visited_vars=_visited_vars)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._expr_scopes.append({})
        self._taint_scopes.append({})
        self._in_system_func.append(bool(_SYSTEM_FUNC_RE.search(node.name)))
        try:
            self.generic_visit(node)
        finally:
            self._expr_scopes.pop()
            self._taint_scopes.pop()
            self._in_system_func.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._expr_scopes.append({})
        self._taint_scopes.append({})
        self._in_system_func.append(False)
        try:
            self.generic_visit(node)
        finally:
            self._expr_scopes.pop()
            self._taint_scopes.pop()
            self._in_system_func.pop()

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        for target in node.targets:
            self._record_assignment(target, node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self.visit(node.value)
        self._record_assignment(node.target, node.value)

    def visit_Return(self, node: ast.Return) -> None:
        if node.value is not None:
            if self._in_system_func[-1]:
                self._inspect_system_prompt_expr(node.value, context="system_prompt_function")
            self.visit(node.value)

    def visit_Dict(self, node: ast.Dict) -> None:
        role_val: ast.AST | None = None
        content_vals: list[ast.AST] = []
        for k, v in zip(node.keys, node.values):
            if v is None:
                continue
            key_str = _const_str(k)
            if key_str == "role":
                role_val = v
            elif key_str in {"content", "parts", "text", "message"}:
                content_vals.append(v)

        if _is_system_role_value(role_val):
            for content_expr in content_vals:
                self._inspect_system_prompt_expr(content_expr, context="system_role_dict")

        self.generic_visit(node)

    def visit_Tuple(self, node: ast.Tuple) -> None:
        if len(node.elts) == 2 and _is_system_role_value(node.elts[0]):
            self._inspect_system_prompt_expr(node.elts[1], context="system_role_tuple")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        callee = _call_name(node)
        base = _call_base_name(node)
        kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}

        # 1. Explicit system-prompt keyword arguments on any SDK call.
        for kw_name, kw_val in kw_map.items():
            if kw_name.lower() in _SYSTEM_KWARGS:
                self._inspect_system_prompt_expr(kw_val, context="system_kwarg")

        # 2. dict(role="system", content=...) or ChatMessage(role="system", content=...)
        if "role" in kw_map and _is_system_role_value(kw_map["role"]):
            for content_key in ("content", "text", "prompt", "message"):
                if content_key in kw_map:
                    self._inspect_system_prompt_expr(kw_map[content_key], context="system_role_call")

        # 3. SystemMessage(...) / SystemMessagePromptTemplate.from_template(...)
        is_system_ctor = callee in _SYSTEM_CALL_NAMES or (
            base in _SYSTEM_CALL_NAMES and callee in {"from_template", "from_messages"}
        )
        if is_system_ctor:
            if node.args:
                self._inspect_system_prompt_expr(node.args[0], context="system_message_call")
            for content_key in ("content", "template", "text", "prompt"):
                if content_key in kw_map:
                    self._inspect_system_prompt_expr(kw_map[content_key], context="system_message_call")

        self.generic_visit(node)


def lint_prompt_templates(source: str, filename: str = "prompts.py") -> list[dict]:
    """Lint Python source for unescaped/unspotlighted f-string interpolation of
    ``user_input`` or ``untrusted_*`` inside system-role prompt templates.

    Returns a sorted list of finding dicts (rule ``PROMPT-001``). Returns an
    empty list on empty input or unparseable Python syntax.
    """
    if not isinstance(source, str) or not source.strip():
        return []

    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError:
        return []

    visitor = _PromptTemplateVisitor(filename=filename)
    visitor.visit(tree)
    visitor.findings.sort(key=lambda item: (item["line"], item["column"], item["variable"]))
    return visitor.findings
