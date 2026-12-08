"""Static checks for prompt size, retrieval depth, and message history growth."""

import ast
import re


_PROMPT_NAME = re.compile(r"(?:^|_)(?:prompts?|instructions?|system_message)(?:_|$)")
_HISTORY_NAME = re.compile(r"(?:^|_)(?:messages|history|chat_memory)(?:_|$)")
_CAMEL_CASE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_PROMPT_LIMIT = 2000
_TOP_K_LIMIT = 20


def _name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript):
        return _key(node.slice)
    return ""


def _key(node: ast.AST | None) -> str:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else ""


def _normalized(name: str) -> str:
    return _CAMEL_CASE.sub("_", name).lower()


def _integer(node: ast.AST | None) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _integer(node.operand)
        if value is not None:
            return -value if isinstance(node.op, ast.USub) else value
    return None


def _literal_chars(node: ast.AST) -> int:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return len(node.value)
    if isinstance(node, ast.JoinedStr):
        return sum(_literal_chars(part) for part in node.values)
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Add):
            return _literal_chars(node.left) + _literal_chars(node.right)
        if isinstance(node.op, ast.Mult):
            for literal, count in ((node.left, node.right), (node.right, node.left)):
                repeats = _integer(count)
                if repeats is not None:
                    # Only the threshold matters. Avoid expanding repeated strings.
                    return min(max(repeats, 0), _PROMPT_LIMIT + 1) * _literal_chars(literal)
    return 0


def _same_expression(left: ast.AST, right: ast.AST) -> bool:
    return ast.unparse(left) == ast.unparse(right)


def _assigned_values(node: ast.AST) -> list[tuple[ast.AST, ast.expr]]:
    if isinstance(node, ast.Assign):
        return [(target, node.value) for target in node.targets]
    if isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
        return [(node.target, node.value)]
    return []


def _is_bounded_slice(node: ast.AST) -> bool:
    if not isinstance(node, ast.Slice) or node.step is not None:
        return False
    lower = _integer(node.lower)
    upper = _integer(node.upper)
    if node.lower is None:
        return upper is not None and upper >= 0
    return node.upper is None and lower is not None and lower < 0


def _caps_history(statement: ast.stmt, receiver: ast.expr) -> bool:
    if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
        method = statement.value.func
        if isinstance(method, ast.Attribute) and method.attr == "clear":
            return _same_expression(method.value, receiver)
    if isinstance(statement, ast.Delete):
        for target in statement.targets:
            if isinstance(target, ast.Subscript) and _same_expression(target.value, receiver):
                section = target.slice
                if isinstance(section, ast.Slice) and section.lower is None and section.step is None:
                    upper = _integer(section.upper)
                    if section.upper is None or (upper is not None and upper < 0):
                        return True
    for target, value in _assigned_values(statement):
        if not _same_expression(target, receiver):
            continue
        if isinstance(value, ast.List):
            return True
        if isinstance(value, ast.Subscript) and _same_expression(value.value, receiver):
            return _is_bounded_slice(value.slice)
    return False


def _bounded_deque(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call) or _name(node.func) != "deque":
        return False
    maxlen = node.args[1] if len(node.args) == 2 else None
    for keyword in node.keywords:
        if keyword.arg == "maxlen":
            maxlen = keyword.value
    limit = _integer(maxlen)
    return limit is not None and limit >= 0


def _length_cap(test: ast.AST, receiver: ast.expr) -> bool:
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return any(_length_cap(part, receiver) for part in test.values)
    if not isinstance(test, ast.Compare) or len(test.ops) != 1:
        return False
    left, right = test.left, test.comparators[0]
    if isinstance(test.ops[0], (ast.Gt, ast.GtE)):
        left, right = right, left
    elif not isinstance(test.ops[0], (ast.Lt, ast.LtE)):
        return False
    return (
        _integer(right) is not None
        and isinstance(left, ast.Call)
        and isinstance(left.func, ast.Name)
        and left.func.id == "len"
        and len(left.args) == 1
        and _same_expression(left.args[0], receiver)
    )


class _Scanner(ast.NodeVisitor):
    def __init__(self, tree: ast.AST, filename: str) -> None:
        self.filename = filename
        self.findings: dict[tuple[int, str], dict] = {}
        self.parents = {
            child: node
            for node in ast.walk(tree)
            for child in ast.iter_child_nodes(node)
        }

    def _report(self, rule: str, node: ast.AST, message: str) -> None:
        line = node.lineno
        self.findings.setdefault(
            (line, rule),
            {
                "rule": rule,
                "severity": "MEDIUM",
                "file": self.filename,
                "line": line,
                "message": message,
            },
        )

    def _check_value(self, name: str, value: ast.expr, *, field: bool = False) -> None:
        name = _normalized(name)
        if _PROMPT_NAME.search(name) or (field and name in {"content", "template"}):
            if _literal_chars(value) > _PROMPT_LIMIT:
                self._report(
                    "BLOAT-001", value, f"Hardcoded prompt exceeds {_PROMPT_LIMIT} characters."
                )
        if name == "top_k":
            count = _integer(value)
            if count is not None and count > _TOP_K_LIMIT:
                self._report(
                    "BLOAT-002", value, f"RAG top_k exceeds {_TOP_K_LIMIT}."
                )

    def generic_visit(self, node: ast.AST) -> None:
        for target, value in _assigned_values(node):
            self._check_value(_name(target), value)
        super().generic_visit(node)

    def visit_keyword(self, node: ast.keyword) -> None:
        if node.arg is not None:
            self._check_value(node.arg, node.value, field=True)
        self.generic_visit(node)

    def visit_Dict(self, node: ast.Dict) -> None:
        for key, value in zip(node.keys, node.values):
            self._check_value(_key(key), value, field=True)
        self.generic_visit(node)

    def visit_arguments(self, node: ast.arguments) -> None:
        positional = node.posonlyargs + node.args
        for arg, default in zip(reversed(positional), reversed(node.defaults)):
            self._check_value(arg.arg, default)
        for arg, default in zip(node.kwonlyargs, node.kw_defaults):
            if default is not None:
                self._check_value(arg.arg, default)
        self.generic_visit(node)

    def _inside_unbounded_loop(self, node: ast.Call, receiver: ast.expr) -> bool:
        child: ast.AST = node
        while child in self.parents:
            parent = self.parents[child]
            if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                break
            if isinstance(parent, (ast.If, ast.While)) and child in parent.body:
                if _length_cap(parent.test, receiver):
                    return False
            if isinstance(parent, (ast.For, ast.AsyncFor, ast.While)) and child in parent.body:
                index = parent.body.index(child)
                if any(_caps_history(stmt, receiver) for stmt in parent.body[:index]):
                    return False
                for stmt in parent.body[index:]:
                    if stmt is not child and _caps_history(stmt, receiver):
                        return False
                    # An early continue can bypass a trailing trim.
                    if any(isinstance(part, ast.Continue) for part in ast.walk(stmt)):
                        break
                return not self._has_bounded_deque(parent, receiver)
            child = parent
        return False

    def _has_bounded_deque(self, loop: ast.stmt, receiver: ast.expr) -> bool:
        container = self.parents.get(loop)
        if container is None:
            return False
        for _, siblings in ast.iter_fields(container):
            if isinstance(siblings, list) and loop in siblings:
                for stmt in reversed(siblings[:siblings.index(loop)]):
                    for target, value in _assigned_values(stmt):
                        if _same_expression(target, receiver):
                            return _bounded_deque(value)
        return False

    def visit_Call(self, node: ast.Call) -> None:
        if _PROMPT_NAME.search(_normalized(_name(node.func))):
            for arg in node.args:
                self._check_value("prompt", arg)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "append":
            receiver = node.func.value
            if _HISTORY_NAME.search(_normalized(_name(receiver))):
                if self._inside_unbounded_loop(node, receiver):
                    self._report(
                        "BLOAT-003", node, "Message history is appended inside a loop without a size bound."
                    )
        self.generic_visit(node)


def scan_prompt_bloat(source_code: str, filename: str = "<memory>") -> list[dict]:
    """Return findings ordered by line and rule for syntactically valid Python."""
    try:
        tree = ast.parse(source_code, filename=filename)
    except SyntaxError:
        return []
    scanner = _Scanner(tree, filename)
    scanner.visit(tree)
    return [scanner.findings[key] for key in sorted(scanner.findings)]
