"""Find missing explicit execution limits in Python agent framework code."""

import ast
from collections import ChainMap


_GRAPH_TYPES = {"StateGraph", "Graph", "MessageGraph"}
_GRAPH_BUILDER = "<langgraph builder>"
_CREW_LIMITS = ("max_iter", "max_rpm")
_AUTO_REPLY_LIMIT = "max_consecutive_auto_reply"
_AUTO_REPLY_POSITION = {"AssistantAgent": 4, "ConversableAgent": 3, "UserProxyAgent": 2}
_SNIPPET_NAMES = {
    "langgraph": "langgraph",
    "crewai": "crewai",
    "autogen": "autogen",
    **{name: f"langgraph.graph.{name}" for name in _GRAPH_TYPES},
    **{name: f"autogen.{name}" for name in _AUTO_REPLY_POSITION},
    "Agent": "crewai.Agent",
    "graph": _GRAPH_BUILDER,
    "workflow": _GRAPH_BUILDER,
    "builder": _GRAPH_BUILDER,
}


def _mapping_items(node: ast.expr | None) -> dict[str, ast.expr]:
    """Recover string keys from a literal mapping, including literal unpackings."""
    items: dict[str, ast.expr] = {}
    if isinstance(node, ast.Dict):
        for key, value in zip(node.keys, node.values):
            if key is None:
                items.update(_mapping_items(value))
            elif isinstance(key, ast.Constant) and isinstance(key.value, str):
                items[key.value] = value
    return items


def _keywords(call: ast.Call) -> dict[str, ast.expr]:
    items: dict[str, ast.expr] = {}
    for keyword in call.keywords:
        if keyword.arg is None:
            items.update(_mapping_items(keyword.value))
        else:
            items[keyword.arg] = keyword.value
    return items


def _positional(call: ast.Call, index: int) -> ast.expr | None:
    for position, argument in enumerate(call.args):
        if isinstance(argument, ast.Starred):
            break
        if position == index:
            return argument
    return None


def _is_explicit(value: ast.expr | None) -> bool:
    return value is not None and not (isinstance(value, ast.Constant) and value.value is None)


class _Scanner(ast.NodeVisitor):
    def __init__(self, filename: str) -> None:
        self.filename = filename
        self.findings: list[dict] = []
        self.bindings: ChainMap[str, str] = ChainMap({}, _SNIPPET_NAMES)
        self.configured_compiles: set[ast.Call] = set()

    def _resolve(self, node: ast.expr | None) -> str:
        if isinstance(node, ast.Name):
            return self.bindings.get(node.id, "")
        if isinstance(node, ast.Attribute):
            base = self._resolve(node.value)
            return f"{base}.{node.attr}" if base else ""
        if isinstance(node, ast.Call):
            module, _, name = self._resolve(node.func).rpartition(".")
            if module.split(".")[0] == "langgraph" and name in _GRAPH_TYPES:
                return _GRAPH_BUILDER
        return ""

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".")[0]
            self.bindings[alias.asname or root] = alias.name if alias.asname else root

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = "." * node.level + (node.module or "")
        for alias in node.names:
            if alias.name != "*":
                self.bindings[alias.asname or alias.name] = f"{module}.{alias.name}"

    def visit_Assign(self, node: ast.Assign) -> None:
        self.generic_visit(node)
        value = self._resolve(node.value)
        for target in node.targets:
            if isinstance(target, ast.Name):
                self.bindings[target.id] = value

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.generic_visit(node)
        if node.value is not None and isinstance(node.target, ast.Name):
            self.bindings[node.target.id] = self._resolve(node.value)

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for decorator in node.decorator_list:
            self.visit(decorator)
        self.visit(node.args)
        if node.returns is not None:
            self.visit(node.returns)

        parameters = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
        parameters += [arg for arg in (node.args.vararg, node.args.kwarg) if arg is not None]
        outer = self.bindings
        self.bindings = outer.new_child({arg.arg: "" for arg in parameters})
        for statement in node.body:
            self.visit(statement)
        self.bindings = outer
        self.bindings[node.name] = ""

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for expression in (*node.decorator_list, *node.bases, *node.keywords):
            self.visit(expression)
        outer = self.bindings
        self.bindings = outer.new_child()
        for statement in node.body:
            self.visit(statement)
        self.bindings = outer
        self.bindings[node.name] = ""

    def _mark_configured_compile(self, call: ast.Call, keywords: dict[str, ast.expr]) -> None:
        method = call.func
        if not isinstance(method, ast.Attribute) or not isinstance(method.value, ast.Call):
            return
        if method.attr == "with_config":
            if _is_explicit(keywords.get("recursion_limit")):
                self.configured_compiles.add(method.value)
            config_index = 0
        elif method.attr in {"invoke", "ainvoke", "stream", "astream", "batch", "abatch"}:
            config_index = 1
        else:
            return
        config = keywords.get("config", _positional(call, config_index))
        if _is_explicit(_mapping_items(config).get("recursion_limit")):
            self.configured_compiles.add(method.value)

    def visit_Call(self, node: ast.Call) -> None:
        keywords = _keywords(node)
        self._mark_configured_compile(node, keywords)
        module, _, name = self._resolve(node.func).rpartition(".")
        root = module.split(".")[0]
        if module == _GRAPH_BUILDER and name == "compile":
            config = _mapping_items(keywords.get("config"))
            if (
                node not in self.configured_compiles
                and not _is_explicit(keywords.get("recursion_limit"))
                and not _is_explicit(config.get("recursion_limit"))
            ):
                self._report(
                    node, "LangGraph", "compile", ("recursion_limit",),
                    "Set recursion_limit in the compiled graph's runtime config "
                    "using with_config or at invocation.",
                )
        elif root == "crewai" and name == "Agent":
            missing = tuple(limit for limit in _CREW_LIMITS if not _is_explicit(keywords.get(limit)))
            if missing:
                self._report(node, "CrewAI", name, missing, f"Set {', '.join(missing)} on the Agent.")
        elif root in {"autogen", "pyautogen", "ag2"} and name in _AUTO_REPLY_POSITION:
            limit = keywords.get(_AUTO_REPLY_LIMIT, _positional(node, _AUTO_REPLY_POSITION[name]))
            if not _is_explicit(limit):
                self._report(
                    node, "AutoGen", name, (_AUTO_REPLY_LIMIT,),
                    f"Set {_AUTO_REPLY_LIMIT} on the {name}.",
                )
        self.generic_visit(node)

    def _report(
        self, node: ast.Call, framework: str, call: str, missing: tuple[str, ...], fix: str,
    ) -> None:
        self.findings.append({
            "rule": "A114",
            "severity": "MEDIUM",
            "file": self.filename,
            "line": node.lineno,
            "end_line": node.end_lineno,
            "column": node.col_offset + 1,
            "framework": framework,
            "missing_parameters": list(missing),
            "message": f"{framework} {call}() is missing an explicit limit for {', '.join(missing)}.",
            "suggested_fix": fix,
        })


def scan_agent_framework_code(source: str, filename: str = "graph.py") -> list[dict]:
    """Return findings in source order for limits visible at each call site."""
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError:
        return []

    scanner = _Scanner(filename)
    scanner.visit(tree)
    return sorted(scanner.findings, key=lambda finding: (finding["line"], finding["column"]))
