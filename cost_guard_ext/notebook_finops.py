"""Static FinOps checks for Python cells and saved notebook outputs."""

import ast
import json
import re
from collections.abc import Iterator


_INLINE_OUTPUT_LIMIT = 1024 * 1024
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_PYTHON_CELL_MAGICS = {"capture", "debug", "prun", "pypy", "python", "python3", "time", "timeit"}
_LLM_ENDPOINTS = {
    ("chat", "completions", "create"),
    ("chat", "completions", "parse"),
    ("chat", "completions", "stream"),
    ("completions", "create"),
    ("messages", "create"),
    ("messages", "stream"),
    ("responses", "create"),
    ("responses", "parse"),
    ("responses", "stream"),
}
_GENERATION_METHODS = {
    "acompletion", "acreate", "agenerate_content", "chat", "chat_stream", "complete", "completion", "create",
    "generate", "generate_content", "generate_content_async", "generate_content_stream",
    "invoke", "ainvoke", "predict", "apredict", "stream", "astream", "converse",
    "converse_stream", "invoke_model", "invoke_model_with_response_stream",
}
_LLM_RECEIVER = re.compile(
    r"(?:^|[._])(?:llm|openai|anthropic|gemini|genai|cohere|bedrock|ollama|mistral|groq|litellm)(?:$|[._])"
)
_LLM_FUNCTIONS = {
    "llm", "call_llm", "query_llm", "generate_content", "generate_content_async", "generate_content_stream",
}
_BATCH_NAME = re.compile(
    r"(?:^|_)(?:batch(?:es)?|texts|sentences|documents|docs|inputs|items|chunks|records)(?:_|$)"
)
_CACHE_NAME = re.compile(r"(?:^|[._])(?:cache|memo)(?:$|[._])")


def _parse_cell(source: str) -> ast.Module:
    try:
        return ast.parse(source)
    except SyntaxError:
        # Preserve notebook line numbers when removing IPython commands.
        lines = source.splitlines(keepends=True)
        for index, line in enumerate(lines):
            command = line.lstrip()
            if command.startswith("%%"):
                magic = command[2:].split(maxsplit=1)
                if not magic or magic[0] not in _PYTHON_CELL_MAGICS:
                    raise
                lines[index] = "\n"
            elif command.startswith(("%", "!", "?")):
                indent = line[: len(line) - len(command)]
                lines[index] = indent + "pass\n"
        return ast.parse("".join(lines))


def _path(node: ast.AST) -> tuple[str, ...]:
    if isinstance(node, ast.Name):
        return (node.id,)
    if isinstance(node, ast.Attribute):
        return _path(node.value) + (node.attr,)
    if isinstance(node, ast.Call):
        return _path(node.func)
    return ()


def _looks_batched(node: ast.expr) -> bool:
    if isinstance(node, (ast.List, ast.Tuple, ast.Set, ast.ListComp, ast.SetComp, ast.GeneratorExp)):
        return True
    if isinstance(node, ast.Subscript):
        return isinstance(node.slice, ast.Slice)
    if isinstance(node, ast.Call):
        return _path(node.func) in {("list",), ("tuple",), ("set",)}
    return bool(_BATCH_NAME.search("_".join(_path(node)).lower()))


def _is_embedding_call(path: tuple[str, ...]) -> bool:
    return (
        path[-1] in {
            "embed", "embedding", "embeddings", "embed_texts", "embed_batch", "embed_documents",
            "aembed_documents", "embed_query", "aembed_query", "embed_content", "embed_content_async",
            "batch_embed_contents", "create_embedding", "create_embeddings",
        }
        or (path[-1] in {"create", "acreate"} and path[-2:-1] in {("embedding",), ("embeddings",)})
        or (path[-1] == "encode" and any(part in {"sentencetransformer", "sentence_transformers"} for part in path))
    )


def _is_batch_embedding(node: ast.Call, path: tuple[str, ...], in_loop: bool) -> bool:
    if in_loop or path[-1] in {
        "embed_texts", "embed_batch", "embed_documents", "aembed_documents", "batch_embed_contents",
    }:
        return True
    return any(_looks_batched(arg) for arg in node.args) or any(
        keyword.arg in {"input", "inputs", "text", "texts", "documents", "sentences", "content", "contents"}
        and _looks_batched(keyword.value)
        for keyword in node.keywords
    )


def _is_cached(node: ast.Call, ancestry: list[tuple[ast.AST, ast.AST]]) -> bool:
    if any(
        keyword.arg in {"cache", "use_cache", "cache_enabled"}
        and isinstance(keyword.value, ast.Constant)
        and keyword.value.value is True
        for keyword in node.keywords
    ):
        return True

    for child, parent in ancestry:
        if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)) and child in parent.body:
            return any(
                _path(decorator)[-1:] in {("cache",), ("lru_cache",), ("cached",), ("cache_data",), ("memoize",)}
                for decorator in parent.decorator_list
            )
        if isinstance(parent, ast.Lambda) and child is parent.body:
            return False
        if isinstance(parent, ast.If) and isinstance(parent.test, ast.Compare):
            test = parent.test
            if len(test.ops) == 1 and _CACHE_NAME.search(".".join(_path(test.comparators[0])).lower()):
                if child in parent.body and isinstance(test.ops[0], ast.NotIn):
                    return True
                if child in parent.orelse and isinstance(test.ops[0], ast.In):
                    return True
    return False


def _is_repeated(ancestry: list[tuple[ast.AST, ast.AST]]) -> bool:
    for child, parent in ancestry:
        if isinstance(parent, _FUNCTIONS):
            body = parent.body if isinstance(parent.body, list) else [parent.body]
            if child in body:
                return False
        if isinstance(parent, (ast.For, ast.AsyncFor)) and (child in parent.body or child is parent.target):
            return True
        if isinstance(parent, ast.While) and (child in parent.body or child is parent.test):
            return True
        if isinstance(parent, _COMPREHENSIONS) and child is not parent.generators[0]:
            return True
        if isinstance(parent, ast.comprehension) and child is not parent.iter:
            return True
    return False


def _cell_findings(
    tree: ast.Module, aliases: dict[str, tuple[str, ...]],
) -> Iterator[tuple[str, str, int, str]]:
    for statement in tree.body:
        if isinstance(statement, ast.Import):
            for entry in statement.names:
                parts = tuple(entry.name.split("."))
                aliases[entry.asname or parts[0]] = parts if entry.asname else parts[:1]
        elif isinstance(statement, ast.ImportFrom) and statement.module and statement.level == 0:
            for entry in statement.names:
                aliases[entry.asname or entry.name] = (*statement.module.split("."), entry.name)

    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    calls = sorted(
        (node for node in parents if isinstance(node, ast.Call)),
        key=lambda node: (node.lineno, node.col_offset),
    )
    for node in calls:
        if not isinstance(node.func, (ast.Name, ast.Attribute)):
            continue
        path = _path(node.func)
        if not path:
            continue
        path = (*aliases.get(path[0], path[:1]), *path[1:])
        path = tuple(part.lower() for part in path)
        ancestry = []
        child = node
        while child in parents:
            parent = parents[child]
            ancestry.append((child, parent))
            child = parent
        in_loop = _is_repeated(ancestry)

        if _is_embedding_call(path):
            if _is_batch_embedding(node, path, in_loop) and not _is_cached(node, ancestry):
                yield (
                    "NB-002", "MEDIUM", node.lineno,
                    "Batch or repeated embedding call has no recognizable cache. Reuse embeddings across runs.",
                )
        elif in_loop and (
            any(path[-len(endpoint):] == endpoint for endpoint in _LLM_ENDPOINTS)
            or (path[-1] in _GENERATION_METHODS and _LLM_RECEIVER.search(".".join(path[:-1])))
            or path[-1] in _LLM_FUNCTIONS
        ):
            yield ("NB-001", "HIGH", node.lineno, "LLM call executes inside a loop and can multiply API costs.")


def audit_ipynb_json(nb_data: dict, filename: str = 'notebook.ipynb') -> list[dict]:
    """Audit code cells in document order without executing any notebook code.

    Findings report a one-based notebook cell number and a one-based cell-local
    line. Saved outputs are measured per code cell as compact UTF-8 JSON and
    reported on line 1 when they exceed 1 MiB. Call and cache checks are static
    heuristics, and import aliases are carried forward in document order.
    """
    findings: list[dict] = []
    aliases: dict[str, tuple[str, ...]] = {}
    cells = nb_data.get("cells", [])
    if not isinstance(cells, list):
        return findings

    for number, cell in enumerate(cells, start=1):
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        if isinstance(source, list):
            source = "".join(part for part in source if isinstance(part, str))

        cell_findings = []
        if isinstance(source, str):
            try:
                tree = _parse_cell(source)
            except (SyntaxError, ValueError, UnicodeError):
                pass
            else:
                cell_findings.extend(_cell_findings(tree, aliases))

        outputs = cell.get("outputs")
        if isinstance(outputs, list) and outputs:
            serialized = json.dumps(outputs, ensure_ascii=False, separators=(",", ":"))
            size = len(serialized.encode("utf-8", errors="surrogatepass"))
            if size > _INLINE_OUTPUT_LIMIT:
                cell_findings.append((
                    "NB-003", "MEDIUM", 1,
                    f"Saved cell outputs total {size:,} bytes, exceeding 1 MiB. Clear or externalize large outputs.",
                ))

        for rule, severity, line, message in cell_findings:
            findings.append({
                "rule": rule,
                "severity": severity,
                "file": filename,
                "cell": number,
                "line": line,
                "message": message,
            })
    return findings
