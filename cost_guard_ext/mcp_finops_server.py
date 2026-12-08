"""Pure-stdlib JSON-RPC 2.0 stdio MCP server for LLM FinOps analytics."""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path
from typing import Any, IO

try:
    from .pricing_catalog import (
        MODEL_PRICING_2026,
        estimate_call_cost,
        suggest_lower_cost_alternatives,
    )
except ImportError:  # pragma: no cover - direct script execution fallback
    from pricing_catalog import (  # type: ignore[no-redef]
        MODEL_PRICING_2026,
        estimate_call_cost,
        suggest_lower_cost_alternatives,
    )

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {
    "name": "ai-pr-cost-guard-finops",
    "version": "0.3.0",
}

_CHARS_PER_TOKEN = 4
_SCANNABLE_EXTENSIONS = {".py", ".txt", ".md", ".yaml", ".yml", ".json"}

_BOILERPLATE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "redundant_politeness",
        re.compile(r"\b(please\s+make\s+sure\s+to|kindly\s+ensure|thank\s+you\s+in\s+advance)\b", re.IGNORECASE),
    ),
    (
        "persona_filler",
        re.compile(r"\b(as\s+an\s+ai\s+(?:language\s+)?model|you\s+are\s+a\s+helpful\s+assistant)\b", re.IGNORECASE),
    ),
    (
        "repetitive_directive",
        re.compile(r"\b(do\s+not\s+forget\s+to|it\s+is\s+very\s+important\s+that\s+you)\b", re.IGNORECASE),
    ),
)

_UNBOUNDED_CONTEXT_PATTERN = re.compile(
    r"(\.read_text\s*\(|\.read\s*\(|json\.dumps\s*\([^)]+\))",
)

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "estimate_llm_cost",
        "description": (
            "Estimate USD cost for a single LLM call using the 2026 multi-provider "
            "pricing catalog, including cached input savings and cheaper alternatives."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {
                    "type": "string",
                    "description": "Model identifier (e.g. 'gpt-5.4', 'claude-sonnet-4-6', 'gemini-2.5-flash').",
                },
                "input_tokens": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Total input token count (including cached_input_tokens).",
                },
                "output_tokens": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Total output token count.",
                },
                "cached_input_tokens": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 0,
                    "description": "Number of input tokens served from prompt cache.",
                },
                "include_alternatives": {
                    "type": "boolean",
                    "default": True,
                    "description": "Include cheaper model alternatives.",
                },
                "max_alternatives": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 3,
                    "description": "Maximum number of cheaper alternatives to return.",
                },
            },
            "required": ["model", "input_tokens", "output_tokens"],
            "additionalProperties": False,
        },
    },
    {
        "name": "simulate_batch_savings",
        "description": (
            "Simulate daily and multi-day LLM spend under prompt caching and "
            "asynchronous batch API discounts."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {
                    "type": "string",
                    "description": "Target model identifier.",
                },
                "requests_per_day": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Average number of LLM requests per day.",
                },
                "avg_input_tokens": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Average input tokens per request.",
                },
                "avg_output_tokens": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Average output tokens per request.",
                },
                "cache_hit_rate": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                    "default": 0.0,
                    "description": "Fraction of input tokens hitting prompt cache (0.0 to 1.0).",
                },
                "batch_discount_rate": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                    "default": 0.5,
                    "description": "Batch API discount rate (0.0 to 1.0, default 0.50).",
                },
                "days": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 30,
                    "description": "Simulation window in days.",
                },
            },
            "required": ["model", "requests_per_day", "avg_input_tokens", "avg_output_tokens"],
            "additionalProperties": False,
        },
    },
    {
        "name": "scan_code_prompt_bloat",
        "description": (
            "Scan source code or a file/directory for prompt bloat anti-patterns "
            "(oversized prompts, un-dedented whitespace, unbounded context injection, "
            "and verbose boilerplate)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Inline source code or prompt text to scan.",
                },
                "path": {
                    "type": "string",
                    "description": "Path to a file or directory to scan.",
                },
                "max_prompt_chars": {
                    "type": "integer",
                    "minimum": 100,
                    "default": 4000,
                    "description": "Character threshold above which a prompt literal is flagged.",
                },
                "model": {
                    "type": "string",
                    "default": "gpt-5.4",
                    "description": "Reference model for estimating per-call USD bloat cost.",
                },
            },
            "additionalProperties": False,
        },
    },
]


def _jsonrpc_result(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _require_int(args: dict[str, Any], key: str, *, minimum: int = 0, default: int | None = None) -> int:
    if key not in args or args[key] is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required integer parameter: {key}")
    val = args[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Parameter '{key}' must be an integer")
    if val < minimum:
        raise ValueError(f"Parameter '{key}' must be >= {minimum}")
    return val


def _require_float(
    args: dict[str, Any],
    key: str,
    *,
    minimum: float = 0.0,
    maximum: float = 1.0,
    default: float | None = None,
) -> float:
    if key not in args or args[key] is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required numeric parameter: {key}")
    val = args[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Parameter '{key}' must be a number")
    fval = float(val)
    if fval < minimum or fval > maximum:
        raise ValueError(f"Parameter '{key}' must be between {minimum} and {maximum}")
    return fval


def _tool_estimate_llm_cost(args: dict[str, Any]) -> dict[str, Any]:
    model = args.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Parameter 'model' must be a non-empty string")
    input_tokens = _require_int(args, "input_tokens", minimum=0)
    output_tokens = _require_int(args, "output_tokens", minimum=0)
    cached_input_tokens = _require_int(args, "cached_input_tokens", minimum=0, default=0)
    include_alternatives = bool(args.get("include_alternatives", True))
    max_alternatives = _require_int(args, "max_alternatives", minimum=0, default=3)

    result = estimate_call_cost(
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=cached_input_tokens,
    )
    if include_alternatives:
        result["alternatives"] = suggest_lower_cost_alternatives(model, max_results=max_alternatives)
    return result


def _tool_simulate_batch_savings(args: dict[str, Any]) -> dict[str, Any]:
    model = args.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Parameter 'model' must be a non-empty string")

    requests_per_day = _require_int(args, "requests_per_day", minimum=0)
    avg_input_tokens = _require_int(args, "avg_input_tokens", minimum=0)
    avg_output_tokens = _require_int(args, "avg_output_tokens", minimum=0)
    cache_hit_rate = _require_float(args, "cache_hit_rate", minimum=0.0, maximum=1.0, default=0.0)
    batch_discount_rate = _require_float(args, "batch_discount_rate", minimum=0.0, maximum=1.0, default=0.5)
    days = _require_int(args, "days", minimum=1, default=30)

    cached_tokens = int(round(avg_input_tokens * cache_hit_rate))
    baseline_call = estimate_call_cost(model, avg_input_tokens, avg_output_tokens, cached_input_tokens=0)
    cached_call = estimate_call_cost(model, avg_input_tokens, avg_output_tokens, cached_input_tokens=cached_tokens)

    baseline_daily = baseline_call["total_cost_usd"] * requests_per_day
    cached_daily = cached_call["total_cost_usd"] * requests_per_day
    batch_multiplier = 1.0 - batch_discount_rate
    batch_and_cached_daily = cached_daily * batch_multiplier

    baseline_period = baseline_daily * days
    cached_period = cached_daily * days
    batch_and_cached_period = batch_and_cached_daily * days
    total_savings_period = max(0.0, baseline_period - batch_and_cached_period)
    savings_pct = (total_savings_period / baseline_period * 100.0) if baseline_period > 0 else 0.0

    return {
        "model": baseline_call["model"],
        "provider": baseline_call["provider"],
        "currency": "USD",
        "simulation_days": days,
        "requests_per_day": requests_per_day,
        "total_requests": requests_per_day * days,
        "cache_hit_rate": cache_hit_rate,
        "batch_discount_rate": batch_discount_rate,
        "baseline_cost_usd": round(baseline_period, 6),
        "cached_only_cost_usd": round(cached_period, 6),
        "batch_and_cached_cost_usd": round(batch_and_cached_period, 6),
        "cache_savings_usd": round(max(0.0, baseline_period - cached_period), 6),
        "batch_savings_usd": round(max(0.0, cached_period - batch_and_cached_period), 6),
        "total_savings_usd": round(total_savings_period, 6),
        "total_savings_pct": round(savings_pct, 2),
        "cheaper_alternatives": suggest_lower_cost_alternatives(model, max_results=3),
    }


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // _CHARS_PER_TOKEN) if text else 0


def _scan_text_source(
    source_name: str,
    text: str,
    max_prompt_chars: int,
    *,
    is_python: bool,
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    lines = text.splitlines()

    if is_python:
        try:
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    val = node.value
                    line_no = getattr(node, "lineno", 1)
                    if len(val) >= max_prompt_chars:
                        excess_chars = len(val) - max_prompt_chars
                        findings.append(
                            {
                                "source": source_name,
                                "line": line_no,
                                "kind": "oversized_prompt_literal",
                                "severity": "high",
                                "estimated_bloat_tokens": _estimate_tokens("x" * excess_chars),
                                "message": (
                                    f"String literal of {len(val)} chars exceeds "
                                    f"max_prompt_chars ({max_prompt_chars})."
                                ),
                            }
                        )
                    if "\n" in val:
                        indented_lines = [
                            ln for ln in val.splitlines() if ln.startswith("    ") and ln.strip()
                        ]
                        if len(indented_lines) >= 4:
                            ws_chars = sum(len(ln) - len(ln.lstrip(" ")) for ln in indented_lines)
                            findings.append(
                                {
                                    "source": source_name,
                                    "line": line_no,
                                    "kind": "undedented_multiline_string",
                                    "severity": "medium",
                                    "estimated_bloat_tokens": _estimate_tokens(" " * ws_chars),
                                    "message": (
                                        f"Multi-line string has {len(indented_lines)} indented lines; "
                                        "use textwrap.dedent() to trim wasted whitespace tokens."
                                    ),
                                }
                            )
        except SyntaxError:
            pass
    elif len(text) >= max_prompt_chars:
        findings.append(
            {
                "source": source_name,
                "line": 1,
                "kind": "oversized_prompt_document",
                "severity": "high",
                "estimated_bloat_tokens": _estimate_tokens("x" * (len(text) - max_prompt_chars)),
                "message": (
                    f"Document length ({len(text)} chars) exceeds "
                    f"max_prompt_chars ({max_prompt_chars})."
                ),
            }
        )

    for idx, line in enumerate(lines, start=1):
        for kind, pattern in _BOILERPLATE_PATTERNS:
            if pattern.search(line):
                findings.append(
                    {
                        "source": source_name,
                        "line": idx,
                        "kind": kind,
                        "severity": "low",
                        "estimated_bloat_tokens": 8,
                        "message": f"Verbose prompt boilerplate matched ({kind}).",
                    }
                )
        if is_python and _UNBOUNDED_CONTEXT_PATTERN.search(line):
            findings.append(
                {
                    "source": source_name,
                    "line": idx,
                    "kind": "unbounded_context_injection",
                    "severity": "medium",
                    "estimated_bloat_tokens": 250,
                    "message": "Potential unbounded file/JSON injection; consider slicing or summarizing.",
                }
            )

    for match in re.finditer(r"\n{4,}", text):
        line_no = text[: match.start()].count("\n") + 1
        extra_newlines = len(match.group(0)) - 2
        findings.append(
            {
                "source": source_name,
                "line": line_no,
                "kind": "excessive_blank_lines",
                "severity": "low",
                "estimated_bloat_tokens": max(1, extra_newlines // 2),
                "message": f"Found {len(match.group(0))} consecutive newlines.",
            }
        )

    return findings


def _tool_scan_code_prompt_bloat(args: dict[str, Any]) -> dict[str, Any]:
    code = args.get("code")
    path_arg = args.get("path")
    if code is None and path_arg is None:
        raise ValueError("Provide at least one of 'code' or 'path'")

    max_prompt_chars = _require_int(args, "max_prompt_chars", minimum=100, default=4000)
    model = args.get("model", "gpt-5.4")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Parameter 'model' must be a non-empty string")

    findings: list[dict[str, Any]] = []
    scanned_sources = 0

    if code is not None:
        if not isinstance(code, str):
            raise ValueError("Parameter 'code' must be a string")
        scanned_sources += 1
        findings.extend(_scan_text_source("<inline>", code, max_prompt_chars, is_python=True))

    if path_arg is not None:
        if not isinstance(path_arg, str) or not path_arg.strip():
            raise ValueError("Parameter 'path' must be a non-empty string")
        target = Path(path_arg)
        if not target.exists():
            raise ValueError(f"Path does not exist: {path_arg}")
        files = [target] if target.is_file() else sorted(
            p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in _SCANNABLE_EXTENSIONS
        )
        for file_path in files:
            try:
                content = file_path.read_text(encoding="utf-8")
            except OSError:
                continue
            scanned_sources += 1
            findings.extend(
                _scan_text_source(
                    str(file_path),
                    content,
                    max_prompt_chars,
                    is_python=file_path.suffix.lower() == ".py",
                )
            )

    total_bloat_tokens = sum(f["estimated_bloat_tokens"] for f in findings)
    bloat_cost = estimate_call_cost(model, total_bloat_tokens, 0) if model.strip().lower() in MODEL_PRICING_2026 else estimate_call_cost("gpt-5.4", total_bloat_tokens, 0)

    return {
        "scanned_sources": scanned_sources,
        "finding_count": len(findings),
        "estimated_bloat_tokens": total_bloat_tokens,
        "estimated_bloat_cost_per_call_usd": bloat_cost["total_cost_usd"],
        "reference_model": bloat_cost["model"],
        "findings": findings,
    }


_TOOL_HANDLERS = {
    "estimate_llm_cost": _tool_estimate_llm_cost,
    "simulate_batch_savings": _tool_simulate_batch_savings,
    "scan_code_prompt_bloat": _tool_scan_code_prompt_bloat,
}


def handle_jsonrpc_request(req: dict) -> dict | None:
    """Handle a single JSON-RPC 2.0 MCP request and return a response dict or None."""
    if not isinstance(req, dict):
        return _jsonrpc_error(None, -32600, "Invalid Request: request must be a JSON object")

    is_notification = "id" not in req
    req_id = req.get("id")

    if req.get("jsonrpc") != "2.0":
        return _jsonrpc_error(req_id, -32600, "Invalid Request: 'jsonrpc' must be '2.0'")

    method = req.get("method")
    if not isinstance(method, str) or not method:
        return _jsonrpc_error(req_id, -32600, "Invalid Request: 'method' must be a non-empty string")

    params = req.get("params")
    if params is None:
        params = {}
    elif not isinstance(params, dict):
        if is_notification:
            return None
        return _jsonrpc_error(req_id, -32602, "Invalid params: 'params' must be an object")

    if method == "notifications/initialized" or method.startswith("notifications/"):
        if is_notification:
            return None
        return _jsonrpc_result(req_id, {})

    if method == "initialize":
        result = {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": SERVER_INFO,
        }
        return None if is_notification else _jsonrpc_result(req_id, result)

    if method == "ping":
        return None if is_notification else _jsonrpc_result(req_id, {})

    if method == "tools/list":
        return None if is_notification else _jsonrpc_result(req_id, {"tools": TOOL_DEFINITIONS})

    if method == "tools/call":
        tool_name = params.get("name")
        if not isinstance(tool_name, str) or not tool_name:
            return None if is_notification else _jsonrpc_error(req_id, -32602, "Invalid params: missing tool 'name'")

        handler = _TOOL_HANDLERS.get(tool_name)
        if handler is None:
            return None if is_notification else _jsonrpc_error(req_id, -32602, f"Unknown tool: {tool_name}")

        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        elif not isinstance(arguments, dict):
            return None if is_notification else _jsonrpc_error(req_id, -32602, "Invalid params: 'arguments' must be an object")

        try:
            payload = handler(arguments)
            tool_result = {
                "content": [{"type": "text", "text": json.dumps(payload)}],
                "isError": False,
            }
        except (ValueError, TypeError) as exc:
            tool_result = {
                "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                "isError": True,
            }
        return None if is_notification else _jsonrpc_result(req_id, tool_result)

    if is_notification:
        return None
    return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")


def _write_message(outstream: IO[Any], payload: Any) -> None:
    encoded = json.dumps(payload, separators=(",", ":")) + "\n"
    try:
        outstream.write(encoded)
    except TypeError:
        outstream.write(encoded.encode("utf-8"))
    outstream.flush()


def serve_stdio(instream: IO[Any], outstream: IO[Any]) -> None:
    """Serve MCP JSON-RPC 2.0 requests line-by-line over stdio streams."""
    while True:
        raw_line = instream.readline()
        if not raw_line:
            break
        if isinstance(raw_line, bytes):
            raw_line = raw_line.decode("utf-8", errors="replace")
        line = raw_line.strip()
        if not line:
            continue

        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            _write_message(outstream, _jsonrpc_error(None, -32700, f"Parse error: {exc}"))
            continue

        if isinstance(message, list):
            if not message:
                _write_message(outstream, _jsonrpc_error(None, -32600, "Invalid Request: empty batch"))
                continue
            responses = []
            for item in message:
                resp = handle_jsonrpc_request(item)
                if resp is not None:
                    responses.append(resp)
            if responses:
                _write_message(outstream, responses)
        else:
            resp = handle_jsonrpc_request(message)
            if resp is not None:
                _write_message(outstream, resp)


if __name__ == "__main__":  # pragma: no cover
    serve_stdio(sys.stdin, sys.stdout)
