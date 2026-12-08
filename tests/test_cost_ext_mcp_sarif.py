"""Deterministic, offline coverage for SARIF, optimization ROI, and MCP."""

import copy
import hashlib
import io
import json

import pytest

from cost_guard_ext.batch_simulator import simulate_optimization_roi
from cost_guard_ext.mcp_finops_server import handle_jsonrpc_request, serve_stdio
from cost_guard_ext.sarif_formatter import (
    STICKY_COMMENT_MARKER,
    findings_to_sarif,
    render_pr_markdown_comment,
)


def rpc(method, params=None, request_id=1):
    return handle_jsonrpc_request(
        {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
    )


def call_tool(name, arguments):
    response = rpc("tools/call", {"name": name, "arguments": arguments})
    result = response["result"]
    return result, json.loads(result["content"][0]["text"])


def test_sarif_empty_document_is_json_serializable():
    document = findings_to_sarif([], version="test-version")
    assert document["version"] == "2.1.0"
    assert document["$schema"].endswith("sarif-2.1.0.json")
    run = document["runs"][0]
    assert run["tool"]["driver"]["version"] == "test-version"
    assert run["tool"]["driver"]["name"] == "ai-pr-cost-guard"
    assert run["tool"]["driver"]["rules"] == run["results"] == []
    assert json.loads(json.dumps(document)) == document


def test_sarif_normalizes_aliases_locations_and_costs_without_mutation():
    findings = [{
        "rule_id": " cost-003 ", "severity": " warning ",
        "path": r".\src\worker.py", "start_line": "7", "col": "2",
        "end_line": 9, "end_column": 12, "snippet": "call()",
        "description": "Set a token cap", "remediation": "Use max_tokens",
        "estimated_monthly_usd": "12.50", "monthly_cost_usd": "invalid",
    }]
    original = copy.deepcopy(findings)
    run = findings_to_sarif(findings)["runs"][0]
    result = run["results"][0]
    assert result["ruleId"] == "COST-003"
    assert result["ruleIndex"] == 0
    assert result["level"] == "warning"
    assert result["locations"][0]["physicalLocation"] == {
        "artifactLocation": {"uri": "src/worker.py"},
        "region": {"startLine": 7, "startColumn": 2, "endLine": 9,
                   "endColumn": 12, "snippet": {"text": "call()"}},
    }
    assert result["message"]["text"] == "Set a token cap Suggested fix: Use max_tokens"
    assert result["properties"] == {
        "severity": "WARNING", "suggestedFix": "Use max_tokens",
        "estimated_monthly_usd": 12.5,
    }
    assert run["tool"]["driver"]["rules"][0]["name"] == "MissingOrExcessiveOutputTokenCap"
    assert findings == original


@pytest.mark.parametrize("line", [None, True, False, 0, -2, "bad"])
def test_sarif_invalid_lines_and_columns_use_safe_defaults(line):
    result = findings_to_sarif([{"line": line, "column": False, "end_line": 0,
                                 "end_column": -1}])["runs"][0]["results"][0]
    assert result["ruleId"] == "COST-GENERIC"
    assert result["locations"][0]["physicalLocation"] == {
        "artifactLocation": {"uri": "unknown"}, "region": {"startLine": 1},
    }


def test_sarif_deduplicates_rules_and_fingerprints_are_stable():
    finding = {"rule": "custom-rule", "severity": "HIGH", "file": "x.py",
               "line": 2, "message": "cost spike"}
    run = findings_to_sarif([None, "ignored", finding, dict(finding)])["runs"][0]
    assert len(run["tool"]["driver"]["rules"]) == 1
    assert [r["ruleIndex"] for r in run["results"]] == [0, 0]
    expected = hashlib.sha256(b"CUSTOM-RULE:x.py:2:cost spike").hexdigest()[:32]
    assert all(r["partialFingerprints"]["primaryLocationLineHash"] == expected
               for r in run["results"])
    changed = dict(finding, line=3)
    other = findings_to_sarif([changed])["runs"][0]["results"][0]
    assert other["partialFingerprints"] != run["results"][0]["partialFingerprints"]


@pytest.mark.parametrize("severity,level", [
    ("critical", "error"), ("ERROR", "error"), ("moderate", "warning"),
    ("INFO", "note"), ("unrecognized", "note"),
])
def test_sarif_severity_mapping(severity, level):
    result = findings_to_sarif([{"severity": severity}])["runs"][0]["results"][0]
    assert result["level"] == level


def test_markdown_empty_review_and_currency():
    comment = render_pr_markdown_comment([None], monthly_projection_usd=1234.5)
    assert comment.startswith(STICKY_COMMENT_MARKER)
    assert "Passed — No Cost Guard Violations" in comment
    assert "$1,234.50 / month" in comment
    assert "### Findings" not in comment


def test_markdown_sorts_severity_and_escapes_table_injection():
    findings = [
        {"rule": "COST-004", "severity": "LOW", "file": "b.py", "line": 8},
        {"rule": "COST-001", "severity": "ERROR", "file": "a|b.py",
         "message": "first|second\nthird", "fix": "cap|retry\r\nnow"},
        {"severity": "WARN"},
    ]
    comment = render_pr_markdown_comment(findings, -2)
    rows = [line for line in comment.splitlines() if line.startswith("| **")]
    assert len(rows) == 3
    assert rows[0].startswith("| **ERROR**")
    assert rows[1].startswith("| **WARN**")
    assert rows[2].startswith("| **LOW**")
    assert r"a\|b.py:1" in rows[0]
    assert r"first\|second third" in rows[0]
    assert r"cap\|retry now" in rows[0]
    assert "Action Required (`1`" in comment
    assert "`MEDIUM: 1`" in comment
    assert "-$2.00 / month" in comment


def test_roi_known_workload_and_annual_savings():
    result = simulate_optimization_roi(1000, 500, 100, 2, 4, 0.75, 0.5)
    assert result == pytest.approx({
        "baseline_monthly_usd": 12, "cached_monthly_usd": 7.5,
        "batch_monthly_usd": 6, "combined_monthly_usd": 3.75,
        "cached_annual_savings_usd": 54, "batch_annual_savings_usd": 72,
        "combined_annual_savings_usd": 99, "annual_savings_usd": 99,
    })


@pytest.mark.parametrize("cache,discount,expected", [(0, 0, 12), (1, 0, 6), (0, 1, 0), (1, 1, 0)])
def test_roi_ratio_endpoints(cache, discount, expected):
    result = simulate_optimization_roi(1000, 500, 100, 2, 4, cache, discount)
    assert result["combined_monthly_usd"] == pytest.approx(expected)


def test_roi_zero_requests_and_small_workload_precision():
    assert set(simulate_optimization_roi(1000, 100, 0, 2, 4).values()) == {0}
    result = simulate_optimization_roi(1, 0, 1, 0.01, 0, 0, 0)
    assert result["baseline_monthly_usd"] == pytest.approx(0.0000003)


@pytest.mark.parametrize("field,value,error", [
    ("input_tokens", True, TypeError), ("output_tokens", 1.5, TypeError),
    ("requests_per_day", "2", TypeError), ("input_tokens", -1, ValueError),
    ("input_rate_1m", False, TypeError), ("output_rate_1m", "4", TypeError),
    ("input_rate_1m", -0.1, ValueError), ("output_rate_1m", float("inf"), ValueError),
    ("cache_hit_ratio", float("nan"), ValueError), ("cache_hit_ratio", 1.01, ValueError),
    ("batch_discount", -0.01, ValueError), ("batch_discount", 1.01, ValueError),
])
def test_roi_rejects_invalid_numeric_inputs(field, value, error):
    args = dict(input_tokens=1000, output_tokens=500, requests_per_day=100,
                input_rate_1m=2, output_rate_1m=4)
    args[field] = value
    with pytest.raises(error):
        simulate_optimization_roi(**args)


def test_mcp_initialization_and_tool_discovery():
    result = rpc("initialize", request_id="init")["result"]
    assert result["protocolVersion"] == "2024-11-05"
    assert result["serverInfo"]["name"] == "ai-pr-cost-guard-finops"
    tools = rpc("tools/list")["result"]["tools"]
    assert {t["name"] for t in tools} == {
        "estimate_llm_cost", "simulate_batch_savings", "scan_code_prompt_bloat",
    }
    assert all(t["inputSchema"]["additionalProperties"] is False for t in tools)
    assert rpc("ping", request_id=0) == {"jsonrpc": "2.0", "id": 0, "result": {}}


@pytest.mark.parametrize("message,code", [
    ([], -32600), ({"id": 1, "method": "ping"}, -32600),
    ({"jsonrpc": "2.0", "id": 1, "method": 3}, -32600),
    ({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": []}, -32602),
])
def test_mcp_invalid_request_boundaries(message, code):
    assert handle_jsonrpc_request(message)["error"]["code"] == code


def test_mcp_unknown_method_tool_and_bad_arguments():
    assert rpc("unknown")["error"]["code"] == -32601
    for params in ({}, {"name": "unknown"}, {"name": "estimate_llm_cost", "arguments": []}):
        assert rpc("tools/call", params)["error"]["code"] == -32602


@pytest.mark.parametrize("method", ["ping", "initialize", "tools/list", "notifications/initialized", "unknown"])
def test_mcp_notifications_do_not_return_responses(method):
    assert handle_jsonrpc_request({"jsonrpc": "2.0", "method": method}) is None


def test_mcp_estimate_cached_cost_and_optional_alternatives():
    result, payload = call_tool("estimate_llm_cost", {
        "model": "gpt-5.4", "input_tokens": 1000, "output_tokens": 100,
        "cached_input_tokens": 400, "include_alternatives": False,
    })
    assert result["isError"] is False
    assert payload["total_cost_usd"] == pytest.approx(0.0031)
    assert payload["cache_savings_usd"] == pytest.approx(0.0009)
    assert "alternatives" not in payload
    result, payload = call_tool("estimate_llm_cost", {
        "model": "gpt-5.4", "input_tokens": 0, "output_tokens": 0,
        "max_alternatives": 1,
    })
    assert result["isError"] is False
    assert len(payload["alternatives"]) == 1


@pytest.mark.parametrize("updates", [
    {"input_tokens": True}, {"input_tokens": -1}, {"output_tokens": "1"},
    {"cached_input_tokens": 101}, {"model": "unknown-model"}, {"model": " "},
])
def test_mcp_cost_validation_returns_tool_errors(updates):
    arguments = dict(model="gpt-5.4", input_tokens=100, output_tokens=10)
    arguments.update(updates)
    result, payload = call_tool("estimate_llm_cost", arguments)
    assert result["isError"] is True
    assert isinstance(payload["error"], str) and payload["error"]


def test_mcp_batch_simulation_accounts_for_paid_cached_tokens():
    result, payload = call_tool("simulate_batch_savings", {
        "model": "gpt-5.4", "requests_per_day": 100, "avg_input_tokens": 1000,
        "avg_output_tokens": 100, "cache_hit_rate": 1, "days": 2,
    })
    assert result["isError"] is False
    assert payload["total_requests"] == 200
    assert payload["baseline_cost_usd"] == pytest.approx(0.8)
    assert payload["cached_only_cost_usd"] == pytest.approx(0.35)
    assert payload["batch_and_cached_cost_usd"] == pytest.approx(0.175)
    assert payload["total_savings_usd"] == pytest.approx(0.625)
    assert payload["total_savings_pct"] == pytest.approx(78.12)


@pytest.mark.parametrize("updates", [{"days": 0}, {"cache_hit_rate": 1.1}, {"batch_discount_rate": True}])
def test_mcp_batch_rejects_invalid_boundaries(updates):
    arguments = dict(model="gpt-5.4", requests_per_day=1,
                     avg_input_tokens=100, avg_output_tokens=10)
    arguments.update(updates)
    result, payload = call_tool("simulate_batch_savings", arguments)
    assert result["isError"] is True
    assert "error" in payload


def test_mcp_scan_detects_patterns_without_executing_source(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sentinel = tmp_path / "must-not-exist"
    code = (
        "from pathlib import Path\nPath('must-not-exist').touch()\n"
        + "prompt = " + repr("x" * 120) + "\n"
        + "context = Path('unused').read_text()\n"
        + "# Please make sure to summarize\n"
    )
    result, payload = call_tool("scan_code_prompt_bloat", {"code": code, "max_prompt_chars": 100})
    assert result["isError"] is False
    assert not sentinel.exists()
    assert payload["scanned_sources"] == 1
    by_kind = {f["kind"]: f for f in payload["findings"]}
    assert set(by_kind) == {"oversized_prompt_literal", "unbounded_context_injection", "redundant_politeness"}
    assert by_kind["oversized_prompt_literal"]["line"] == 3
    assert payload["estimated_bloat_tokens"] == 263


def test_mcp_scan_directory_filters_extensions_and_handles_clean_input(tmp_path):
    (tmp_path / "clean.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "prompt.txt").write_text("x" * 120, encoding="utf-8")
    (tmp_path / "ignored.bin").write_bytes(b"x" * 500)
    result, payload = call_tool("scan_code_prompt_bloat", {"path": str(tmp_path), "max_prompt_chars": 100})
    assert result["isError"] is False
    assert payload["scanned_sources"] == 2
    assert payload["finding_count"] == 1
    assert payload["findings"][0]["kind"] == "oversized_prompt_document"
    result, payload = call_tool("scan_code_prompt_bloat", {"code": "x = 1"})
    assert result["isError"] is False
    assert payload["findings"] == []
    assert payload["estimated_bloat_cost_per_call_usd"] == 0


@pytest.mark.parametrize("arguments", [{}, {"code": 1}, {"code": "", "max_prompt_chars": 99}, {"path": ""}])
def test_mcp_scan_invalid_arguments_return_errors(arguments):
    result, payload = call_tool("scan_code_prompt_bloat", arguments)
    assert result["isError"] is True
    assert "error" in payload


@pytest.mark.parametrize("binary", [False, True])
def test_mcp_stdio_recovers_from_parse_errors_and_filters_batch_notifications(binary):
    messages = "\nnot-json\n[]\n" + json.dumps([
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 7, "method": "ping"},
    ]) + "\n" + json.dumps({"jsonrpc": "2.0", "method": "ping"}) + "\n"
    instream = io.BytesIO(messages.encode()) if binary else io.StringIO(messages)
    outstream = io.BytesIO() if binary else io.StringIO()
    serve_stdio(instream, outstream)
    responses = [json.loads(line) for line in outstream.getvalue().splitlines()]
    assert len(responses) == 3
    assert responses[0]["error"]["code"] == -32700
    assert responses[0]["id"] is None
    assert responses[1]["error"]["code"] == -32600
    assert responses[2] == [{"jsonrpc": "2.0", "id": 7, "result": {}}]
