import csv
import io
import json
import re

import pytest

from cost_guard_ext.cost_trend_ledger import CostTrendLedger
from cost_guard_ext.embedding_cost_planner import estimate_embedding_corpus_cost
from cost_guard_ext.gitlab_bitbucket_exporter import (
    BITBUCKET_MAX_ANNOTATIONS,
    BITBUCKET_MAX_SUMMARY_CHARS,
    to_bitbucket_annotations,
    to_gitlab_code_quality,
)


def test_embedding_overlap_bills_only_repeated_tokens():
    result = estimate_embedding_corpus_cost(
        num_docs=1000,
        avg_chars_per_doc=2001,
        chunk_size_tokens=256,
        chunk_overlap_tokens=32,
    )

    assert result["raw_tokens_per_doc"] == 501
    assert result["chunks_per_doc"] == 3
    assert result["total_chunks"] == 3000
    assert result["raw_total_tokens"] == 501_000
    assert result["overlap_overhead_tokens"] == 64_000
    assert result["total_tokens"] == 565_000
    assert result["estimated_cost_usd"] == pytest.approx(0.0113)
    assert result["batch_cost_usd"] == pytest.approx(0.00565)


def test_embedding_resolves_model_and_compares_provider_limits():
    result = estimate_embedding_corpus_cost(
        num_docs=1000, avg_chars_per_doc=4000, chunk_size_tokens=1024,
        model="  COHERE:EMBED-ENGLISH-V3.0  ",
    )

    assert result["model"] == "embed-english-v3.0"
    assert result["provider"] == "cohere"
    assert result["dimensions"] == 1024
    assert result["model_max_tokens"] == 512
    assert result["exceeds_model_max_tokens"] is True
    assert result["estimated_cost_usd"] == result["batch_cost_usd"] == pytest.approx(0.1)

    comparison = result["provider_comparison"]
    assert comparison["embed-english-v3.0"]["exceeds_model_max_tokens"] is True
    assert comparison["gemini-embedding-001"]["exceeds_model_max_tokens"] is False
    assert comparison["gemini-embedding-001"]["batch_cost_usd"] == pytest.approx(0.075)
    assert comparison["voyage-3"]["estimated_cost_usd"] == pytest.approx(0.06)


@pytest.mark.parametrize(("num_docs", "avg_chars_per_doc"), [(0, 100), (10, 0)])
def test_embedding_empty_corpus_costs_zero(num_docs, avg_chars_per_doc):
    result = estimate_embedding_corpus_cost(num_docs, avg_chars_per_doc)

    assert result["total_chunks"] == result["total_tokens"] == 0
    assert result["estimated_cost_usd"] == result["batch_cost_usd"] == 0


def test_embedding_rejects_overlap_equal_to_chunk_size():
    with pytest.raises(ValueError, match="strictly less than chunk_size_tokens"):
        estimate_embedding_corpus_cost(1, 100, chunk_size_tokens=64, chunk_overlap_tokens=64)


def test_embedding_rejects_unknown_model():
    with pytest.raises(ValueError, match="Unknown embedding model"):
        estimate_embedding_corpus_cost(1, 100, model="missing-model")


def test_gitlab_normalizes_location_and_security_finding():
    finding = {
        "ruleId": " cost-001 ",
        "severity": " blocker ",
        "location": {"path": "./src\\client.py", "lines": {"begin": "12", "end": 14}},
        "description": "Credential\n  finding",
        "remediation": "Use a secret store.",
        "fingerprint": " known-id ",
    }

    assert to_gitlab_code_quality([finding]) == [
        {
            "type": "issue",
            "check_name": "COST-001",
            "description": "Credential finding Suggested fix: Use a secret store.",
            "categories": ["Security"],
            "severity": "blocker",
            "fingerprint": "known-id",
            "location": {"path": "src/client.py", "lines": {"begin": 12, "end": 14}},
        }
    ]


def test_gitlab_duplicate_fingerprints_are_stable_and_unique():
    finding = {"rule": "cost-004", "file": "src/client.py", "line": 7, "severity": "WARN"}
    findings = [dict(finding, fingerprint="shared"), dict(finding, fingerprint="shared"), finding]

    issues = to_gitlab_code_quality(findings)
    fingerprints = [issue["fingerprint"] for issue in issues]

    assert issues == to_gitlab_code_quality(findings)
    assert len(set(fingerprints)) == 3
    assert fingerprints[0] == "shared"
    assert all(re.fullmatch(r"[0-9a-f]{32}", value) for value in fingerprints[1:])
    assert all(issue["severity"] == "minor" for issue in issues)


def test_gitlab_falls_back_for_invalid_location_and_unknown_severity():
    [issue] = to_gitlab_code_quality([{"line": False, "end_line": 0, "severity": "custom"}])

    assert issue["check_name"] == "COST-GENERIC"
    assert issue["severity"] == "info"
    assert issue["location"] == {"path": "unknown", "lines": {"begin": 1}}


def test_bitbucket_maps_severity_and_keeps_duplicate_annotations():
    security_finding = {
        "rule": "cost-001", "severity": "critical", "file": "client.py", "line": 8,
        "external_id": "shared",
    }
    findings = [security_finding, security_finding, {"rule": "cost-004", "severity": "warn"}]
    report = to_bitbucket_annotations(findings)
    first, second, third = report["annotations"]

    assert report == to_bitbucket_annotations(findings)
    assert report["report_type"] == "SECURITY"
    assert report["result"] == "FAILED"
    assert first["external_id"] == "ai-pr-cost-guard-shared"
    assert len({annotation["external_id"] for annotation in report["annotations"]}) == 3
    assert first["annotation_type"] == second["annotation_type"] == "VULNERABILITY"
    assert first["severity"] == "CRITICAL"
    assert (first["path"], first["line"]) == ("client.py", 8)
    assert (third["annotation_type"], third["severity"]) == ("CODE_SMELL", "MEDIUM")


def test_bitbucket_truncates_summary_and_preserves_details():
    message = "Slow\nrequest " + "x" * BITBUCKET_MAX_SUMMARY_CHARS
    [annotation] = to_bitbucket_annotations(
        [{"rule": "cost-004", "message": message, "fix": "Set a timeout."}]
    )["annotations"]

    assert len(annotation["summary"]) == BITBUCKET_MAX_SUMMARY_CHARS
    assert annotation["summary"].startswith("[COST-004] Slow request ")
    assert annotation["summary"].endswith("...")
    assert annotation["details"] == f"{message}\nSuggested fix: Set a timeout."


def test_bitbucket_counts_blocking_findings_beyond_annotation_limit():
    findings = [
        {"file": "client.py", "line": line, "severity": "low"}
        for line in range(1, BITBUCKET_MAX_ANNOTATIONS + 1)
    ]
    findings.append({"severity": "high", "line": BITBUCKET_MAX_ANNOTATIONS + 1})
    report = to_bitbucket_annotations(findings)

    assert len(report["annotations"]) == BITBUCKET_MAX_ANNOTATIONS
    assert report["annotations"][-1]["line"] == BITBUCKET_MAX_ANNOTATIONS
    assert report["total_findings"] == BITBUCKET_MAX_ANNOTATIONS + 1
    assert report["result"] == "FAILED"
    assert f"Showing first {BITBUCKET_MAX_ANNOTATIONS} annotations." in report["details"]
    counts = {entry["title"]: entry["value"] for entry in report["data"]}
    assert counts["High"] == 1
    assert counts["Low"] == BITBUCKET_MAX_ANNOTATIONS


def test_bitbucket_empty_report_passes():
    report = to_bitbucket_annotations([])

    assert report["result"] == "PASSED"
    assert report["total_findings"] == 0
    assert report["annotations"] == []


def test_ledger_tracks_signed_deltas_in_order_and_protects_history():
    ledger = CostTrendLedger()
    previous = {"commit_sha": "before", "commit": "ignored", "monthly_projected_usd": "10.25"}
    current = {"commit": "after", "monthly_projected_usd": 12.345678912}

    first = ledger.compute_cost_delta(previous, current)
    second = ledger.compute_cost_delta(current, previous)

    assert first == {
        "prev_commit": "before",
        "curr_commit": "after",
        "prev_monthly_projected_usd": 10.25,
        "curr_monthly_projected_usd": 12.345678912,
        "delta_usd": 2.09567891,
    }
    assert second["delta_usd"] == -2.09567891
    assert ledger.history == [first, second]
    first["delta_usd"] = 0
    snapshot = ledger.history
    snapshot[1]["curr_commit"] = "changed"
    snapshot.clear()
    assert [entry["delta_usd"] for entry in ledger.history] == [2.09567891, -2.09567891]
    assert ledger.history[1]["curr_commit"] == "before"


@pytest.mark.parametrize("invalid_amount", [True, -1, "nan", float("inf"), None])
def test_ledger_rejects_invalid_projection_without_recording_it(invalid_amount):
    ledger = CostTrendLedger()
    valid = {"monthly_projected_usd": 1}

    with pytest.raises(ValueError, match=r"curr_snapshot\.monthly_projected_usd"):
        ledger.compute_cost_delta(valid, {"monthly_projected_usd": invalid_amount})

    assert ledger.history == []


def test_ledger_exports_csv_and_json_to_strings_and_files(tmp_path):
    ledger = CostTrendLedger()
    previous = {"commit_sha": "révision,1", "monthly_projected_usd": 5}
    current = {"commit_sha": "revision-2", "monthly_projected_usd": 4.25}
    entry = ledger.compute_cost_delta(previous, current)
    csv_path = tmp_path / "ledger.csv"
    json_path = tmp_path / "ledger.json"

    csv_text = ledger.export_csv(csv_path)
    json_text = ledger.export_json(json_path)

    assert csv_path.read_bytes().decode("utf-8") == csv_text == ledger.export_csv()
    assert json_path.read_text(encoding="utf-8") == json_text == ledger.export_json()
    reader = csv.DictReader(io.StringIO(csv_text))
    assert reader.fieldnames == list(entry)
    assert list(reader) == [{key: str(value) for key, value in entry.items()}]
    assert json.loads(json_text) == [entry]
