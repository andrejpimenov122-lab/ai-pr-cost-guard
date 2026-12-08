"""GitLab Code Quality and Bitbucket Code Insights exporters for AI PR Cost Guard.

Converts normalized or raw AI PR Cost Guard findings into:
1. GitLab CI/CD Code Quality JSON report arrays (Code Climate issue specification
   with deterministic unique fingerprints).
2. Bitbucket Cloud / Data Center Code Insights report and bulk-annotation payloads.

Uses only the Python 3.11+ standard library.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

TOOL_NAME = "ai-pr-cost-guard"
REPORT_TITLE = "AI PR Cost Guard"
BITBUCKET_MAX_SUMMARY_CHARS = 450
BITBUCKET_MAX_ANNOTATIONS = 1000

_SEVERITY_TO_GITLAB: dict[str, str] = {
    "BLOCKER": "blocker",
    "CRITICAL": "critical",
    "HIGH": "major",
    "ERROR": "major",
    "MAJOR": "major",
    "MEDIUM": "minor",
    "MODERATE": "minor",
    "WARN": "minor",
    "WARNING": "minor",
    "MINOR": "minor",
    "LOW": "info",
    "INFO": "info",
    "NOTE": "info",
}

_SEVERITY_TO_BITBUCKET: dict[str, str] = {
    "BLOCKER": "CRITICAL",
    "CRITICAL": "CRITICAL",
    "HIGH": "HIGH",
    "ERROR": "HIGH",
    "MAJOR": "HIGH",
    "MEDIUM": "MEDIUM",
    "MODERATE": "MEDIUM",
    "WARN": "MEDIUM",
    "WARNING": "MEDIUM",
    "MINOR": "MEDIUM",
    "LOW": "LOW",
    "INFO": "LOW",
    "NOTE": "LOW",
}

_BLOCKING_BITBUCKET_SEVERITIES = frozenset({"CRITICAL", "HIGH"})


def _normalize_severity(raw: Any) -> str:
    sev = str(raw or "LOW").strip().upper()
    return sev if sev else "LOW"


def _normalize_path(finding: dict[str, Any]) -> str:
    raw_path: Any = finding.get("file") or finding.get("path") or finding.get("uri")
    if not raw_path and isinstance(finding.get("location"), dict):
        raw_path = finding["location"].get("path")
    path = str(raw_path or "").strip().replace("\\", "/")
    while path.startswith("./") or path.startswith("/"):
        path = path[2:] if path.startswith("./") else path[1:]
    return path or "unknown"


def _positive_int(value: Any, default: int | None = None) -> int | None:
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value) or not value.is_integer()):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= 1 else default


def _extract_start_line(finding: dict[str, Any]) -> int:
    raw_line = finding.get("line") if finding.get("line") is not None else finding.get("start_line")
    if raw_line is None and isinstance(finding.get("location"), dict):
        lines = finding["location"].get("lines")
        if isinstance(lines, dict):
            raw_line = lines.get("begin")
    line = _positive_int(raw_line, default=1)
    assert line is not None
    return line


def _extract_end_line(finding: dict[str, Any], start_line: int) -> int | None:
    raw_end = finding.get("end_line")
    if raw_end is None and isinstance(finding.get("location"), dict):
        lines = finding["location"].get("lines")
        if isinstance(lines, dict):
            raw_end = lines.get("end")
    end_line = _positive_int(raw_end)
    if end_line is not None and end_line >= start_line:
        return end_line
    return None


def _extract_rule_id(finding: dict[str, Any]) -> str:
    for key in ("rule", "rule_id", "ruleId", "check_name", "kind", "id"):
        val = finding.get(key)
        if val is not None and str(val).strip():
            return str(val).strip().upper()
    return "COST-GENERIC"


def _extract_message(finding: dict[str, Any]) -> str:
    for key in ("message", "description", "summary"):
        val = finding.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return "AI FinOps cost guard violation detected."


def _extract_fix(finding: dict[str, Any]) -> str:
    for key in ("suggested_fix", "fix", "remediation"):
        val = finding.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


_SECURITY_RULE_TOKENS = frozenset(
    {"SECRET", "SECRETS", "KEY", "KEYS", "APIKEY", "CREDENTIAL", "CREDENTIALS"}
)


def _is_security_rule(rule_id: str) -> bool:
    if rule_id == "COST-001":
        return True
    tokens = {part for part in rule_id.replace("-", "_").split("_") if part}
    return bool(tokens & _SECURITY_RULE_TOKENS)


def _gitlab_categories(rule_id: str) -> list[str]:
    if _is_security_rule(rule_id):
        return ["Security"]
    return ["Performance", "Bug Risk"]


def _bitbucket_annotation_type(rule_id: str, bb_severity: str) -> str:
    if _is_security_rule(rule_id):
        return "VULNERABILITY"
    if bb_severity in _BLOCKING_BITBUCKET_SEVERITIES:
        return "BUG"
    return "CODE_SMELL"


def _single_line(text: str) -> str:
    return " ".join(text.replace("\r\n", "\n").replace("\r", "\n").split())


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _unique_fingerprint(
    explicit_fingerprint: Any,
    rule_id: str,
    path: str,
    start_line: int,
    message: str,
    seen: set[str],
) -> str:
    if explicit_fingerprint is not None and str(explicit_fingerprint).strip():
        candidate = str(explicit_fingerprint).strip()
        if candidate not in seen:
            seen.add(candidate)
            return candidate

    base_payload = f"{rule_id}:{path}:{start_line}:{message}"
    occurrence = 0
    while True:
        payload = base_payload if occurrence == 0 else f"{base_payload}:{occurrence}"
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]
        if digest not in seen:
            seen.add(digest)
            return digest
        occurrence += 1


def to_gitlab_code_quality(findings: list[dict]) -> list[dict]:
    """Convert AI PR Cost Guard findings to GitLab Code Quality JSON format.

    Produces a JSON-serializable list of Code Climate issue dictionaries conforming
    to GitLab's ``artifacts:reports:codequality`` specification, with deterministic
    unique 32-character hex fingerprints and normalized severities
    (``blocker``, ``critical``, ``major``, ``minor``, ``info``).

    Args:
        findings: Sequence of finding dictionaries.

    Returns:
        List of GitLab Code Quality issue dictionaries.
    """
    issues: list[dict[str, Any]] = []
    seen_fingerprints: set[str] = set()

    for finding in findings or []:
        if not isinstance(finding, dict):
            continue

        rule_id = _extract_rule_id(finding)
        raw_severity = _normalize_severity(finding.get("severity"))
        gitlab_severity = _SEVERITY_TO_GITLAB.get(raw_severity, "info")
        path = _normalize_path(finding)
        start_line = _extract_start_line(finding)
        end_line = _extract_end_line(finding, start_line)
        message = _extract_message(finding)
        suggested_fix = _extract_fix(finding)

        description = (
            f"{message} Suggested fix: {suggested_fix}"
            if suggested_fix and suggested_fix not in message
            else message
        )

        fingerprint = _unique_fingerprint(
            finding.get("fingerprint"),
            rule_id,
            path,
            start_line,
            message,
            seen_fingerprints,
        )

        lines_spec: dict[str, int] = {"begin": start_line}
        if end_line is not None:
            lines_spec["end"] = end_line

        issues.append(
            {
                "type": "issue",
                "check_name": rule_id,
                "description": _single_line(description),
                "categories": _gitlab_categories(rule_id),
                "severity": gitlab_severity,
                "fingerprint": fingerprint,
                "location": {
                    "path": path,
                    "lines": lines_spec,
                },
            }
        )

    return issues


def to_bitbucket_annotations(findings: list[dict]) -> dict:
    """Convert AI PR Cost Guard findings to a Bitbucket Code Insights payload.

    Produces a JSON-serializable dictionary containing Bitbucket Code Insights
    report metadata (``title``, ``details``, ``report_type``, ``reporter``,
    ``external_id``, ``result``, ``data``) alongside the normalized ``annotations``
    list capped to Bitbucket's 1,000-annotation per-report limit.

    Args:
        findings: Sequence of finding dictionaries.

    Returns:
        Dictionary representing the Bitbucket Code Insights report and annotations.
    """
    annotations: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    counts: dict[str, int] = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}
    has_security_finding = False

    for finding in findings or []:
        if not isinstance(finding, dict):
            continue

        rule_id = _extract_rule_id(finding)
        raw_severity = _normalize_severity(finding.get("severity"))
        bb_severity = _SEVERITY_TO_BITBUCKET.get(raw_severity, "LOW")
        counts[bb_severity] = counts.get(bb_severity, 0) + 1

        if _is_security_rule(rule_id):
            has_security_finding = True

        if len(annotations) >= BITBUCKET_MAX_ANNOTATIONS:
            continue

        path = _normalize_path(finding)
        start_line = _extract_start_line(finding)
        message = _extract_message(finding)
        suggested_fix = _extract_fix(finding)

        raw_ext = finding.get("external_id") or finding.get("fingerprint")
        normalized_ext: str | None = None
        if raw_ext is not None and str(raw_ext).strip():
            cleaned_ext = str(raw_ext).strip()
            normalized_ext = (
                cleaned_ext
                if cleaned_ext.startswith(f"{TOOL_NAME}-")
                else f"{TOOL_NAME}-{cleaned_ext}"
            )[:255]

        if normalized_ext is not None and normalized_ext not in seen_ids:
            seen_ids.add(normalized_ext)
            external_id = normalized_ext
        else:
            base_payload = f"{rule_id}:{path}:{start_line}:{message}"
            occurrence = 0
            while True:
                payload = base_payload if occurrence == 0 else f"{base_payload}:{occurrence}"
                digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]
                candidate_id = f"{TOOL_NAME}-{digest}"
                if candidate_id not in seen_ids:
                    seen_ids.add(candidate_id)
                    external_id = candidate_id
                    break
                occurrence += 1

        summary_raw = f"[{rule_id}] {_single_line(message)}"
        summary = _truncate(summary_raw, BITBUCKET_MAX_SUMMARY_CHARS)

        details = (
            f"{message}\nSuggested fix: {suggested_fix}"
            if suggested_fix and suggested_fix not in message
            else message
        )
        single_line_msg = (
            f"{_single_line(message)} Suggested fix: {_single_line(suggested_fix)}"
            if suggested_fix and suggested_fix not in message
            else _single_line(message)
        )

        annotations.append(
            {
                "external_id": external_id,
                "path": path,
                "line": start_line,
                "annotation_type": _bitbucket_annotation_type(rule_id, bb_severity),
                "severity": bb_severity,
                "summary": summary,
                "details": details,
                "message": single_line_msg,
            }
        )

    total_findings = sum(counts.values())
    blocking_count = counts["CRITICAL"] + counts["HIGH"]
    report_result = "FAILED" if blocking_count > 0 else "PASSED"
    report_type = "SECURITY" if has_security_finding else "BUG"

    if total_findings == 0:
        report_details = "No AI FinOps cost guard violations detected."
    else:
        truncated_note = (
            f" Showing first {BITBUCKET_MAX_ANNOTATIONS} annotations."
            if total_findings > BITBUCKET_MAX_ANNOTATIONS
            else ""
        )
        report_details = (
            f"Detected {total_findings} AI FinOps finding(s) "
            f"({blocking_count} critical/high, {total_findings - blocking_count} medium/low)."
            f"{truncated_note}"
        )

    return {
        "title": REPORT_TITLE,
        "details": report_details,
        "report_type": report_type,
        "reporter": TOOL_NAME,
        "external_id": TOOL_NAME,
        "result": report_result,
        "total_findings": total_findings,
        "data": [
            {"title": "Total Findings", "type": "NUMBER", "value": total_findings},
            {"title": "Critical", "type": "NUMBER", "value": counts["CRITICAL"]},
            {"title": "High", "type": "NUMBER", "value": counts["HIGH"]},
            {"title": "Medium", "type": "NUMBER", "value": counts["MEDIUM"]},
            {"title": "Low", "type": "NUMBER", "value": counts["LOW"]},
        ],
        "annotations": annotations,
    }


__all__ = [
    "BITBUCKET_MAX_ANNOTATIONS",
    "BITBUCKET_MAX_SUMMARY_CHARS",
    "REPORT_TITLE",
    "TOOL_NAME",
    "to_bitbucket_annotations",
    "to_gitlab_code_quality",
]
