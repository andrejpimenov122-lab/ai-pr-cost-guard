"""SARIF 2.1.0 and GitHub PR sticky-comment formatters for AI PR Cost Guard.

Uses only the Python 3.11+ standard library.
"""

from __future__ import annotations

import hashlib
from typing import Any

SARIF_SCHEMA_URL = "https://json.schemastore.org/sarif-2.1.0.json"
SARIF_VERSION = "2.1.0"
TOOL_NAME = "ai-pr-cost-guard"
TOOL_INFO_URI = "https://github.com/ai-pr-cost-guard/ai-pr-cost-guard"
STICKY_COMMENT_MARKER = "<!-- ai-pr-cost-guard:sticky-comment -->"

_SEVERITY_TO_SARIF_LEVEL: dict[str, str] = {
    "CRITICAL": "error",
    "HIGH": "error",
    "ERROR": "error",
    "MEDIUM": "warning",
    "MODERATE": "warning",
    "WARN": "warning",
    "WARNING": "warning",
    "LOW": "note",
    "INFO": "note",
    "NOTE": "note",
}

_SEVERITY_TO_SECURITY_SCORE: dict[str, str] = {
    "CRITICAL": "9.5",
    "HIGH": "8.0",
    "ERROR": "8.0",
    "MEDIUM": "5.5",
    "MODERATE": "5.5",
    "WARN": "5.5",
    "WARNING": "5.5",
    "LOW": "2.5",
    "INFO": "1.0",
    "NOTE": "1.0",
}

_SEVERITY_ORDER: dict[str, int] = {
    "CRITICAL": 0,
    "HIGH": 1,
    "ERROR": 1,
    "MEDIUM": 2,
    "MODERATE": 2,
    "WARN": 2,
    "WARNING": 2,
    "LOW": 3,
    "INFO": 4,
    "NOTE": 4,
}

_KNOWN_RULES: dict[str, dict[str, Any]] = {
    "COST-001": {
        "name": "ExposedLLMApiKey",
        "shortDescription": "Exposed LLM provider API key detected",
        "fullDescription": (
            "Hardcoded OpenAI, Anthropic, Google Gemini, or other LLM API credentials "
            "can be abused for unauthorized high-volume API spend."
        ),
        "defaultLevel": "error",
        "tags": ["finops", "security", "secrets", "ai-cost-guard"],
    },
    "COST-002": {
        "name": "UnboundedLLMLoopOrRetry",
        "shortDescription": "LLM SDK call inside unbounded loop or retry",
        "fullDescription": (
            "Invoking an LLM inside an unbounded loop or retry decorator without an explicit "
            "iteration cap risks runaway token consumption and billing spikes."
        ),
        "defaultLevel": "error",
        "tags": ["finops", "reliability", "ai-cost-guard"],
    },
    "COST-003": {
        "name": "MissingOrExcessiveOutputTokenCap",
        "shortDescription": "Missing, invalid, or policy-exceeding output token cap",
        "fullDescription": (
            "LLM calls without a bounded max_tokens / max_output_tokens limit can generate "
            "unpredictably large responses and inflate per-request spend."
        ),
        "defaultLevel": "warning",
        "tags": ["finops", "cost-control", "ai-cost-guard"],
    },
    "COST-004": {
        "name": "MissingFiniteTimeout",
        "shortDescription": "Missing finite timeout on LLM client or request",
        "fullDescription": (
            "Omitting a finite timeout on LLM clients or per-request calls can leave workers "
            "hanging and trigger duplicate retries."
        ),
        "defaultLevel": "note",
        "tags": ["finops", "reliability", "ai-cost-guard"],
    },
}


def _normalize_severity(raw: Any) -> str:
    sev = str(raw or "LOW").strip().upper()
    return sev if sev else "LOW"


def _severity_to_level(severity: str) -> str:
    return _SEVERITY_TO_SARIF_LEVEL.get(severity, "note")


def _normalize_uri(raw_path: Any) -> str:
    path = str(raw_path or "unknown").strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path or "unknown"


def _positive_int(value: Any, default: int | None = None) -> int | None:
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= 1 else default


def _extract_rule_id(finding: dict[str, Any]) -> str:
    for key in ("rule", "rule_id", "ruleId", "id"):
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


def _build_fingerprint(rule_id: str, uri: str, start_line: int, message: str) -> str:
    payload = f"{rule_id}:{uri}:{start_line}:{message}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:32]


def _build_rule_descriptor(rule_id: str, severity: str, fallback_message: str) -> dict[str, Any]:
    known = _KNOWN_RULES.get(rule_id)
    if known:
        name = known["name"]
        short_desc = known["shortDescription"]
        full_desc = known["fullDescription"]
        level = known["defaultLevel"]
        tags = list(known["tags"])
    else:
        name = "".join(part.capitalize() for part in rule_id.replace("-", "_").split("_") if part) or "CostGuardRule"
        short_desc = f"FinOps rule {rule_id}"
        full_desc = fallback_message
        level = _severity_to_level(severity)
        tags = ["finops", "ai-cost-guard"]

    return {
        "id": rule_id,
        "name": name,
        "shortDescription": {"text": short_desc},
        "fullDescription": {"text": full_desc},
        "defaultConfiguration": {"level": level},
        "properties": {
            "tags": tags,
            "precision": "high",
            "security-severity": _SEVERITY_TO_SECURITY_SCORE.get(severity, "2.5"),
        },
    }


def findings_to_sarif(findings: list[dict], version: str = "0.3.0") -> dict:
    """Convert AI PR Cost Guard findings into a valid SARIF 2.1.0 document.

    Args:
        findings: Sequence of finding dictionaries (e.g. ``rule``, ``severity``,
            ``file``, ``line``, ``message``, and optional ``suggested_fix``,
            ``column``, ``end_line``, ``end_column``, ``snippet``).
        version: Tool semantic version string to embed in the SARIF driver metadata.

    Returns:
        A JSON-serializable dictionary conforming to SARIF 2.1.0.
    """
    rules: list[dict[str, Any]] = []
    rule_index_by_id: dict[str, int] = {}
    results: list[dict[str, Any]] = []

    for finding in findings or []:
        if not isinstance(finding, dict):
            continue

        rule_id = _extract_rule_id(finding)
        severity = _normalize_severity(finding.get("severity"))
        level = _severity_to_level(severity)
        message = _extract_message(finding)
        suggested_fix = _extract_fix(finding)
        uri = _normalize_uri(finding.get("file") or finding.get("path") or finding.get("uri"))

        start_line = _positive_int(
            finding.get("line") if finding.get("line") is not None else finding.get("start_line"),
            default=1,
        )
        assert start_line is not None  # guaranteed by default=1

        start_col = _positive_int(
            finding.get("column")
            if finding.get("column") is not None
            else finding.get("start_column") or finding.get("col")
        )
        end_line = _positive_int(finding.get("end_line"))
        end_col = _positive_int(finding.get("end_column"))

        if rule_id not in rule_index_by_id:
            rule_index_by_id[rule_id] = len(rules)
            rules.append(_build_rule_descriptor(rule_id, severity, message))

        region: dict[str, Any] = {"startLine": start_line}
        if start_col is not None:
            region["startColumn"] = start_col
        if end_line is not None and end_line >= start_line:
            region["endLine"] = end_line
        if end_col is not None:
            region["endColumn"] = end_col
        if finding.get("snippet"):
            region["snippet"] = {"text": str(finding["snippet"])}

        full_message = f"{message} Suggested fix: {suggested_fix}" if suggested_fix else message

        result_properties: dict[str, Any] = {"severity": severity}
        if suggested_fix:
            result_properties["suggestedFix"] = suggested_fix
        for cost_key in ("estimated_monthly_usd", "monthly_cost_usd", "estimated_cost_usd"):
            if finding.get(cost_key) is not None:
                try:
                    result_properties[cost_key] = float(finding[cost_key])
                except (TypeError, ValueError):
                    pass

        results.append(
            {
                "ruleId": rule_id,
                "ruleIndex": rule_index_by_id[rule_id],
                "level": level,
                "message": {"text": full_message},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": uri},
                            "region": region,
                        }
                    }
                ],
                "partialFingerprints": {
                    "primaryLocationLineHash": _build_fingerprint(
                        rule_id, uri, start_line, message
                    )
                },
                "properties": result_properties,
            }
        )

    return {
        "$schema": SARIF_SCHEMA_URL,
        "version": SARIF_VERSION,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": TOOL_NAME,
                        "version": str(version),
                        "informationUri": TOOL_INFO_URI,
                        "rules": rules,
                    }
                },
                "results": results,
            }
        ],
    }


def _escape_md_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\r\n", " ").replace("\n", " ").strip()


def _format_usd(amount: float) -> str:
    try:
        numeric = float(amount)
    except (TypeError, ValueError):
        numeric = 0.0
    if numeric < 0:
        return f"-${abs(numeric):,.2f}"
    return f"${numeric:,.2f}"


def render_pr_markdown_comment(
    findings: list[dict], monthly_projection_usd: float = 0.0
) -> str:
    """Render a deterministic GitHub PR sticky comment summarizing FinOps findings.

    Args:
        findings: Sequence of finding dictionaries.
        monthly_projection_usd: Estimated monthly LLM spend projection in USD.

    Returns:
        GitHub-flavored Markdown string prefixed with a sticky-comment HTML marker.
    """
    valid_findings = [f for f in (findings or []) if isinstance(f, dict)]

    counts: dict[str, int] = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}
    for finding in valid_findings:
        sev = _normalize_severity(finding.get("severity"))
        if sev == "ERROR":
            sev = "HIGH"
        elif sev in ("WARN", "WARNING", "MODERATE"):
            sev = "MEDIUM"
        elif sev in ("INFO", "NOTE"):
            sev = "LOW"
        counts[sev] = counts.get(sev, 0) + 1

    blocking_count = counts["CRITICAL"] + counts["HIGH"]
    if blocking_count > 0:
        status_text = f"Action Required (`{blocking_count}` high/critical finding(s))"
    elif valid_findings:
        status_text = f"Warnings Only (`{len(valid_findings)}` finding(s))"
    else:
        status_text = "Passed — No Cost Guard Violations"

    projection_str = _format_usd(monthly_projection_usd)

    lines: list[str] = [
        STICKY_COMMENT_MARKER,
        "## AI PR Cost Guard — FinOps Review",
        "",
        f"- **Status:** {status_text}",
        f"- **Projected Monthly LLM Spend:** `{projection_str} / month`",
        (
            f"- **Findings:** `{len(valid_findings)}` "
            f"(`CRITICAL: {counts['CRITICAL']}`, `HIGH: {counts['HIGH']}`, "
            f"`MEDIUM: {counts['MEDIUM']}`, `LOW: {counts['LOW']}`)"
        ),
        "",
    ]

    if not valid_findings:
        lines.append("No FinOps, secret-exposure, or unbounded LLM spend issues were detected in this PR.")
        return "\n".join(lines)

    sorted_findings = sorted(
        valid_findings,
        key=lambda item: (
            _SEVERITY_ORDER.get(_normalize_severity(item.get("severity")), 99),
            _normalize_uri(item.get("file") or item.get("path") or item.get("uri")),
            _positive_int(
                item.get("line") if item.get("line") is not None else item.get("start_line"),
                default=1,
            )
            or 1,
            _extract_rule_id(item),
        ),
    )

    lines.extend(
        [
            "### Findings",
            "",
            "| Severity | Rule | Location | Issue | Suggested Fix |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
    )

    for finding in sorted_findings:
        severity = _normalize_severity(finding.get("severity"))
        rule_id = _extract_rule_id(finding)
        uri = _normalize_uri(finding.get("file") or finding.get("path") or finding.get("uri"))
        line_no = _positive_int(
            finding.get("line") if finding.get("line") is not None else finding.get("start_line"),
            default=1,
        )
        location = f"`{_escape_md_cell(uri)}:{line_no}`"
        message = _escape_md_cell(_extract_message(finding))
        fix = _escape_md_cell(_extract_fix(finding)) or "—"
        lines.append(
            f"| **{severity}** | `{_escape_md_cell(rule_id)}` | {location} | {message} | {fix} |"
        )

    lines.extend(
        [
            "",
            "<sub>Generated automatically by <code>ai-pr-cost-guard</code>. "
            "Update the PR to refresh this sticky comment.</sub>",
        ]
    )

    return "\n".join(lines)


__all__ = [
    "SARIF_SCHEMA_URL",
    "SARIF_VERSION",
    "STICKY_COMMENT_MARKER",
    "findings_to_sarif",
    "render_pr_markdown_comment",
]
