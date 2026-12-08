"""GitHub Code Scanning SARIF 2.1.0 upload size and deduplication optimizer.

Enforces GitHub Code Scanning upload constraints (hard 5,000-result ceiling,
configurable ``max_results`` cap, and 10 MB uncompressed payload ceiling) with
deterministic SHA-256 fingerprint deduplication, severity/cost-aware retention,
and consistent ``tool.driver.rules`` / ``ruleIndex`` compaction.

Uses only the Python 3.11+ standard library.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any

SARIF_SCHEMA_URL = "https://json.schemastore.org/sarif-2.1.0.json"
SARIF_VERSION = "2.1.0"
GITHUB_MAX_RESULTS = 5000
GITHUB_MAX_SARIF_BYTES = 10_000_000  # 10 MB uncompressed ceiling (also < 10 MiB)

_LEVEL_RANK: dict[str, int] = {
    "error": 0,
    "warning": 1,
    "note": 2,
    "none": 3,
}

_SEVERITY_RANK: dict[str, int] = {
    "BLOCKER": 0,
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
    "NONE": 5,
}

_LEVEL_DEFAULT_SEVERITY_RANK: dict[int, int] = {
    0: 1,  # error -> HIGH
    1: 2,  # warning -> MEDIUM
    2: 3,  # note -> LOW
    3: 5,  # none -> NONE
}

_COST_PROPERTY_KEYS = (
    "estimated_monthly_usd",
    "monthly_cost_usd",
    "estimated_cost_usd",
)

_BULKY_RUN_KEYS = (
    "artifacts",
    "invocations",
    "webRequests",
    "webResponses",
    "threadFlowLocations",
    "graphs",
    "logicalLocations",
    "conversion",
    "externalPropertyFileReferences",
)

_BULKY_RESULT_KEYS = (
    "codeFlows",
    "graphs",
    "graphTraversals",
    "stacks",
    "attachments",
    "fixes",
    "webRequest",
    "webResponse",
    "provenance",
    "suppressions",
)


@dataclass(frozen=True)
class _RankedCandidate:
    sort_key: tuple[int, int, float, float, str, int, int, str, str, int, int]
    run_idx: int
    orig_idx: int
    canonical_rule_id: str
    fingerprint: str
    raw_result: dict[str, Any]


def _positive_int(value: Any, default: int | None = None) -> int | None:
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, float) and (
        math.isnan(value) or math.isinf(value) or not value.is_integer()
    ):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= 1 else default


def _finite_float(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(parsed) or math.isinf(parsed):
        return default
    return parsed


def _normalize_uri(raw_uri: Any) -> str:
    uri = str(raw_uri or "").strip().replace("\\", "/")
    if "://" not in uri:
        while uri.startswith("./") or uri.startswith("/"):
            uri = uri[2:] if uri.startswith("./") else uri[1:]
    return uri or "unknown"


def _extract_primary_location(result: dict[str, Any]) -> tuple[str, int, int | None]:
    locations = result.get("locations")
    if isinstance(locations, list) and locations:
        first_loc = locations[0]
        if isinstance(first_loc, dict):
            phys = first_loc.get("physicalLocation")
            if isinstance(phys, dict):
                artifact = phys.get("artifactLocation")
                raw_uri = artifact.get("uri") if isinstance(artifact, dict) else None
                uri = _normalize_uri(raw_uri)

                region = phys.get("region")
                if isinstance(region, dict):
                    start_line = _positive_int(region.get("startLine"), default=1)
                    assert start_line is not None
                    start_col = _positive_int(region.get("startColumn"))
                    return uri, start_line, start_col
                return uri, 1, None
    return "unknown", 1, None


def _extract_message_text(result: dict[str, Any]) -> str:
    msg = result.get("message")
    if isinstance(msg, dict):
        for key in ("text", "markdown", "id"):
            val = msg.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    elif isinstance(msg, str) and msg.strip():
        return msg.strip()
    return ""


def _extract_existing_fingerprint(result: dict[str, Any]) -> str | None:
    for field in ("partialFingerprints", "fingerprints"):
        fp_map = result.get(field)
        if not isinstance(fp_map, dict) or not fp_map:
            continue
        primary = fp_map.get("primaryLocationLineHash")
        if isinstance(primary, str) and primary.strip():
            return primary.strip()
        pairs = sorted(
            (str(k).strip(), str(v).strip())
            for k, v in fp_map.items()
            if k is not None and v is not None and str(k).strip() and str(v).strip()
        )
        if len(pairs) == 1 and len(pairs[0][1]) <= 128:
            return pairs[0][1]
        if pairs:
            joined = "|".join(f"{k}={v}" for k, v in pairs)
            return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:32]
    return None


def compute_result_fingerprint(
    result: dict[str, Any], resolved_rule_id: str = ""
) -> str:
    """Return an existing or deterministically computed SHA-256 SARIF fingerprint."""
    existing = _extract_existing_fingerprint(result)
    if existing:
        return existing

    raw_rule = resolved_rule_id or str(result.get("ruleId") or "").strip()
    norm_rule = raw_rule.upper() if raw_rule else "COST-GENERIC"
    uri, start_line, start_col = _extract_primary_location(result)
    message = _extract_message_text(result)

    if start_col is not None:
        payload = f"{norm_rule}:{uri}:{start_line}:{start_col}:{message}"
    else:
        payload = f"{norm_rule}:{uri}:{start_line}:{message}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def _index_driver_rules(
    run: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    tool = run.get("tool")
    driver = tool.get("driver") if isinstance(tool, dict) else None
    raw_rules = driver.get("rules") if isinstance(driver, dict) else None

    ordered_rules: list[dict[str, Any]] = []
    exact_by_id: dict[str, dict[str, Any]] = {}
    upper_by_id: dict[str, dict[str, Any]] = {}

    if isinstance(raw_rules, list):
        for item in raw_rules:
            if not isinstance(item, dict):
                continue
            ordered_rules.append(item)
            raw_id = item.get("id")
            if raw_id is not None and str(raw_id).strip():
                clean_id = str(raw_id).strip()
                exact_by_id.setdefault(clean_id, item)
                upper_by_id.setdefault(clean_id.upper(), item)

    return ordered_rules, exact_by_id, upper_by_id


def _resolve_rule_for_result(
    result: dict[str, Any],
    ordered_rules: list[dict[str, Any]],
    exact_by_id: dict[str, dict[str, Any]],
    upper_by_id: dict[str, dict[str, Any]],
) -> tuple[str, dict[str, Any] | None]:
    raw_rule_id = result.get("ruleId")
    if raw_rule_id is not None and str(raw_rule_id).strip():
        candidate_id = str(raw_rule_id).strip()
        matched = exact_by_id.get(candidate_id) or upper_by_id.get(candidate_id.upper())
        if matched is not None:
            return str(matched["id"]).strip(), matched
        return candidate_id, None

    raw_idx = result.get("ruleIndex")
    if not isinstance(raw_idx, bool) and isinstance(raw_idx, int):
        if 0 <= raw_idx < len(ordered_rules):
            matched = ordered_rules[raw_idx]
            matched_id = matched.get("id")
            if matched_id is not None and str(matched_id).strip():
                return str(matched_id).strip(), matched

    return "", None


def _build_priority_key(
    result: dict[str, Any],
    matched_rule: dict[str, Any] | None,
    canonical_rule_id: str,
    fingerprint: str,
    run_idx: int,
    orig_idx: int,
) -> tuple[int, int, float, float, str, int, int, str, str, int, int]:
    raw_level = result.get("level")
    if not (isinstance(raw_level, str) and raw_level.strip()) and matched_rule:
        default_cfg = matched_rule.get("defaultConfiguration")
        if isinstance(default_cfg, dict):
            raw_level = default_cfg.get("level")
    norm_level = str(raw_level or "warning").strip().lower()
    level_rank = _LEVEL_RANK.get(norm_level, 2)

    props = result.get("properties") if isinstance(result.get("properties"), dict) else {}
    raw_sev = props.get("severity")
    if isinstance(raw_sev, str) and raw_sev.strip():
        sev_rank = _SEVERITY_RANK.get(
            raw_sev.strip().upper(),
            _LEVEL_DEFAULT_SEVERITY_RANK.get(level_rank, 3),
        )
    else:
        sev_rank = _LEVEL_DEFAULT_SEVERITY_RANK.get(level_rank, 3)

    max_cost = 0.0
    for cost_key in _COST_PROPERTY_KEYS:
        if cost_key in props:
            max_cost = max(max_cost, _finite_float(props.get(cost_key), 0.0))

    sec_score = 0.0
    if isinstance(props.get("security-severity"), (int, float, str)):
        sec_score = max(sec_score, _finite_float(props.get("security-severity"), 0.0))
    if matched_rule and isinstance(matched_rule.get("properties"), dict):
        sec_score = max(
            sec_score,
            _finite_float(matched_rule["properties"].get("security-severity"), 0.0),
        )

    uri, start_line, start_col = _extract_primary_location(result)
    norm_rule_upper = canonical_rule_id.upper() if canonical_rule_id else "COST-GENERIC"

    return (
        level_rank,
        sev_rank,
        -max_cost,
        -sec_score,
        uri,
        start_line,
        start_col if start_col is not None else 0,
        norm_rule_upper,
        fingerprint,
        run_idx,
        orig_idx,
    )


def _normalize_result_copy(
    raw_result: dict[str, Any],
    canonical_rule_id: str,
    fingerprint: str,
) -> dict[str, Any]:
    res = copy.deepcopy(raw_result)
    if canonical_rule_id:
        res["ruleId"] = canonical_rule_id

    locations = res.get("locations")
    if isinstance(locations, list):
        for loc in locations:
            if not isinstance(loc, dict):
                continue
            phys = loc.get("physicalLocation")
            if not isinstance(phys, dict):
                continue
            artifact = phys.get("artifactLocation")
            if isinstance(artifact, dict) and "uri" in artifact:
                artifact["uri"] = _normalize_uri(artifact.get("uri"))

    pf = res.get("partialFingerprints")
    if not isinstance(pf, dict):
        res["partialFingerprints"] = {"primaryLocationLineHash": fingerprint}
    else:
        existing_primary = pf.get("primaryLocationLineHash")
        if not (isinstance(existing_primary, str) and existing_primary.strip()):
            pf["primaryLocationLineHash"] = fingerprint
        else:
            pf["primaryLocationLineHash"] = existing_primary.strip()

    return res


def _truncate_str(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    if limit <= 3:
        return value[:limit]
    return value[: limit - 3] + "..."


def _serialized_size_bytes(doc: dict[str, Any]) -> int:
    return len(json.dumps(doc, ensure_ascii=True).encode("utf-8"))


def _assemble_document(
    base_top: dict[str, Any],
    run_templates: list[dict[str, Any]],
    run_rule_maps: list[tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]], bool]],
    selected_candidates: list[_RankedCandidate],
    prune_empty_rules: bool = False,
) -> dict[str, Any]:
    doc = copy.deepcopy(base_top)
    grouped: list[list[_RankedCandidate]] = [[] for _ in run_templates]
    for cand in selected_candidates:
        grouped[cand.run_idx].append(cand)

    out_runs: list[dict[str, Any]] = []
    for run_idx, run_tpl in enumerate(run_templates):
        run_copy = copy.deepcopy(run_tpl)
        ordered_rules, exact_by_id, upper_by_id, orig_had_results = run_rule_maps[run_idx]
        cands = grouped[run_idx]

        out_results: list[dict[str, Any]] = []
        new_rules: list[dict[str, Any]] = []
        new_rule_idx: dict[str, int] = {}

        if not cands and not orig_had_results and not prune_empty_rules:
            for rule_obj in ordered_rules:
                raw_id = rule_obj.get("id")
                if raw_id is not None and str(raw_id).strip():
                    cid = str(raw_id).strip()
                    if cid not in new_rule_idx:
                        new_rule_idx[cid] = len(new_rules)
                        new_rules.append(copy.deepcopy(rule_obj))
        else:
            for cand in cands:
                res_copy = _normalize_result_copy(
                    cand.raw_result, cand.canonical_rule_id, cand.fingerprint
                )
                matched = (
                    exact_by_id.get(cand.canonical_rule_id)
                    or upper_by_id.get(cand.canonical_rule_id.upper())
                    if cand.canonical_rule_id
                    else None
                )
                if matched is not None:
                    cid = str(matched["id"]).strip()
                    res_copy["ruleId"] = cid
                    if cid not in new_rule_idx:
                        new_rule_idx[cid] = len(new_rules)
                        new_rules.append(copy.deepcopy(matched))
                    res_copy["ruleIndex"] = new_rule_idx[cid]
                else:
                    res_copy.pop("ruleIndex", None)
                out_results.append(res_copy)

        tool = run_copy.get("tool")
        if not isinstance(tool, dict):
            tool = {"driver": {"name": "ai-pr-cost-guard", "rules": new_rules}}
            run_copy["tool"] = tool
        else:
            driver = tool.get("driver")
            if not isinstance(driver, dict):
                tool["driver"] = {"name": "ai-pr-cost-guard", "rules": new_rules}
            elif "rules" in driver or new_rules:
                driver["rules"] = new_rules

        run_copy["results"] = out_results
        out_runs.append(run_copy)

    doc["runs"] = out_runs
    return doc


def _apply_moderate_payload_trim(doc: dict[str, Any]) -> None:
    """Trim bulky metadata, oversized snippets, and verbose messages in-place."""
    for run in doc.get("runs", []):
        if not isinstance(run, dict):
            continue
        for key in _BULKY_RUN_KEYS:
            run.pop(key, None)

        driver = run.get("tool", {}).get("driver") if isinstance(run.get("tool"), dict) else None
        if isinstance(driver, dict) and isinstance(driver.get("rules"), list):
            for rule in driver["rules"]:
                if not isinstance(rule, dict):
                    continue
                for desc_key in ("shortDescription", "fullDescription", "help"):
                    desc = rule.get(desc_key)
                    if isinstance(desc, dict):
                        for tkey in ("text", "markdown"):
                            if isinstance(desc.get(tkey), str):
                                desc[tkey] = _truncate_str(desc[tkey], 512)

        for res in run.get("results", []):
            if not isinstance(res, dict):
                continue
            for bkey in _BULKY_RESULT_KEYS:
                res.pop(bkey, None)

            msg = res.get("message")
            if isinstance(msg, dict):
                if isinstance(msg.get("text"), str):
                    msg["text"] = _truncate_str(msg["text"], 1000)
                    msg.pop("markdown", None)
                elif isinstance(msg.get("markdown"), str):
                    msg["markdown"] = _truncate_str(msg["markdown"], 1000)

            locs = res.get("locations")
            if isinstance(locs, list) and locs:
                del locs[1:]
                phys = locs[0].get("physicalLocation") if isinstance(locs[0], dict) else None
                if isinstance(phys, dict):
                    phys.pop("contextRegion", None)
                    region = phys.get("region")
                    if isinstance(region, dict):
                        snippet = region.get("snippet")
                        if isinstance(snippet, dict):
                            snippet.pop("rendered", None)
                            if isinstance(snippet.get("text"), str):
                                snippet["text"] = _truncate_str(snippet["text"], 256)

            props = res.get("properties")
            if isinstance(props, dict):
                for pk, pv in list(props.items()):
                    if isinstance(pv, str):
                        props[pk] = _truncate_str(pv, 256)


def _apply_aggressive_payload_trim(doc: dict[str, Any]) -> None:
    """Strip snippets, non-essential result properties, and rule prose in-place."""
    for run in doc.get("runs", []):
        if not isinstance(run, dict):
            continue
        driver = run.get("tool", {}).get("driver") if isinstance(run.get("tool"), dict) else None
        if isinstance(driver, dict) and isinstance(driver.get("rules"), list):
            for rule in driver["rules"]:
                if not isinstance(rule, dict):
                    continue
                rule.pop("help", None)
                rule.pop("fullDescription", None)

        for res in run.get("results", []):
            if not isinstance(res, dict):
                continue
            res.pop("relatedLocations", None)
            msg = res.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("text"), str):
                msg["text"] = _truncate_str(msg["text"], 300)

            locs = res.get("locations")
            if isinstance(locs, list) and locs and isinstance(locs[0], dict):
                phys = locs[0].get("physicalLocation")
                if isinstance(phys, dict) and isinstance(phys.get("region"), dict):
                    phys["region"].pop("snippet", None)

            props = res.get("properties")
            if isinstance(props, dict):
                compact_props: dict[str, Any] = {}
                if "severity" in props and isinstance(props["severity"], str):
                    compact_props["severity"] = _truncate_str(props["severity"], 32)
                for cost_key in _COST_PROPERTY_KEYS:
                    if cost_key in props and isinstance(props[cost_key], (int, float)):
                        compact_props[cost_key] = props[cost_key]
                res["properties"] = compact_props


def compact_sarif_for_github(
    sarif_doc: dict,
    max_results: int = 1000,
) -> dict:
    """Deduplicate and compact a SARIF 2.1.0 document for GitHub Code Scanning.

    Enforces:
    - Deterministic fingerprint deduplication per run (using existing
      ``partialFingerprints`` / ``fingerprints`` or a SHA-256 location/message digest).
    - Result count cap ``min(max_results, 5000)`` retaining highest-severity and
      highest-cost findings in deterministic order.
    - Rule deduplication, unreferenced rule pruning, and valid ``ruleIndex`` updates.
    - GitHub Code Scanning's 10 MB uncompressed payload size limit via progressive
      field compaction followed by O(log N) binary search truncation if needed.

    Args:
        sarif_doc: Input SARIF 2.1.0 dictionary (never mutated).
        max_results: Desired maximum results to retain (default ``1000``, clamped
            to GitHub's ``5000`` ceiling). Must be a non-negative integer.

    Returns:
        A new, valid JSON-serializable SARIF 2.1.0 dictionary within GitHub limits.
    """
    if not isinstance(sarif_doc, dict):
        raise TypeError("sarif_doc must be a dict")
    if isinstance(max_results, bool) or not isinstance(max_results, int):
        raise TypeError("max_results must be an integer")
    if max_results < 0:
        raise ValueError("max_results must be non-negative")

    effective_max_results = min(max_results, GITHUB_MAX_RESULTS)

    base_top: dict[str, Any] = {}
    for k, v in sarif_doc.items():
        if k != "runs":
            base_top[k] = copy.deepcopy(v)
    if not isinstance(base_top.get("$schema"), str) or not base_top["$schema"].strip():
        base_top["$schema"] = SARIF_SCHEMA_URL
    if not isinstance(base_top.get("version"), str) or not base_top["version"].strip():
        base_top["version"] = SARIF_VERSION

    raw_runs = sarif_doc.get("runs")
    if not isinstance(raw_runs, list):
        raw_runs = []

    run_templates: list[dict[str, Any]] = []
    run_rule_maps: list[
        tuple[
            list[dict[str, Any]],
            dict[str, dict[str, Any]],
            dict[str, dict[str, Any]],
            bool,
        ]
    ] = []
    all_deduped: list[_RankedCandidate] = []

    for raw_run in raw_runs:
        if not isinstance(raw_run, dict):
            continue
        run_idx = len(run_templates)

        tpl: dict[str, Any] = {}
        for rk, rv in raw_run.items():
            if rk == "results":
                continue
            if rk == "tool" and isinstance(rv, dict):
                tool_copy: dict[str, Any] = {}
                for tk, tv in rv.items():
                    if tk == "driver" and isinstance(tv, dict):
                        drv_copy = {
                            dk: copy.deepcopy(dv)
                            for dk, dv in tv.items()
                            if dk != "rules"
                        }
                        if "rules" in tv:
                            drv_copy["rules"] = []
                        tool_copy["driver"] = drv_copy
                    else:
                        tool_copy[tk] = copy.deepcopy(tv)
                tpl["tool"] = tool_copy
            else:
                tpl[rk] = copy.deepcopy(rv)
        run_templates.append(tpl)

        ordered_rules, exact_by_id, upper_by_id = _index_driver_rules(raw_run)
        raw_results = raw_run.get("results")
        valid_raw_results = (
            [r for r in raw_results if isinstance(r, dict)]
            if isinstance(raw_results, list)
            else []
        )
        orig_had_results = len(valid_raw_results) > 0
        run_rule_maps.append((ordered_rules, exact_by_id, upper_by_id, orig_had_results))

        best_in_run: dict[tuple[str, str], _RankedCandidate] = {}
        for orig_idx, res in enumerate(valid_raw_results):
            canonical_rule_id, matched_rule = _resolve_rule_for_result(
                res, ordered_rules, exact_by_id, upper_by_id
            )
            fingerprint = compute_result_fingerprint(res, canonical_rule_id)
            dedup_key = (canonical_rule_id.upper(), fingerprint)
            sort_key = _build_priority_key(
                res,
                matched_rule,
                canonical_rule_id,
                fingerprint,
                run_idx,
                orig_idx,
            )
            candidate = _RankedCandidate(
                sort_key=sort_key,
                run_idx=run_idx,
                orig_idx=orig_idx,
                canonical_rule_id=canonical_rule_id,
                fingerprint=fingerprint,
                raw_result=res,
            )
            existing_cand = best_in_run.get(dedup_key)
            if existing_cand is None or candidate.sort_key < existing_cand.sort_key:
                best_in_run[dedup_key] = candidate

        all_deduped.extend(best_in_run.values())

    all_deduped.sort(key=lambda c: c.sort_key)
    selected = all_deduped[:effective_max_results]

    doc = _assemble_document(base_top, run_templates, run_rule_maps, selected)
    if _serialized_size_bytes(doc) <= GITHUB_MAX_SARIF_BYTES:
        return doc

    # Stage 2: Moderate field trimming (preserves all selected alerts).
    _apply_moderate_payload_trim(doc)
    if _serialized_size_bytes(doc) <= GITHUB_MAX_SARIF_BYTES:
        return doc

    # Stage 3: Aggressive snippet & property stripping (still preserves alert count).
    _apply_aggressive_payload_trim(doc)
    if _serialized_size_bytes(doc) <= GITHUB_MAX_SARIF_BYTES:
        return doc

    # Stage 4: Binary search maximum prefix of highest-priority alerts within 10 MB.
    trimmed_templates = copy.deepcopy(run_templates)
    for tpl in trimmed_templates:
        for key in _BULKY_RUN_KEYS:
            tpl.pop(key, None)

    def _build_slim_for_count(count: int) -> dict[str, Any]:
        candidate_doc = _assemble_document(
            base_top,
            trimmed_templates,
            run_rule_maps,
            selected[:count],
            prune_empty_rules=True,
        )
        _apply_moderate_payload_trim(candidate_doc)
        _apply_aggressive_payload_trim(candidate_doc)
        return candidate_doc

    lo = 0
    hi = len(selected)
    best_doc: dict[str, Any] | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        trial_doc = _build_slim_for_count(mid)
        if _serialized_size_bytes(trial_doc) <= GITHUB_MAX_SARIF_BYTES:
            best_doc = trial_doc
            lo = mid + 1
        else:
            hi = mid - 1

    if best_doc is not None:
        return best_doc

    # Stage 5: Pathological top-level metadata fallback.
    minimal_runs: list[dict[str, Any]] = []
    for tpl in trimmed_templates[:20]:
        drv = tpl.get("tool", {}).get("driver") if isinstance(tpl.get("tool"), dict) else {}
        name = _truncate_str(str((drv or {}).get("name") or "ai-pr-cost-guard"), 128)
        minimal_runs.append({"tool": {"driver": {"name": name, "rules": []}}, "results": []})
    return {
        "$schema": SARIF_SCHEMA_URL,
        "version": SARIF_VERSION,
        "runs": minimal_runs,
    }


__all__ = [
    "GITHUB_MAX_RESULTS",
    "GITHUB_MAX_SARIF_BYTES",
    "SARIF_SCHEMA_URL",
    "SARIF_VERSION",
    "compact_sarif_for_github",
    "compute_result_fingerprint",
]
