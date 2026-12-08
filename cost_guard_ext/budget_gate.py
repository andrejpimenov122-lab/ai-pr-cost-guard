"""Declarative FinOps budget policy gate for PR LLM cost estimates.

Evaluates static or token-modeled per-call LLM cost estimates against declarative
unit-cost (`max_cost_per_1k_requests_usd`), 30-day burn-rate (`max_monthly_projected_usd`),
model denylist (`blocked_models`), and output token ceiling (`require_max_tokens`)
guardrails using the Python 3.11+ standard library only.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import fnmatch
import math
from typing import Any

try:
    from .pricing_catalog import (
        MODEL_PRICING_2026,
        estimate_call_cost,
        suggest_lower_cost_alternatives,
    )
except ImportError:  # pragma: no cover - fallback when loaded outside package context
    try:
        from pricing_catalog import (  # type: ignore[no-redef]
            MODEL_PRICING_2026,
            estimate_call_cost,
            suggest_lower_cost_alternatives,
        )
    except ImportError:  # pragma: no cover
        MODEL_PRICING_2026 = {}
        estimate_call_cost = None  # type: ignore[assignment]
        suggest_lower_cost_alternatives = None  # type: ignore[assignment]

_DAYS_PER_MONTH = 30.0
_REQUESTS_PER_1K = 1000.0
_MAX_TOKENS_KEYS = ("max_tokens", "max_output_tokens", "max_completion_tokens")
_DIRECT_COST_KEYS = (
    "total_cost_usd",
    "cost_per_call_usd",
    "cost_usd",
    "estimated_cost_usd",
    "max_output_cost_usd",
)
_POLICY_KEYS = frozenset(
    {
        "max_cost_per_1k_requests_usd",
        "max_monthly_projected_usd",
        "blocked_models",
        "require_max_tokens",
    }
)


def _coerce_non_negative_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"{field_name} must be a non-negative number, got {type(value).__name__}")
    try:
        numeric = float(value)
    except ValueError as exc:
        raise ValueError(f"{field_name} must be a valid float, got {value!r}") from exc
    if math.isnan(numeric) or numeric < 0.0:
        raise ValueError(f"{field_name} must be non-negative and non-NaN, got {value!r}")
    return numeric


def _coerce_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
    raise ValueError(f"{field_name} must be a boolean, got {value!r}")


def _normalize_blocked_models(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        items = [part.strip() for part in raw.split(",")]
        return tuple(item for item in items if item)
    if isinstance(raw, Mapping) or not isinstance(raw, Iterable):
        raise TypeError(
            f"blocked_models must be a sequence or comma-separated string, got {type(raw).__name__}"
        )
    normalized: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise TypeError(f"blocked_models entries must be strings, got {type(item).__name__}")
        cleaned = item.strip()
        if cleaned:
            normalized.append(cleaned)
    return tuple(normalized)


@dataclass
class BudgetPolicy:
    """Declarative FinOps budget thresholds and model guardrails for PR gates."""

    max_cost_per_1k_requests_usd: float = 5.0
    max_monthly_projected_usd: float = 200.0
    blocked_models: tuple[str, ...] = ()
    require_max_tokens: bool = True

    def __post_init__(self) -> None:
        self.max_cost_per_1k_requests_usd = _coerce_non_negative_float(
            self.max_cost_per_1k_requests_usd, "max_cost_per_1k_requests_usd"
        )
        self.max_monthly_projected_usd = _coerce_non_negative_float(
            self.max_monthly_projected_usd, "max_monthly_projected_usd"
        )
        self.blocked_models = _normalize_blocked_models(self.blocked_models)
        self.require_max_tokens = _coerce_bool(self.require_max_tokens, "require_max_tokens")


def _extract_policy_section(data: Mapping[str, Any]) -> Mapping[str, Any]:
    """Resolve either a flat policy dictionary or nested budget policy table."""
    if any(key in data for key in _POLICY_KEYS):
        return data

    for section_key in ("budget_policy", "budget"):
        nested = data.get(section_key)
        if isinstance(nested, Mapping):
            return nested

    tool_section = data.get("tool")
    if isinstance(tool_section, Mapping):
        cg_section = tool_section.get("cost-guard", tool_section.get("cost_guard"))
        if isinstance(cg_section, Mapping):
            for section_key in ("budget_policy", "budget"):
                nested = cg_section.get(section_key)
                if isinstance(nested, Mapping):
                    return nested
            if any(key in cg_section for key in _POLICY_KEYS):
                return cg_section

    return data


def load_budget_policy(data: dict[str, Any]) -> BudgetPolicy:
    """Construct and validate a ``BudgetPolicy`` from a parsed config dictionary."""
    if not isinstance(data, Mapping):
        raise TypeError(f"Policy data must be a dict, got {type(data).__name__}")

    section = _extract_policy_section(data)
    defaults = BudgetPolicy()

    max_per_1k = (
        _coerce_non_negative_float(
            section["max_cost_per_1k_requests_usd"], "max_cost_per_1k_requests_usd"
        )
        if "max_cost_per_1k_requests_usd" in section
        and section["max_cost_per_1k_requests_usd"] is not None
        else defaults.max_cost_per_1k_requests_usd
    )
    max_monthly = (
        _coerce_non_negative_float(
            section["max_monthly_projected_usd"], "max_monthly_projected_usd"
        )
        if "max_monthly_projected_usd" in section
        and section["max_monthly_projected_usd"] is not None
        else defaults.max_monthly_projected_usd
    )
    blocked = (
        _normalize_blocked_models(section["blocked_models"])
        if "blocked_models" in section
        else defaults.blocked_models
    )
    require_max_tok = (
        _coerce_bool(section["require_max_tokens"], "require_max_tokens")
        if "require_max_tokens" in section and section["require_max_tokens"] is not None
        else defaults.require_max_tokens
    )

    return BudgetPolicy(
        max_cost_per_1k_requests_usd=max_per_1k,
        max_monthly_projected_usd=max_monthly,
        blocked_models=blocked,
        require_max_tokens=require_max_tok,
    )


def _split_provider_model(identifier: str) -> tuple[str | None, str]:
    lowered = identifier.strip().lower()
    for sep in ("/", ":"):
        if sep in lowered:
            provider, bare = lowered.split(sep, 1)
            return provider.strip() or None, bare.strip()
    return None, lowered


def _match_blocked_model(model: str | None, blocked_models: tuple[str, ...]) -> str | None:
    """Return the first matching blocked pattern for ``model``, or ``None``."""
    if not model or not isinstance(model, str) or not blocked_models:
        return None
    raw_lower = model.strip().lower()
    if not raw_lower or raw_lower == "dynamic/unknown":
        return None

    model_provider, bare_model = _split_provider_model(raw_lower)
    if model_provider is None and bare_model in MODEL_PRICING_2026:
        model_provider = str(MODEL_PRICING_2026[bare_model].get("provider", "")).lower() or None

    for pattern in blocked_models:
        pat_lower = pattern.strip().lower()
        if not pat_lower:
            continue
        has_wildcard = any(ch in pat_lower for ch in "*?[]")
        pat_provider, bare_pat = _split_provider_model(pat_lower)

        if pat_provider is not None:
            candidates = [raw_lower]
            if model_provider:
                candidates.append(f"{model_provider}/{bare_model}")
                candidates.append(f"{model_provider}:{bare_model}")
            if has_wildcard:
                if any(fnmatch.fnmatchcase(cand, pat_lower) for cand in candidates):
                    return pattern
            elif pat_lower in candidates:
                return pattern
        else:
            candidates = [raw_lower, bare_model]
            if has_wildcard:
                if any(fnmatch.fnmatchcase(cand, bare_pat) for cand in candidates):
                    return pattern
            elif bare_pat in candidates:
                return pattern

    return None


def _is_positive_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and not math.isnan(value)
        and not math.isinf(value)
        and value > 0
    )


def _has_valid_max_tokens(est: Mapping[str, Any]) -> bool:
    """Check whether an estimate declares an explicit positive output token cap.

    Recognizes ``max_tokens``, ``max_output_tokens``, ``max_completion_tokens``,
    and boolean ``has_max_tokens`` flags, as well as ``bounded_status`` from
    ``cost_guard.py``.
    """
    if est.get("bounded_status") == "MISSING_OUTPUT_CAP":
        return False

    present_caps = [est[key] for key in _MAX_TOKENS_KEYS if key in est]
    if "has_max_tokens" in est:
        flag = est["has_max_tokens"]
        if not flag:
            return False
        if present_caps:
            return all(_is_positive_number(val) for val in present_caps if val is not None) and any(
                _is_positive_number(val) for val in present_caps
            )
        return True

    if not present_caps:
        return False

    return any(_is_positive_number(val) for val in present_caps) and all(
        _is_positive_number(val) for val in present_caps if val is not None
    )


def _extract_estimate_cost_usd(est: Mapping[str, Any]) -> float:
    """Resolve single-request USD cost for an estimate record."""
    calls_multiplier = 1.0
    raw_calls = est.get("calls_per_request")
    if _is_positive_number(raw_calls):
        calls_multiplier = float(raw_calls)  # type: ignore[arg-type]

    loop_mult = est.get("loop_multiplier")
    numeric_loop = float(loop_mult) if _is_positive_number(loop_mult) else 1.0  # type: ignore[arg-type]

    for key in _DIRECT_COST_KEYS:
        if key in est and est[key] is not None:
            cost_val = _coerce_non_negative_float(est[key], key)
            if key == "max_output_cost_usd":
                # cost_guard._build_call_estimate already includes loop_multiplier.
                return cost_val * calls_multiplier
            return cost_val * numeric_loop * calls_multiplier

    if "cost_per_1k_requests_usd" in est and est["cost_per_1k_requests_usd"] is not None:
        per_1k = _coerce_non_negative_float(
            est["cost_per_1k_requests_usd"], "cost_per_1k_requests_usd"
        )
        return (per_1k / _REQUESTS_PER_1K) * numeric_loop * calls_multiplier

    model = est.get("model")
    if isinstance(model, str) and model.strip() and estimate_call_cost is not None:
        in_tok_raw = est.get("input_tokens", 0)
        cached_tok_raw = est.get("cached_input_tokens", 0)
        out_tok_raw = est.get("output_tokens")
        if out_tok_raw is None:
            for cap_key in _MAX_TOKENS_KEYS:
                if _is_positive_number(est.get(cap_key)):
                    out_tok_raw = int(est[cap_key])
                    break
        if out_tok_raw is None:
            out_tok_raw = 0

        if (
            isinstance(in_tok_raw, (int, float))
            and not isinstance(in_tok_raw, bool)
            and isinstance(out_tok_raw, (int, float))
            and not isinstance(out_tok_raw, bool)
            and isinstance(cached_tok_raw, (int, float))
            and not isinstance(cached_tok_raw, bool)
            and (in_tok_raw > 0 or out_tok_raw > 0)
        ):
            try:
                priced = estimate_call_cost(
                    model=model,
                    input_tokens=max(0, int(in_tok_raw)),
                    output_tokens=max(0, int(out_tok_raw)),
                    cached_input_tokens=max(0, min(int(in_tok_raw), int(cached_tok_raw))),
                )
                return float(priced["total_cost_usd"]) * numeric_loop * calls_multiplier
            except ValueError:
                return 0.0

    return 0.0


def _build_recommendations(
    models_seen: list[str],
    policy: BudgetPolicy,
) -> list[dict[str, Any]]:
    if suggest_lower_cost_alternatives is None:
        return []

    recommendations: list[dict[str, Any]] = []
    seen_canonical: set[str] = set()
    for model in models_seen:
        key = model.strip().lower()
        if not key or key == "dynamic/unknown" or key in seen_canonical:
            continue
        seen_canonical.add(key)
        try:
            alternatives = suggest_lower_cost_alternatives(model, max_results=5)
        except ValueError:
            continue
        allowed_alts = [
            alt
            for alt in alternatives
            if _match_blocked_model(str(alt.get("model", "")), policy.blocked_models) is None
        ][:3]
        if allowed_alts:
            recommendations.append({"for_model": model, "alternatives": allowed_alts})
    return recommendations


def evaluate_pr_estimates(
    estimates: list[dict[str, Any]],
    policy: BudgetPolicy,
    daily_requests: int = 1000,
) -> dict[str, Any]:
    """Evaluate PR LLM call estimates against a ``BudgetPolicy``.

    Accepts estimate dictionaries produced by ``pricing_catalog.estimate_call_cost``,
    ``cost_guard.ScanResult.call_estimates``, or custom dictionaries containing
    ``model``, ``total_cost_usd`` (or ``cost_usd`` / ``max_output_cost_usd``), and
    ``max_tokens`` (or ``max_output_tokens`` / ``max_completion_tokens`` /
    ``has_max_tokens``).
    """
    if not isinstance(policy, BudgetPolicy):
        raise TypeError(f"policy must be a BudgetPolicy instance, got {type(policy).__name__}")
    if isinstance(daily_requests, bool) or not isinstance(daily_requests, int) or daily_requests < 0:
        raise ValueError(f"daily_requests must be a non-negative integer, got {daily_requests!r}")
    if not isinstance(estimates, (list, tuple)):
        raise TypeError(f"estimates must be a list of dicts, got {type(estimates).__name__}")

    per_request_total = 0.0
    violations: list[dict[str, Any]] = []
    blocked_models_found: list[str] = []
    missing_max_tokens_count = 0
    models_seen: list[str] = []

    for idx, est in enumerate(estimates):
        if not isinstance(est, Mapping):
            raise TypeError(f"Each estimate must be a dict, got {type(est).__name__} at index {idx}")

        raw_model = est.get("model")
        model_str = str(raw_model).strip() if raw_model is not None else ""
        if model_str:
            models_seen.append(model_str)

        per_request_total += _extract_estimate_cost_usd(est)

        if est.get("bounded_status") == "UNBOUNDED_LOOP" or est.get("loop_multiplier") == "unbounded":
            violations.append(
                {
                    "rule": "BUDGET-005",
                    "type": "unbounded_loop",
                    "severity": "HIGH",
                    "estimate_index": idx,
                    "model": model_str or "unknown",
                    "file": est.get("file"),
                    "line": est.get("line"),
                    "message": (
                        f"Estimate #{idx} (model '{model_str or 'unknown'}') executes inside an "
                        "unbounded loop, preventing a finite cost ceiling."
                    ),
                }
            )

        matched_block = _match_blocked_model(model_str, policy.blocked_models)
        if matched_block is not None:
            if model_str not in blocked_models_found:
                blocked_models_found.append(model_str)
            violations.append(
                {
                    "rule": "BUDGET-003",
                    "type": "blocked_model",
                    "severity": "HIGH",
                    "estimate_index": idx,
                    "model": model_str,
                    "matched_pattern": matched_block,
                    "file": est.get("file"),
                    "line": est.get("line"),
                    "message": (
                        f"Model '{model_str}' is disallowed by budget policy "
                        f"(matched blocked_models entry '{matched_block}')."
                    ),
                }
            )

        if not _has_valid_max_tokens(est):
            missing_max_tokens_count += 1
            if policy.require_max_tokens:
                violations.append(
                    {
                        "rule": "BUDGET-004",
                        "type": "missing_max_tokens",
                        "severity": "MEDIUM",
                        "estimate_index": idx,
                        "model": model_str or "unknown",
                        "file": est.get("file"),
                        "line": est.get("line"),
                        "message": (
                            f"Estimate #{idx} (model '{model_str or 'unknown'}') is missing a "
                            "positive max_tokens / max_output_tokens cap."
                        ),
                    }
                )

    per_request_cost_usd = round(per_request_total, 8)
    cost_per_1k_requests_usd = round(per_request_total * _REQUESTS_PER_1K, 8)
    daily_projected_usd = round(per_request_total * daily_requests, 8)
    monthly_projected_usd = round(daily_projected_usd * _DAYS_PER_MONTH, 8)

    if cost_per_1k_requests_usd > policy.max_cost_per_1k_requests_usd:
        violations.insert(
            0,
            {
                "rule": "BUDGET-001",
                "type": "max_cost_per_1k_exceeded",
                "severity": "HIGH",
                "actual_usd": cost_per_1k_requests_usd,
                "limit_usd": policy.max_cost_per_1k_requests_usd,
                "message": (
                    f"Cost per 1,000 requests (${cost_per_1k_requests_usd:.4f}) exceeds policy "
                    f"limit (${policy.max_cost_per_1k_requests_usd:.4f})."
                ),
            },
        )

    if monthly_projected_usd > policy.max_monthly_projected_usd:
        insert_pos = 1 if violations and violations[0]["rule"] == "BUDGET-001" else 0
        violations.insert(
            insert_pos,
            {
                "rule": "BUDGET-002",
                "type": "max_monthly_projected_exceeded",
                "severity": "HIGH",
                "actual_usd": monthly_projected_usd,
                "limit_usd": policy.max_monthly_projected_usd,
                "daily_requests": daily_requests,
                "message": (
                    f"Projected 30-day monthly spend (${monthly_projected_usd:.2f} at "
                    f"{daily_requests} req/day) exceeds policy limit "
                    f"(${policy.max_monthly_projected_usd:.2f})."
                ),
            },
        )

    needs_recommendations = any(
        v["rule"] in {"BUDGET-001", "BUDGET-002", "BUDGET-003"} for v in violations
    )
    recommendations = _build_recommendations(models_seen, policy) if needs_recommendations else []
    passed = len(violations) == 0

    return {
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
        "estimate_count": len(estimates),
        "daily_requests": daily_requests,
        "per_request_cost_usd": per_request_cost_usd,
        "cost_per_1k_requests_usd": cost_per_1k_requests_usd,
        "daily_projected_usd": daily_projected_usd,
        "monthly_projected_usd": monthly_projected_usd,
        "blocked_models_found": blocked_models_found,
        "missing_max_tokens_count": missing_max_tokens_count,
        "violations": violations,
        "recommendations": recommendations,
        "policy": {
            "max_cost_per_1k_requests_usd": policy.max_cost_per_1k_requests_usd,
            "max_monthly_projected_usd": policy.max_monthly_projected_usd,
            "blocked_models": list(policy.blocked_models),
            "require_max_tokens": policy.require_max_tokens,
        },
    }


__all__ = [
    "BudgetPolicy",
    "load_budget_policy",
    "evaluate_pr_estimates",
]
