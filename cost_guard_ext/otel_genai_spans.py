"""OpenTelemetry GenAI span parser and FinOps cost breakdown estimator."""

from __future__ import annotations

import re
from typing import Any

from .pricing_catalog import MODEL_PRICING_2026, estimate_call_cost

_DATE_SUFFIX_RE = re.compile(r"-\d{4}-?\d{2}-?\d{2}$")

_INPUT_TOKEN_KEYS = ("gen_ai.usage.input_tokens", "gen_ai.usage.prompt_tokens")
_OUTPUT_TOKEN_KEYS = ("gen_ai.usage.output_tokens", "gen_ai.usage.completion_tokens")
_CACHED_TOKEN_KEYS = (
    "gen_ai.usage.cache_read.input_tokens",
    "gen_ai.usage.cached_input_tokens",
)
_MODEL_KEYS = ("gen_ai.request.model", "gen_ai.response.model")
_PROVIDER_KEYS = ("gen_ai.provider.name", "gen_ai.system")


def _decode_otlp_value(raw: Any) -> Any:
    """Unwrap an OTLP AnyValue dict if present, otherwise return raw."""
    if not isinstance(raw, dict):
        return raw
    for key in ("stringValue", "intValue", "doubleValue", "boolValue"):
        if key in raw:
            return raw[key]
    return raw


def _extract_attributes(span: dict[str, Any]) -> dict[str, Any]:
    """Normalize span attributes from flat dict, OTLP KV list, or top-level keys."""
    attrs: dict[str, Any] = {}
    raw_attrs = span.get("attributes")

    if isinstance(raw_attrs, dict):
        for k, v in raw_attrs.items():
            attrs[str(k)] = _decode_otlp_value(v)
    elif isinstance(raw_attrs, list):
        for item in raw_attrs:
            if isinstance(item, dict) and "key" in item:
                attrs[str(item["key"])] = _decode_otlp_value(item.get("value"))

    for key in (*_INPUT_TOKEN_KEYS, *_OUTPUT_TOKEN_KEYS, *_CACHED_TOKEN_KEYS, *_MODEL_KEYS, *_PROVIDER_KEYS):
        if key not in attrs and key in span:
            attrs[key] = _decode_otlp_value(span[key])

    return attrs


def _first_present(attrs: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in attrs and attrs[key] is not None:
            return attrs[key]
    return None


def _parse_token_count(value: Any, field_name: str) -> int:
    """Parse a non-negative integer token count from int, whole float, or numeric str."""
    if value is None:
        return 0
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a non-negative integer, got bool")
    if isinstance(value, int):
        count = value
    elif isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"{field_name} must be a whole number, got {value!r}")
        count = int(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return 0
        try:
            count = int(stripped)
        except ValueError as exc:
            raise ValueError(f"{field_name} must be an integer, got {value!r}") from exc
    else:
        raise ValueError(f"{field_name} must be an integer, got {type(value).__name__}")

    if count < 0:
        raise ValueError(f"{field_name} must be non-negative, got {count}")
    return count


def _resolve_candidate_model(raw_model: str) -> str | None:
    """Return a matching key in MODEL_PRICING_2026 or None if unknown."""
    candidate = raw_model.strip().lower()
    if not candidate:
        return None
    if candidate in MODEL_PRICING_2026:
        return candidate

    for sep in ("/", ":"):
        if sep in candidate:
            _, suffix = candidate.split(sep, 1)
            if suffix in MODEL_PRICING_2026:
                return suffix
            candidate = suffix

    stripped_date = _DATE_SUFFIX_RE.sub("", candidate)
    if stripped_date in MODEL_PRICING_2026:
        return stripped_date

    return None


def _empty_model_bucket(provider: str, priced: bool) -> dict[str, Any]:
    return {
        "provider": provider,
        "priced": priced,
        "span_count": 0,
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "input_cost_usd": 0.0,
        "cached_input_cost_usd": 0.0,
        "output_cost_usd": 0.0,
        "total_cost_usd": 0.0,
        "cache_savings_usd": 0.0,
    }


def _empty_provider_bucket() -> dict[str, Any]:
    return {
        "span_count": 0,
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "total_cost_usd": 0.0,
    }


def analyze_otel_genai_spans(spans: list[dict]) -> dict[str, Any]:
    """Parse OpenTelemetry GenAI spans into a FinOps cost breakdown.

    Supports standard OTel GenAI attributes (``gen_ai.usage.input_tokens``,
    ``gen_ai.usage.output_tokens``, ``gen_ai.request.model``) as well as
    ``gen_ai.response.model``, cached input token attributes, and OTLP
    key-value attribute lists. Non-GenAI spans without model or token
    attributes are counted in ``skipped_spans``.
    """
    if not isinstance(spans, list):
        raise TypeError("spans must be a list of dicts")

    by_model: dict[str, dict[str, Any]] = {}
    by_provider: dict[str, dict[str, Any]] = {}
    span_details: list[dict[str, Any]] = []
    unpriced_models: set[str] = set()

    genai_spans = 0
    priced_spans = 0
    unpriced_spans = 0
    skipped_spans = 0

    total_input_tokens = 0
    total_cached_input_tokens = 0
    total_output_tokens = 0
    total_input_cost = 0.0
    total_cached_cost = 0.0
    total_output_cost = 0.0
    total_cost = 0.0
    total_cache_savings = 0.0

    for idx, span in enumerate(spans):
        if not isinstance(span, dict):
            raise TypeError(f"spans[{idx}] must be a dict")

        attrs = _extract_attributes(span)
        raw_model = _first_present(attrs, _MODEL_KEYS)
        raw_input = _first_present(attrs, _INPUT_TOKEN_KEYS)
        raw_output = _first_present(attrs, _OUTPUT_TOKEN_KEYS)
        raw_cached = _first_present(attrs, _CACHED_TOKEN_KEYS)
        raw_provider = _first_present(attrs, _PROVIDER_KEYS)

        if raw_model is None and raw_input is None and raw_output is None and raw_cached is None:
            skipped_spans += 1
            continue

        genai_spans += 1
        input_tokens = _parse_token_count(raw_input, "gen_ai.usage.input_tokens")
        output_tokens = _parse_token_count(raw_output, "gen_ai.usage.output_tokens")
        cached_tokens = _parse_token_count(raw_cached, "gen_ai.usage.cache_read.input_tokens")
        if cached_tokens > input_tokens:
            cached_tokens = input_tokens

        model_str = str(raw_model).strip() if raw_model is not None else ""
        resolved_model = _resolve_candidate_model(model_str) if model_str else None
        fallback_provider = str(raw_provider).strip().lower() if raw_provider else "unknown"

        if resolved_model is not None:
            est = estimate_call_cost(
                model=resolved_model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_input_tokens=cached_tokens,
            )
            canonical_model = est["model"]
            provider = est["provider"]
            input_cost = est["input_cost_usd"]
            cached_cost = est["cached_input_cost_usd"]
            output_cost = est["output_cost_usd"]
            span_cost = est["total_cost_usd"]
            cache_savings = est["cache_savings_usd"]
            priced = True
            priced_spans += 1
        else:
            canonical_model = model_str or "unknown"
            provider = fallback_provider
            input_cost = 0.0
            cached_cost = 0.0
            output_cost = 0.0
            span_cost = 0.0
            cache_savings = 0.0
            priced = False
            unpriced_spans += 1
            if canonical_model:
                unpriced_models.add(canonical_model)

        span_total_tokens = input_tokens + output_tokens
        total_input_tokens += input_tokens
        total_cached_input_tokens += cached_tokens
        total_output_tokens += output_tokens
        total_input_cost += input_cost
        total_cached_cost += cached_cost
        total_output_cost += output_cost
        total_cost += span_cost
        total_cache_savings += cache_savings

        model_bucket = by_model.setdefault(
            canonical_model, _empty_model_bucket(provider=provider, priced=priced)
        )
        model_bucket["span_count"] += 1
        model_bucket["input_tokens"] += input_tokens
        model_bucket["cached_input_tokens"] += cached_tokens
        model_bucket["output_tokens"] += output_tokens
        model_bucket["total_tokens"] += span_total_tokens
        model_bucket["input_cost_usd"] = round(model_bucket["input_cost_usd"] + input_cost, 8)
        model_bucket["cached_input_cost_usd"] = round(
            model_bucket["cached_input_cost_usd"] + cached_cost, 8
        )
        model_bucket["output_cost_usd"] = round(model_bucket["output_cost_usd"] + output_cost, 8)
        model_bucket["total_cost_usd"] = round(model_bucket["total_cost_usd"] + span_cost, 8)
        model_bucket["cache_savings_usd"] = round(
            model_bucket["cache_savings_usd"] + cache_savings, 8
        )

        prov_bucket = by_provider.setdefault(provider, _empty_provider_bucket())
        prov_bucket["span_count"] += 1
        prov_bucket["input_tokens"] += input_tokens
        prov_bucket["cached_input_tokens"] += cached_tokens
        prov_bucket["output_tokens"] += output_tokens
        prov_bucket["total_tokens"] += span_total_tokens
        prov_bucket["total_cost_usd"] = round(prov_bucket["total_cost_usd"] + span_cost, 8)

        span_details.append({
            "span_id": span.get("span_id", span.get("spanId")),
            "trace_id": span.get("trace_id", span.get("traceId")),
            "name": span.get("name"),
            "model": canonical_model,
            "provider": provider,
            "priced": priced,
            "input_tokens": input_tokens,
            "cached_input_tokens": cached_tokens,
            "output_tokens": output_tokens,
            "total_tokens": span_total_tokens,
            "total_cost_usd": span_cost,
        })

    return {
        "currency": "USD",
        "total_spans": len(spans),
        "genai_spans": genai_spans,
        "priced_spans": priced_spans,
        "unpriced_spans": unpriced_spans,
        "skipped_spans": skipped_spans,
        "total_input_tokens": total_input_tokens,
        "total_cached_input_tokens": total_cached_input_tokens,
        "total_output_tokens": total_output_tokens,
        "total_tokens": total_input_tokens + total_output_tokens,
        "total_input_cost_usd": round(total_input_cost, 8),
        "total_cached_input_cost_usd": round(total_cached_cost, 8),
        "total_output_cost_usd": round(total_output_cost, 8),
        "total_cost_usd": round(total_cost, 8),
        "total_cache_savings_usd": round(total_cache_savings, 8),
        "by_model": by_model,
        "by_provider": by_provider,
        "unpriced_models": sorted(unpriced_models),
        "spans": span_details,
    }
