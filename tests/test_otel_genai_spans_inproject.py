"""In-project unit tests for cost_guard_ext.otel_genai_spans."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from cost_guard_ext.otel_genai_spans import (
    _decode_otlp_value,
    _extract_attributes,
    _parse_token_count,
    _resolve_candidate_model,
    analyze_otel_genai_spans,
)


# ---------------------------------------------------------------------------
# Helper unit tests
# ---------------------------------------------------------------------------


def test_decode_otlp_value_variants() -> None:
    assert _decode_otlp_value({"stringValue": "gpt-4o"}) == "gpt-4o"
    assert _decode_otlp_value({"intValue": 1200}) == 1200
    assert _decode_otlp_value({"doubleValue": 42.0}) == 42.0
    assert _decode_otlp_value({"boolValue": True}) is True
    assert _decode_otlp_value({"otherKey": "x"}) == {"otherKey": "x"}
    assert _decode_otlp_value("plain") == "plain"
    assert _decode_otlp_value(99) == 99


def test_extract_attributes_flat_dict_and_top_level_fallback() -> None:
    span = {
        "attributes": {
            "gen_ai.request.model": "gpt-4o-mini",
            "gen_ai.usage.input_tokens": {"intValue": "500"},
        },
        "gen_ai.usage.output_tokens": 120,
        # Should not overwrite attribute already present in attributes
        "gen_ai.request.model": "should-not-overwrite",
    }
    attrs = _extract_attributes(span)
    assert attrs["gen_ai.request.model"] == "gpt-4o-mini"
    assert attrs["gen_ai.usage.input_tokens"] == "500"
    assert attrs["gen_ai.usage.output_tokens"] == 120


def test_extract_attributes_otlp_kv_list() -> None:
    span = {
        "attributes": [
            {"key": "gen_ai.request.model", "value": {"stringValue": "claude-sonnet-4-6"}},
            {"key": "gen_ai.usage.input_tokens", "value": {"intValue": 1000}},
            {"key": "gen_ai.usage.output_tokens", "value": {"intValue": 250}},
            {"value": {"stringValue": "x"}},
            "not-a-dict",
        ]
    }
    attrs = _extract_attributes(span)
    assert attrs["gen_ai.request.model"] == "claude-sonnet-4-6"
    assert attrs["gen_ai.usage.input_tokens"] == 1000
    assert attrs["gen_ai.usage.output_tokens"] == 250
    assert len(attrs) == 3


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, 0),
        (0, 0),
        (42, 42),
        (100.0, 100),
        ("250", 250),
        ("  15  ", 15),
        ("   ", 0),
    ],
)
def test_parse_token_count_valid(raw: object, expected: int) -> None:
    assert _parse_token_count(raw, "gen_ai.usage.input_tokens") == expected


@pytest.mark.parametrize(
    "bad_value",
    [
        True,
        False,
        -1,
        -100.0,
        12.5,
        "12.5",
        "not-a-number",
        [100],
        {"tokens": 10},
    ],
)
def test_parse_token_count_invalid_raises_value_error(bad_value: object) -> None:
    with pytest.raises(ValueError):
        _parse_token_count(bad_value, "gen_ai.usage.input_tokens")


def test_resolve_candidate_model_variants() -> None:
    assert _resolve_candidate_model("gpt-4o") == "gpt-4o"
    assert _resolve_candidate_model("  GPT-4O-MINI ") == "gpt-4o-mini"
    assert _resolve_candidate_model("openai/gpt-4.1") == "gpt-4.1"
    assert _resolve_candidate_model("anthropic:claude-haiku-4-5") == "claude-haiku-4-5"
    assert _resolve_candidate_model("gpt-4o-2024-08-06") == "gpt-4o"
    assert _resolve_candidate_model("openai/gpt-4o-20240806") == "gpt-4o"
    assert _resolve_candidate_model("") is None
    assert _resolve_candidate_model("   ") is None
    assert _resolve_candidate_model("unknown-custom-llm") is None


# ---------------------------------------------------------------------------
# analyze_otel_genai_spans input validation & empty report
# ---------------------------------------------------------------------------


def test_empty_spans_returns_well_formed_report() -> None:
    report = analyze_otel_genai_spans([])
    assert report == {
        "currency": "USD",
        "total_spans": 0,
        "genai_spans": 0,
        "priced_spans": 0,
        "unpriced_spans": 0,
        "skipped_spans": 0,
        "total_input_tokens": 0,
        "total_cached_input_tokens": 0,
        "total_output_tokens": 0,
        "total_tokens": 0,
        "total_input_cost_usd": 0.0,
        "total_cached_input_cost_usd": 0.0,
        "total_output_cost_usd": 0.0,
        "total_cost_usd": 0.0,
        "total_cache_savings_usd": 0.0,
        "by_model": {},
        "by_provider": {},
        "unpriced_models": [],
        "spans": [],
    }


@pytest.mark.parametrize("bad_spans", [None, "spans", 123, {"spans": []}, ("a",)])
def test_non_list_input_raises_type_error(bad_spans: object) -> None:
    with pytest.raises(TypeError, match="list of dicts"):
        analyze_otel_genai_spans(bad_spans)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_item", ["not-a-dict", 42, None, ["span"]])
def test_non_dict_span_item_raises_type_error(bad_item: object) -> None:
    with pytest.raises(TypeError, match=r"spans\[0\] must be a dict"):
        analyze_otel_genai_spans([bad_item])  # type: ignore[list-item]


@pytest.mark.parametrize(
    "bad_token",
    [True, -5, 3.14, "abc", [1, 2]],
)
def test_invalid_token_values_in_span_raise_value_error(bad_token: object) -> None:
    span = {
        "attributes": {
            "gen_ai.request.model": "gpt-4o",
            "gen_ai.usage.input_tokens": bad_token,
            "gen_ai.usage.output_tokens": 10,
        }
    }
    with pytest.raises(ValueError):
        analyze_otel_genai_spans([span])


# ---------------------------------------------------------------------------
# Aggregation, OTLP vs flat attributes, unpriced & skipped spans
# ---------------------------------------------------------------------------


def test_otlp_list_attributes_priced_span() -> None:
    spans = [
        {
            "spanId": "sp-1",
            "traceId": "tr-1",
            "name": "chat gpt-4o",
            "attributes": [
                {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-4o"}},
                {"key": "gen_ai.usage.input_tokens", "value": {"intValue": 1_000_000}},
                {"key": "gen_ai.usage.output_tokens", "value": {"intValue": 500_000}},
            ],
        }
    ]
    report = analyze_otel_genai_spans(spans)
    assert report["total_spans"] == 1
    assert report["genai_spans"] == 1
    assert report["priced_spans"] == 1
    assert report["unpriced_spans"] == 0
    assert report["skipped_spans"] == 0
    assert report["total_input_tokens"] == 1_000_000
    assert report["total_output_tokens"] == 500_000
    assert report["total_tokens"] == 1_500_000
    # gpt-4o: $2.50/1M input + $10.00/1M * 0.5 output = $7.50
    assert report["total_input_cost_usd"] == pytest.approx(2.50)
    assert report["total_output_cost_usd"] == pytest.approx(5.00)
    assert report["total_cost_usd"] == pytest.approx(7.50)
    assert report["spans"][0]["span_id"] == "sp-1"
    assert report["spans"][0]["trace_id"] == "tr-1"
    assert report["spans"][0]["name"] == "chat gpt-4o"


def test_flat_dict_attributes_and_legacy_token_keys() -> None:
    spans = [
        {
            "span_id": "sp-legacy",
            "trace_id": "tr-legacy",
            "name": "completion",
            "attributes": {
                "gen_ai.response.model": "gemini-2.5-flash",
                "gen_ai.usage.prompt_tokens": 200_000,
                "gen_ai.usage.completion_tokens": 100_000,
            },
        }
    ]
    report = analyze_otel_genai_spans(spans)
    assert report["priced_spans"] == 1
    assert report["by_provider"]["gemini"]["input_tokens"] == 200_000
    assert report["by_provider"]["gemini"]["output_tokens"] == 100_000
    assert report["by_model"]["gemini-2.5-flash"]["provider"] == "gemini"
    assert report["by_model"]["gemini-2.5-flash"]["priced"] is True
    assert report["total_cost_usd"] > 0.0


def test_cached_input_tokens_and_clamping() -> None:
    spans = [
        {
            "attributes": {
                "gen_ai.request.model": "claude-sonnet-4-6",
                "gen_ai.usage.input_tokens": 1_000,
                # Exceeds input_tokens -> clamped to 1_000
                "gen_ai.usage.cache_read.input_tokens": 5_000,
                "gen_ai.usage.output_tokens": 200,
            }
        }
    ]
    report = analyze_otel_genai_spans(spans)
    assert report["total_cached_input_tokens"] == 1_000
    assert report["total_cache_savings_usd"] > 0.0
    assert report["total_cost_usd"] >= 0.0


def test_unknown_model_goes_to_unpriced_bucket_with_zero_cost() -> None:
    spans = [
        {
            "attributes": {
                "gen_ai.request.model": "my-private-model-v1",
                "gen_ai.provider.name": "CustomCloud",
                "gen_ai.usage.input_tokens": 10_000,
                "gen_ai.usage.output_tokens": 2_000,
            }
        },
        {
            "attributes": {
                "gen_ai.usage.input_tokens": 500,
                "gen_ai.usage.output_tokens": 100,
            }
        },
    ]
    report = analyze_otel_genai_spans(spans)
    assert report["priced_spans"] == 0
    assert report["unpriced_spans"] == 2
    assert report["total_cost_usd"] == 0.0
    assert report["unpriced_models"] == ["my-private-model-v1", "unknown"]

    custom_bucket = report["by_model"]["my-private-model-v1"]
    assert custom_bucket["priced"] is False
    assert custom_bucket["provider"] == "customcloud"
    assert custom_bucket["total_cost_usd"] == 0.0
    assert custom_bucket["input_tokens"] == 10_000
    assert custom_bucket["output_tokens"] == 2_000

    unknown_bucket = report["by_model"]["unknown"]
    assert unknown_bucket["priced"] is False
    assert unknown_bucket["provider"] == "unknown"
    assert unknown_bucket["total_cost_usd"] == 0.0


def test_non_genai_spans_are_skipped() -> None:
    spans = [
        {"name": "http.get", "attributes": {"http.method": "GET", "http.status_code": 200}},
        {
            "name": "llm.call",
            "attributes": {
                "gen_ai.request.model": "deepseek-chat",
                "gen_ai.usage.input_tokens": 1000,
                "gen_ai.usage.output_tokens": 500,
            },
        },
    ]
    report = analyze_otel_genai_spans(spans)
    assert report["total_spans"] == 2
    assert report["genai_spans"] == 1
    assert report["skipped_spans"] == 1
    assert len(report["spans"]) == 1
    assert report["spans"][0]["model"] == "deepseek-chat"


def test_totals_equal_sum_of_model_and_provider_buckets() -> None:
    spans = [
        {
            "attributes": [
                {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-4o"}},
                {"key": "gen_ai.usage.input_tokens", "value": {"intValue": 12_000}},
                {"key": "gen_ai.usage.cache_read.input_tokens", "value": {"intValue": 4_000}},
                {"key": "gen_ai.usage.output_tokens", "value": {"intValue": 3_000}},
            ]
        },
        {
            "attributes": {
                "gen_ai.request.model": "openai/gpt-4o-mini-2024-07-18",
                "gen_ai.usage.input_tokens": 8_000,
                "gen_ai.usage.output_tokens": 2_000,
            }
        },
        {
            "attributes": {
                "gen_ai.request.model": "claude-haiku-4-5",
                "gen_ai.usage.input_tokens": 5_000,
                "gen_ai.usage.output_tokens": 1_500,
            }
        },
        {
            "attributes": {
                "gen_ai.request.model": "local-llama-9b",
                "gen_ai.system": "ollama",
                "gen_ai.usage.input_tokens": 3_000,
                "gen_ai.usage.output_tokens": 700,
            }
        },
        {"name": "db.query", "attributes": {"db.system": "sqlite"}},
    ]
    report = analyze_otel_genai_spans(spans)

    by_model = report["by_model"]
    by_provider = report["by_provider"]

    assert set(by_provider.keys()) == {"openai", "anthropic", "ollama"}
    assert by_provider["openai"]["span_count"] == 2

    assert report["total_input_tokens"] == sum(b["input_tokens"] for b in by_model.values())
    assert report["total_cached_input_tokens"] == sum(
        b["cached_input_tokens"] for b in by_model.values()
    )
    assert report["total_output_tokens"] == sum(b["output_tokens"] for b in by_model.values())
    assert report["total_tokens"] == sum(b["total_tokens"] for b in by_model.values())
    assert report["total_cost_usd"] == pytest.approx(
        sum(b["total_cost_usd"] for b in by_model.values())
    )

    assert report["total_input_tokens"] == sum(b["input_tokens"] for b in by_provider.values())
    assert report["total_cached_input_tokens"] == sum(
        b["cached_input_tokens"] for b in by_provider.values()
    )
    assert report["total_output_tokens"] == sum(b["output_tokens"] for b in by_provider.values())
    assert report["total_tokens"] == sum(b["total_tokens"] for b in by_provider.values())
    assert report["total_cost_usd"] == pytest.approx(
        sum(b["total_cost_usd"] for b in by_provider.values())
    )

    assert report["total_cost_usd"] >= 0.0
    for bucket in by_model.values():
        assert bucket["total_cost_usd"] >= 0.0
        if not bucket["priced"]:
            assert bucket["total_cost_usd"] == 0.0
