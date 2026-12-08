"""Offline context capacity, retrieval-quality, and pricing-threshold checks."""

from __future__ import annotations

from .pricing_catalog import _resolve_model


def check_context_window_fit(
    model: str,
    estimated_input_tokens: int,
    max_output_tokens: int = 4096,
) -> dict:
    """Check an estimated request against the local model pricing catalog.

    Capacity and the strictly greater than 75% quality warning include the
    output reservation. An exact fit is allowed. ``overflow_tokens`` is the
    amount to remove from input/output to fit; no prompt is truncated here.

    Pricing advisories use input tokens alone and decimal 128k/200k thresholds,
    strictly exceeded. They identify potential tier jumps, not confirmed
    surcharges: the local catalog has no model-specific tier pricing. Rates
    and eligibility must be checked against the deployment's pricing terms.

    Warnings are JSON-serializable dictionaries with stable rule identifiers.
    Unknown/empty models raise ValueError, matching the pricing catalog.
    Token counts must be nonnegative integers (booleans are rejected).
    """
    for name, value in (
        ("estimated_input_tokens", estimated_input_tokens),
        ("max_output_tokens", max_output_tokens),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
        if value < 0:
            raise ValueError(f"{name} must be nonnegative")

    canonical_model, entry = _resolve_model(model)
    context_window = entry["context_window"]
    total_tokens = estimated_input_tokens + max_output_tokens
    overflow_tokens = max(0, total_tokens - context_window)
    warnings: list[dict] = []

    if overflow_tokens:
        warnings.append({
            "rule": "CONTEXT-001",
            "severity": "HIGH",
            "message": (
                f"Estimated input plus reserved output ({total_tokens:,} tokens) "
                f"exceeds the {context_window:,}-token context window by "
                f"{overflow_tokens:,} tokens. The request may be rejected or "
                "truncated; reduce input or the output reservation."
            ),
        })

    # Integer comparison preserves the exact boundary without rounding.
    lost_in_middle_risk = total_tokens * 4 > context_window * 3
    if lost_in_middle_risk:
        warnings.append({
            "rule": "CONTEXT-002",
            "severity": "MEDIUM",
            "message": (
                "Estimated input plus reserved output exceeds 75% of the "
                "context window. Lost-in-the-middle degradation may reduce "
                "recall of relevant details; retrieve or summarize focused "
                "context and place critical instructions near the boundaries."
            ),
        })

    pricing_thresholds_crossed = [
        threshold for threshold in (128_000, 200_000)
        if estimated_input_tokens > threshold
    ]
    for threshold in pricing_thresholds_crossed:
        warnings.append({
            "rule": "CONTEXT-003",
            "severity": "MEDIUM",
            "threshold_tokens": threshold,
            "message": (
                f"Estimated input exceeds {threshold:,} tokens, a potential "
                "long-context pricing tier boundary. Verify this model's "
                "deployment pricing; a surcharge is not established by the "
                "local catalog. Reduce input or split independent work if "
                "a higher tier applies."
            ),
        })

    return {
        "model": canonical_model,
        "provider": entry["provider"],
        "context_window": context_window,
        "estimated_input_tokens": estimated_input_tokens,
        "max_output_tokens": max_output_tokens,
        "total_tokens": total_tokens,
        "fits": overflow_tokens == 0,
        "overflow_tokens": overflow_tokens,
        "remaining_tokens": max(0, context_window - total_tokens),
        "available_input_tokens": max(0, context_window - max_output_tokens),
        "utilization_pct": total_tokens / context_window * 100,
        "lost_in_middle_risk": lost_in_middle_risk,
        "pricing_thresholds_crossed": pricing_thresholds_crossed,
        "warnings": warnings,
    }
