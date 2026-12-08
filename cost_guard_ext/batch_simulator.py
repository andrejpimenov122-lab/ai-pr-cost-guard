"""Estimate monthly API costs and annual savings from caching and batching."""

import math


def simulate_optimization_roi(
    input_tokens: int,
    output_tokens: int,
    requests_per_day: int,
    input_rate_1m: float,
    output_rate_1m: float,
    cache_hit_ratio: float = 0.7,
    batch_discount: float = 0.5,
) -> dict:
    """Return USD costs for a constant workload over a 30-day month.

    Token counts are per request; rates are USD per million tokens. Cache hits
    avoid input charges entirely, an idealized assumption because no cached
    input rate is supplied. Output charges are unaffected by caching.
    ``batch_discount`` is the fraction of charges removed (0 means no discount,
    1 means free). Combined costs apply that discount after caching.

    Annual savings use twelve such months, relative to the baseline. The
    ``annual_savings_usd`` value is the combined strategy's annual savings;
    separate caching and batching savings are also returned. Values are left
    unrounded so small workloads retain precision.

    Raise TypeError for invalid numeric types and ValueError for negative,
    nonfinite, or out-of-range values.
    """
    for name, value in (
        ("input_tokens", input_tokens),
        ("output_tokens", output_tokens),
        ("requests_per_day", requests_per_day),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
        if value < 0:
            raise ValueError(f"{name} must be nonnegative")

    for name, value in (
        ("input_rate_1m", input_rate_1m),
        ("output_rate_1m", output_rate_1m),
        ("cache_hit_ratio", cache_hit_ratio),
        ("batch_discount", batch_discount),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a real number")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if cache_hit_ratio > 1 or batch_discount > 1:
        raise ValueError("cache_hit_ratio and batch_discount must be between 0 and 1")

    monthly_requests = requests_per_day * 30
    input_cost = input_tokens / 1_000_000 * input_rate_1m * monthly_requests
    output_cost = output_tokens / 1_000_000 * output_rate_1m * monthly_requests
    baseline = input_cost + output_cost
    cached = input_cost * (1 - cache_hit_ratio) + output_cost
    batch = baseline * (1 - batch_discount)
    combined = cached * (1 - batch_discount)

    return {
        "baseline_monthly_usd": baseline,
        "cached_monthly_usd": cached,
        "batch_monthly_usd": batch,
        "combined_monthly_usd": combined,
        "cached_annual_savings_usd": (baseline - cached) * 12,
        "batch_annual_savings_usd": (baseline - batch) * 12,
        "combined_annual_savings_usd": (baseline - combined) * 12,
        "annual_savings_usd": (baseline - combined) * 12,
    }
