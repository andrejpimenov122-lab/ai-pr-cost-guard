"""2026 multi-provider LLM pricing catalog and cost estimation helpers.

All rates are in USD per 1,000,000 tokens and use Python standard library only.
"""

from __future__ import annotations

from typing import Any

_TOKENS_PER_MILLION = 1_000_000
_BLENDED_INPUT_WEIGHT = 0.7
_BLENDED_OUTPUT_WEIGHT = 0.3


def _entry(
    provider: str,
    input_per_1m: float,
    cached_input_per_1m: float,
    output_per_1m: float,
    context_window: int,
    tier: str,
    supports_caching: bool = True,
) -> dict[str, Any]:
    return {
        "provider": provider,
        "input_per_1m": input_per_1m,
        "cached_input_per_1m": cached_input_per_1m,
        "output_per_1m": output_per_1m,
        "context_window": context_window,
        "tier": tier,
        "supports_caching": supports_caching,
    }


MODEL_PRICING_2026: dict[str, dict[str, Any]] = {
    # OpenAI
    "gpt-5.4": _entry("openai", 2.50, 0.25, 15.00, 1_000_000, "flagship"),
    "gpt-5.4-mini": _entry("openai", 0.75, 0.075, 4.50, 400_000, "mini"),
    "gpt-5.4-nano": _entry("openai", 0.20, 0.02, 1.25, 400_000, "nano"),
    "gpt-4.1": _entry("openai", 2.00, 0.50, 8.00, 1_000_000, "standard"),
    "gpt-4.1-mini": _entry("openai", 0.40, 0.10, 1.60, 1_000_000, "mini"),
    "gpt-4o": _entry("openai", 2.50, 1.25, 10.00, 128_000, "standard"),
    "gpt-4o-mini": _entry("openai", 0.15, 0.075, 0.60, 128_000, "mini"),
    "o3": _entry("openai", 2.00, 0.50, 8.00, 200_000, "reasoning"),
    "o4-mini": _entry("openai", 1.10, 0.275, 4.40, 200_000, "reasoning"),
    # Anthropic
    "claude-opus-4-6": _entry("anthropic", 5.00, 0.50, 25.00, 200_000, "flagship"),
    "claude-sonnet-4-6": _entry("anthropic", 3.00, 0.30, 15.00, 200_000, "standard"),
    "claude-haiku-4-5": _entry("anthropic", 1.00, 0.10, 5.00, 200_000, "mini"),
    "claude-3-7-sonnet": _entry("anthropic", 3.00, 0.30, 15.00, 200_000, "standard"),
    # Google Gemini
    "gemini-2.5-pro": _entry("gemini", 1.25, 0.125, 10.00, 1_000_000, "flagship"),
    "gemini-2.5-flash": _entry("gemini", 0.30, 0.03, 2.50, 1_000_000, "standard"),
    "gemini-2.5-flash-lite": _entry("gemini", 0.10, 0.01, 0.40, 1_000_000, "mini"),
    "gemini-2.0-flash": _entry("gemini", 0.10, 0.025, 0.40, 1_000_000, "mini"),
    # Groq
    "llama-3.3-70b-versatile": _entry("groq", 0.59, 0.59, 0.79, 131_072, "standard", supports_caching=False),
    "llama-3.1-8b-instant": _entry("groq", 0.05, 0.05, 0.08, 131_072, "mini", supports_caching=False),
    "qwen-qwq-32b": _entry("groq", 0.29, 0.29, 0.39, 131_072, "reasoning", supports_caching=False),
    "mixtral-8x7b-32768": _entry("groq", 0.24, 0.24, 0.24, 32_768, "standard", supports_caching=False),
    # Cohere
    "command-a-03-2025": _entry("cohere", 2.50, 1.25, 10.00, 256_000, "flagship"),
    "command-r-plus": _entry("cohere", 2.50, 1.25, 10.00, 128_000, "standard"),
    "command-r": _entry("cohere", 0.15, 0.075, 0.60, 128_000, "mini"),
    # DeepSeek
    "deepseek-chat": _entry("deepseek", 0.27, 0.07, 1.10, 128_000, "standard"),
    "deepseek-reasoner": _entry("deepseek", 0.55, 0.14, 2.19, 128_000, "reasoning"),
    # Mistral
    "mistral-large-latest": _entry("mistral", 2.00, 1.00, 6.00, 128_000, "flagship"),
    "mistral-medium-latest": _entry("mistral", 0.40, 0.20, 2.00, 128_000, "standard"),
    "mistral-small-latest": _entry("mistral", 0.10, 0.05, 0.30, 128_000, "mini"),
    "codestral-latest": _entry("mistral", 0.30, 0.15, 0.90, 256_000, "standard"),
}


def _resolve_model(model: str) -> tuple[str, dict[str, Any]]:
    """Resolve a model identifier (optionally provider-prefixed) to its catalog entry."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")

    candidate = model.strip().lower()
    if candidate in MODEL_PRICING_2026:
        return candidate, MODEL_PRICING_2026[candidate]

    for sep in ("/", ":"):
        if sep in candidate:
            _, suffix = candidate.split(sep, 1)
            if suffix in MODEL_PRICING_2026:
                return suffix, MODEL_PRICING_2026[suffix]

    raise ValueError(f"Unknown model in 2026 pricing catalog: {model!r}")


def _blended_rate(entry: dict[str, Any]) -> float:
    return (
        _BLENDED_INPUT_WEIGHT * entry["input_per_1m"]
        + _BLENDED_OUTPUT_WEIGHT * entry["output_per_1m"]
    )


def estimate_call_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
) -> dict[str, Any]:
    """Estimate USD cost for a single LLM call, accounting for cached input tokens.

    ``input_tokens`` is the total input token count (including ``cached_input_tokens``).
    """
    if input_tokens < 0 or output_tokens < 0 or cached_input_tokens < 0:
        raise ValueError("Token counts must be non-negative")
    if cached_input_tokens > input_tokens:
        raise ValueError("cached_input_tokens cannot exceed input_tokens")

    canonical_model, entry = _resolve_model(model)
    uncached_input_tokens = input_tokens - cached_input_tokens

    uncached_input_cost = (uncached_input_tokens / _TOKENS_PER_MILLION) * entry["input_per_1m"]
    cached_input_cost = (cached_input_tokens / _TOKENS_PER_MILLION) * entry["cached_input_per_1m"]
    output_cost = (output_tokens / _TOKENS_PER_MILLION) * entry["output_per_1m"]
    total_cost = uncached_input_cost + cached_input_cost + output_cost

    uncached_baseline = (input_tokens / _TOKENS_PER_MILLION) * entry["input_per_1m"] + output_cost
    cache_savings = max(0.0, uncached_baseline - total_cost)

    return {
        "model": canonical_model,
        "provider": entry["provider"],
        "currency": "USD",
        "input_tokens": input_tokens,
        "uncached_input_tokens": uncached_input_tokens,
        "cached_input_tokens": cached_input_tokens,
        "output_tokens": output_tokens,
        "input_cost_usd": round(uncached_input_cost, 8),
        "cached_input_cost_usd": round(cached_input_cost, 8),
        "output_cost_usd": round(output_cost, 8),
        "total_cost_usd": round(total_cost, 8),
        "cache_savings_usd": round(cache_savings, 8),
    }


def suggest_lower_cost_alternatives(model: str, max_results: int = 3) -> list[dict[str, Any]]:
    """Return up to ``max_results`` cheaper models ranked by estimated cost savings."""
    if max_results < 0:
        raise ValueError("max_results must be non-negative")
    if max_results == 0:
        return []

    canonical_model, base_entry = _resolve_model(model)
    base_blended = _blended_rate(base_entry)
    if base_blended <= 0:
        return []

    candidates: list[dict[str, Any]] = []
    for alt_model, alt_entry in MODEL_PRICING_2026.items():
        if alt_model == canonical_model:
            continue
        alt_blended = _blended_rate(alt_entry)
        if alt_blended >= base_blended:
            continue
        savings_pct = ((base_blended - alt_blended) / base_blended) * 100.0
        candidates.append(
            {
                "model": alt_model,
                "provider": alt_entry["provider"],
                "same_provider": alt_entry["provider"] == base_entry["provider"],
                "tier": alt_entry["tier"],
                "context_window": alt_entry["context_window"],
                "input_per_1m": alt_entry["input_per_1m"],
                "cached_input_per_1m": alt_entry["cached_input_per_1m"],
                "output_per_1m": alt_entry["output_per_1m"],
                "blended_per_1m": round(alt_blended, 4),
                "savings_pct": round(savings_pct, 2),
            }
        )

    candidates.sort(
        key=lambda item: (-item["savings_pct"], not item["same_provider"], item["model"])
    )
    return candidates[:max_results]
