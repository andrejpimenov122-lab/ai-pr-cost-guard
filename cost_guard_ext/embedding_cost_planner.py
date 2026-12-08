"""Vector DB embedding & re-index cost planner across OpenAI, Cohere, Gemini, and Voyage.

All rates are in USD per 1,000,000 tokens and use Python standard library only.
"""

from __future__ import annotations

import math
from typing import Any

_TOKENS_PER_MILLION = 1_000_000
_CHARS_PER_TOKEN = 4.0


def _model_entry(
    provider: str,
    per_1m: float,
    max_tokens: int,
    dimensions: int,
    batch_discount: float = 0.0,
) -> dict[str, Any]:
    return {
        "provider": provider,
        "per_1m": per_1m,
        "max_tokens": max_tokens,
        "dimensions": dimensions,
        "batch_discount": batch_discount,
    }


EMBEDDING_PRICING_2026: dict[str, dict[str, Any]] = {
    # OpenAI (50% Batch API discount)
    "text-embedding-3-small": _model_entry("openai", 0.02, 8_191, 1_536, batch_discount=0.5),
    "text-embedding-3-large": _model_entry("openai", 0.13, 8_191, 3_072, batch_discount=0.5),
    "text-embedding-ada-002": _model_entry("openai", 0.10, 8_191, 1_536, batch_discount=0.5),
    # Cohere
    "embed-v4.0": _model_entry("cohere", 0.12, 128_000, 1_536),
    "embed-english-v3.0": _model_entry("cohere", 0.10, 512, 1_024),
    "embed-multilingual-v3.0": _model_entry("cohere", 0.10, 512, 1_024),
    "embed-english-light-v3.0": _model_entry("cohere", 0.10, 512, 384),
    "embed-multilingual-light-v3.0": _model_entry("cohere", 0.10, 512, 384),
    # Google Gemini (50% Batch API discount on gemini-embedding-001)
    "gemini-embedding-001": _model_entry("gemini", 0.15, 2_048, 3_072, batch_discount=0.5),
    "text-embedding-004": _model_entry("gemini", 0.025, 2_048, 768),
    # Voyage AI
    "voyage-3-large": _model_entry("voyage", 0.18, 32_000, 1_024),
    "voyage-3": _model_entry("voyage", 0.06, 32_000, 1_024),
    "voyage-3-lite": _model_entry("voyage", 0.02, 32_000, 512),
    "voyage-code-3": _model_entry("voyage", 0.18, 32_000, 1_024),
    "voyage-finance-2": _model_entry("voyage", 0.12, 32_000, 1_024),
    "voyage-law-2": _model_entry("voyage", 0.12, 16_000, 1_024),
}


def _resolve_embedding_model(model: str) -> tuple[str, dict[str, Any]]:
    """Resolve a model identifier (optionally provider-prefixed) to its catalog entry."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")

    candidate = model.strip().lower()
    if candidate in EMBEDDING_PRICING_2026:
        return candidate, EMBEDDING_PRICING_2026[candidate]

    for sep in ("/", ":"):
        if sep in candidate:
            _, suffix = candidate.split(sep, 1)
            if suffix in EMBEDDING_PRICING_2026:
                return suffix, EMBEDDING_PRICING_2026[suffix]

    raise ValueError(f"Unknown embedding model: {model!r}")


def _validate_inputs(
    num_docs: int,
    avg_chars_per_doc: int | float,
    chunk_size_tokens: int,
    chunk_overlap_tokens: int,
) -> None:
    if isinstance(num_docs, bool) or not isinstance(num_docs, int):
        raise TypeError("num_docs must be an integer")
    if num_docs < 0:
        raise ValueError("num_docs must be non-negative")

    if isinstance(avg_chars_per_doc, bool) or not isinstance(avg_chars_per_doc, (int, float)):
        raise TypeError("avg_chars_per_doc must be a real number")
    if not math.isfinite(avg_chars_per_doc) or avg_chars_per_doc < 0:
        raise ValueError("avg_chars_per_doc must be finite and non-negative")

    if isinstance(chunk_size_tokens, bool) or not isinstance(chunk_size_tokens, int):
        raise TypeError("chunk_size_tokens must be an integer")
    if chunk_size_tokens <= 0:
        raise ValueError("chunk_size_tokens must be positive")

    if isinstance(chunk_overlap_tokens, bool) or not isinstance(chunk_overlap_tokens, int):
        raise TypeError("chunk_overlap_tokens must be an integer")
    if chunk_overlap_tokens < 0:
        raise ValueError("chunk_overlap_tokens must be non-negative")
    if chunk_overlap_tokens >= chunk_size_tokens:
        raise ValueError("chunk_overlap_tokens must be strictly less than chunk_size_tokens")


def _compute_chunk_metrics(
    num_docs: int,
    avg_chars_per_doc: int | float,
    chunk_size_tokens: int,
    chunk_overlap_tokens: int,
) -> tuple[int, int, int, int]:
    """Return (raw_tokens_per_doc, chunks_per_doc, raw_total_tokens, total_tokens)."""
    if num_docs == 0 or avg_chars_per_doc == 0:
        return 0, 0, 0, 0

    raw_tokens_per_doc = math.ceil(avg_chars_per_doc / _CHARS_PER_TOKEN)
    if raw_tokens_per_doc <= chunk_size_tokens:
        chunks_per_doc = 1
    else:
        stride = chunk_size_tokens - chunk_overlap_tokens
        chunks_per_doc = 1 + math.ceil((raw_tokens_per_doc - chunk_size_tokens) / stride)

    billed_tokens_per_doc = raw_tokens_per_doc + (chunks_per_doc - 1) * chunk_overlap_tokens
    raw_total_tokens = num_docs * raw_tokens_per_doc
    total_tokens = num_docs * billed_tokens_per_doc
    return raw_tokens_per_doc, chunks_per_doc, raw_total_tokens, total_tokens


def estimate_embedding_corpus_cost(
    num_docs: int,
    avg_chars_per_doc: int,
    chunk_size_tokens: int = 512,
    chunk_overlap_tokens: int = 64,
    model: str = "text-embedding-3-small",
) -> dict:
    """Estimate initial embedding / full re-index cost for a document corpus.

    Uses ~4 characters per token, computes sliding-window chunk counts and
    overlap token overhead, and prices the resulting tokens across OpenAI,
    Cohere, Gemini, and Voyage embedding rates.
    """
    _validate_inputs(num_docs, avg_chars_per_doc, chunk_size_tokens, chunk_overlap_tokens)
    canonical_model, entry = _resolve_embedding_model(model)

    raw_tokens_per_doc, chunks_per_doc, raw_total_tokens, total_tokens = _compute_chunk_metrics(
        num_docs, avg_chars_per_doc, chunk_size_tokens, chunk_overlap_tokens
    )
    total_chunks = num_docs * chunks_per_doc
    overlap_overhead_tokens = total_tokens - raw_total_tokens

    estimated_cost = (total_tokens / _TOKENS_PER_MILLION) * entry["per_1m"]
    batch_cost = estimated_cost * (1.0 - entry["batch_discount"])

    provider_comparison: dict[str, dict[str, Any]] = {}
    for candidate_name, candidate_entry in EMBEDDING_PRICING_2026.items():
        cand_cost = (total_tokens / _TOKENS_PER_MILLION) * candidate_entry["per_1m"]
        cand_batch = cand_cost * (1.0 - candidate_entry["batch_discount"])
        provider_comparison[candidate_name] = {
            "provider": candidate_entry["provider"],
            "rate_per_1m_tokens_usd": candidate_entry["per_1m"],
            "estimated_cost_usd": round(cand_cost, 6),
            "batch_cost_usd": round(cand_batch, 6),
            "exceeds_model_max_tokens": chunk_size_tokens > candidate_entry["max_tokens"],
        }

    return {
        "model": canonical_model,
        "provider": entry["provider"],
        "currency": "USD",
        "num_docs": num_docs,
        "avg_chars_per_doc": avg_chars_per_doc,
        "chunk_size_tokens": chunk_size_tokens,
        "chunk_overlap_tokens": chunk_overlap_tokens,
        "raw_tokens_per_doc": raw_tokens_per_doc,
        "chunks_per_doc": chunks_per_doc,
        "total_chunks": total_chunks,
        "raw_total_tokens": raw_total_tokens,
        "overlap_overhead_tokens": overlap_overhead_tokens,
        "total_tokens": total_tokens,
        "rate_per_1m_tokens_usd": entry["per_1m"],
        "estimated_cost_usd": round(estimated_cost, 6),
        "batch_cost_usd": round(batch_cost, 6),
        "exceeds_model_max_tokens": chunk_size_tokens > entry["max_tokens"],
        "model_max_tokens": entry["max_tokens"],
        "dimensions": entry["dimensions"],
        "provider_comparison": provider_comparison,
    }
