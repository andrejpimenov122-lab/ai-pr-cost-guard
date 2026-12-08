"""Extended cost-guard utilities for multi-provider LLM pricing and analytics."""

from .pricing_catalog import (
    MODEL_PRICING_2026,
    estimate_call_cost,
    suggest_lower_cost_alternatives,
)

__version__ = '0.3.0'

__all__ = [
    '__version__',
    'MODEL_PRICING_2026',
    'estimate_call_cost',
    'suggest_lower_cost_alternatives',
]
