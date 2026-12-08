"""Deterministic offline unit tests for cost_guard_ext core modules.

Covers:
- cost_guard_ext.pricing_catalog
- cost_guard_ext.budget_gate
- cost_guard_ext.prompt_bloat_detector
"""

from __future__ import annotations

import math
import pytest

from cost_guard_ext.pricing_catalog import (
    MODEL_PRICING_2026,
    estimate_call_cost,
    suggest_lower_cost_alternatives,
)
from cost_guard_ext.budget_gate import (
    BudgetPolicy,
    evaluate_pr_estimates,
    load_budget_policy,
)
from cost_guard_ext.prompt_bloat_detector import scan_prompt_bloat


# ---------------------------------------------------------------------------
# pricing_catalog tests
# ---------------------------------------------------------------------------


def test_estimate_call_cost_normal_and_cached():
    assert "gpt-5.4" in MODEL_PRICING_2026
    assert "claude-opus-4-6" in MODEL_PRICING_2026
    assert "gemini-2.5-flash" in MODEL_PRICING_2026

    res = estimate_call_cost(
        model="gpt-5.4",
        input_tokens=1_000_000,
        output_tokens=100_000,
        cached_input_tokens=400_000,
    )
    assert res["model"] == "gpt-5.4"
    assert res["provider"] == "openai"
    assert res["currency"] == "USD"
    assert res["input_tokens"] == 1_000_000
    assert res["uncached_input_tokens"] == 600_000
    assert res["cached_input_tokens"] == 400_000
    assert res["output_tokens"] == 100_000
    # 0.6M * $2.50 = $1.50; 0.4M * $0.25 = $0.10; 0.1M * $15.00 = $1.50
    assert res["input_cost_usd"] == pytest.approx(1.50)
    assert res["cached_input_cost_usd"] == pytest.approx(0.10)
    assert res["output_cost_usd"] == pytest.approx(1.50)
    assert res["total_cost_usd"] == pytest.approx(3.10)
    # Uncached baseline = $2.50 + $1.50 = $4.00 => savings = $0.90
    assert res["cache_savings_usd"] == pytest.approx(0.90)


def test_estimate_call_cost_provider_prefix_and_case_insensitive():
    slash = estimate_call_cost("OpenAI/GPT-5.4", input_tokens=500_000, output_tokens=0)
    colon = estimate_call_cost("anthropic:Claude-Opus-4-6", input_tokens=200_000, output_tokens=100_000)

    assert slash["model"] == "gpt-5.4"
    assert slash["provider"] == "openai"
    assert slash["total_cost_usd"] == pytest.approx(1.25)

    assert colon["model"] == "claude-opus-4-6"
    assert colon["provider"] == "anthropic"
    # 0.2M * $5.00 + 0.1M * $25.00 = $1.00 + $2.50 = $3.50
    assert colon["total_cost_usd"] == pytest.approx(3.50)


def test_estimate_call_cost_boundaries_and_validation_errors():
    # Zero tokens
    zero = estimate_call_cost("gpt-4o-mini", 0, 0, cached_input_tokens=0)
    assert zero["total_cost_usd"] == 0.0
    assert zero["cache_savings_usd"] == 0.0

    # All input tokens cached
    full_cache = estimate_call_cost("gpt-5.4", 1_000_000, 0, cached_input_tokens=1_000_000)
    assert full_cache["uncached_input_tokens"] == 0
    assert full_cache["input_cost_usd"] == 0.0
    assert full_cache["cached_input_cost_usd"] == pytest.approx(0.25)
    assert full_cache["cache_savings_usd"] == pytest.approx(2.25)

    # Provider without cache discount (cached rate == input rate)
    groq = estimate_call_cost("llama-3.3-70b-versatile", 1_000_000, 0, cached_input_tokens=500_000)
    assert groq["cache_savings_usd"] == 0.0

    # Validation errors
    with pytest.raises(ValueError, match="non-negative"):
        estimate_call_cost("gpt-5.4", -1, 10)
    with pytest.raises(ValueError, match="non-negative"):
        estimate_call_cost("gpt-5.4", 10, -1)
    with pytest.raises(ValueError, match="non-negative"):
        estimate_call_cost("gpt-5.4", 10, 10, cached_input_tokens=-5)
    with pytest.raises(ValueError, match="cannot exceed"):
        estimate_call_cost("gpt-5.4", 100, 10, cached_input_tokens=101)
    with pytest.raises(ValueError, match="Unknown model"):
        estimate_call_cost("nonexistent-model-999", 100, 10)
    with pytest.raises(ValueError, match="non-empty"):
        estimate_call_cost("   ", 100, 10)
    with pytest.raises(ValueError, match="non-empty"):
        estimate_call_cost(None, 100, 10)  # type: ignore[arg-type]


def test_suggest_lower_cost_alternatives_ranking_and_edge_cases():
    alts = suggest_lower_cost_alternatives("claude-opus-4-6", max_results=5)
    assert len(alts) == 5
    assert all(alt["model"] != "claude-opus-4-6" for alt in alts)
    assert all(alt["savings_pct"] > 0 for alt in alts)
    # Strictly non-increasing savings order
    savings = [alt["savings_pct"] for alt in alts]
    assert savings == sorted(savings, reverse=True)

    # max_results == 0 returns empty list without error
    assert suggest_lower_cost_alternatives("claude-opus-4-6", max_results=0) == []

    # Cheapest model in catalog has no cheaper alternatives
    assert suggest_lower_cost_alternatives("llama-3.1-8b-instant", max_results=3) == []

    # Negative max_results raises ValueError
    with pytest.raises(ValueError, match="non-negative"):
        suggest_lower_cost_alternatives("gpt-5.4", max_results=-1)


# ---------------------------------------------------------------------------
# budget_gate tests
# ---------------------------------------------------------------------------


def test_load_budget_policy_flat_nested_and_pyproject_formats():
    default_policy = load_budget_policy({})
    assert default_policy == BudgetPolicy(
        max_cost_per_1k_requests_usd=5.0,
        max_monthly_projected_usd=200.0,
        blocked_models=(),
        require_max_tokens=True,
    )

    flat = load_budget_policy(
        {
            "max_cost_per_1k_requests_usd": "12.5",
            "max_monthly_projected_usd": 500,
            "blocked_models": "claude-opus-4-6, openai/o3 , ",
            "require_max_tokens": "false",
        }
    )
    assert flat.max_cost_per_1k_requests_usd == 12.5
    assert flat.max_monthly_projected_usd == 500.0
    assert flat.blocked_models == ("claude-opus-4-6", "openai/o3")
    assert flat.require_max_tokens is False

    nested = load_budget_policy(
        {
            "budget_policy": {
                "max_cost_per_1k_requests_usd": 2.0,
                "blocked_models": ["gpt-5.4"],
            }
        }
    )
    assert nested.max_cost_per_1k_requests_usd == 2.0
    assert nested.blocked_models == ("gpt-5.4",)

    pyproject = load_budget_policy(
        {
            "tool": {
                "cost-guard": {
                    "budget": {
                        "max_monthly_projected_usd": 75.0,
                        "require_max_tokens": "yes",
                    }
                }
            }
        }
    )
    assert pyproject.max_monthly_projected_usd == 75.0
    assert pyproject.require_max_tokens is True


def test_budget_policy_validation_errors():
    with pytest.raises(ValueError):
        BudgetPolicy(max_cost_per_1k_requests_usd=-0.01)
    with pytest.raises(ValueError):
        BudgetPolicy(max_monthly_projected_usd=math.nan)
    with pytest.raises(TypeError):
        BudgetPolicy(max_cost_per_1k_requests_usd=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        BudgetPolicy(require_max_tokens="maybe")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        BudgetPolicy(blocked_models={"a": 1})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        BudgetPolicy(blocked_models=[123])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        load_budget_policy(["not", "a", "dict"])  # type: ignore[arg-type]


def test_evaluate_pr_estimates_pass_and_exact_boundary():
    policy = BudgetPolicy(
        max_cost_per_1k_requests_usd=5.0,
        max_monthly_projected_usd=150.0,
        require_max_tokens=True,
    )
    # Exact boundary: $0.005/req * 1000 = $5.00 per 1k; * 1000/day * 30 = $150.00/month
    result = evaluate_pr_estimates(
        estimates=[{"model": "gpt-4o-mini", "total_cost_usd": 0.005, "max_tokens": 512}],
        policy=policy,
        daily_requests=1000,
    )
    assert result["passed"] is True
    assert result["status"] == "PASS"
    assert result["violations"] == []
    assert result["recommendations"] == []
    assert result["cost_per_1k_requests_usd"] == pytest.approx(5.0)
    assert result["monthly_projected_usd"] == pytest.approx(150.0)

    # Empty estimate list and zero daily requests
    empty_res = evaluate_pr_estimates([], policy, daily_requests=0)
    assert empty_res["passed"] is True
    assert empty_res["per_request_cost_usd"] == 0.0
    assert empty_res["monthly_projected_usd"] == 0.0


def test_evaluate_pr_estimates_cost_exceeded_token_pricing_and_filtered_recommendations():
    # Block the cheapest model so we verify recommendations exclude blocked models
    policy = BudgetPolicy(
        max_cost_per_1k_requests_usd=1.0,
        max_monthly_projected_usd=20.0,
        blocked_models=("llama-3.1-8b-instant",),
        require_max_tokens=True,
    )
    # Estimate priced dynamically via pricing_catalog + multipliers
    # gpt-5.4: 1000 input ($0.0025) + 500 output ($0.0075) = $0.01/call
    # calls_per_request=2, loop_multiplier=2 => $0.04/request => $40 per 1k => $1200/month at 1000/day
    result = evaluate_pr_estimates(
        estimates=[
            {
                "model": "gpt-5.4",
                "input_tokens": 1000,
                "output_tokens": 500,
                "max_output_tokens": 500,
                "calls_per_request": 2,
                "loop_multiplier": 2,
            }
        ],
        policy=policy,
        daily_requests=1000,
    )
    assert result["passed"] is False
    assert result["status"] == "FAIL"
    assert result["per_request_cost_usd"] == pytest.approx(0.04)
    assert result["cost_per_1k_requests_usd"] == pytest.approx(40.0)
    assert result["monthly_projected_usd"] == pytest.approx(1200.0)

    rules = [v["rule"] for v in result["violations"]]
    assert rules[:2] == ["BUDGET-001", "BUDGET-002"]

    assert len(result["recommendations"]) == 1
    alts = result["recommendations"][0]["alternatives"]
    assert len(alts) > 0
    assert all(alt["model"] != "llama-3.1-8b-instant" for alt in alts)


def test_evaluate_pr_estimates_blocked_models_wildcards_and_dynamic_unknown():
    policy = BudgetPolicy(
        max_cost_per_1k_requests_usd=1000.0,
        max_monthly_projected_usd=100000.0,
        blocked_models=("anthropic/*", "gpt-5.*", "openai:o3"),
        require_max_tokens=False,
    )
    estimates = [
        {"model": "claude-opus-4-6", "total_cost_usd": 0.001},       # matched via catalog provider anthropic/*
        {"model": "OpenAI/GPT-5.4-Mini", "total_cost_usd": 0.001},   # matched via gpt-5.*
        {"model": "o3", "total_cost_usd": 0.001},                    # matched via openai:o3
        {"model": "dynamic/unknown", "total_cost_usd": 0.001},       # must NOT trigger blocked_model
        {"model": "gemini-2.5-flash", "total_cost_usd": 0.001},      # allowed
    ]
    result = evaluate_pr_estimates(estimates, policy, daily_requests=10)
    assert result["passed"] is False
    blocked_violations = [v for v in result["violations"] if v["rule"] == "BUDGET-003"]
    assert len(blocked_violations) == 3
    assert result["blocked_models_found"] == ["claude-opus-4-6", "OpenAI/GPT-5.4-Mini", "o3"]


def test_evaluate_pr_estimates_max_tokens_and_unbounded_loop_rules():
    strict_policy = BudgetPolicy(
        max_cost_per_1k_requests_usd=100.0,
        max_monthly_projected_usd=5000.0,
        require_max_tokens=True,
    )
    estimates = [
        {"model": "gpt-4o-mini", "total_cost_usd": 0.001},  # missing max_tokens
        {"model": "gpt-4o-mini", "total_cost_usd": 0.001, "max_tokens": 0},  # non-positive
        {"model": "gpt-4o-mini", "total_cost_usd": 0.001, "bounded_status": "MISSING_OUTPUT_CAP", "max_tokens": 100},
        {"model": "gpt-4o-mini", "total_cost_usd": 0.001, "max_completion_tokens": 256, "loop_multiplier": "unbounded"},
        {"model": "gpt-4o-mini", "total_cost_usd": 0.001, "has_max_tokens": True},  # valid
    ]
    result = evaluate_pr_estimates(estimates, strict_policy, daily_requests=100)
    assert result["passed"] is False
    assert result["missing_max_tokens_count"] == 3
    rules = [v["rule"] for v in result["violations"]]
    assert rules.count("BUDGET-004") == 3
    assert rules.count("BUDGET-005") == 1

    # With require_max_tokens=False, BUDGET-004 is suppressed but missing_max_tokens_count is still recorded
    relaxed_policy = BudgetPolicy(
        max_cost_per_1k_requests_usd=100.0,
        max_monthly_projected_usd=5000.0,
        require_max_tokens=False,
    )
    relaxed_res = evaluate_pr_estimates(estimates[:3], relaxed_policy, daily_requests=100)
    assert relaxed_res["passed"] is True
    assert relaxed_res["missing_max_tokens_count"] == 3


def test_evaluate_pr_estimates_input_type_and_value_guards():
    policy = BudgetPolicy()
    with pytest.raises(TypeError):
        evaluate_pr_estimates([], {"max_cost_per_1k_requests_usd": 5.0})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        evaluate_pr_estimates([], policy, daily_requests=-1)
    with pytest.raises(ValueError):
        evaluate_pr_estimates([], policy, daily_requests=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        evaluate_pr_estimates("not-a-list", policy)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        evaluate_pr_estimates(["not-a-dict"], policy)  # type: ignore[list-item]


# ---------------------------------------------------------------------------
# prompt_bloat_detector tests
# ---------------------------------------------------------------------------


def test_scan_prompt_bloat_001_prompt_threshold_and_surfaces():
    exact_2000 = "a" * 2000
    over_2000 = "a" * 2001

    safe_code = f'''
system_prompt = "{exact_2000}"
unrelated_data = "{over_2000}"
'''
    assert scan_prompt_bloat(safe_code, "safe.py") == []

    bloated_code = f'''
system_prompt = "{over_2000}"
systemPrompt = "{over_2000}"
payload = {{"content": "{over_2000}"}}
def run(instructions="{over_2000}"):
    return call_llm(template="{over_2000}")
build_prompt("{over_2000}")
'''
    findings = scan_prompt_bloat(bloated_code, "bloated.py")
    assert len(findings) == 6
    assert all(f["rule"] == "BLOAT-001" for f in findings)
    assert all(f["file"] == "bloated.py" for f in findings)
    assert all(f["severity"] == "MEDIUM" for f in findings)


def test_scan_prompt_bloat_001_concat_fstring_and_dos_safe_repeat():
    long_literal = "z" * 2001
    code = f'''
prompt_concat = ("x" * 1000) + ("y" * 1001)
prompt_fstr = f"prefix {long_literal} {{dynamic_var}}"
# Security/boundary: astronomical repeat must NOT allocate memory or hang
prompt_dos = "A" * 10_000_000_000
prompt_neg = "A" * -5000
'''
    findings = scan_prompt_bloat(code, "dos_check.py")
    assert [f["rule"] for f in findings] == ["BLOAT-001", "BLOAT-001", "BLOAT-001"]
    assert [f["line"] for f in findings] == [2, 3, 5]


def test_scan_prompt_bloat_002_rag_top_k_boundaries():
    code = '''
top_k = 20
neg_ok = search(top_k=-5)
bad_assign = 0
top_k = 21
results = vector_store.query(top_k=50)
cfg = {"top_k": 100}
def retrieve(top_k=25):
    pass
topK = 30
'''
    findings = scan_prompt_bloat(code, "rag.py")
    assert len(findings) == 5
    assert all(f["rule"] == "BLOAT-002" for f in findings)
    assert [f["line"] for f in findings] == [5, 6, 7, 8, 10]


def test_scan_prompt_bloat_003_unbounded_history_loops_and_scope():
    code = '''
messages = []
messages.append("outside loop is ok")

for turn in turns:
    messages.append(turn)
    results.append(turn)

async def stream_chat(stream):
    async for chunk in stream:
        self.chat_memory.append(chunk)

while active:
    def inner_callback(msg):
        history.append(msg)
    history.append("outer")
'''
    findings = scan_prompt_bloat(code, "loops.py")
    assert len(findings) == 3
    assert all(f["rule"] == "BLOAT-003" for f in findings)
    # Line 6 (for), Line 11 (async for), Line 16 (while); NOT line 3, line 7, or line 15 (inner def)
    assert [f["line"] for f in findings] == [6, 11, 16]


def test_scan_prompt_bloat_003_bounded_mitigations_and_continue_bypass():
    bounded_code = '''
from collections import deque

def bounded_examples(items):
    messages = []
    for x in items:
        messages.append(x)
        messages = messages[-20:]

    history = []
    for x in items:
        if len(history) < 50:
            history.append(x)

    chat_memory = deque(maxlen=100)
    for x in items:
        chat_memory.append(x)

    cleared = []
    for x in items:
        messages.clear()
        messages.append(x)

    deleted = []
    for x in items:
        history.append(x)
        del history[:-10]
'''
    assert scan_prompt_bloat(bounded_code, "bounded.py") == []

    bypass_code = '''
def continue_bypass(items):
    messages = []
    for x in items:
        messages.append(x)
        if x.skip:
            continue
        messages = messages[-10:]
'''
    findings = scan_prompt_bloat(bypass_code, "bypass.py")
    assert len(findings) == 1
    assert findings[0]["rule"] == "BLOAT-003"
    assert findings[0]["line"] == 5


def test_scan_prompt_bloat_syntax_error_empty_and_ordering():
    assert scan_prompt_bloat("", "empty.py") == []
    assert scan_prompt_bloat("def broken(:\n    pass", "broken.py") == []

    mixed = f'''
top_k = 50
prompt = "{"a" * 2005}"
for x in xs:
    messages.append(x)
'''
    findings = scan_prompt_bloat(mixed, "mixed.py")
    assert [(f["line"], f["rule"]) for f in findings] == [
        (2, "BLOAT-002"),
        (3, "BLOAT-001"),
        (5, "BLOAT-003"),
    ]
