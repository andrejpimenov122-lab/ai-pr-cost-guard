"""Deterministic offline unit tests for Wave 8 Cost-Guard extensions:
- cost_guard_ext.notebook_finops (audit_ipynb_json)
- cost_guard_ext.ts_sdk_scanner (scan_typescript_llm_calls)
- cost_guard_ext.context_window_guard (check_context_window_fit)
"""

from __future__ import annotations

import pytest

from cost_guard_ext.context_window_guard import check_context_window_fit
from cost_guard_ext.notebook_finops import audit_ipynb_json
from cost_guard_ext.ts_sdk_scanner import scan_typescript_llm_calls


# ---------------------------------------------------------------------------
# 1. notebook_finops.audit_ipynb_json tests
# ---------------------------------------------------------------------------


def test_notebook_llm_call_in_loop_and_magic_lines() -> None:
    nb = {
        "cells": [
            {"cell_type": "markdown", "source": ["# Intro\n"]},
            {
                "cell_type": "code",
                "source": [
                    "%%time\n",
                    "%matplotlib inline\n",
                    "for prompt in prompts:\n",
                    "    resp = client.chat.completions.create(model='gpt-4o-mini', messages=[])\n",
                ],
                "outputs": [],
            },
        ]
    }
    findings = audit_ipynb_json(nb, filename="demo.ipynb")
    assert len(findings) == 1
    finding = findings[0]
    assert finding["rule"] == "NB-001"
    assert finding["severity"] == "HIGH"
    assert finding["file"] == "demo.ipynb"
    assert finding["cell"] == 2
    assert finding["line"] == 4


def test_notebook_cross_cell_import_alias_and_comprehension() -> None:
    nb = {
        "cells": [
            {
                "cell_type": "code",
                "source": "import litellm as ll\n",
                "outputs": [],
            },
            {
                "cell_type": "code",
                "source": "results = [ll.completion(model='gpt-4o', messages=m) for m in batches]\n",
                "outputs": [],
            },
        ]
    }
    findings = audit_ipynb_json(nb, filename="alias.ipynb")
    assert [f["rule"] for f in findings] == ["NB-001"]
    assert findings[0]["cell"] == 2
    assert findings[0]["line"] == 1


def test_notebook_batch_embedding_uncached_vs_cached() -> None:
    nb = {
        "cells": [
            {
                "cell_type": "code",
                "source": (
                    "vecs = client.embeddings.create(model='text-embedding-3-small', input=documents)\n"
                ),
                "outputs": [],
            },
            {
                "cell_type": "code",
                "source": (
                    "from functools import lru_cache\n"
                    "@lru_cache(maxsize=128)\n"
                    "def get_vecs(docs_tuple):\n"
                    "    return client.embeddings.create(model='text-embedding-3-small', input=list(docs_tuple))\n"
                ),
                "outputs": [],
            },
            {
                "cell_type": "code",
                "source": (
                    "if batch_key not in embedding_cache:\n"
                    "    embedding_cache[batch_key] = embedder.embed_documents(texts)\n"
                ),
                "outputs": [],
            },
        ]
    }
    findings = audit_ipynb_json(nb)
    assert len(findings) == 1
    assert findings[0]["rule"] == "NB-002"
    assert findings[0]["severity"] == "MEDIUM"
    assert findings[0]["cell"] == 1
    assert findings[0]["line"] == 1


def test_notebook_large_inline_output_exceeds_one_mib() -> None:
    oversized_text = "x" * (1024 * 1024 + 128)
    nb = {
        "cells": [
            {
                "cell_type": "code",
                "source": "print('small')\n",
                "outputs": [{"output_type": "stream", "name": "stdout", "text": ["ok\n"]}],
            },
            {
                "cell_type": "code",
                "source": "print('huge')\n",
                "outputs": [{"output_type": "stream", "name": "stdout", "text": [oversized_text]}],
            },
        ]
    }
    findings = audit_ipynb_json(nb, filename="heavy.ipynb")
    assert len(findings) == 1
    assert findings[0]["rule"] == "NB-003"
    assert findings[0]["severity"] == "MEDIUM"
    assert findings[0]["file"] == "heavy.ipynb"
    assert findings[0]["cell"] == 2
    assert findings[0]["line"] == 1


# ---------------------------------------------------------------------------
# 2. ts_sdk_scanner.scan_typescript_llm_calls tests
# ---------------------------------------------------------------------------


def test_ts_scanner_vercel_missing_max_tokens_and_abort_signal() -> None:
    ts_code = """
    import { generateText } from 'ai';
    const res = await generateText({
      model: openai('gpt-4o-mini'),
      prompt: 'Summarize this PR',
    });
    """
    findings = scan_typescript_llm_calls(ts_code, filename="pr_bot.ts")
    assert [f["rule"] for f in findings] == ["COST-003", "COST-004"]
    assert all(f["sdk"] == "vercel-ai" and f["call"] == "generateText" for f in findings)
    assert findings[0]["severity"] == "MEDIUM"
    assert findings[1]["severity"] == "LOW"
    assert findings[0]["file"] == "pr_bot.ts"
    assert findings[0]["line"] == 3


def test_ts_scanner_vercel_compliant_with_spread_and_generics() -> None:
    ts_code = """
    const sharedGuards = {
      maxOutputTokens: 512,
      abortSignal: AbortSignal.timeout(15_000),
    } as const;

    const stream = streamText<MyOutput>({
      model: anthropic('claude-sonnet-4-6'),
      prompt: `Hello ${userName}`,
      ...sharedGuards,
    });
    """
    assert scan_typescript_llm_calls(ts_code, filename="stream.ts") == []


def test_ts_scanner_openai_client_level_timeout_and_missing_cap() -> None:
    ts_code = """
    const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY, timeout: 20_000 });
    const completion = await openai.chat.completions.create({
      model: 'gpt-5.4-mini',
      messages: [{ role: 'user', content: 'Hi' }],
    });
    """
    findings = scan_typescript_llm_calls(ts_code, filename="openai_client.ts")
    # Client has a valid finite timeout, so only COST-003 (missing token cap) fires.
    assert [f["rule"] for f in findings] == ["COST-003"]
    assert findings[0]["sdk"] == "openai"
    assert findings[0]["call"] == "chat.completions.create"


def test_ts_scanner_openai_request_options_and_invalid_values() -> None:
    compliant_ts = """
    const out = await client.chat.completions.create(
      { model: 'gpt-4o', messages, max_completion_tokens: 1024 },
      { signal: AbortSignal.timeout(10_000) }
    );
    """
    assert scan_typescript_llm_calls(compliant_ts) == []

    invalid_ts = """
    const bad = await client.chat.completions.create(
      { model: 'gpt-4o', messages, max_tokens: 0 },
      { timeout: Infinity }
    );
    """
    findings = scan_typescript_llm_calls(invalid_ts)
    assert [f["rule"] for f in findings] == ["COST-003", "COST-004"]
    assert "max_tokens" in findings[0]["message"]
    assert "timeout" in findings[1]["message"]


def test_ts_scanner_ignores_comments_strings_regex_and_declarations() -> None:
    ts_code = """
    // generateText({ prompt: 'commented out' })
    /* client.chat.completions.create({ model: 'gpt-4o' }) */
    const rx = /generateText\\(\\{/g;
    const label = "streamText({ prompt: 'not a call' })";
    function generateText(opts: Options) {
      return opts;
    }
    """
    assert scan_typescript_llm_calls(ts_code) == []


# ---------------------------------------------------------------------------
# 3. context_window_guard.check_context_window_fit tests
# ---------------------------------------------------------------------------


def test_context_window_fit_well_within_budget_and_provider_prefix() -> None:
    result = check_context_window_fit("openai/gpt-4o", estimated_input_tokens=20_000, max_output_tokens=4_000)
    assert result["model"] == "gpt-4o"
    assert result["provider"] == "openai"
    assert result["context_window"] == 128_000
    assert result["total_tokens"] == 24_000
    assert result["fits"] is True
    assert result["overflow_tokens"] == 0
    assert result["remaining_tokens"] == 104_000
    assert result["available_input_tokens"] == 124_000
    assert result["lost_in_middle_risk"] is False
    assert result["pricing_thresholds_crossed"] == []
    assert result["warnings"] == []


def test_context_window_exact_75_percent_boundary_vs_strictly_above() -> None:
    # gpt-4o has a 128,000 context window; 75% is exactly 96,000 tokens.
    at_75 = check_context_window_fit("gpt-4o", estimated_input_tokens=92_000, max_output_tokens=4_000)
    assert at_75["utilization_pct"] == pytest.approx(75.0)
    assert at_75["lost_in_middle_risk"] is False
    assert at_75["warnings"] == []

    above_75 = check_context_window_fit("gpt-4o", estimated_input_tokens=92_001, max_output_tokens=4_000)
    assert above_75["lost_in_middle_risk"] is True
    assert [w["rule"] for w in above_75["warnings"]] == ["CONTEXT-002"]


def test_context_window_exact_100_percent_fit_vs_overflow() -> None:
    exact_fit = check_context_window_fit("gpt-4o", estimated_input_tokens=124_000, max_output_tokens=4_000)
    assert exact_fit["fits"] is True
    assert exact_fit["overflow_tokens"] == 0
    assert [w["rule"] for w in exact_fit["warnings"]] == ["CONTEXT-002"]

    overflow = check_context_window_fit("gpt-4o", estimated_input_tokens=125_000, max_output_tokens=4_000)
    assert overflow["fits"] is False
    assert overflow["overflow_tokens"] == 1_000
    assert overflow["remaining_tokens"] == 0
    assert [w["rule"] for w in overflow["warnings"]] == ["CONTEXT-001", "CONTEXT-002"]


def test_context_window_pricing_tier_thresholds_128k_and_200k() -> None:
    # gemini-2.5-pro has a 1,000,000-token context window.
    tier_128k = check_context_window_fit("gemini-2.5-pro", estimated_input_tokens=150_000, max_output_tokens=4_000)
    assert tier_128k["fits"] is True
    assert tier_128k["lost_in_middle_risk"] is False
    assert tier_128k["pricing_thresholds_crossed"] == [128_000]
    assert [(w["rule"], w["threshold_tokens"]) for w in tier_128k["warnings"]] == [("CONTEXT-003", 128_000)]

    tier_both = check_context_window_fit("gemini:gemini-2.5-pro", estimated_input_tokens=250_000, max_output_tokens=4_000)
    assert tier_both["pricing_thresholds_crossed"] == [128_000, 200_000]
    assert [w["threshold_tokens"] for w in tier_both["warnings"]] == [128_000, 200_000]


def test_context_window_input_validation_errors() -> None:
    with pytest.raises(TypeError):
        check_context_window_fit("gpt-4o", estimated_input_tokens=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        check_context_window_fit("gpt-4o", estimated_input_tokens=1000, max_output_tokens=12.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        check_context_window_fit("gpt-4o", estimated_input_tokens=-1)
    with pytest.raises(ValueError):
        check_context_window_fit("nonexistent-model-999", estimated_input_tokens=1000)
