# AI PR Cost Guard v0.3.0 — FinOps Playbook

> **Scope:** Operational and engineering reference for `cost_guard.py` (core diff-aware AST & secret gate) and the `cost_guard_ext/` v0.3.0 FinOps extension suite.  
> **Runtime:** 100% Python 3.11+ standard library — zero external `pip` dependencies, zero outbound network calls, deterministic offline execution.

---

## 1. Architecture & Capability Matrix

AI PR Cost Guard v0.3.0 combines a **fast pre-merge static gate** (`cost_guard.py`) with a **modular FinOps analytics, multi-language scanning, CI reporting, and MCP server suite** (`cost_guard_ext/`).

```text
ai-pr-cost-guard/
├── cost_guard.py                          # Core CLI & diff-aware Python/JS/TS/ipynb gate (COST-001..004)
└── cost_guard_ext/                        # v0.3.0 FinOps extension package
    ├── pricing_catalog.py                 # 2026 30-model / 7-provider pricing catalog & cheaper alternatives
    ├── budget_gate.py                     # Declarative PR budget policy gate (BUDGET-001..005)
    ├── batch_simulator.py                 # Prompt caching + Batch API 30-day & annual ROI simulator
    ├── context_window_guard.py            # Context fit, >75% lost-in-middle & 128k/200k tier checks
    ├── prompt_bloat_detector.py           # Python AST prompt bloat, RAG top_k & unbounded history checks
    ├── embedding_cost_planner.py          # Vector DB corpus embedding & re-index planner (16 models)
    ├── cost_trend_ledger.py               # Commit-over-commit projected monthly burn-rate delta ledger
    ├── notebook_finops.py                 # Non-executing Jupyter .ipynb FinOps auditor (NB-001..003)
    ├── ts_sdk_scanner.py                  # TypeScript Vercel AI SDK & OpenAI SDK static scanner
    ├── sarif_formatter.py                 # SARIF 2.1.0 & GitHub PR sticky Markdown comment formatter
    ├── gitlab_bitbucket_exporter.py       # GitLab Code Quality & Bitbucket Code Insights exporters
    └── mcp_finops_server.py               # Pure-stdlib JSON-RPC 2.0 stdio MCP server for IDE/agent FinOps
```

### Complete Rule ID Catalog

| Rule ID | Module | Default Severity | What It Detects |
| :--- | :--- | :--- | :--- |
| `COST-001` | `cost_guard.py` | **HIGH** | Hardcoded OpenAI (`sk-`, `sk-proj-`, `sk-svcacct-`), Anthropic (`sk-ant-`), or Google Gemini (`AIzaSy...`) API keys across code, `.env`/config files, and `.ipynb` outputs (values always redacted). |
| `COST-002` | `cost_guard.py` | **HIGH** | LLM SDK calls inside unbounded `while`/`for` loops, single-hop helper functions called in loops, or unbounded retry decorators / excessive SDK `max_retries`. |
| `COST-003` | `cost_guard.py`, `ts_sdk_scanner.py` | **MEDIUM** | Missing, invalid, or policy-exceeding output token caps (`max_tokens`, `max_output_tokens`, `max_completion_tokens`, `maxTokens`, `maxOutputTokens`). |
| `COST-004` | `cost_guard.py`, `ts_sdk_scanner.py` | **LOW** | Missing or non-finite `timeout` / `abortSignal` / `signal` on SDK clients or per-request LLM calls. |
| `BUDGET-001` | `budget_gate.py` | **HIGH** | Estimated cost per 1,000 requests exceeds `max_cost_per_1k_requests_usd`. |
| `BUDGET-002` | `budget_gate.py` | **HIGH** | Projected 30-day monthly spend exceeds `max_monthly_projected_usd`. |
| `BUDGET-003` | `budget_gate.py` | **HIGH** | Model matches a `blocked_models` entry (exact or wildcard `fnmatch` pattern). |
| `BUDGET-004` | `budget_gate.py` | **MEDIUM** | Estimate lacks a positive `max_tokens` / `max_output_tokens` / `max_completion_tokens` cap when `require_max_tokens=True`. |
| `BUDGET-005` | `budget_gate.py` | **HIGH** | Estimate executes inside an unbounded loop (`bounded_status == "UNBOUNDED_LOOP"`). |
| `NB-001` | `notebook_finops.py` | **HIGH** | LLM generation call inside a loop or comprehension in a Jupyter code cell. |
| `NB-002` | `notebook_finops.py` | **MEDIUM** | Batch or loop-repeated embedding call in a notebook without a recognizable cache (`@lru_cache`, `@cache`, `cache=True`, cache dict check). |
| `NB-003` | `notebook_finops.py` | **MEDIUM** | Saved notebook cell outputs exceed 1 MiB (`1,048,576` bytes compact UTF-8 JSON). |
| `BLOAT-001` | `prompt_bloat_detector.py` | **MEDIUM** | Hardcoded prompt/instruction/template string literal exceeds `2,000` characters. |
| `BLOAT-002` | `prompt_bloat_detector.py` | **MEDIUM** | RAG retrieval parameter `top_k` exceeds `20`. |
| `BLOAT-003` | `prompt_bloat_detector.py` | **MEDIUM** | Message history (`messages`, `history`, `chat_memory`) appended inside a loop without a bound (`deque(maxlen=...)`, slice trim, `clear()`, or `len(...)` guard). |
| `CONTEXT-001` | `context_window_guard.py` | **HIGH** | `estimated_input_tokens + max_output_tokens` exceeds the model's `context_window`. |
| `CONTEXT-002` | `context_window_guard.py` | **MEDIUM** | Total context utilization strictly exceeds `75%` (lost-in-the-middle recall degradation risk). |
| `CONTEXT-003` | `context_window_guard.py` | **MEDIUM** | `estimated_input_tokens` strictly exceeds `128,000` or `200,000` tokens (potential long-context pricing tier boundary advisory). |

---

## 2. Core Static PR Gate (`cost_guard.py`)

### Supported Scan Modes & CLI Reference

```bash
# 1. Scan a directory or specific files (default: JSON output)
python3 cost_guard.py ./src

# 2. Local pre-commit: scan staged git changes (`git diff --cached`)
python3 cost_guard.py --git-diff --format text

# 3. Branch diff against main
python3 cost_guard.py --git-diff --git-ref origin/main...HEAD --markdown

# 4. Pipe any unified diff over stdin (ideal for CI runners)
git diff origin/main...HEAD | python3 cost_guard.py --diff --markdown

# 5. Fail on HIGH and MEDIUM with an explicit policy file
python3 cost_guard.py --config .cost-guard.json --fail-on HIGH,MEDIUM ./src
```

**CLI Flags:**
- `paths`: Files or directories to scan (defaults to `.` outside diff mode).
- `--git-diff` / `--git-ref <ref>`: Runs `git diff --unified=0 --no-color` (staged index by default, or against `<ref>`).
- `--diff` / `--diff-file <path>`: Parses a unified diff from stdin or a patch file and scopes findings to diff-affected lines.
- `--format {json,text,markdown}`: Output format (`markdown` when `--markdown` is set, otherwise `json`).
- `--markdown`: Emits a Markdown summary with per-call static output ceilings and appends to `$GITHUB_STEP_SUMMARY` when running in GitHub Actions.
- `--config <path>`: Explicit `.cost-guard.json` or `pyproject.toml` policy file.
- `--fail-on <severities>`: Comma-separated blocking severities (default: `HIGH`).

**Exit Codes:** `0` = no blocking violations, `1` = blocking violation(s) found, `2` = CLI / git diff error.

### Policy Configuration & Suppressions

`cost_guard.py` auto-discovers `.cost-guard.json` or `[tool.cost-guard]` in `pyproject.toml`:

```toml
[tool.cost-guard]
max_output_tokens_limit = 16384
max_loop_iterations = 20
max_sdk_retries = 5
max_total_attempts = 15
require_timeout = true
fail_on_severities = ["HIGH"]
disabled_rules = []
require_suppression_reason = true
```

**Inline suppression** (reason is mandatory by default via `-- <reason>` or `reason: <reason>`):
```python
# cost-guard: ignore COST-003 -- structured JSON extraction bounded by schema
resp = client.chat.completions.create(model="gpt-4.1-mini", messages=msgs, timeout=30)
```

---

## 3. 2026 Multi-Provider Pricing Catalog (`cost_guard_ext/pricing_catalog.py`)

`MODEL_PRICING_2026` provides offline USD rates per **1,000,000 tokens** across **30 models and 7 providers**. Model lookups accept bare names (`"gpt-5.4"`) or provider-prefixed identifiers (`"openai/gpt-5.4"`, `"anthropic:claude-sonnet-4-6"`).

### Reference Pricing Table (USD per 1M Tokens)

| Provider | Model | Input | Cached Input | Output | Context Window | Tier | Caching |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :---: |
| **OpenAI** | `gpt-5.4` | $2.50 | $0.25 | $15.00 | 1,000,000 | flagship | Yes |
| **OpenAI** | `gpt-5.4-mini` | $0.75 | $0.075 | $4.50 | 400,000 | mini | Yes |
| **OpenAI** | `gpt-5.4-nano` | $0.20 | $0.02 | $1.25 | 400,000 | nano | Yes |
| **OpenAI** | `gpt-4.1` | $2.00 | $0.50 | $8.00 | 1,000,000 | standard | Yes |
| **OpenAI** | `gpt-4.1-mini` | $0.40 | $0.10 | $1.60 | 1,000,000 | mini | Yes |
| **OpenAI** | `gpt-4o` | $2.50 | $1.25 | $10.00 | 128,000 | standard | Yes |
| **OpenAI** | `gpt-4o-mini` | $0.15 | $0.075 | $0.60 | 128,000 | mini | Yes |
| **OpenAI** | `o3` | $2.00 | $0.50 | $8.00 | 200,000 | reasoning | Yes |
| **OpenAI** | `o4-mini` | $1.10 | $0.275 | $4.40 | 200,000 | reasoning | Yes |
| **Anthropic** | `claude-opus-4-6` | $5.00 | $0.50 | $25.00 | 200,000 | flagship | Yes |
| **Anthropic** | `claude-sonnet-4-6` | $3.00 | $0.30 | $15.00 | 200,000 | standard | Yes |
| **Anthropic** | `claude-haiku-4-5` | $1.00 | $0.10 | $5.00 | 200,000 | mini | Yes |
| **Anthropic** | `claude-3-7-sonnet` | $3.00 | $0.30 | $15.00 | 200,000 | standard | Yes |
| **Google Gemini** | `gemini-2.5-pro` | $1.25 | $0.125 | $10.00 | 1,000,000 | flagship | Yes |
| **Google Gemini** | `gemini-2.5-flash` | $0.30 | $0.03 | $2.50 | 1,000,000 | standard | Yes |
| **Google Gemini** | `gemini-2.5-flash-lite` | $0.10 | $0.01 | $0.40 | 1,000,000 | mini | Yes |
| **Google Gemini** | `gemini-2.0-flash` | $0.10 | $0.025 | $0.40 | 1,000,000 | mini | Yes |
| **Groq** | `llama-3.3-70b-versatile` | $0.59 | $0.59 | $0.79 | 131,072 | standard | No |
| **Groq** | `llama-3.1-8b-instant` | $0.05 | $0.05 | $0.08 | 131,072 | mini | No |
| **Groq** | `qwen-qwq-32b` | $0.29 | $0.29 | $0.39 | 131,072 | reasoning | No |
| **Groq** | `mixtral-8x7b-32768` | $0.24 | $0.24 | $0.24 | 32,768 | standard | No |
| **Cohere** | `command-a-03-2025` | $2.50 | $1.25 | $10.00 | 256,000 | flagship | Yes |
| **Cohere** | `command-r-plus` | $2.50 | $1.25 | $10.00 | 128,000 | standard | Yes |
| **Cohere** | `command-r` | $0.15 | $0.075 | $0.60 | 128,000 | mini | Yes |
| **DeepSeek** | `deepseek-chat` | $0.27 | $0.07 | $1.10 | 128,000 | standard | Yes |
| **DeepSeek** | `deepseek-reasoner` | $0.55 | $0.14 | $2.19 | 128,000 | reasoning | Yes |
| **Mistral** | `mistral-large-latest` | $2.00 | $1.00 | $6.00 | 128,000 | flagship | Yes |
| **Mistral** | `mistral-medium-latest` | $0.40 | $0.20 | $2.00 | 128,000 | standard | Yes |
| **Mistral** | `mistral-small-latest` | $0.10 | $0.05 | $0.30 | 128,000 | mini | Yes |
| **Mistral** | `codestral-latest` | $0.30 | $0.15 | $0.90 | 256,000 | standard | Yes |

### Usage

```python
from cost_guard_ext import estimate_call_cost, suggest_lower_cost_alternatives

# input_tokens is total input (including cached_input_tokens)
cost = estimate_call_cost(
    model="openai/gpt-5.4",
    input_tokens=10_000,
    output_tokens=1_200,
    cached_input_tokens=7_000,
)
# -> {"total_cost_usd": 0.02725, "cache_savings_usd": 0.01575, ...}

# Ranks cheaper models by 70% input / 30% output blended rate
alts = suggest_lower_cost_alternatives("claude-opus-4-6", max_results=3)
```

---

## 4. FinOps Analytics & Policy Guardrails (`cost_guard_ext/`)

### 4.1 Declarative Budget Policy Gate (`budget_gate.py`)

Enforces per-1k-request unit cost, 30-day monthly burn rate, model denylists (supports `fnmatch` wildcards like `"claude-opus-*"` or `"openai/o1*"`), and output token caps against `cost_guard.ScanResult.call_estimates` or `estimate_call_cost` payloads.

```python
from cost_guard_ext.budget_gate import load_budget_policy, evaluate_pr_estimates

policy = load_budget_policy({
    "max_cost_per_1k_requests_usd": 5.0,
    "max_monthly_projected_usd": 200.0,
    "blocked_models": ["claude-opus-*", "o3"],
    "require_max_tokens": True,
})

report = evaluate_pr_estimates(
    estimates=[{"model": "gpt-5.4", "input_tokens": 2000, "max_output_tokens": 800}],
    policy=policy,
    daily_requests=1000,
)
# report["status"] -> "PASS" | "FAIL"
# report["violations"] -> BUDGET-001..BUDGET-005
# report["recommendations"] -> non-blocked cheaper model suggestions on failure
```

### 4.2 Prompt Caching & Batch API ROI Simulator (`batch_simulator.py`)

Models 30-day monthly spend and 12-month annualized savings for constant workloads under prompt caching and asynchronous Batch API discounts (default: `cache_hit_ratio=0.7`, `batch_discount=0.5`).

```python
from cost_guard_ext.batch_simulator import simulate_optimization_roi

roi = simulate_optimization_roi(
    input_tokens=4_000,
    output_tokens=600,
    requests_per_day=5_000,
    input_rate_1m=2.50,
    output_rate_1m=15.00,
    cache_hit_ratio=0.75,
    batch_discount=0.50,
)
# Keys: baseline_monthly_usd, cached_monthly_usd, batch_monthly_usd,
#       combined_monthly_usd, cached_annual_savings_usd,
#       batch_annual_savings_usd, combined_annual_savings_usd, annual_savings_usd
```

### 4.3 Context Window & Long-Context Tier Guard (`context_window_guard.py`)

Checks capacity fit, lost-in-the-middle quality degradation (`> 75%` of context window including `max_output_tokens`), and long-context pricing tier boundaries (`> 128k` and `> 200k` input tokens).

```python
from cost_guard_ext.context_window_guard import check_context_window_fit

check = check_context_window_fit("claude-sonnet-4-6", estimated_input_tokens=160_000, max_output_tokens=4_096)
# check["fits"] -> True
# check["lost_in_middle_risk"] -> True (CONTEXT-002)
# check["pricing_thresholds_crossed"] -> [128000] (CONTEXT-003)
```

### 4.4 Prompt Bloat & Unbounded History Detector (`prompt_bloat_detector.py`)

Static Python AST scanner for input-side token inflation:
- **`BLOAT-001`**: Hardcoded prompt/instruction/template string literals (including `f`-strings and `+`/`*` concatenations) exceeding `2,000` characters.
- **`BLOAT-002`**: RAG `top_k > 20` in assignments, kwargs, dicts, or function defaults.
- **`BLOAT-003`**: Appending to `messages`, `history`, or `chat_memory` inside `for`/`async for`/`while` loops without a size cap. Recognizes `collections.deque(maxlen=N)`, bounded slices (`messages = messages[-10:]`), `del messages[:-10]`, `.clear()`, and `if len(messages) < N:` guards.

```python
from cost_guard_ext.prompt_bloat_detector import scan_prompt_bloat

findings = scan_prompt_bloat(Path("agent.py").read_text(encoding="utf-8"), filename="agent.py")
```

### 4.5 Vector DB Embedding & Re-Index Cost Planner (`embedding_cost_planner.py`)

Estimates initial corpus ingestion and full re-index spend across **16 embedding models** (OpenAI, Cohere, Google Gemini, Voyage AI), modeling sliding-window chunking (~4 chars/token), overlap token overhead, `max_tokens` overflow flags, and 50% Batch API discounts (OpenAI & `gemini-embedding-001`).

```python
from cost_guard_ext.embedding_cost_planner import estimate_embedding_corpus_cost

plan = estimate_embedding_corpus_cost(
    num_docs=50_000,
    avg_chars_per_doc=8_000,
    chunk_size_tokens=512,
    chunk_overlap_tokens=64,
    model="text-embedding-3-small",
)
# plan["total_chunks"], plan["overlap_overhead_tokens"],
# plan["estimated_cost_usd"], plan["batch_cost_usd"], plan["provider_comparison"]
```

### 4.6 Commit-over-Commit Cost Trend Ledger (`cost_trend_ledger.py`)

Tracks projected monthly spend deltas across commits using `budget_gate.evaluate_pr_estimates` snapshots (`monthly_projected_usd` + `commit_sha`/`commit`) and exports audit trails to CSV or JSON.

```python
from cost_guard_ext.cost_trend_ledger import CostTrendLedger

ledger = CostTrendLedger()
ledger.compute_cost_delta(
    {"commit_sha": "a1b2c3d", "monthly_projected_usd": 140.00},
    {"commit_sha": "e4f5g6h", "monthly_projected_usd": 195.50},
)
ledger.export_csv("finops-trend.csv")
ledger.export_json("finops-trend.json")
```

---

## 5. Jupyter Notebook FinOps Auditing (`cost_guard_ext/notebook_finops.py`)

`audit_ipynb_json(nb_data, filename="notebook.ipynb")` statically inspects `.ipynb` JSON documents in cell order **without executing notebook code**. It safely strips IPython line/cell magics (`%timeit`, `%%capture`, `!cmd`) while preserving cell-local line numbers and carries import aliases forward across cells.

| Rule | Severity | Trigger | Remediation |
| :--- | :--- | :--- | :--- |
| `NB-001` | **HIGH** | OpenAI/Anthropic/Gemini/Bedrock/LiteLLM/LangChain generation calls inside `for`, `async for`, `while`, or comprehensions. | Batch inputs, add a hard slice/cap, or move to an asynchronous Batch API job. |
| `NB-002` | **MEDIUM** | Batch or looped embedding calls (`embeddings.create`, `embed_documents`, `SentenceTransformer.encode`, etc.) without a recognizable cache (`@lru_cache`, `@cache`, `cache=True`, or `if x not in cache:`). | Persist embeddings to disk/Parquet or wrap with a disk/memory cache to avoid re-billing on kernel restarts. |
| `NB-003` | **MEDIUM** | Saved cell `outputs` exceed `1 MiB` (`1,048,576` bytes compact UTF-8 JSON). | Strip notebook outputs before commit (`nbstripout`) or externalize large payloads. |

```python
import json
from pathlib import Path
from cost_guard_ext.notebook_finops import audit_ipynb_json

nb = json.loads(Path("experiments/eval.ipynb").read_text(encoding="utf-8"))
findings = audit_ipynb_json(nb, filename="experiments/eval.ipynb")
```

---

## 6. TypeScript & Vercel AI SDK Scanner (`cost_guard_ext/ts_sdk_scanner.py`)

`scan_typescript_llm_calls(ts_source, filename="app.ts")` uses a custom zero-dependency TypeScript/JavaScript tokenizer that accurately ignores comments, regex literals, and string/template contents, strips TypeScript generics (`generateText<T>(...)`) and `as`/`satisfies` assertions, resolves local `const opts = { ... }` object spreads, and tracks `new OpenAI({ timeout })` / `new AzureOpenAI({ timeout })` client instances.

### Targeted SDK Calls & Rules

| SDK | Calls Scanned | Valid Output Cap Keys (`COST-003`) | Valid Timeout / Signal Keys (`COST-004`) |
| :--- | :--- | :--- | :--- |
| **Vercel AI SDK** | `generateText(...)`, `streamText(...)` | `maxTokens`, `maxOutputTokens` | `abortSignal`, `signal`, `timeout` |
| **OpenAI TS SDK** | `*.chat.completions.create(...)` | `max_completion_tokens`, `max_tokens`, `maxTokens`, `maxOutputTokens` | `timeout` (client or request options), `signal`, `abortSignal` |

```typescript
// Compliant Vercel AI SDK call (passes COST-003 and COST-004)
const result = await generateText({
  model: openai("gpt-5.4-mini"),
  prompt: userQuery,
  maxOutputTokens: 1024,
  abortSignal: AbortSignal.timeout(15_000),
});
```

```python
from pathlib import Path
from cost_guard_ext.ts_sdk_scanner import scan_typescript_llm_calls

findings = scan_typescript_llm_calls(Path("src/chat.ts").read_text(encoding="utf-8"), "src/chat.ts")
```

---

## 7. SARIF 2.1.0 & GitHub PR Sticky Comments (`cost_guard_ext/sarif_formatter.py`)

### SARIF 2.1.0 for GitHub Code Scanning

`findings_to_sarif(findings, version="0.3.0")` outputs a schema-compliant SARIF 2.1.0 document (`https://json.schemastore.org/sarif-2.1.0.json`) with:
- Severity mapping: `CRITICAL`/`HIGH` -> `error` (`security-severity` `9.5`/`8.0`), `MEDIUM` -> `warning` (`5.5`), `LOW` -> `note` (`2.5`).
- Deterministic 32-char SHA-256 `partialFingerprints.primaryLocationLineHash` for alert deduplication across PR updates.
- Rich rule descriptors for `COST-001`..`COST-004` and automatic descriptor generation for extension rules (`NB-*`, `BLOAT-*`, `BUDGET-*`, `CONTEXT-*`).

```yaml
# .github/workflows/finops-sarif.yml
- name: Run AI PR Cost Guard & Export SARIF
  run: |
    python3 -c '
    import json, pathlib
    import cost_guard
    from cost_guard_ext.sarif_formatter import findings_to_sarif, render_pr_markdown_comment

    res = cost_guard.scan_path_detailed(pathlib.Path("src"))
    sarif = findings_to_sarif(res.issues, version="0.3.0")
    pathlib.Path("cost-guard.sarif").write_text(json.dumps(sarif, indent=2))
    pathlib.Path("pr-comment.md").write_text(
        render_pr_markdown_comment(res.issues, monthly_projection_usd=0.0)
    )
    '

- name: Upload SARIF to GitHub Code Scanning
  uses: github/codeql-action/upload-sarif@v3
  with:
    sarif_file: cost-guard.sarif
```

### Sticky PR Comments

`render_pr_markdown_comment(findings, monthly_projection_usd=0.0)` prefixes output with `<!-- ai-pr-cost-guard:sticky-comment -->` (`STICKY_COMMENT_MARKER`) so CI bots can find and update a single comment per PR instead of spamming new comments on every push.

---

## 8. GitLab Code Quality & Bitbucket Code Insights (`cost_guard_ext/gitlab_bitbucket_exporter.py`)

### GitLab CI/CD Code Quality

`to_gitlab_code_quality(findings)` produces a Code Climate JSON array compatible with `artifacts:reports:codequality`:
- Severity mapping: `CRITICAL` -> `critical`, `HIGH` -> `major`, `MEDIUM` -> `minor`, `LOW` -> `info`.
- Categories: `["Security"]` for `COST-001`/secret rules; `["Performance", "Bug Risk"]` for FinOps/reliability rules.
- Guaranteed unique 32-character hex `fingerprint` per issue.

```yaml
# .gitlab-ci.yml
ai_cost_guard:
  image: python:3.11-slim
  script:
    - |
      python3 -c '
      import json, pathlib, cost_guard
      from cost_guard_ext.gitlab_bitbucket_exporter import to_gitlab_code_quality
      res = cost_guard.scan_path_detailed(pathlib.Path("src"))
      pathlib.Path("gl-code-quality-report.json").write_text(
          json.dumps(to_gitlab_code_quality(res.issues), indent=2)
      )
      '
  artifacts:
    reports:
      codequality: gl-code-quality-report.json
```

### Bitbucket Code Insights

`to_bitbucket_annotations(findings)` returns a Code Insights report payload (`title`, `details`, `report_type` = `SECURITY` or `BUG`, `result` = `FAILED` on `CRITICAL`/`HIGH` else `PASSED`, `data` summary counters, and `annotations` capped at Bitbucket's `1,000`-annotation limit with `450`-char summaries).

```python
import json
from pathlib import Path
import cost_guard
from cost_guard_ext.gitlab_bitbucket_exporter import to_bitbucket_annotations

res = cost_guard.scan_path_detailed(Path("src"))
payload = to_bitbucket_annotations(res.issues)
# PUT report metadata (without "annotations") to:
#   /2.0/repositories/{workspace}/{repo}/commit/{sha}/reports/ai-pr-cost-guard
# POST payload["annotations"] in batches of 100 to:
#   /2.0/repositories/{workspace}/{repo}/commit/{sha}/reports/ai-pr-cost-guard/annotations
Path("bitbucket-insights.json").write_text(json.dumps(payload, indent=2))
```

---

## 9. FinOps MCP Server (`cost_guard_ext/mcp_finops_server.py`)

`mcp_finops_server.py` is a pure-stdlib **JSON-RPC 2.0 stdio Model Context Protocol (MCP) server** (`protocolVersion: "2024-11-05"`, `serverInfo: {"name": "ai-pr-cost-guard-finops", "version": "0.3.0"}`). It lets coding agents and IDEs query 2026 pricing, simulate batch/caching ROI, and detect prompt bloat interactively before code is even committed.

### Supported MCP Methods
- `initialize`, `notifications/initialized`, `ping`
- `tools/list`, `tools/call`
- Single and JSON-RPC batch requests over line-delimited stdio (`serve_stdio`).

### Exposed MCP Tools

| Tool Name | Required Parameters | Optional Parameters | Output Highlights |
| :--- | :--- | :--- | :--- |
| `estimate_llm_cost` | `model`, `input_tokens`, `output_tokens` | `cached_input_tokens` (`0`), `include_alternatives` (`true`), `max_alternatives` (`3`) | Exact USD breakdown, cache savings, and ranked cheaper alternatives. |
| `simulate_batch_savings` | `model`, `requests_per_day`, `avg_input_tokens`, `avg_output_tokens` | `cache_hit_rate` (`0.0`), `batch_discount_rate` (`0.5`), `days` (`30`) | Baseline vs. cached vs. batch+cached period spend, savings %, and cheaper models. |
| `scan_code_prompt_bloat` | `code` or `path` | `max_prompt_chars` (`4000`), `model` (`"gpt-5.4"`) | Detects oversized prompts, un-dedented multiline strings, unbounded `.read()`/`json.dumps()`, boilerplate, excessive blank lines, and estimated USD bloat per call. |

### IDE / MCP Client Configuration

Add to Cursor (`.cursor/mcp.json`), Claude Desktop, or VS Code MCP settings:

```json
{
  "mcpServers": {
    "ai-pr-cost-guard-finops": {
      "command": "python3",
      "args": ["-m", "cost_guard_ext.mcp_finops_server"],
      "cwd": "/path/to/ai-pr-cost-guard"
    }
  }
}
```

### Quick Stdio Smoke Test

```bash
printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"estimate_llm_cost","arguments":{"model":"gpt-5.4","input_tokens":5000,"output_tokens":1000,"cached_input_tokens":3000}}}' \
  | python3 -m cost_guard_ext.mcp_finops_server
```

---

## 10. Operational Rollout & Incident Runbook

### Phased Adoption Checklist

1. **Phase 1 — Developer Guardrails (Day 1):**
   - Enable pre-commit hook (`cost-guard --git-diff --format text`) to block `COST-001` (leaked keys) and `COST-002` (unbounded loops) locally.
   - Register `cost_guard_ext.mcp_finops_server` in team IDE configs so engineers price prompts and simulate batching while coding.
2. **Phase 2 — CI/CD Enforcement (Week 1):**
   - Add `cost_guard.py --diff --markdown` + `sarif_formatter.findings_to_sarif` on GitHub (or `to_gitlab_code_quality` / `to_bitbucket_annotations` on GitLab/Bitbucket).
   - Enable `ts_sdk_scanner.scan_typescript_llm_calls` for frontend/BFF repos and `notebook_finops.audit_ipynb_json` for data science repos.
3. **Phase 3 — Continuous FinOps Governance (Month 1):**
   - Enforce `budget_gate.evaluate_pr_estimates` with org-wide `max_cost_per_1k_requests_usd`, `max_monthly_projected_usd`, and `blocked_models`.
   - Record main-branch snapshots in `CostTrendLedger` and archive CSV/JSON trend artifacts per release.
   - Run `embedding_cost_planner.estimate_embedding_corpus_cost` before any vector DB schema migration or re-index.

### Incident Response: `COST-001` (Exposed API Key)

1. **Revoke immediately** in the provider console (OpenAI / Anthropic / Google Cloud) — deleting a commit does **not** revoke a leaked key.
2. **Rotate** credentials in your secret manager and verify usage logs for unauthorized spend spikes.
3. **Audit git history** with Gitleaks or TruffleHog and rewrite/purge history if the repository is public.

### Local Verification Suite

```bash
python3 -m compileall -q cost_guard.py cost_guard_ext
python3 -m unittest discover -s tests -v
```
