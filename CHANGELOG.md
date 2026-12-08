# Changelog

All notable changes to `ai-pr-cost-guard` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] - 0.4.0 candidate

### Added

- `cost_guard_ext/otel_genai_spans.py` — OpenTelemetry GenAI span parser (`analyze_otel_genai_spans`) that decodes `gen_ai.*` attributes (including OTLP `AnyValue` wrappers and cached input tokens) into a `MODEL_PRICING_2026` USD cost breakdown.
- `cost_guard_ext/sarif_dedup.py` — GitHub Code Scanning SARIF 2.1.0 deduplication and payload compaction optimizer enforcing the 5,000-result and 10 MB uncompressed upload ceilings via deterministic SHA-256 fingerprints and rule-index compaction.
- `cost_guard_ext/polyglot/__init__.py` — Unified `scan_any_file(path, content)` router dispatching source, manifest, workflow, Dockerfile, and SQL files to the dependency-free polyglot FinOps scanners in source order.
- `cost_guard_ext/polyglot/go_scanner.py` — Lexical FinOps and secret scanner for Go OpenAI and Anthropic SDK calls (`COST-001`..`COST-004`).
- `cost_guard_ext/polyglot/rust_scanner.py` — Static scanner for Rust `async-openai` and `rig` builders covering hardcoded API keys, unbounded loops/retries, and missing token caps (`COST-001`..`COST-003`).
- `cost_guard_ext/polyglot/java_scanner.py` — Static FinOps scanner for Java Spring AI (`ChatClient`, `ChatOptions`) and LangChain4j (`ChatLanguageModel`, `ChatRequest`) unbounded loops, missing output token caps, and missing timeouts (`COST-002`..`COST-004`).
- `cost_guard_ext/polyglot/csharp_scanner.py` — Token-based FinOps and hardcoded-secret scanner for C# Semantic Kernel source (`COST-001`..`COST-003`).
- `cost_guard_ext/polyglot/kotlin_scanner.py` — Lexical FinOps and secret scanner for Kotlin Koog and OpenAI-Kotlin SDK usage (`COST-001`..`COST-004`).
- `cost_guard_ext/polyglot/swift_scanner.py` — Static scanner for Swift OpenAI/LLM SDKs detecting client-side iOS mobile API key embedding and unbounded retry/Combine loops (`COST-001`, `COST-002`).
- `cost_guard_ext/polyglot/ruby_scanner.py` — Static scanner for Ruby OpenAI and Anthropic SDK calls inside unbounded loops or missing `max_tokens` and `request_timeout` controls (`COST-002`..`COST-004`).
- `cost_guard_ext/polyglot/php_scanner.py` — Lexical FinOps scanner for PHP OpenAI and Laravel Prism calls missing output token caps or HTTP timeouts (`COST-003`, `COST-004`).
- `cost_guard_ext/polyglot/dockerfile_model_guard.py` — Lexical Dockerfile scanner detecting `ENV`/`ARG` baked-in AI API keys (`COST-001`) and unpinned or mutable-ref Hugging Face weight downloads in image layers (`COST-005`).
- `cost_guard_ext/polyglot/k8s_gpu_manifest_guard.py` — Stdlib-only Kubernetes YAML/JSON GPU manifest guard checking missing `nvidia.com/gpu` resource limits (`K8S-GPU-001`), missing `Job`/`CronJob` `activeDeadlineSeconds` (`K8S-GPU-002`), and replica/HPA GPU scaling hazards (`K8S-GPU-003`).
- `cost_guard_ext/polyglot/terraform_ai_finops.py` — Terraform HCL lexical scanner flagging provisioned model throughput SKUs (`A109-PROVISIONED-THROUGHPUT`) and AWS/Azure/GCP GPU compute resources lacking a matching budget alert (`A109-GPU-NO-BUDGET`).
- `cost_guard_ext/polyglot/github_actions_ai_guard.py` — Non-executing GitHub Actions YAML structural scanner detecting paid LLM secret exposure in `pull_request_target` workflows reachable from external forks (`A111`).
- `cost_guard_ext/polyglot/sql_pgvector_guard.py` — PostgreSQL `pgvector` SQL analyzer detecting distance queries without a bounded `LIMIT`/`FETCH FIRST` clause (`COST-PGV-001`) and `vector`/`halfvec`/`sparsevec` columns missing `HNSW` or `IVFFlat` indexes (`COST-PGV-002`).
- `cost_guard_ext/polyglot/agent_framework_guard.py` — Python AST guard detecting missing explicit execution limits (`recursion_limit`, `max_iter`/`max_rpm`, `max_consecutive_auto_reply`) in LangGraph, CrewAI, and AutoGen code (`A114`).
- `cost_guard_ext/polyglot/prompt_template_linter.py` — Python AST prompt-injection linter flagging unescaped or unspotlighted f-string interpolation of untrusted inputs inside system-role prompt templates (`PROMPT-001` / `A115`).
- Polyglot verification suites (`tests/test_polyglot_compiled.py`, `tests/test_polyglot_scripting_mobile.py`, `tests/test_polyglot_infra_ci.py`, `tests/test_polyglot_agents_and_router.py`) and CI workflow template (`docs/workflows/ci.yml`).

## [0.3.0] - 2026-11-21

### Added

- `cost_guard_ext/__init__.py` — Extension package exporting multi-provider LLM pricing and FinOps analysis helpers with zero external `pip` dependencies.
- `cost_guard_ext/pricing_catalog.py` — Offline 2026 pricing catalog (`MODEL_PRICING_2026`) covering 30 models across 7 providers (OpenAI, Anthropic, Google Gemini, Groq, Cohere, DeepSeek, Mistral), `estimate_call_cost()` with cached-input accounting, and `suggest_lower_cost_alternatives()`.
- `cost_guard_ext/budget_gate.py` — Declarative PR budget policy gate (`BUDGET-001`..`BUDGET-005`) enforcing per-1k-request unit cost, 30-day projected burn rate, wildcard `blocked_models` denylists, output token caps, and loop bounds.
- `cost_guard_ext/batch_simulator.py` — 30-day monthly spend and 12-month annualized savings simulator (`simulate_optimization_roi`) for prompt caching and asynchronous Batch API discounts.
- `cost_guard_ext/context_window_guard.py` — Offline context fit (`CONTEXT-001`), `>75%` lost-in-the-middle utilization (`CONTEXT-002`), and `128k`/`200k` long-context pricing tier threshold checks (`CONTEXT-003`).
- `cost_guard_ext/prompt_bloat_detector.py` — Python AST input-token bloat scanner checking oversized prompt literals (`BLOAT-001`), RAG `top_k > 20` (`BLOAT-002`), and unbounded loop growth of message history (`BLOAT-003`).
- `cost_guard_ext/embedding_cost_planner.py` — Vector DB corpus ingestion and re-index cost planner (`estimate_embedding_corpus_cost`) across 16 embedding models (OpenAI, Cohere, Google Gemini, Voyage AI) modeling chunk overlap and Batch API discounts.
- `cost_guard_ext/cost_trend_ledger.py` — Commit-over-commit projected monthly burn-rate delta tracker (`CostTrendLedger`) with CSV and JSON audit export.
- `cost_guard_ext/notebook_finops.py` — Non-executing Jupyter `.ipynb` auditor (`audit_ipynb_json`) detecting looped LLM calls (`NB-001`), uncached looped/batch embeddings (`NB-002`), and `>1 MiB` saved cell outputs (`NB-003`).
- `cost_guard_ext/ts_sdk_scanner.py` — Zero-dependency TypeScript tokenizer and static scanner (`scan_typescript_llm_calls`) for Vercel AI SDK (`generateText`, `streamText`) and OpenAI TS SDK (`chat.completions.create`) `COST-003` and `COST-004` checks.
- `cost_guard_ext/sarif_formatter.py` — Schema-compliant SARIF 2.1.0 exporter (`findings_to_sarif`) with deterministic SHA-256 `partialFingerprints` and sticky GitHub PR Markdown comment renderer (`render_pr_markdown_comment`).
- `cost_guard_ext/gitlab_bitbucket_exporter.py` — GitLab CI/CD Code Quality JSON exporter (`to_gitlab_code_quality`) and Bitbucket Code Insights report/annotation payload builder (`to_bitbucket_annotations`).
- `cost_guard_ext/mcp_finops_server.py` — Pure-stdlib JSON-RPC 2.0 stdio MCP server (`ai-pr-cost-guard-finops`, protocol `2024-11-05`) exposing `estimate_llm_cost`, `simulate_batch_savings`, and `scan_code_prompt_bloat`.
- Documentation and test suites: `docs/FINOPS_PLAYBOOK_V030.md`, `tests/test_cost_ext_core.py`, `tests/test_cost_ext_mcp_sarif.py`, `tests/test_wave8_embed_gitlab_ledger.py`, and `tests/test_wave8_notebook_ts_ctx.py`.

## [0.2.1] - 2026-11-21

### Added

- Expanded diff-aware static gate in `cost_guard.py` supporting `--git-diff`, `--git-ref`, `--diff`, `--diff-file`, `--markdown` (`$GITHUB_STEP_SUMMARY`), `.cost-guard.json` / `[tool.cost-guard]` policy files, inline `# cost-guard: ignore` suppressions, `.env` and `.ipynb` secret scanning with redaction, and `COST-004` missing-timeout detection.
- `uvx ai-pr-cost-guard` quickstart, Hugging Face Spaces demo link, and `language: python` pre-commit hook configuration targeting staged `.py`, `.ts`, `.tsx`, `.js`, `.jsx`, `.mjs`, and `.cjs` files.

## [0.2.0] - 2026-11-19

### Added

- Python packaging in `pyproject.toml` exposing the `ai-pr-cost-guard` and `cost-guard` CLI entrypoints (`cost_guard:main`).
- Python `ast` LLM call inspection, JS/TS loop and call checks, Google Gemini (`AIzaSy...`) API key detection, `.pre-commit-hooks.yaml`, and `docs/ci-workflow-example.yml`.

## [0.1.0] - 2026-11-18

### Added

- Initial `cost_guard.py` CLI scanner (`COST-001`..`COST-003`), composite GitHub Action (`action.yml`), MIT `LICENSE`, community/issue templates, and `tests/test_cost_guard.py`.

---

## GitHub Release notes (copy-paste for v0.4.0)

**Title:** `ai-pr-cost-guard v0.4.0 — Polyglot FinOps Scanners, OpenTelemetry GenAI Cost Breakdown & SARIF Compaction`

### Highlights

- **Polyglot LLM SDK static scanning (`cost_guard_ext.polyglot`):** Adds dependency-free static FinOps and secret scanners for Go, Rust (`async-openai`, `rig`), Java (Spring AI, LangChain4j), C# (Semantic Kernel), Kotlin (Koog, OpenAI-Kotlin), Swift (iOS client-side key leak & retry checks), Ruby (OpenAI, Anthropic), and PHP (OpenAI, Laravel Prism), dispatched via `scan_any_file()`.
- **Infrastructure, CI & `pgvector` cost guards:** Adds offline scanners for Dockerfiles (`COST-001`, `COST-005`), Kubernetes GPU manifests (`K8S-GPU-001`..`003`), Terraform HCL provisioned model throughput and GPU budget alerts (`A109-PROVISIONED-THROUGHPUT`, `A109-GPU-NO-BUDGET`), GitHub Actions `pull_request_target` paid LLM secret exposure (`A111`), and PostgreSQL `pgvector` unbounded distance queries / missing `HNSW` or `IVFFlat` indexes (`COST-PGV-001`, `COST-PGV-002`).
- **Python agent execution bounds & prompt-template linting:** Adds `ast`-based checks for missing explicit execution limits in LangGraph, CrewAI, and AutoGen (`agent_framework_guard`, rule `A114`) and unescaped/unspotlighted untrusted input interpolation inside system-role prompt templates (`prompt_template_linter`, rule `PROMPT-001` / `A115`).
- **OpenTelemetry GenAI span cost breakdown (`otel_genai_spans`):** Parses `gen_ai.*` token, model, and provider span attributes (including OTLP `AnyValue` payloads and cached input token counters) into per-span and total USD estimates using `MODEL_PRICING_2026`.
- **GitHub Code Scanning SARIF 2.1.0 compaction (`sarif_dedup`):** Deduplicates findings by deterministic SHA-256 fingerprint, compacts `tool.driver.rules` indices, and enforces GitHub Code Scanning's 5,000-result and 10 MB uncompressed upload limits using 100% Python 3.11+ standard library with zero external `pip` dependencies.

### Install

```bash
pip install -U ai-pr-cost-guard
```

### Links

- **PyPI:** https://pypi.org/project/ai-pr-cost-guard/
- **Hugging Face Space:** https://huggingface.co/spaces/snsnshnwh/ai-pr-cost-guard
- **GitHub:** https://github.com/andrejpimenov122-lab/ai-pr-cost-guard
