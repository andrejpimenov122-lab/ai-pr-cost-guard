# Security Policy

This policy covers **ai-pr-cost-guard 0.3.0** (MIT), as declared in `pyproject.toml`.

## Reporting a Vulnerability

Please report vulnerabilities privately; do not open public issues containing
exploit details, real API keys, private source code, or third-party data.

- Preferred channel, when available: [GitHub private security report](https://github.com/andrejpimenov122-lab/ai-pr-cost-guard/security/advisories/new).
- This GitHub URL is **planned, published after the owner pushes**. Both the
  repository and report URL returned HTTP 404 on 2026-11-22; private reporting
  availability is **not verified**. Use email until it is available.
- Fallback: **andreyy.2200223@gmail.com**.
- Include the version/commit, affected module, minimal sanitized reproducer,
  invocation and policy settings, expected/actual results, and security impact.
- We aim to acknowledge reports within **72 hours** and target coordinated
  disclosure within **14 days** of receipt. These are targets, not guaranteed
  fix deadlines; we will coordinate any necessary extension with the reporter.

## Supported Versions

| Version | Supported |
| ------- | --------- |
| 0.3.x | Yes |
| < 0.3 | No |

## Scope

Security reports are welcome for the following local project components:

- `cost_guard.py`: Python AST and JS/TS scanning, secret redaction, notebook
  input handling, diff filtering, policy loading, suppressions, and CLI reports.
- `cost_guard_ext/`: `pricing_catalog.py`, `budget_gate.py`, `batch_simulator.py`,
  `context_window_guard.py`, `prompt_bloat_detector.py`,
  `embedding_cost_planner.py`, `cost_trend_ledger.py`, `notebook_finops.py`,
  `ts_sdk_scanner.py`, `sarif_formatter.py`, `gitlab_bitbucket_exporter.py`,
  and `mcp_finops_server.py`, including package initialization.
- Repository integration surfaces: `action.yml`, `.pre-commit-hooks.yaml`,
  packaging in `pyproject.toml`, and documented CI workflows.
- Local development additions `cost_guard_ext/polyglot/`, `otel_genai_spans.py`,
  and `sarif_dedup.py` are also reportable; `CHANGELOG.md` marks these as
  **unreleased (0.4.0 candidate)**, not 0.3.0 release features.

Third-party SDKs, model providers, and hosting platforms are outside this
project's remediation scope. Report defects in our integrations privately.

## Threat Model

- Treat PR source, unified diffs, notebook JSON/outputs, policy files, and MCP
  requests as untrusted. Report parsing crashes, excessive resource consumption,
  unintended file access, or leakage across these input/output boundaries.
- The tool statically checks exposed keys, unbounded LLM loops/retries, missing
  token caps/timeouts, and modeled costs. It is not a runtime spending limiter;
  estimates do not guarantee actual provider charges or exhaustive detection.
- Changes to disabled rules, severity thresholds, suppressions, or scanned diff
  scope can weaken a gate. Review policy and CI changes separately from findings.
- The notebook auditor is non-executing. Polyglot scanners use lexical/structural
  heuristics with limited cross-file visibility; false negatives are possible.
  The core CLI does not automatically invoke the polyglot router.
- MCP uses JSON-RPC over stdio. Run it with only the filesystem permissions its
  client needs; the documented prompt-bloat tool accepts a local `path` input.
- Reports may contain paths, messages, and supplied snippets. Review artifacts
  and PR summaries before publishing, even when detected keys are redacted.

## Security Practices

- `pyproject.toml` declares `dependencies = []`: zero runtime dependencies.
  The build system separately requires `setuptools>=61.0`.
- The FinOps playbook documents offline execution with zero outbound network
  calls: no telemetry is part of that documented local execution model.
  Hosted-demo telemetry and retention are **not verified**; use synthetic inputs.
- The README and core module docstring describe redacted secret findings.
  Never include working credentials in reports or reproduction samples.
- `CHANGELOG.md` documents deterministic SHA-256 SARIF fingerprints for finding
  identity; these are not package signatures or integrity verification.
  Lockfile enforcement is **not verified** by the reviewed release sources.
- Evidence checked with curl HTTP status and fetched page text on 2026-11-22:
  [PyPI](https://pypi.org/project/ai-pr-cost-guard/) returned 200 with a client
  challenge, so its release contents are **not verified**;
  [Hugging Face Space](https://huggingface.co/spaces/snsnshnwh/ai-pr-cost-guard)
  returned 200 and identified AI PR Cost Guard. Demo functionality is **not verified**.
  Local claims above derive from README, changelog, package metadata, module
  docstrings, and the two engineering guides in `docs/`.

## Coordinated Disclosure and Credit

Please allow private triage and remediation before releasing exploit details.
We will coordinate the advisory and disclosure date with the reporter and offer
public credit with their consent; anonymous reports and credit are welcome.
