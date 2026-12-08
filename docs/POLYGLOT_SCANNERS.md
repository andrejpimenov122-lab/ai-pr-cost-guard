# Polyglot FinOps Scanners Guide (`cost_guard_ext.polyglot`)

> **Scope:** Engineering and integration guide for the dependency-free polyglot FinOps scanners in `cost_guard_ext/polyglot/`, covering 13 non-Python language, infrastructure, CI, and SQL targets plus 2 Python AST extension linters.  
> **Runtime:** 100% Python 3.11+ standard library — zero external `pip` packages, zero language toolchains, zero network access, deterministic offline execution.

---

## 1. Router Entry Points & Module Exports

`cost_guard_ext.polyglot` provides a single file-routing entry point (`scan_any_file`) alongside direct imports for each underlying scanner module and function.

### Verifying Exported Symbols

From `projects_src/ai-pr-cost-guard`:

```bash
python3 -c "import cost_guard_ext.polyglot as p; print(dir(p))"
```

Verified output:

```python
[
    'Callable', 'PurePosixPath', '_SCANNERS', '__all__', '__annotate__',
    '__builtins__', '__cached__', '__conditional_annotations__', '__doc__',
    '__file__', '__loader__', '__name__', '__package__', '__path__', '__spec__',
    'agent_framework_guard', 'csharp_scanner', 'dockerfile_model_guard',
    'github_actions_ai_guard', 'go_scanner', 'java_scanner',
    'k8s_gpu_manifest_guard', 'kotlin_scanner', 'lint_prompt_templates',
    'php_scanner', 'prompt_template_linter', 'ruby_scanner', 'rust_scanner',
    'scan_agent_framework_code', 'scan_any_file', 'scan_csharp_source',
    'scan_dockerfile', 'scan_github_workflow', 'scan_go_source',
    'scan_java_source', 'scan_k8s_yaml', 'scan_kotlin_source',
    'scan_php_source', 'scan_ruby_source', 'scan_rust_source',
    'scan_sql_pgvector', 'scan_swift_source', 'scan_terraform_hcl',
    'sql_pgvector_guard', 'swift_scanner', 'terraform_ai_finops',
]
```

### Primary Router: `scan_any_file(path: str, content: str) -> list[dict]`

Defined in `cost_guard_ext/polyglot/__init__.py` (`__all__ = ["scan_any_file"]`):

- **In-memory execution:** Accepts a logical file path (`path`) and UTF-8 source string (`content`) without touching the filesystem, preserving the caller's exact `path` string in each finding's `"file"` field.
- **Cross-platform, case-insensitive routing:** Normalizes `\` to `/` via `PurePosixPath` for suffix/basename matching while keeping the original POSIX or Windows path untouched in findings.
- **Dispatch table (`_SCANNERS`) & `Dockerfile` special case:**
  - If `PurePosixPath(path).name.lower() == "dockerfile"`, runs `(scan_dockerfile,)`.
  - Otherwise looks up `PurePosixPath(path).suffix.lower()` in `_SCANNERS`:
    - `.go` -> `(scan_go_source,)`
    - `.rs` -> `(scan_rust_source,)`
    - `.java` -> `(scan_java_source,)`
    - `.cs` -> `(scan_csharp_source,)`
    - `.rb` -> `(scan_ruby_source,)`
    - `.php` -> `(scan_php_source,)`
    - `.kt` -> `(scan_kotlin_source,)`
    - `.swift` -> `(scan_swift_source,)`
    - `.tf` -> `(scan_terraform_hcl,)`
    - `.yaml` / `.yml` -> `(scan_k8s_yaml, scan_github_workflow)`
    - `.sql` -> `(scan_sql_pgvector,)`
    - `.py` -> `(scan_agent_framework_code, lint_prompt_templates)`
  - Unsupported extensions (e.g., `.md`, `.txt`, `.json`) return `[]`.
- **Deterministic ordering:** Combines all findings without rewriting or suppressing them, sorted by `(finding.get("line", 0), finding.get("column", 0), finding.get("rule", ""))`.

> **Parameter Order Note:** `scan_any_file(path, content)` takes `path` **first** and `content` **second**. Individual scanner functions (`scan_go_source(source, filename="main.go")`, `lint_prompt_templates(source, filename="prompts.py")`, etc.) take `source` **first** and an optional `filename` **second**.

---

## 2. Scanner Reference Matrix

`cost_guard_ext/polyglot/` contains **13 non-Python language, infrastructure, CI, and SQL FinOps scanners** (all lexical/structural, zero AST dependencies) plus **2 Python `ast`-based linters** routed together under `.py` (15 scanner modules total).

### 2.1 The 13 Language, Infrastructure, CI & SQL Scanners

| # | Target | Module & Entry Point | Routed File Types | SDKs / Workload Targets | Rules & Severities Emitted | Verified Example Finding (Summary) |
| :- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **Go** | `go_scanner.py`<br>`scan_go_source(source, filename="main.go")` | `.go` | `go-openai` (`CreateChatCompletion`), Anthropic Go SDK (`Messages.New`), `context.WithTimeout` | `COST-001` (`HIGH`)<br>`COST-002` (`HIGH`)<br>`COST-003` (`MEDIUM`)<br>`COST-004` (`LOW`) | `{"rule": "COST-002", "severity": "HIGH", "file": "bot.go", "line": 2, "call": "CreateChatCompletion", "sdk": "openai", "message": "CreateChatCompletion runs inside an unbounded Go for loop (line 2)."}` |
| 2 | **Rust** | `rust_scanner.py`<br>`scan_rust_source(source, filename="main.rs")` | `.rs` | `async-openai` (`CreateChatCompletionRequestArgs`, `.chat().create`), `rig` (`.agent`, `.completion_request`, `.prompt`), `.retry(...)` | `COST-001` (`HIGH`)<br>`COST-002` (`HIGH`)<br>`COST-003` (`MEDIUM`) | `{"rule": "COST-002", "severity": "HIGH", "file": "main.rs", "line": 1, "call": "retry", "sdk": "rust", "message": "Unbounded retry detected: \`.retry(10)\` allows excessive retries (>5)."}` |
| 3 | **Java** | `java_scanner.py`<br>`scan_java_source(source, filename="App.java")` | `.java` | Spring AI (`ChatClient`, `ChatModel`, `ChatOptions`), LangChain4j (`ChatLanguageModel`, `OpenAiChatModel.builder()`) | `COST-002` (`HIGH`)<br>`COST-003` (`MEDIUM`)<br>`COST-004` (`LOW`) | `{"rule": "COST-003", "rule_id": "COST-003", "severity": "MEDIUM", "file": "Service.java", "line": 2, "sdk": "spring-ai", "language": "java", "call": "ChatClient.prompt.call", "message": "Spring AI ChatClient call 'ChatClient.prompt.call' is missing \`maxTokens\` ..."}` |
| 4 | **C#** | `csharp_scanner.py`<br>`scan_csharp_source(source, filename="Program.cs")` | `.cs` | Microsoft Semantic Kernel (`InvokePromptAsync`, `OpenAIPromptExecutionSettings`, `AddAzureOpenAIChatCompletion`), `AzureOpenAIClient` | `COST-001` (`HIGH`)<br>`COST-002` (`HIGH`)<br>`COST-003` (`MEDIUM`) | `{"rule": "COST-003", "severity": "MEDIUM", "file": "Worker.cs", "line": 1, "sdk": "semantic-kernel", "call": "OpenAIPromptExecutionSettings", "message": "OpenAIPromptExecutionSettings is missing MaxTokens."}` |
| 5 | **Ruby** | `ruby_scanner.py`<br>`scan_ruby_source(source, filename="app.rb")` | `.rb` | `ruby-openai` (`OpenAI::Client`, `OpenAI.configure`), `anthropic` (`Anthropic::Client`, `Anthropic.configure`) | `COST-002` (`HIGH`)<br>`COST-003` (`MEDIUM`)<br>`COST-004` (`LOW`) | `{"rule": "COST-002", "severity": "HIGH", "file": "worker.rb", "line": 3, "call": "client.chat", "sdk": "openai", "language": "ruby", "message": "Ruby Openai LLM call 'client.chat' is executed inside an unbounded 'loop do' loop (started at line 2), risking runaway API spend."}` |
| 6 | **PHP** | `php_scanner.py`<br>`scan_php_source(source, filename="app.php")` | `.php` | `openai-php/client` (`OpenAI::client`), Laravel Prism (`Prism::text()`) | `COST-003` (`MEDIUM`)<br>`COST-004` (`LOW`) | `{"rule": "COST-003", "severity": "MEDIUM", "file": "app.php", "line": 2, "call": "Prism::text", "sdk": "prism", "message": "PHP prism call 'Prism::text' is missing a bounded output token limit."}` |
| 7 | **Kotlin** | `kotlin_scanner.py`<br>`scan_kotlin_source(source, filename="Main.kt")` | `.kt` | `openai-kotlin` (`OpenAI`, `chatCompletion`, `ChatCompletionRequest`), JetBrains Koog (`ai.koog`, `OpenAILLMClient`, `AIAgent`), Ktor `HttpTimeout` | `COST-001` (`HIGH`)<br>`COST-002` (`HIGH`)<br>`COST-003` (`MEDIUM`)<br>`COST-004` (`LOW`) | `{"rule": "COST-004", "severity": "LOW", "file": "Main.kt", "line": 1, "call": "chatCompletion", "sdk": "openai-kotlin", "message": "Kotlin openai-kotlin call 'chatCompletion' is missing an HttpTimeout or finite Timeout configuration."}` |
| 8 | **Swift** | `swift_scanner.py`<br>`scan_swift_source(source, filename="App.swift")` | `.swift` | Swift OpenAI / Anthropic / Gemini mobile clients, HTTP `Bearer` headers, Combine `.retry(...)`, `while` / `0...` / recursive `catch` retries | `COST-001` (`CRITICAL`)<br>`COST-002` (`HIGH`) | `{"rule": "COST-002", "severity": "HIGH", "file": "App.swift", "line": 1, "sdk": "combine", "call": "retry", "message": "Combine/publisher \`.retry(Int.max)\` allows unbounded or excessive automatic retries."}` |
| 9 | **Terraform HCL** | `terraform_ai_finops.py`<br>`scan_terraform_hcl(source, filename="main.tf")` | `.tf` | AWS Bedrock PTU, Azure Cognitive PTU (`azurerm_cognitive_deployment`, `azapi_resource`), AWS/Azure/GCP GPU VMs & billing budgets | `A109-PROVISIONED-THROUGHPUT` (`HIGH`)<br>`A109-GPU-NO-BUDGET` (`HIGH`) | `{"rule": "A109-PROVISIONED-THROUGHPUT", "severity": "HIGH", "file": "main.tf", "line": 1, "resource_type": "aws_bedrock_provisioned_model_throughput", "resource_name": "pt", "message": "aws_bedrock_provisioned_model_throughput.pt provisions billable model throughput."}` |
| 10 | **Kubernetes YAML** | `k8s_gpu_manifest_guard.py`<br>`scan_k8s_yaml(source, filename="deploy.yaml", *, max_gpu_replicas=8, max_total_gpus=16, max_replicas=50, max_hpa_replicas=20)` | `.yaml`, `.yml` | `Pod`, `Deployment`, `StatefulSet`, `DaemonSet`, `ReplicaSet`, `Job`, `CronJob`, `HorizontalPodAutoscaler` (`nvidia.com/gpu`, `amd.com/gpu`, `habana.ai/gaudi`, Intel GPU) | `K8S-GPU-001` (`HIGH`)<br>`K8S-GPU-002` (`HIGH` / `MEDIUM`)<br>`K8S-GPU-003` (`CRITICAL` / `HIGH`) | `{"rule": "K8S-GPU-001", "severity": "HIGH", "file": "gpu.yaml", "line": 9, "kind": "Pod", "resource": "p", "container": "w", "message": "Pod 'p' container 'w' references 'nvidia.com/gpu' but is missing resources.limits."}` |
| 11 | **GitHub Actions** | `github_actions_ai_guard.py`<br>`scan_github_workflow(source, filename="ci.yml")` | `.yaml`, `.yml` | `pull_request_target` workflows referencing `secrets.OPENAI_API_KEY` or `secrets.ANTHROPIC_API_KEY` without fork-exclusion `if:` guards | `A111` (`HIGH`) | `{"rule": "A111", "severity": "HIGH", "file": ".github/workflows/pr.yml", "line": 6, "job": "j", "step": "", "secret": "OPENAI_API_KEY", "message": "pull_request_target exposes OPENAI_API_KEY to a job reachable by external forks."}` |
| 12 | **Dockerfile** | `dockerfile_model_guard.py`<br>`scan_dockerfile(source, filename="Dockerfile")` | `Dockerfile` (basename) | `ENV` / `ARG` / `ONBUILD` AI API keys and `RUN huggingface-cli download` / `hf download` without pinned `--revision` | `COST-001` (`CRITICAL` / `HIGH`)<br>`COST-005` (`HIGH` / `MEDIUM`) | `{"rule": "COST-005", "severity": "HIGH", "file": "Dockerfile", "line": 2, "instruction": "RUN", "repo_id": "org/model-7b", "message": "Dockerfile RUN \`huggingface-cli download org/model-7b\` uses mutable \`--revision main\` ..."}` |
| 13 | **PostgreSQL `pgvector`** | `sql_pgvector_guard.py`<br>`scan_sql_pgvector(source, filename="schema.sql")` | `.sql` | `vector` / `halfvec` / `sparsevec` DDL, `hnsw` / `ivfflat` indexes, PL/pgSQL routines, `<->`, `<=>`, `<#>`, `<+>` distance queries | `COST-PGV-001` (`HIGH`)<br>`COST-PGV-002` (`HIGH`) | `{"rule": "COST-PGV-001", "severity": "HIGH", "file": "queries.sql", "line": 1, "operator": "<=>", "message": "pgvector distance query using \`<=>\` has no bounded \`LIMIT\` clause ..."}` |

### 2.2 Python AST Extension Scanners Routed Under `.py`

When `scan_any_file` receives a `.py` path, it also runs two stdlib `ast` scanners included in `cost_guard_ext/polyglot/`:

| Module & Entry Point | Routed File Types | Frameworks / Patterns | Rules & Severities Emitted | Verified Example Finding (Summary) |
| :--- | :--- | :--- | :--- | :--- |
| `agent_framework_guard.py`<br>`scan_agent_framework_code(source, filename="graph.py")` | `.py` | LangGraph (`StateGraph.compile` missing `recursion_limit`), CrewAI (`Agent` missing `max_iter` / `max_rpm`), AutoGen / AG2 (`AssistantAgent`, `ConversableAgent`, `UserProxyAgent` missing `max_consecutive_auto_reply`) | `A114` (`MEDIUM`) | `{"rule": "A114", "severity": "MEDIUM", "file": "agent.py", "line": 2, "framework": "CrewAI", "missing_parameters": ["max_iter", "max_rpm"], "message": "CrewAI Agent() is missing an explicit limit for max_iter, max_rpm."}` |
| `prompt_template_linter.py`<br>`lint_prompt_templates(source, filename="prompts.py")` | `.py` | System/developer prompt dicts, tuples, kwargs, `SystemMessage(...)`, `system_prompt` variables/functions interpolating raw `user_input` / `untrusted_*` without XML/fence delimiter spotlighting or escaping | `PROMPT-001` (`HIGH`) | `{"rule": "PROMPT-001", "severity": "HIGH", "file": "prompts.py", "line": 1, "variable": "user_input", "expression": "user_input", "context": "system_prompt_variable", "message": "Raw f-string interpolation of untrusted input \`user_input\` ..."}` |

### 2.3 Emitted Rule Catalog Across `cost_guard_ext.polyglot`

| Rule ID | Emitted By | Severity | Condition Flagged |
| :--- | :--- | :--- | :--- |
| `COST-001` | `go_scanner`, `rust_scanner`, `csharp_scanner`, `kotlin_scanner`, `swift_scanner`, `dockerfile_model_guard` | `CRITICAL` (Swift mobile keys, Dockerfile literal keys) / `HIGH` | Hardcoded LLM API credentials (including hex/Unicode escapes in Go, concatenated/`.joined` keys in Swift, `AzureKeyCredential` in C#, and `ENV`/`ARG` key exposure in Dockerfiles). Raw secrets are never included in findings. |
| `COST-002` | `go_scanner`, `rust_scanner`, `java_scanner`, `csharp_scanner`, `ruby_scanner`, `kotlin_scanner`, `swift_scanner` | `HIGH` | LLM SDK calls inside unbounded loops (`for {}`, `loop {}`, `while (true)`, `loop do`, postfix `while`, `0...`) or unbounded/excessive retry chains (`.retry(10)`, `.retry(Int.max)`, unguarded recursive `catch`). |
| `COST-003` | `go_scanner`, `rust_scanner`, `java_scanner`, `csharp_scanner`, `ruby_scanner`, `php_scanner`, `kotlin_scanner` | `MEDIUM` | Missing, zero, negative, or `null`/`None` output token cap (`MaxTokens`, `max_tokens`, `max_completion_tokens`, `maxTokens`, `maxOutputTokens`). |
| `COST-004` | `go_scanner`, `java_scanner`, `ruby_scanner`, `php_scanner`, `kotlin_scanner` | `LOW` | Missing or non-positive request/client timeout (`context.WithTimeout`, `Duration`, `request_timeout`, `withTimeout`, `HttpTimeout`). |
| `COST-005` | `dockerfile_model_guard` | `HIGH` (large/unfiltered/dataset) / `MEDIUM` (filtered) | `RUN huggingface-cli download` or `RUN hf download` with missing `--revision` or mutable ref (`main`, `master`, `latest`, `head`). |
| `COST-PGV-001` | `sql_pgvector_guard` | `HIGH` | `pgvector` distance query (`<->`, `<=>`, `<#>`, `<+>`) without a finite positive `LIMIT` or `FETCH FIRST`/`FETCH NEXT` clause. |
| `COST-PGV-002` | `sql_pgvector_guard` | `HIGH` | `vector`, `halfvec`, or `sparsevec` column (or `btree`/`gist`/`gin` index on a vector column) missing an `hnsw` or `ivfflat` ANN index. |
| `K8S-GPU-001` | `k8s_gpu_manifest_guard` | `HIGH` | GPU pod/container (`nvidia.com/gpu`, `amd.com/gpu`, `habana.ai/gaudi`, `gpu.intel.com/*`) missing `resources.limits` or setting an invalid GPU limit. |
| `K8S-GPU-002` | `k8s_gpu_manifest_guard` | `HIGH` (GPU) / `MEDIUM` (CPU) | Kubernetes `Job` or `CronJob` missing a positive integer `activeDeadlineSeconds`. |
| `K8S-GPU-003` | `k8s_gpu_manifest_guard` | `CRITICAL` / `HIGH` | `replicas`, Job `parallelism`, or `HorizontalPodAutoscaler` `maxReplicas` exceeding safe CPU/GPU thresholds (cross-referencing target GPU workloads across multi-doc YAML). |
| `A109-PROVISIONED-THROUGHPUT` | `terraform_ai_finops` | `HIGH` | Billable provisioned model capacity (`aws_bedrock_provisioned_model_throughput`, Azure `ProvisionedManaged` / `GlobalProvisionedManaged` / `DataZoneProvisionedManaged` SKUs). |
| `A109-GPU-NO-BUDGET` | `terraform_ai_finops` | `HIGH` | Enabled AWS, Azure, or GCP GPU compute resource without a matching active billing budget/alarm under the same `provider` configuration in the file. |
| `A111` | `github_actions_ai_guard` | `HIGH` | `pull_request_target` workflow exposing `secrets.OPENAI_API_KEY` or `secrets.ANTHROPIC_API_KEY` to a job or step without a provable fork-exclusion `if:` guard. |
| `A114` | `agent_framework_guard` | `MEDIUM` | Python LangGraph `compile()`, CrewAI `Agent()`, or AutoGen agent constructor missing explicit execution/iteration limits. |
| `PROMPT-001` | `prompt_template_linter` | `HIGH` | Python system/developer prompt interpolating untrusted input (`user_input`, `untrusted_*`, tainted aliases) without delimiter spotlighting or escaping. |

---

## 3. Copy-Paste Usage

### 3.1 Python API: Router (`scan_any_file`)

Use `scan_any_file(path, content)` to scan mixed-language repositories or git diffs in memory:

```python
import json
from pathlib import Path
from cost_guard_ext.polyglot import scan_any_file

SKIP_DIRS = {".git", "node_modules", "vendor", "target", "bin", "obj", ".venv", "__pycache__"}

all_findings: list[dict] = []
for file_path in sorted(Path(".").rglob("*")):
    if not file_path.is_file() or (set(file_path.parts) & SKIP_DIRS):
        continue
    content = file_path.read_text(encoding="utf-8", errors="ignore")
    all_findings.extend(scan_any_file(file_path.as_posix(), content))

print(json.dumps(all_findings, indent=2))
```

### 3.2 Python API: Calling Individual Scanners Directly

Call a specific scanner directly when scanning code snippets without file extensions, passing custom filenames (such as `Dockerfile.inference`), or overriding Kubernetes GPU quota thresholds:

```python
from pathlib import Path
from cost_guard_ext.polyglot.dockerfile_model_guard import scan_dockerfile
from cost_guard_ext.polyglot.k8s_gpu_manifest_guard import (
    DEFAULT_MAX_GPU_REPLICAS,
    DEFAULT_MAX_HPA_REPLICAS,
    DEFAULT_MAX_REPLICAS,
    DEFAULT_MAX_TOTAL_GPUS,
    scan_k8s_yaml,
)
from cost_guard_ext.polyglot.sql_pgvector_guard import scan_sql_pgvector

# 1. Non-standard Dockerfile basename (not matched by scan_any_file basename check)
docker_findings = scan_dockerfile(
    'FROM python:3.12-slim\nRUN hf download meta-llama/Llama-3-8B --revision main\n',
    filename="deploy/Dockerfile.inference",
)

# 2. Custom GPU replica / total GPU ceilings on multi-document Kubernetes manifests
k8s_findings = scan_k8s_yaml(
    Path("k8s/inference.yaml").read_text(encoding="utf-8")
    if Path("k8s/inference.yaml").exists()
    else "",
    filename="k8s/inference.yaml",
    max_gpu_replicas=4,      # default: DEFAULT_MAX_GPU_REPLICAS (8)
    max_total_gpus=8,        # default: DEFAULT_MAX_TOTAL_GPUS (16)
    max_replicas=30,         # default: DEFAULT_MAX_REPLICAS (50)
    max_hpa_replicas=10,     # default: DEFAULT_MAX_HPA_REPLICAS (20)
)

# 3. Direct SQL pgvector schema + query check
sql_findings = scan_sql_pgvector(
    "SELECT id FROM docs ORDER BY embedding <=> $1;",
    filename="db/queries.sql",
)
```

### 3.3 CLI Usage (What Actually Exists)

The package installs two console scripts pointing to `cost_guard:main` (`cost-guard` and `ai-pr-cost-guard`, or `python3 cost_guard.py`).

**Actual CLI flags on `cost_guard.py`:**

```text
cost-guard [--git-diff] [--git-ref GIT_REF] [--diff] [--diff-file DIFF_FILE]
           [--markdown] [--format {json,text,markdown}] [--config CONFIG]
           [--fail-on FAIL_ON] [--version] [paths ...]
```

> **Important:** `cost_guard.py` runs the core Python AST, JS/TS, `.ipynb`, and secret scanners (`COST-001`..`COST-004`). It does **not** have a `--polyglot` or `--sarif` CLI flag and does not automatically invoke `cost_guard_ext.polyglot`.

To run both the core CLI gate and the polyglot router in CI or pre-commit hooks:

```bash
# 1. Core diff-aware Python/JS/TS/ipynb gate via existing CLI flags
python3 cost_guard.py --git-diff --git-ref origin/main...HEAD --fail-on HIGH,CRITICAL --format text

# 2. Polyglot FinOps gate over changed files via python3 -c
git diff --name-only --diff-filter=ACMR origin/main...HEAD | python3 -c '
import json, pathlib, sys
from cost_guard_ext.polyglot import scan_any_file

findings = []
for rel in (line.strip() for line in sys.stdin if line.strip()):
    p = pathlib.Path(rel)
    if p.is_file():
        findings.extend(scan_any_file(rel, p.read_text(encoding="utf-8", errors="ignore")))

print(json.dumps(findings, indent=2))
blocking = [f for f in findings if f.get("severity") in {"CRITICAL", "HIGH"}]
sys.exit(1 if blocking else 0)
'
```

---

## 4. Limitations & Design Trade-offs

1. **Lexical / Regex Tokenization — No Compiler AST for the 13 Non-Python Targets:**
   - All 13 non-Python scanners (`go_scanner`, `rust_scanner`, `java_scanner`, `csharp_scanner`, `ruby_scanner`, `php_scanner`, `kotlin_scanner`, `swift_scanner`, `terraform_ai_finops`, `k8s_gpu_manifest_guard`, `github_actions_ai_guard`, `dockerfile_model_guard`, `sql_pgvector_guard`) use custom Python stdlib regular expressions, lexical tokenizers, brace/block matchers, and lightweight YAML/HCL/SQL structural readers.
   - Only `agent_framework_guard.py` and `prompt_template_linter.py` parse syntax trees via Python's built-in `ast` module (returning `[]` on `SyntaxError`).
   - Macro expansion (Rust `macro_rules!`), preprocessor directives, reflection, dynamic method dispatch, and complex type inference are not evaluated.

2. **Single-File Visibility Only (No Cross-File Resolution):**
   - Each scanner inspects only the `source` string passed to it.
   - Helper functions, shared HTTP clients, constants imported from other modules, Spring `application.properties`/`application.yml`, Laravel container bindings, Terraform `var.*` values / child `module` blocks / separate `budgets.tf` files, reusable GitHub Actions workflows, cluster-level Kubernetes `ResourceQuota` manifests in other files, and `CREATE TABLE` statements split into earlier SQL migrations (unless a non-ANN `CREATE INDEX` and vector query co-occur) cannot be resolved across file boundaries.

3. **Conservative Control & Condition Heuristics:**
   - **Caps & timeouts:** Several language scanners (such as Go, PHP, and Kotlin) treat unrecognized non-negative runtime identifiers/expressions (e.g., `maxTokens = cfg.limit`) as explicit controls to avoid false positives, flagging only missing controls or provably invalid literals (`0`, negative values, `nil`/`null`/`false`, `Duration.INFINITE`, `Int.MAX_VALUE`).
   - **GitHub Actions `if:` guards (`github_actions_ai_guard`):** Uses abstract boolean evaluation assuming an external fork PR. Unrecognized expressions evaluate to `{True, False}` (potentially runnable) and **do** trigger `A111` unless combined (`&&`) with a provable fork guard such as `!github.event.pull_request.head.repo.fork` or `github.event.pull_request.head.repo.full_name == github.repository`.

4. **`Dockerfile` Basename Matching in `scan_any_file`:**
   - `scan_any_file` checks `filename.name.lower() == "dockerfile"`. Files named `Dockerfile.gpu`, `Dockerfile.inference`, or `Containerfile` return `[]` through `scan_any_file`; pass them directly to `scan_dockerfile(source, filename=...)`.

5. **Inline Comment Suppression Coverage:**
   - Inside `cost_guard_ext/polyglot/`, only `java_scanner.py` and `swift_scanner.py` parse `// cost-guard: ignore <RULE_ID>` comments. The remaining polyglot scanners emit raw findings without comment-based suppression (filter downstream or manage baselines via SARIF fingerprints).

---

## 5. Mapping Findings to SARIF 2.1.0 (`sarif_formatter.py` & `sarif_dedup.py`)

Every finding dictionary emitted by `cost_guard_ext.polyglot` maps directly into SARIF 2.1.0 via `cost_guard_ext.sarif_formatter` and can be deduplicated and size-capped for GitHub Code Scanning via `cost_guard_ext.sarif_dedup`.

### 5.1 Field & Severity Mapping (`sarif_formatter.findings_to_sarif`)

`findings_to_sarif(findings: list[dict], version: str = "0.3.0") -> dict` produces a schema-valid SARIF 2.1.0 document (`SARIF_SCHEMA_URL = "https://json.schemastore.org/sarif-2.1.0.json"`, `SARIF_VERSION = "2.1.0"`, `TOOL_NAME = "ai-pr-cost-guard"`):

| Polyglot Finding Key(s) | SARIF 2.1.0 Target Path | Mapping Behavior |
| :--- | :--- | :--- |
| `rule` (or `rule_id`, `ruleId`, `id`) | `result.ruleId` & `tool.driver.rules[].id` | Uppercased string (falls back to `"COST-GENERIC"`). Linked via 0-based `result.ruleIndex`. |
| `severity` | `result.level`, `result.properties.severity`, `rule.properties.security-severity` | `CRITICAL` -> `"error"` (`"9.5"`), `HIGH`/`ERROR` -> `"error"` (`"8.0"`), `MEDIUM`/`WARN`/`WARNING`/`MODERATE` -> `"warning"` (`"5.5"`), `LOW` -> `"note"` (`"2.5"`), `INFO`/`NOTE` -> `"note"` (`"1.0"`). |
| `file` (or `path`, `uri`) | `locations[0].physicalLocation.artifactLocation.uri` | Backslashes converted to `/`; leading `./` stripped (falls back to `"unknown"`). |
| `line`, `column`, `end_line`, `end_column`, `snippet` | `locations[0].physicalLocation.region` | Mapped to 1-based `startLine` (default `1`), optional `startColumn`, `endLine` (when `>= startLine`), `endColumn`, and `snippet.text`. |
| `message` + `suggested_fix` | `result.message.text` & `result.properties.suggestedFix` | Appends `" Suggested fix: <suggested_fix>"` to `message.text` when present and stores `suggestedFix` in `result.properties`. |
| `(rule_id, uri, start_line, message)` | `result.partialFingerprints.primaryLocationLineHash` | Deterministic 32-character hex SHA-256 digest of `f"{rule_id}:{uri}:{start_line}:{message}"`. |
| `estimated_monthly_usd`, `monthly_cost_usd`, `estimated_cost_usd` | `result.properties.<key>` | Copied as `float` if present on a finding. |

**Rule Descriptor Generation (`tool.driver.rules`):**
- `COST-001` (`ExposedLLMApiKey`), `COST-002` (`UnboundedLLMLoopOrRetry`), `COST-003` (`MissingOrExcessiveOutputTokenCap`), and `COST-004` (`MissingFiniteTimeout`) use curated descriptions and tags from `_KNOWN_RULES`.
- Polyglot-specific rules (`COST-005`, `COST-PGV-001`, `COST-PGV-002`, `K8S-GPU-001`..`003`, `A109-PROVISIONED-THROUGHPUT`, `A109-GPU-NO-BUDGET`, `A111`, `A114`, `PROMPT-001`) automatically receive PascalCase rule names (e.g., `Cost005`, `CostPgv001`, `K8sGpu001`, `A109ProvisionedThroughput`, `Prompt001`), `shortDescription.text = "FinOps rule <RULE_ID>"`, `fullDescription.text` from the first finding's message, and `tags = ["finops", "ai-cost-guard"]`.

### 5.2 Deduplication & GitHub Code Scanning Compaction (`sarif_dedup.py`)

When combining findings from `cost_guard.py` and `cost_guard_ext.polyglot` (for example, when both scan `.py` or `.yaml` files in large monorepos), pass the SARIF document through `compact_sarif_for_github(sarif_doc: dict, max_results: int = 1000) -> dict`:

- **Deterministic Deduplication (`compute_result_fingerprint`):** Deduplicates per run on `(canonical_rule_id.upper(), fingerprint)`, reusing `partialFingerprints.primaryLocationLineHash` when present or computing a 32-char SHA-256 digest over rule ID, normalized URI, `startLine`, optional `startColumn`, and message text.
- **Severity & Cost-Aware Retention Cap:** Enforces `min(max_results, GITHUB_MAX_RESULTS)` (`GITHUB_MAX_RESULTS = 5000`), prioritizing `error` before `warning` before `note`, `CRITICAL` before `HIGH` before `MEDIUM` before `LOW`, higher USD cost estimates, and higher `security-severity` scores.
- **Rule Compaction:** Deduplicates `tool.driver.rules`, prunes rules with zero retained results, and rewrites `result.ruleIndex` so indices stay valid.
- **10 MB Payload Ceiling (`GITHUB_MAX_SARIF_BYTES = 10_000_000`):** Progressively trims bulky run/result fields, truncates long messages/snippets, strips non-essential properties, and falls back to `O(log N)` binary search prefix truncation if needed so GitHub's `upload-sarif` step never rejects the payload.

### 5.3 End-to-End Polyglot -> SARIF + Sticky PR Comment Pipeline

```python
import json
from pathlib import Path
from cost_guard_ext.polyglot import scan_any_file
from cost_guard_ext.sarif_dedup import compact_sarif_for_github
from cost_guard_ext.sarif_formatter import findings_to_sarif, render_pr_markdown_comment

findings: list[dict] = []
for path in sorted(Path(".").rglob("*")):
    if path.is_file() and ".git" not in path.parts:
        findings.extend(
            scan_any_file(path.as_posix(), path.read_text(encoding="utf-8", errors="ignore"))
        )

# 1. Convert polyglot findings to SARIF 2.1.0 and compact for GitHub Code Scanning
raw_sarif = findings_to_sarif(findings, version="0.3.0")
github_sarif = compact_sarif_for_github(raw_sarif, max_results=1000)
Path("polyglot-cost-guard.sarif").write_text(json.dumps(github_sarif, indent=2), encoding="utf-8")

# 2. Render deterministic GitHub PR sticky comment (prefixed with STICKY_COMMENT_MARKER)
pr_comment = render_pr_markdown_comment(findings, monthly_projection_usd=0.0)
Path("polyglot-pr-comment.md").write_text(pr_comment, encoding="utf-8")
```
