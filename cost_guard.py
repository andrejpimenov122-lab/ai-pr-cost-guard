#!/usr/bin/env python3
"""AI PR Cost & Secret Guard (v0.2.1).

Diff-aware Python AST and JS/TS static FinOps gate for:
- COST-001 (HIGH): Exposed OpenAI, Anthropic, and Google Gemini API keys (redacted; incl. .env & .ipynb outputs)
- COST-002 (HIGH): LLM SDK calls inside unbounded while/for loops or unbounded retry decorators
- COST-003 (MEDIUM): Endpoint-aware missing, invalid, or policy-exceeding output token caps
- COST-004 (LOW): Missing finite timeout on SDK client or per-request call
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass, field
import fnmatch
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

__version__ = "0.2.1"

SKIP_DIRS = {
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    "dist",
    "build",
    ".pytest_cache",
    ".mypy_cache",
    ".tox",
}

PYTHON_SUFFIXES = {".py"}
JS_TS_SUFFIXES = {".js", ".ts", ".tsx", ".jsx", ".mjs", ".cjs"}
NOTEBOOK_SUFFIXES = {".ipynb"}
SECRET_ONLY_SUFFIXES = {".env", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg"}
CODE_SUFFIXES = PYTHON_SUFFIXES | JS_TS_SUFFIXES | NOTEBOOK_SUFFIXES

# Offline reference output pricing (USD per 1M tokens: (input_usd, output_usd)).
# Used strictly to compute per-call static output ceilings when model + cap are literals.
OFFLINE_MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4-turbo": (10.00, 30.00),
    "gpt-4-32k": (60.00, 120.00),
    "gpt-4": (30.00, 60.00),
    "o4-mini": (1.10, 4.40),
    "o3-mini": (1.10, 4.40),
    "o3": (2.00, 8.00),
    "o1-mini": (1.10, 4.40),
    "o1": (15.00, 60.00),
    "claude-opus-4": (15.00, 75.00),
    "claude-sonnet-4": (3.00, 15.00),
    "claude-3-7-sonnet": (3.00, 15.00),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-5-haiku": (0.80, 4.00),
    "claude-3-opus": (15.00, 75.00),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-1.5-pro": (1.25, 5.00),
    "gemini-1.5-flash": (0.075, 0.30),
}

SECRET_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    (
        "Anthropic",
        "sk-ant-***REDACTED***",
        re.compile(r"\bsk-ant-[A-Za-z0-9\-_]{20,}\b"),
    ),
    (
        "OpenAI",
        "sk-proj-***REDACTED***",
        re.compile(r"\bsk-proj-[A-Za-z0-9\-_]{20,}\b"),
    ),
    (
        "OpenAI",
        "sk-svcacct-***REDACTED***",
        re.compile(r"\bsk-svcacct-[A-Za-z0-9\-_]{20,}\b"),
    ),
    (
        "OpenAI",
        "sk-***REDACTED***",
        re.compile(r"\bsk-(?!ant-|proj-|svcacct-)[A-Za-z0-9]{20,}\b"),
    ),
    (
        "Google Gemini",
        "AIzaSy***REDACTED***",
        re.compile(r"\bAIzaSy[A-Za-z0-9\-_]{20,45}\b"),
    ),
]

INLINE_SUPPRESS_RE = re.compile(
    r"cost-guard:\s*ignore\s+([A-Za-z0-9_,\-\s]+?)(?:(?:\s+--\s+|\s+reason:\s*)(.+))?$",
    re.IGNORECASE,
)

GUARD_IDENTIFIER_SUBSTRINGS = (
    "attempt",
    "retr",
    "try_",
    "tries",
    "step",
    "turn",
    "iter",
    "count",
    "idx",
    "budget",
    "cost",
    "spend",
    "spent",
    "token",
    "limit",
    "max_",
    "cap",
    "deadline",
    "timeout",
    "elapsed",
    "remaining",
    "quota",
)

TIME_CALL_NAMES = {"monotonic", "time", "perf_counter", "now"}


@dataclass
class PolicyConfig:
    """Configurable FinOps lint thresholds and rule suppressions."""

    max_output_tokens_limit: int = 16384
    max_loop_iterations: int = 20
    max_sdk_retries: int = 5
    max_total_attempts: int = 15
    require_timeout: bool = True
    fail_on_severities: tuple[str, ...] = ("HIGH",)
    disabled_rules: frozenset[str] = field(default_factory=frozenset)
    require_suppression_reason: bool = True
    suppressions: list[dict[str, str]] = field(default_factory=list)


@dataclass
class ClientInfo:
    """Locally resolved LLM SDK client configuration."""

    provider: str
    lineno: int
    end_lineno: int
    timeout_state: str  # "configured" | "disabled" | "missing" | "unresolved"
    max_retries: int | str | None = None  # int, "unresolved", or None


@dataclass
class FileDiff:
    """Parsed unified diff hunks for a single file."""

    old_path: str | None
    new_path: str | None
    is_new_file: bool = False
    is_deleted: bool = False
    added_lines: dict[int, str] = field(default_factory=dict)
    deleted_lines: list[tuple[int, str]] = field(default_factory=list)


@dataclass
class ScanResult:
    """Structured scan output across files or diffs."""

    issues: list[dict[str, Any]] = field(default_factory=list)
    call_estimates: list[dict[str, Any]] = field(default_factory=list)
    suppressed_count: int = 0


class _Unresolved:
    """Sentinel representing a non-constant dynamic AST expression."""


UNRESOLVED = _Unresolved()


def load_policy(config_path: Path | None = None, root: Path | None = None) -> PolicyConfig:
    """Load policy configuration from JSON or pyproject.toml `[tool.cost-guard]`."""
    raw: dict[str, Any] = {}
    search_root = root if (root and root.is_dir()) else (root.parent if root else Path("."))

    if config_path is not None:
        raw = _read_config_file(config_path)
    else:
        json_candidate = search_root / ".cost-guard.json"
        pyproject_candidate = search_root / "pyproject.toml"
        if json_candidate.is_file():
            raw = _read_config_file(json_candidate)
        elif pyproject_candidate.is_file():
            raw = _read_config_file(pyproject_candidate)

    if not raw:
        return PolicyConfig()

    fail_sev = raw.get("fail_on_severities", ["HIGH"])
    if isinstance(fail_sev, str):
        fail_sev = [s.strip().upper() for s in fail_sev.split(",") if s.strip()]
    else:
        fail_sev = [str(s).strip().upper() for s in fail_sev if str(s).strip()]

    disabled = frozenset(str(r).strip().upper() for r in raw.get("disabled_rules", []))
    suppressions = [
        {
            "rule": str(item.get("rule", "")).strip().upper(),
            "file": str(item.get("file", "*")).strip(),
            "reason": str(item.get("reason", "")).strip(),
        }
        for item in raw.get("suppressions", [])
        if isinstance(item, dict)
    ]

    return PolicyConfig(
        max_output_tokens_limit=int(raw.get("max_output_tokens_limit", 16384)),
        max_loop_iterations=int(raw.get("max_loop_iterations", 20)),
        max_sdk_retries=int(raw.get("max_sdk_retries", 5)),
        max_total_attempts=int(raw.get("max_total_attempts", 15)),
        require_timeout=bool(raw.get("require_timeout", True)),
        fail_on_severities=tuple(fail_sev) if fail_sev else ("HIGH",),
        disabled_rules=disabled,
        require_suppression_reason=bool(raw.get("require_suppression_reason", True)),
        suppressions=suppressions,
    )


def _read_config_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    if path.suffix == ".toml":
        if tomllib is None:
            return {}
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        tool_cfg = data.get("tool", {})
        if isinstance(tool_cfg, dict):
            cg = tool_cfg.get("cost-guard", tool_cfg.get("cost_guard", {}))
            if isinstance(cg, dict):
                return cg
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except Exception:
        return {}


def _lookup_output_price_per_1m(model_name: str | None) -> float | None:
    if not model_name:
        return None
    normalized = model_name.strip().lower()
    if normalized in OFFLINE_MODEL_PRICING_USD_PER_1M:
        return OFFLINE_MODEL_PRICING_USD_PER_1M[normalized][1]
    # Match dated model snapshots by longest prefix (e.g., gpt-4o-2024-08-06 -> gpt-4o)
    for prefix in sorted(OFFLINE_MODEL_PRICING_USD_PER_1M.keys(), key=len, reverse=True):
        if normalized.startswith(prefix + "-") or normalized.startswith(prefix + "@"):
            return OFFLINE_MODEL_PRICING_USD_PER_1M[prefix][1]
    return None


def _build_call_estimate(
    file_str: str,
    line: int,
    endpoint: str,
    model_name: str | None,
    cap_value: int | None,
    loop_bound: int | str | None,
) -> dict[str, Any]:
    """Build deterministic static per-call output ceiling estimate."""
    out_price = _lookup_output_price_per_1m(model_name)
    if loop_bound == "unbounded":
        bounded_status = "UNBOUNDED_LOOP"
        max_cost = None
    elif cap_value is None or cap_value <= 0:
        bounded_status = "MISSING_OUTPUT_CAP"
        max_cost = None
    elif out_price is None:
        bounded_status = "MODEL_UNRESOLVED"
        max_cost = None
    else:
        multiplier = loop_bound if isinstance(loop_bound, int) and loop_bound > 0 else 1
        bounded_status = "BOUNDED"
        max_cost = round((cap_value * multiplier / 1_000_000.0) * out_price, 6)

    return {
        "file": file_str,
        "line": line,
        "endpoint": endpoint,
        "model": model_name or "dynamic/unknown",
        "max_output_tokens": cap_value,
        "loop_multiplier": loop_bound if loop_bound is not None else 1,
        "bounded_status": bounded_status,
        "max_output_cost_usd": max_cost,
    }


def _is_placeholder_secret(matched_text: str) -> bool:
    """Filter obvious documentation placeholders while keeping synthetic test/live keys."""
    upper = matched_text.upper()
    for marker in ("YOUR_", "REPLACE_ME", "PLACEHOLDER", "INSERT_", "EXAMPLE_KEY"):
        if marker in upper:
            return True
    # Strip known prefix before checking repeated 'x' or '*' masks
    suffix = matched_text
    for prefix in ("sk-ant-", "sk-proj-", "sk-svcacct-", "sk-", "AIzaSy"):
        if suffix.startswith(prefix):
            suffix = suffix[len(prefix) :]
            break
    stripped = suffix.strip("-_")
    if stripped and set(stripped.lower()) <= {"x", "*"}:
        return True
    return False


def _scan_lines_for_secrets(
    lines_by_no: dict[int, str],
    file_str: str,
    location_note: str = "",
) -> list[dict[str, Any]]:
    """Scan numbered text lines for leaked AI provider credentials and redact values."""
    issues: list[dict[str, Any]] = []
    for line_no in sorted(lines_by_no.keys()):
        line_text = lines_by_no[line_no]
        seen_spans: list[tuple[int, int]] = []
        for provider, redacted_label, pattern in SECRET_PATTERNS:
            for match in pattern.finditer(line_text):
                span = (match.start(), match.end())
                if any(not (span[1] <= s[0] or span[0] >= s[1]) for s in seen_spans):
                    continue
                raw_val = match.group(0)
                if _is_placeholder_secret(raw_val):
                    continue
                seen_spans.append(span)
                loc_suffix = f" ({location_note})" if location_note else ""
                issues.append(
                    {
                        "rule": "COST-001",
                        "severity": "HIGH",
                        "confidence": "high",
                        "file": file_str,
                        "line": line_no,
                        "end_line": line_no,
                        "message": (
                            f"Exposed {provider} API key ({redacted_label}) detected{loc_suffix}. "
                            "Deleting a committed key does not revoke it."
                        ),
                        "suggested_fix": (
                            f"Rotate/revoke the credential in the {provider} console, load secrets from "
                            "environment variables, and scan git history with Gitleaks or TruffleHog."
                        ),
                    }
                )
    return issues


def _extract_inline_suppressions(source: str) -> tuple[dict[int, tuple[set[str], str]], set[int]]:
    """Return (valid_suppressions_by_line, lines_missing_reason)."""
    valid: dict[int, tuple[set[str], str]] = {}
    missing_reason: set[int] = set()
    for idx, line in enumerate(source.splitlines(), start=1):
        match = INLINE_SUPPRESS_RE.search(line)
        if not match:
            continue
        raw_rules = match.group(1)
        reason = (match.group(2) or "").strip()
        rules = {
            tok.strip().upper()
            for tok in re.split(r"[,\s]+", raw_rules)
            if tok.strip()
        }
        if not rules:
            continue
        if reason:
            valid[idx] = (rules, reason)
        else:
            missing_reason.add(idx)
    return valid, missing_reason


def _apply_policy_and_suppressions(
    issues: list[dict[str, Any]],
    source: str,
    policy: PolicyConfig,
) -> tuple[list[dict[str, Any]], int]:
    """Filter issues against policy disabled rules, config suppressions, and inline comments."""
    valid_inline, missing_reason_lines = _extract_inline_suppressions(source)
    kept: list[dict[str, Any]] = []
    suppressed = 0

    for issue in issues:
        rule = str(issue["rule"]).upper()
        if rule in policy.disabled_rules:
            suppressed += 1
            continue
        if rule == "COST-004" and not policy.require_timeout:
            suppressed += 1
            continue

        file_str = str(issue["file"])
        line_no = int(issue["line"])

        # Config-level suppressions (require non-empty reason when configured)
        matched_cfg = False
        for sup in policy.suppressions:
            sup_rule = sup.get("rule", "")
            sup_file = sup.get("file", "*")
            sup_reason = sup.get("reason", "")
            if sup_rule in {rule, "ALL", "*"} and (
                fnmatch.fnmatch(file_str, sup_file) or sup_file in file_str
            ):
                if sup_reason or not policy.require_suppression_reason:
                    matched_cfg = True
                    break
        if matched_cfg:
            suppressed += 1
            continue

        # Inline suppression on the finding line or immediately preceding comment line
        inline_hit = False
        for check_line in (line_no, max(1, line_no - 1)):
            if check_line in valid_inline:
                sup_rules, _ = valid_inline[check_line]
                if rule in sup_rules or "ALL" in sup_rules:
                    inline_hit = True
                    break
        if inline_hit:
            suppressed += 1
            continue

        if line_no in missing_reason_lines or max(1, line_no - 1) in missing_reason_lines:
            issue = dict(issue)
            issue["message"] = (
                f"{issue['message']} (Note: inline 'cost-guard: ignore' requires '-- <reason>' to take effect.)"
            )

        kept.append(issue)

    return kept, suppressed


# ---------------------------------------------------------------------------
# Python AST Scanner
# ---------------------------------------------------------------------------


class _PythonAstAnalyzer:
    """Endpoint-aware Python AST scanner for LLM FinOps risks."""

    def __init__(self, source: str, file_str: str, policy: PolicyConfig) -> None:
        self.source = source
        self.file_str = file_str
        self.policy = policy
        self.issues: list[dict[str, Any]] = []
        self.call_estimates: list[dict[str, Any]] = []

        self.sdk_class_aliases: dict[str, str] = {
            "OpenAI": "openai",
            "AsyncOpenAI": "openai",
            "AzureOpenAI": "openai",
            "AsyncAzureOpenAI": "openai",
            "Anthropic": "anthropic",
            "AsyncAnthropic": "anthropic",
            "AnthropicBedrock": "anthropic",
            "AnthropicVertex": "anthropic",
        }
        self.sdk_module_aliases: dict[str, str] = {
            "openai": "openai",
            "anthropic": "anthropic",
            "genai": "gemini",
        }
        self.module_constants: dict[str, Any] = {}
        self.module_clients: dict[str, ClientInfo] = {}
        self.all_client_defs: list[tuple[str, ClientInfo]] = []
        self.clients_flagged_at_call: set[tuple[str, int]] = set()
        self.local_functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}

    def analyze(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        try:
            tree = ast.parse(self.source, filename=self.file_str)
        except SyntaxError:
            return [], []

        self._collect_module_scope(tree)
        self._walk_node(
            tree,
            ancestors=[],
            local_constants=dict(self.module_constants),
            local_clients=dict(self.module_clients),
            func_Loop_stack=[],
        )
        self._check_standalone_clients()
        return self.issues, self.call_estimates

    def _collect_module_scope(self, tree: ast.Module) -> None:
        assigned_counts: dict[str, int] = {}
        for stmt in tree.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    as_name = alias.asname or alias.name.split(".")[0]
                    if alias.name in {"openai"}:
                        self.sdk_module_aliases[as_name] = "openai"
                    elif alias.name in {"anthropic"}:
                        self.sdk_module_aliases[as_name] = "anthropic"
                    elif alias.name in {"google.genai", "google.generativeai"}:
                        self.sdk_module_aliases[as_name] = "gemini"
            elif isinstance(stmt, ast.ImportFrom):
                mod = stmt.module or ""
                for alias in stmt.names:
                    local_name = alias.asname or alias.name
                    if mod.startswith("openai") and alias.name in {
                        "OpenAI",
                        "AsyncOpenAI",
                        "AzureOpenAI",
                        "AsyncAzureOpenAI",
                    }:
                        self.sdk_class_aliases[local_name] = "openai"
                    elif mod.startswith("anthropic") and alias.name in {
                        "Anthropic",
                        "AsyncAnthropic",
                        "AnthropicBedrock",
                        "AnthropicVertex",
                    }:
                        self.sdk_class_aliases[local_name] = "anthropic"
                    elif mod == "google" and alias.name in {"genai", "generativeai"}:
                        self.sdk_module_aliases[local_name] = "gemini"
                    elif mod.startswith("google.genai") and alias.name == "Client":
                        self.sdk_class_aliases[local_name] = "gemini"
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.local_functions[stmt.name] = stmt

            target_name, value_node = self._extract_simple_assignment(stmt)
            if target_name is not None:
                assigned_counts[target_name] = assigned_counts.get(target_name, 0) + 1

        for stmt in tree.body:
            target_name, value_node = self._extract_simple_assignment(stmt)
            if target_name is None or value_node is None:
                continue
            if assigned_counts.get(target_name, 0) == 1:
                val = self._eval_static(value_node, self.module_constants)
                if val is not UNRESOLVED:
                    self.module_constants[target_name] = val
            else:
                self.module_constants[target_name] = UNRESOLVED

            client_info = self._resolve_client_expr(
                value_node, self.module_constants, self.module_clients
            )
            if client_info is not None:
                self.module_clients[target_name] = client_info
                if isinstance(value_node, ast.Call) and self._match_client_constructor(value_node):
                    self.all_client_defs.append((target_name, client_info))

    def _walk_node(
        self,
        node: ast.AST,
        ancestors: list[ast.AST],
        local_constants: dict[str, Any],
        local_clients: dict[str, ClientInfo],
        func_Loop_stack: list[ast.AST],
    ) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scoped_consts = dict(local_constants)
            scoped_clients = dict(local_clients)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # Function parameters shadow outer constants/clients as unresolved
                for arg in (
                    list(node.args.posonlyargs)
                    + list(node.args.args)
                    + list(node.args.kwonlyargs)
                ):
                    if arg.arg != "self":
                        scoped_consts[arg.arg] = UNRESOLVED
                        scoped_clients.pop(arg.arg, None)

            counts: dict[str, int] = {}
            for stmt in node.body:
                t_name, _ = self._extract_simple_assignment(stmt)
                if t_name:
                    counts[t_name] = counts.get(t_name, 0) + 1
                if isinstance(stmt, ast.AugAssign):
                    aug_name = self._target_key(stmt.target)
                    if aug_name:
                        counts[aug_name] = counts.get(aug_name, 0) + 2

            new_ancestors = ancestors + [node]
            for stmt in node.body:
                t_name, val_node = self._extract_simple_assignment(stmt)
                if t_name and val_node is not None:
                    if counts.get(t_name, 0) == 1:
                        evaluated = self._eval_static(val_node, scoped_consts)
                        scoped_consts[t_name] = evaluated
                    else:
                        scoped_consts[t_name] = UNRESOLVED

                    c_info = self._resolve_client_expr(val_node, scoped_consts, scoped_clients)
                    if c_info is not None:
                        scoped_clients[t_name] = c_info
                        if isinstance(val_node, ast.Call) and self._match_client_constructor(val_node):
                            self.all_client_defs.append((t_name, c_info))

                self._walk_node(
                    stmt,
                    new_ancestors,
                    scoped_consts,
                    scoped_clients,
                    func_Loop_stack=[] if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else func_Loop_stack,
                )
            return

        new_ancestors = ancestors + [node]
        if isinstance(node, ast.Call):
            endpoint_match = self._match_llm_call(node, local_constants, local_clients)
            if endpoint_match is not None:
                self._inspect_llm_call(
                    node,
                    endpoint_match,
                    ancestors=ancestors,
                    extra_loops=func_Loop_stack,
                    local_constants=local_constants,
                )
            elif isinstance(node.func, ast.Name) and node.func.id in self.local_functions:
                # Single-hop local helper called inside an enclosing loop
                enclosing_loops = self._enclosing_loops_in_current_fn(ancestors)
                if enclosing_loops:
                    target_fn = self.local_functions[node.func.id]
                    if target_fn not in ancestors:
                        for stmt in target_fn.body:
                            self._walk_node(
                                stmt,
                                ancestors + [target_fn],
                                dict(self.module_constants),
                                dict(self.module_clients),
                                func_Loop_stack=enclosing_loops,
                            )

        for child in ast.iter_child_nodes(node):
            self._walk_node(child, new_ancestors, local_constants, local_clients, func_Loop_stack)

    def _extract_simple_assignment(
        self, stmt: ast.AST
    ) -> tuple[str | None, ast.expr | None]:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            key = self._target_key(stmt.targets[0])
            return key, stmt.value
        if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            key = self._target_key(stmt.target)
            return key, stmt.value
        return None, None

    @staticmethod
    def _target_key(target: ast.AST) -> str | None:
        if isinstance(target, ast.Name):
            return target.id
        if (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "self"
        ):
            return f"self.{target.attr}"
        return None

    def _eval_static(self, expr: ast.AST, consts: dict[str, Any]) -> Any:
        if isinstance(expr, ast.Constant):
            return expr.value
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.USub, ast.UAdd)):
            inner = self._eval_static(expr.operand, consts)
            if isinstance(inner, (int, float)) and not isinstance(inner, bool):
                return -inner if isinstance(expr.op, ast.USub) else inner
            return UNRESOLVED
        if isinstance(expr, ast.Name):
            return consts.get(expr.id, UNRESOLVED)
        if isinstance(expr, ast.Dict):
            out: dict[str, Any] = {}
            for k_node, v_node in zip(expr.keys, expr.values):
                if k_node is None:
                    return UNRESOLVED
                k_val = self._eval_static(k_node, consts)
                if not isinstance(k_val, str):
                    return UNRESOLVED
                out[k_val] = self._eval_static(v_node, consts)
            return out
        if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
            return [self._eval_static(elt, consts) for elt in expr.elts]
        return UNRESOLVED

    def _match_client_constructor(self, call: ast.Call) -> str | None:
        func = call.func
        if isinstance(func, ast.Name) and func.id in self.sdk_class_aliases:
            return self.sdk_class_aliases[func.id]
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            mod_provider = self.sdk_module_aliases.get(func.value.id)
            if mod_provider == "openai" and func.attr in {
                "OpenAI",
                "AsyncOpenAI",
                "AzureOpenAI",
                "AsyncAzureOpenAI",
            }:
                return "openai"
            if mod_provider == "anthropic" and func.attr in {
                "Anthropic",
                "AsyncAnthropic",
                "AnthropicBedrock",
                "AnthropicVertex",
            }:
                return "anthropic"
            if mod_provider == "gemini" and func.attr in {"Client", "GenerativeModel"}:
                return "gemini"
        return None

    def _resolve_client_expr(
        self,
        expr: ast.AST,
        consts: dict[str, Any],
        clients: dict[str, ClientInfo],
    ) -> ClientInfo | None:
        key = self._target_key(expr)
        if key and key in clients:
            return clients[key]

        if not isinstance(expr, ast.Call):
            return None

        # Handle `client.with_options(timeout=..., max_retries=...)`
        if isinstance(expr.func, ast.Attribute) and expr.func.attr == "with_options":
            base_info = self._resolve_client_expr(expr.func.value, consts, clients)
            base_provider = base_info.provider if base_info else "openai"
            t_state = self._extract_timeout_state_from_call(expr, consts)
            eff_timeout = (
                t_state
                if t_state != "missing"
                else (base_info.timeout_state if base_info else "unresolved")
            )
            retries = self._extract_int_kwarg(expr, "max_retries", consts)
            eff_retries = (
                retries
                if retries is not None
                else (base_info.max_retries if base_info else None)
            )
            return ClientInfo(
                provider=base_provider,
                lineno=base_info.lineno if base_info else expr.lineno,
                end_lineno=base_info.end_lineno if base_info else (expr.end_lineno or expr.lineno),
                timeout_state=eff_timeout,
                max_retries=eff_retries,
            )

        provider = self._match_client_constructor(expr)
        if provider is None:
            return None

        timeout_state = self._extract_timeout_state_from_call(expr, consts)
        max_retries = self._extract_int_kwarg(expr, "max_retries", consts)
        return ClientInfo(
            provider=provider,
            lineno=expr.lineno,
            end_lineno=expr.end_lineno or expr.lineno,
            timeout_state=timeout_state,
            max_retries=max_retries,
        )

    def _extract_timeout_state_from_call(
        self, call: ast.Call, consts: dict[str, Any]
    ) -> str:
        has_unpacked_kwargs = False
        for kw in call.keywords:
            if kw.arg is None:
                val = self._eval_static(kw.value, consts)
                if isinstance(val, dict) and "timeout" in val:
                    return self._classify_timeout_value(val["timeout"])
                has_unpacked_kwargs = True
                continue

            if kw.arg == "timeout":
                return self._classify_timeout_value_node(kw.value, consts)

            if kw.arg in {"http_options", "request_options", "config"}:
                nested = self._extract_nested_dict_or_call_field(kw.value, "timeout", consts)
                if nested is not None:
                    return self._classify_timeout_value(nested)
                nested_http = self._extract_nested_dict_or_call_field(
                    kw.value, "http_options", consts
                )
                if isinstance(nested_http, dict) and "timeout" in nested_http:
                    return self._classify_timeout_value(nested_http["timeout"])

        return "unresolved" if has_unpacked_kwargs else "missing"

    def _classify_timeout_value_node(
        self, node: ast.AST, consts: dict[str, Any]
    ) -> str:
        if isinstance(node, ast.Call):
            # e.g. httpx.Timeout(30.0) or Timeout(connect=5, read=30)
            func_name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
            )
            if "Timeout" in func_name:
                if node.args:
                    first = self._eval_static(node.args[0], consts)
                    if first is None or (isinstance(first, (int, float)) and first <= 0):
                        return "disabled"
                return "configured"
        val = self._eval_static(node, consts)
        return self._classify_timeout_value(val)

    @staticmethod
    def _classify_timeout_value(val: Any) -> str:
        if val is None:
            return "disabled"
        if isinstance(val, bool):
            return "disabled"
        if isinstance(val, (int, float)):
            return "configured" if val > 0 else "disabled"
        if val is UNRESOLVED:
            return "configured"
        return "configured"

    def _extract_int_kwarg(
        self, call: ast.Call, arg_name: str, consts: dict[str, Any]
    ) -> int | str | None:
        for kw in call.keywords:
            if kw.arg == arg_name:
                val = self._eval_static(kw.value, consts)
                if isinstance(val, int) and not isinstance(val, bool):
                    return val
                return "unresolved"
        return None

    def _extract_nested_dict_or_call_field(
        self, node: ast.AST, field_name: str, consts: dict[str, Any]
    ) -> Any:
        val = self._eval_static(node, consts)
        if isinstance(val, dict) and field_name in val:
            return val[field_name]
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == field_name:
                    return self._eval_static(kw.value, consts)
        return None

    def _match_llm_call(
        self,
        call: ast.Call,
        consts: dict[str, Any],
        clients: dict[str, ClientInfo],
    ) -> dict[str, Any] | None:
        """Identify SDK endpoint, receiver client variable, and inline with_options overrides."""
        attrs: list[str] = []
        curr: ast.AST = call.func
        inline_timeout_override: str | None = None
        inline_retries_override: int | str | None = None

        while isinstance(curr, ast.Attribute):
            attrs.append(curr.attr)
            nxt = curr.value
            if (
                isinstance(nxt, ast.Call)
                and isinstance(nxt.func, ast.Attribute)
                and nxt.func.attr == "with_options"
            ):
                t_st = self._extract_timeout_state_from_call(nxt, consts)
                if t_st != "missing":
                    inline_timeout_override = t_st
                r_st = self._extract_int_kwarg(nxt, "max_retries", consts)
                if r_st is not None:
                    inline_retries_override = r_st
                curr = nxt.func.value
            else:
                curr = nxt

        if not attrs:
            return None
        chain = ".".join(reversed(attrs))
        root_key = self._target_key(curr)

        endpoint: str | None = None
        if (
            chain.endswith("chat.completions.create")
            or chain.endswith("chat.completions.parse")
            or chain.endswith("chat.completions.stream")
            or chain.endswith("completions.create")
            or (root_key == "ChatCompletion" and chain == "create")
        ):
            endpoint = "openai.chat.completions"
        elif (
            chain.endswith("responses.create")
            or chain.endswith("responses.parse")
            or chain.endswith("responses.stream")
        ):
            endpoint = "openai.responses"
        elif chain.endswith("messages.create") or chain.endswith("messages.stream"):
            endpoint = "anthropic.messages"
        elif chain.endswith("generate_content") or chain.endswith("generate_content_async"):
            endpoint = "gemini.generate_content"

        if endpoint is None:
            return None

        client_info = clients.get(root_key) if root_key else None
        if client_info is None and isinstance(curr, ast.Call):
            client_info = self._resolve_client_expr(curr, consts, clients)

        return {
            "endpoint": endpoint,
            "root_key": root_key,
            "client_info": client_info,
            "inline_timeout": inline_timeout_override,
            "inline_retries": inline_retries_override,
        }

    def _inspect_llm_call(
        self,
        call: ast.Call,
        match: dict[str, Any],
        ancestors: list[ast.AST],
        extra_loops: list[ast.AST],
        local_constants: dict[str, Any],
    ) -> None:
        endpoint = match["endpoint"]
        client_info: ClientInfo | None = match["client_info"]
        root_key: str | None = match["root_key"]
        start_line = call.lineno
        end_line = call.end_lineno or call.lineno

        effective_retries: int | None = None
        if isinstance(match["inline_retries"], int):
            effective_retries = match["inline_retries"]
        elif client_info and isinstance(client_info.max_retries, int):
            effective_retries = client_info.max_retries

        # 1. Check COST-002 (loops, comprehensions, retry decorators, excessive SDK retries)
        loop_bound = self._check_loops_and_retries(
            call,
            endpoint=endpoint,
            ancestors=ancestors,
            extra_loops=extra_loops,
            consts=local_constants,
            effective_sdk_retries=effective_retries,
        )

        # 2. Check COST-003 (endpoint-specific output token cap)
        cap_value = self._check_output_token_cap(call, endpoint, local_constants)

        # 3. Check COST-004 (client or per-request timeout)
        self._check_timeout(
            call,
            endpoint=endpoint,
            root_key=root_key,
            client_info=client_info,
            inline_timeout=match["inline_timeout"],
            consts=local_constants,
        )

        # 4. Record offline per-call token ceiling estimate
        model_val = self._extract_model_name(call, local_constants)
        self.call_estimates.append(
            _build_call_estimate(
                file_str=self.file_str,
                line=start_line,
                endpoint=endpoint,
                model_name=model_val,
                cap_value=cap_value,
                loop_bound=loop_bound,
            )
        )

    def _extract_model_name(self, call: ast.Call, consts: dict[str, Any]) -> str | None:
        for kw in call.keywords:
            if kw.arg == "model":
                val = self._eval_static(kw.value, consts)
                return val if isinstance(val, str) else None
            if kw.arg is None:
                val = self._eval_static(kw.value, consts)
                if isinstance(val, dict) and isinstance(val.get("model"), str):
                    return val["model"]
        return None

    @staticmethod
    def _enclosing_loops_in_current_fn(ancestors: list[ast.AST]) -> list[ast.AST]:
        loops: list[ast.AST] = []
        for anc in reversed(ancestors):
            if isinstance(anc, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                break
            if isinstance(
                anc,
                (
                    ast.While,
                    ast.For,
                    ast.AsyncFor,
                    ast.ListComp,
                    ast.SetComp,
                    ast.DictComp,
                    ast.GeneratorExp,
                ),
            ):
                loops.append(anc)
        return loops

    def _check_loops_and_retries(
        self,
        call: ast.Call,
        endpoint: str,
        ancestors: list[ast.AST],
        extra_loops: list[ast.AST],
        consts: dict[str, Any],
        effective_sdk_retries: int | None,
    ) -> int | str | None:
        loops = self._enclosing_loops_in_current_fn(ancestors) + list(extra_loops)
        enclosing_fn = next(
            (
                a
                for a in reversed(ancestors)
                if isinstance(a, (ast.FunctionDef, ast.AsyncFunctionDef))
            ),
            None,
        )

        # Check unbounded retry decorators on enclosing function
        if enclosing_fn is not None:
            dec_unbounded, dec_line = self._has_unbounded_retry_decorator(
                enclosing_fn, consts
            )
            if dec_unbounded:
                self.issues.append(
                    {
                        "rule": "COST-002",
                        "severity": "HIGH",
                        "confidence": "high",
                        "file": self.file_str,
                        "line": call.lineno,
                        "end_line": call.end_lineno or call.lineno,
                        "context_start_line": dec_line,
                        "context_end_line": enclosing_fn.end_lineno or call.lineno,
                        "message": (
                            f"LLM call '{endpoint}' inside function '{enclosing_fn.name}' uses a retry "
                            "decorator without an explicit finite stop/max_tries/max_time bound."
                        ),
                        "suggested_fix": (
                            "Configure an explicit finite stop policy such as "
                            "@retry(stop=stop_after_attempt(3)) or @backoff.on_exception(..., max_tries=3)."
                        ),
                    }
                )
                return "unbounded"

        cumulative_bound = 1
        for loop_node in loops:
            is_bounded, bound_count, reason = self._classify_python_loop(loop_node, consts)
            loop_start = getattr(loop_node, "lineno", call.lineno)
            loop_end = getattr(loop_node, "end_lineno", call.end_lineno or call.lineno)
            if not is_bounded:
                self.issues.append(
                    {
                        "rule": "COST-002",
                        "severity": "HIGH",
                        "confidence": "high",
                        "file": self.file_str,
                        "line": call.lineno,
                        "end_line": call.end_lineno or call.lineno,
                        "context_start_line": loop_start,
                        "context_end_line": loop_end,
                        "message": (
                            f"LLM call '{endpoint}' is nested inside an unbounded {reason} "
                            f"(starting line {loop_start}) without an explicit finite attempts, "
                            "budget, or deadline guard."
                        ),
                        "suggested_fix": (
                            "Bound iterations explicitly (e.g., `for attempt in range(3):`, slice inputs "
                            "`items[:MAX_ITEMS]`, or enforce an explicit attempt/token-budget/deadline `break`)."
                        ),
                    }
                )
                return "unbounded"
            if isinstance(bound_count, int):
                cumulative_bound *= bound_count

        # Check excessive SDK retries or multiplicative retry fan-out
        if effective_sdk_retries is not None and effective_sdk_retries > self.policy.max_sdk_retries:
            self.issues.append(
                {
                    "rule": "COST-002",
                    "severity": "HIGH",
                    "confidence": "high",
                    "file": self.file_str,
                    "line": call.lineno,
                    "end_line": call.end_lineno or call.lineno,
                    "message": (
                        f"LLM call '{endpoint}' configures max_retries={effective_sdk_retries}, "
                        f"exceeding policy max_sdk_retries={self.policy.max_sdk_retries}."
                    ),
                    "suggested_fix": f"Lower SDK max_retries to <= {self.policy.max_sdk_retries}.",
                }
            )
            return "unbounded"

        if (
            cumulative_bound > 1
            and effective_sdk_retries is not None
            and cumulative_bound * (1 + effective_sdk_retries) > self.policy.max_total_attempts
        ):
            total_attempts = cumulative_bound * (1 + effective_sdk_retries)
            self.issues.append(
                {
                    "rule": "COST-002",
                    "severity": "HIGH",
                    "confidence": "high",
                    "file": self.file_str,
                    "line": call.lineno,
                    "end_line": call.end_lineno or call.lineno,
                    "message": (
                        f"Multiplicative retry amplification on '{endpoint}': outer loop ({cumulative_bound}x) "
                        f"* (1 + SDK max_retries={effective_sdk_retries}) = {total_attempts} potential "
                        f"attempts (policy ceiling: {self.policy.max_total_attempts})."
                    ),
                    "suggested_fix": (
                        "Set max_retries=0 on the SDK client when managing retries in an outer loop, "
                        "or reduce outer retry attempts."
                    ),
                }
            )

        return cumulative_bound if cumulative_bound > 1 else None

    def _has_unbounded_retry_decorator(
        self,
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
        consts: dict[str, Any],
    ) -> tuple[bool, int]:
        for dec in fn_node.decorator_list:
            dec_name = self._decorator_name(dec)
            if not dec_name:
                continue
            is_retry = (
                dec_name in {"retry", "tenacity.retry"}
                or dec_name.endswith(".retry")
                or dec_name.startswith("backoff.on_")
                or dec_name in {"on_exception", "on_predicate"}
            )
            if not is_retry:
                continue
            if isinstance(dec, ast.Name) or isinstance(dec, ast.Attribute):
                # Bare `@retry` without arguments retries forever
                return True, dec.lineno
            if isinstance(dec, ast.Call):
                bounded = False
                for kw in dec.keywords:
                    if kw.arg in {"stop", "max_tries", "max_time", "max_attempts"}:
                        val = self._eval_static(kw.value, consts)
                        if kw.arg == "stop" and isinstance(kw.value, ast.Call):
                            stop_fn = self._decorator_name(kw.value.func) or ""
                            if "stop_never" in stop_fn:
                                bounded = False
                            elif kw.value.args:
                                arg0 = self._eval_static(kw.value.args[0], consts)
                                if isinstance(arg0, (int, float)) and 0 < arg0 <= self.policy.max_loop_iterations * 30:
                                    bounded = True
                                elif arg0 is UNRESOLVED:
                                    bounded = True
                            else:
                                bounded = True
                        elif isinstance(val, (int, float)) and 0 < val <= self.policy.max_loop_iterations * 30:
                            bounded = True
                        elif val is UNRESOLVED and kw.value is not None:
                            bounded = True
                if not bounded:
                    return True, dec.lineno
        return False, fn_node.lineno

    @staticmethod
    def _decorator_name(node: ast.AST) -> str | None:
        if isinstance(node, ast.Call):
            return _PythonAstAnalyzer._decorator_name(node.func)
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            parent = _PythonAstAnalyzer._decorator_name(node.value)
            return f"{parent}.{node.attr}" if parent else node.attr
        return None

    def _classify_python_loop(
        self, loop_node: ast.AST, consts: dict[str, Any]
    ) -> tuple[bool, int | None, str]:
        if isinstance(loop_node, ast.While):
            if self._while_condition_is_bounded(loop_node, consts):
                return True, None, "while loop"
            if self._body_has_explicit_budget_or_attempt_guard(loop_node.body, consts):
                return True, None, "while loop"
            return False, None, "`while` loop"

        if isinstance(loop_node, (ast.For, ast.AsyncFor)):
            iter_bound = self._static_iterable_bound(loop_node.iter, consts)
            if iter_bound is not None:
                if iter_bound <= self.policy.max_loop_iterations:
                    return True, iter_bound, "`for` loop"
                if self._body_has_explicit_budget_or_attempt_guard(loop_node.body, consts):
                    return True, None, "`for` loop"
                return (
                    False,
                    None,
                    f"`for` loop with range/bound {iter_bound} (> {self.policy.max_loop_iterations})",
                )
            if self._body_has_explicit_budget_or_attempt_guard(loop_node.body, consts):
                return True, None, "`for` loop"
            return False, None, "`for` loop over unbounded iterable"

        if isinstance(
            loop_node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
        ):
            total = 1
            for gen in loop_node.generators:
                b = self._static_iterable_bound(gen.iter, consts)
                if b is None or b > self.policy.max_loop_iterations:
                    return False, None, "comprehension over unbounded iterable"
                total *= b
            return True, total, "comprehension"

        return True, None, "loop"

    def _static_iterable_bound(
        self, iter_node: ast.AST, consts: dict[str, Any]
    ) -> int | None:
        # 1. range(N) or range(start, stop[, step])
        if isinstance(iter_node, ast.Call):
            fn_name = self._decorator_name(iter_node.func) or ""
            if fn_name == "range" and 1 <= len(iter_node.args) <= 3:
                vals = [self._eval_static(a, consts) for a in iter_node.args]
                if all(isinstance(v, int) and not isinstance(v, bool) for v in vals):
                    if len(vals) == 1:
                        return max(0, vals[0])
                    if len(vals) == 2:
                        return max(0, vals[1] - vals[0])
                    step = vals[2]
                    if step != 0:
                        return max(0, len(range(vals[0], vals[1], step)))
            if fn_name in {"islice", "itertools.islice"} and len(iter_node.args) >= 2:
                stop_val = self._eval_static(iter_node.args[1], consts)
                if isinstance(stop_val, int) and stop_val >= 0:
                    return stop_val

        # 2. Constant tuple/list/set literal: `for model in ("gpt-4o-mini", "gpt-4o"):`
        if isinstance(iter_node, (ast.Tuple, ast.List, ast.Set)):
            return len(iter_node.elts)

        # 3. Sliced collection: `for item in items[:10]:`
        if isinstance(iter_node, ast.Subscript) and isinstance(iter_node.slice, ast.Slice):
            sl = iter_node.slice
            upper = self._eval_static(sl.upper, consts) if sl.upper is not None else None
            lower = self._eval_static(sl.lower, consts) if sl.lower is not None else 0
            if isinstance(upper, int) and isinstance(lower, int) and upper >= 0 and lower >= 0:
                return max(0, upper - lower)

        return None

    def _while_condition_is_bounded(
        self, while_node: ast.While, consts: dict[str, Any]
    ) -> bool:
        test = while_node.test
        if not isinstance(test, ast.Compare):
            return False
        if self._expr_uses_clock(test):
            return True

        # Check numeric comparison where a variable in the test is mutated inside body
        compared_names = {
            n.id for n in ast.walk(test) if isinstance(n, ast.Name)
        }
        if not compared_names:
            return False

        # Ensure if a literal bound is used, it doesn't exceed max_loop_iterations
        for comp in [test.left] + list(test.comparators):
            val = self._eval_static(comp, consts)
            if isinstance(val, int) and not isinstance(val, bool):
                if val > self.policy.max_loop_iterations:
                    return False

        mutated = self._mutated_names_in_stmts(while_node.body)
        return bool(compared_names & mutated)

    def _body_has_explicit_budget_or_attempt_guard(
        self, stmts: list[ast.stmt], consts: dict[str, Any]
    ) -> bool:
        mutated = self._mutated_names_in_stmts(stmts)
        for stmt in stmts:
            for sub in ast.walk(stmt):
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if isinstance(sub, ast.If):
                    if not self._branch_exits_loop(sub.body) and not self._branch_exits_loop(
                        sub.orelse
                    ):
                        continue
                    if self._is_budget_or_attempt_condition(sub.test, mutated, consts):
                        return True
        return False

    @staticmethod
    def _branch_exits_loop(stmts: list[ast.stmt]) -> bool:
        for s in stmts:
            if isinstance(s, (ast.Break, ast.Return, ast.Raise)):
                return True
        return False

    def _is_budget_or_attempt_condition(
        self,
        test: ast.AST,
        mutated_names: set[str],
        consts: dict[str, Any],
    ) -> bool:
        if self._expr_uses_clock(test):
            return True

        names_in_test: set[str] = set()
        attrs_in_test: set[str] = set()
        for node in ast.walk(test):
            if isinstance(node, ast.Name):
                names_in_test.add(node.id)
            elif isinstance(node, ast.Attribute):
                attrs_in_test.add(node.attr)

        all_identifiers = {ident.lower() for ident in (names_in_test | attrs_in_test)}

        # Explicit comparison (`>=`, `>`, `<=`, `<`, `==`) against a counter or budget variable
        if isinstance(test, ast.Compare):
            # Reject response-status checks like `resp.status == "done"` or `finish_reason == "stop"`
            comparators_vals = [
                self._eval_static(c, consts) for c in ([test.left] + list(test.comparators))
            ]
            if any(isinstance(v, str) for v in comparators_vals):
                return False

            if names_in_test & mutated_names:
                for v in comparators_vals:
                    if isinstance(v, int) and not isinstance(v, bool) and v > self.policy.max_loop_iterations * 100:
                        # Allow token/dollar budgets like `tokens >= 50000` when token/budget named
                        if not any(
                            k in ident for ident in all_identifiers for k in ("token", "budget", "cost", "char")
                        ):
                            return False
                return True

            if any(
                sub_kw in ident
                for ident in all_identifiers
                for sub_kw in GUARD_IDENTIFIER_SUBSTRINGS
            ):
                return True

        # Explicit budget guard helper call like `if budget.exceeded(): break`
        if any(
            sub_kw in ident
            for ident in all_identifiers
            for sub_kw in ("budget", "deadline", "quota", "max_attempts", "max_retries", "max_steps")
        ):
            return True

        if isinstance(test, ast.BoolOp):
            return any(
                self._is_budget_or_attempt_condition(v, mutated_names, consts)
                for v in test.values
            )
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return self._is_budget_or_attempt_condition(test.operand, mutated_names, consts)

        return False

    @staticmethod
    def _expr_uses_clock(expr: ast.AST) -> bool:
        for node in ast.walk(expr):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr in TIME_CALL_NAMES:
                    return True
                if isinstance(node.func, ast.Name) and node.func.id in TIME_CALL_NAMES:
                    return True
        return False

    @staticmethod
    def _mutated_names_in_stmts(stmts: list[ast.stmt]) -> set[str]:
        mutated: set[str] = set()
        for stmt in stmts:
            for node in ast.walk(stmt):
                if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
                    mutated.add(node.target.id)
                elif isinstance(node, ast.Assign):
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            mutated.add(t.id)
        return mutated

    def _check_output_token_cap(
        self,
        call: ast.Call,
        endpoint: str,
        consts: dict[str, Any],
    ) -> int | None:
        kw_map: dict[str, Any] = {}
        has_unknown_unpack = False

        for kw in call.keywords:
            if kw.arg is None:
                unpacked = self._eval_static(kw.value, consts)
                if isinstance(unpacked, dict):
                    for k, v in unpacked.items():
                        kw_map.setdefault(k, v)
                else:
                    has_unknown_unpack = True
            else:
                kw_map[kw.arg] = self._eval_static(kw.value, consts)

        valid_fields: tuple[str, ...]
        wrong_fields: tuple[str, ...]
        suggested_fix: str

        if endpoint == "openai.chat.completions":
            valid_fields = ("max_completion_tokens", "max_tokens")
            wrong_fields = ("max_output_tokens",)
            suggested_fix = "Add max_completion_tokens=1024 (or your endpoint policy cap)."
        elif endpoint == "openai.responses":
            valid_fields = ("max_output_tokens",)
            wrong_fields = ("max_tokens", "max_completion_tokens")
            suggested_fix = "Set max_output_tokens=1024 on responses.create(...)."
        elif endpoint == "anthropic.messages":
            valid_fields = ("max_tokens",)
            wrong_fields = ("max_output_tokens", "max_completion_tokens")
            suggested_fix = "Set max_tokens=1024 on messages.create(...)."
        else:  # gemini.generate_content
            valid_fields = ("max_output_tokens",)
            wrong_fields = ("max_tokens", "max_completion_tokens")
            suggested_fix = (
                'Pass config={"max_output_tokens": 1024} (or GenerateContentConfig(max_output_tokens=1024)).'
            )
            # Also inspect nested `config` / `generation_config`
            for cfg_kw in call.keywords:
                if cfg_kw.arg in {"config", "generation_config"}:
                    nested_cap = self._extract_nested_dict_or_call_field(
                        cfg_kw.value, "max_output_tokens", consts
                    )
                    if nested_cap is not None:
                        kw_map.setdefault("max_output_tokens", nested_cap)
                    for wf in wrong_fields:
                        nested_wrong = self._extract_nested_dict_or_call_field(
                            cfg_kw.value, wf, consts
                        )
                        if nested_wrong is not None:
                            kw_map.setdefault(wf, nested_wrong)

        present_field = next((f for f in valid_fields if f in kw_map), None)
        if present_field is not None:
            val = kw_map[present_field]
            if val is None:
                self.issues.append(
                    {
                        "rule": "COST-003",
                        "severity": "MEDIUM",
                        "confidence": "high",
                        "file": self.file_str,
                        "line": call.lineno,
                        "end_line": call.end_lineno or call.lineno,
                        "message": (
                            f"LLM call '{endpoint}' explicitly sets '{present_field}=None', "
                            "leaving output token generation uncapped."
                        ),
                        "suggested_fix": suggested_fix,
                    }
                )
                return None
            if isinstance(val, bool) or (isinstance(val, int) and val <= 0):
                self.issues.append(
                    {
                        "rule": "COST-003",
                        "severity": "MEDIUM",
                        "confidence": "high",
                        "file": self.file_str,
                        "line": call.lineno,
                        "end_line": call.end_lineno or call.lineno,
                        "message": (
                            f"LLM call '{endpoint}' sets non-positive '{present_field}={val}'; "
                            "output cap must be a positive integer."
                        ),
                        "suggested_fix": suggested_fix,
                    }
                )
                return None
            if isinstance(val, int) and val > self.policy.max_output_tokens_limit:
                self.issues.append(
                    {
                        "rule": "COST-003",
                        "severity": "MEDIUM",
                        "confidence": "high",
                        "file": self.file_str,
                        "line": call.lineno,
                        "end_line": call.end_lineno or call.lineno,
                        "message": (
                            f"LLM call '{endpoint}' sets '{present_field}={val}', exceeding policy "
                            f"ceiling max_output_tokens_limit={self.policy.max_output_tokens_limit}."
                        ),
                        "suggested_fix": (
                            f"Lower {present_field} to <= {self.policy.max_output_tokens_limit} "
                            "or document a justified suppression."
                        ),
                    }
                )
                return val
            return val if isinstance(val, int) else None

        # Check endpoint mismatch (e.g., passing `max_tokens` to `responses.create`)
        used_wrong = next((wf for wf in wrong_fields if wf in kw_map), None)
        if used_wrong is not None:
            self.issues.append(
                {
                    "rule": "COST-003",
                    "severity": "MEDIUM",
                    "confidence": "high",
                    "file": self.file_str,
                    "line": call.lineno,
                    "end_line": call.end_lineno or call.lineno,
                    "message": (
                        f"Endpoint cap mismatch on '{endpoint}': '{used_wrong}' is not honored by this "
                        f"endpoint; use '{valid_fields[0]}' instead."
                    ),
                    "suggested_fix": f"Replace '{used_wrong}' with '{valid_fields[0]}' (e.g., {valid_fields[0]}=1024).",
                }
            )
            return None

        if has_unknown_unpack:
            self.issues.append(
                {
                    "rule": "COST-003",
                    "severity": "MEDIUM",
                    "confidence": "unresolved",
                    "file": self.file_str,
                    "line": call.lineno,
                    "end_line": call.end_lineno or call.lineno,
                    "message": (
                        f"Unresolved output cap on '{endpoint}': call unpacks dynamic `**kwargs` "
                        f"without an explicit '{valid_fields[0]}' argument."
                    ),
                    "suggested_fix": suggested_fix,
                }
            )
            return None

        if endpoint == "anthropic.messages":
            msg = (
                "Anthropic 'messages.create' is missing required 'max_tokens' parameter "
                "(omitting 'max_tokens' fails SDK/API validation rather than running unbounded; "
                "set an explicit policy-compliant cap)."
            )
        else:
            valid_desc = " / ".join(f"'{f}'" for f in valid_fields)
            msg = f"LLM call '{endpoint}' is missing {valid_desc} output token cap."

        self.issues.append(
            {
                "rule": "COST-003",
                "severity": "MEDIUM",
                "confidence": "high",
                "file": self.file_str,
                "line": call.lineno,
                "end_line": call.end_lineno or call.lineno,
                "message": msg,
                "suggested_fix": suggested_fix,
            }
        )
        return None

    def _check_timeout(
        self,
        call: ast.Call,
        endpoint: str,
        root_key: str | None,
        client_info: ClientInfo | None,
        inline_timeout: str | None,
        consts: dict[str, Any],
    ) -> None:
        call_timeout = self._extract_timeout_state_from_call(call, consts)
        if call_timeout == "configured" or inline_timeout == "configured":
            return

        if call_timeout == "disabled" or inline_timeout == "disabled":
            self.issues.append(
                {
                    "rule": "COST-004",
                    "severity": "LOW",
                    "confidence": "high",
                    "file": self.file_str,
                    "line": call.lineno,
                    "end_line": call.end_lineno or call.lineno,
                    "message": f"LLM call '{endpoint}' explicitly disables request timeout (timeout=None/0).",
                    "suggested_fix": "Pass a finite positive timeout (e.g., timeout=30.0) on client or request.",
                }
            )
            return

        if client_info is not None:
            if client_info.timeout_state == "configured":
                return
            self.clients_flagged_at_call.add((root_key or "", client_info.lineno))
            self.issues.append(
                {
                    "rule": "COST-004",
                    "severity": "LOW",
                    "confidence": "high" if client_info.timeout_state in {"missing", "disabled"} else "unresolved",
                    "file": self.file_str,
                    "line": call.lineno,
                    "end_line": call.end_lineno or call.lineno,
                    "client_start_line": client_info.lineno,
                    "client_end_line": client_info.end_lineno,
                    "message": (
                        f"Missing finite 'timeout' on '{endpoint}' request and locally constructed "
                        f"'{client_info.provider}' client (line {client_info.lineno})."
                    ),
                    "suggested_fix": (
                        "Configure timeout=30.0 on the SDK client constructor or pass timeout=30.0 per call."
                    ),
                }
            )
            return

        self.issues.append(
            {
                "rule": "COST-004",
                "severity": "LOW",
                "confidence": "unresolved",
                "file": self.file_str,
                "line": call.lineno,
                "end_line": call.end_lineno or call.lineno,
                "message": (
                    f"Advisory: '{endpoint}' sets no per-request 'timeout' and receiver client "
                    "timeout is not locally resolved in this file."
                ),
                "suggested_fix": (
                    "Pass timeout=30.0 on the request or construct the SDK client locally with timeout=30.0."
                ),
            }
        )

    def _check_standalone_clients(self) -> None:
        """Flag standalone SDK client constructors without timeout when no calls already flagged them."""
        for var_name, c_info in self.all_client_defs:
            if c_info.timeout_state not in {"missing", "disabled"}:
                continue
            if (var_name, c_info.lineno) in self.clients_flagged_at_call:
                continue
            # Also skip if every call on this variable in this file supplied an explicit per-call timeout
            if any(
                est for est in self.call_estimates
            ) and not any(
                i["rule"] == "COST-004" for i in self.issues
            ):
                continue
            self.issues.append(
                {
                    "rule": "COST-004",
                    "severity": "LOW",
                    "confidence": "high",
                    "file": self.file_str,
                    "line": c_info.lineno,
                    "end_line": c_info.end_lineno,
                    "message": (
                        f"SDK client '{var_name}' ({c_info.provider}) is instantiated without a finite 'timeout'."
                    ),
                    "suggested_fix": "Pass timeout=30.0 when constructing the SDK client.",
                }
            )


# ---------------------------------------------------------------------------
# JS / TS Structural Scanner
# ---------------------------------------------------------------------------


def _mask_js_comments_and_strings(source: str) -> str:
    """Replace comments and string interiors with spaces while keeping exact offsets and newlines."""
    chars = list(source)
    n = len(chars)
    i = 0
    while i < n:
        ch = chars[i]
        nxt = chars[i + 1] if i + 1 < n else ""
        # Line comment //
        if ch == "/" and nxt == "/":
            chars[i] = " "
            chars[i + 1] = " "
            i += 2
            while i < n and chars[i] != "\n":
                chars[i] = " "
                i += 1
            continue
        # Block comment /* ... */
        if ch == "/" and nxt == "*":
            chars[i] = " "
            chars[i + 1] = " "
            i += 2
            while i < n:
                if chars[i] == "*" and i + 1 < n and chars[i + 1] == "/":
                    chars[i] = " "
                    chars[i + 1] = " "
                    i += 2
                    break
                if chars[i] != "\n":
                    chars[i] = " "
                i += 1
            continue
        # Single, double, or template string literal
        if ch in {"'", '"', "`"}:
            quote = ch
            i += 1
            while i < n:
                c = chars[i]
                if c == "\\":
                    if chars[i] != "\n":
                        chars[i] = " "
                    if i + 1 < n and chars[i + 1] != "\n":
                        chars[i + 1] = " "
                    i += 2
                    continue
                if c == quote:
                    i += 1
                    break
                if c != "\n":
                    chars[i] = " "
                i += 1
            continue
        i += 1
    return "".join(chars)


def _find_matching_delim(masked: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for idx in range(open_idx, len(masked)):
        c = masked[idx]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return idx
    return len(masked) - 1


class _JsTsScanner:
    """Comment- and brace-aware JS/TS scanner for OpenAI, Anthropic, and Gemini SDK calls."""

    CLIENT_RE = re.compile(
        r"\b(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?::[^=;]+)?=\s*new\s+"
        r"(?:[A-Za-z_$][A-Za-z0-9_$.]*\.)?"
        r"(OpenAI|AzureOpenAI|Anthropic|GoogleGenAI|GoogleGenerativeAI)\s*\("
    )
    LOOP_RE = re.compile(r"\b(while|for)\s*(?:await\s*)?\(")
    CALL_RE = re.compile(
        r"\b([A-Za-z_$][A-Za-z0-9_$.]*?)\."
        r"(chat\.completions\.create|completions\.create|responses\.create|"
        r"messages\.create|messages\.stream|"
        r"models\.generateContentStream|models\.generateContent|"
        r"generateContentStream|generateContent)\s*\("
    )

    def __init__(self, source: str, file_str: str, policy: PolicyConfig) -> None:
        self.source = source
        self.masked = _mask_js_comments_and_strings(source)
        self.file_str = file_str
        self.policy = policy
        self.issues: list[dict[str, Any]] = []
        self.call_estimates: list[dict[str, Any]] = []

    def _line_of(self, offset: int) -> int:
        return self.source.count("\n", 0, max(0, offset)) + 1

    def analyze(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        clients = self._collect_clients()
        loops = self._collect_loops()
        flagged_clients: set[str] = set()
        any_calls = False

        for match in self.CALL_RE.finditer(self.masked):
            any_calls = True
            receiver = match.group(1).split(".")[0]
            method_chain = match.group(2)
            open_paren = match.end() - 1
            close_paren = _find_matching_delim(self.masked, open_paren, "(", ")")
            call_start_line = self._line_of(match.start())
            call_end_line = self._line_of(close_paren)
            args_src = self.source[open_paren + 1 : close_paren]
            args_masked = self.masked[open_paren + 1 : close_paren]

            endpoint = self._normalize_endpoint(method_chain)

            # 1. COST-002: Enclosing JS/TS loops
            loop_bound: int | str | None = None
            for lp in loops:
                if lp["start"] <= match.start() <= lp["end"]:
                    if not lp["bounded"]:
                        self.issues.append(
                            {
                                "rule": "COST-002",
                                "severity": "HIGH",
                                "confidence": "high",
                                "file": self.file_str,
                                "line": call_start_line,
                                "end_line": call_end_line,
                                "context_start_line": lp["start_line"],
                                "context_end_line": lp["end_line"],
                                "message": (
                                    f"LLM call '{endpoint}' inside unbounded JS/TS `{lp['kind']}` loop "
                                    f"(line {lp['start_line']}) without explicit attempt/budget/deadline guard."
                                ),
                                "suggested_fix": (
                                    "Use a bounded loop (`for (let attempt = 0; attempt < 3; attempt++)`), "
                                    "`.slice(0, MAX_ITEMS)`, or an explicit attempt/deadline `break`."
                                ),
                            }
                        )
                        loop_bound = "unbounded"
                        break
                    if isinstance(lp["bound_count"], int):
                        loop_bound = (loop_bound or 1) * lp["bound_count"] if isinstance(loop_bound, int) else lp["bound_count"]

            # 2. COST-003: Output token cap
            cap_val = self._check_js_token_cap(
                endpoint, args_src, args_masked, call_start_line, call_end_line
            )

            # 3. COST-004: Timeout on client or request
            has_req_timeout = bool(
                re.search(r"\btimeout\s*:\s*(?!null\b|undefined\b|0\b)\S+", args_src)
                or re.search(r"\bAbortSignal\.timeout\s*\(", args_src)
            )
            c_info = clients.get(receiver)
            if not has_req_timeout:
                if c_info is not None:
                    if c_info.timeout_state != "configured":
                        flagged_clients.add(receiver)
                        self.issues.append(
                            {
                                "rule": "COST-004",
                                "severity": "LOW",
                                "confidence": "high",
                                "file": self.file_str,
                                "line": call_start_line,
                                "end_line": call_end_line,
                                "client_start_line": c_info.lineno,
                                "client_end_line": c_info.end_lineno,
                                "message": (
                                    f"Missing 'timeout' on '{endpoint}' request and `{receiver}` SDK client "
                                    f"(line {c_info.lineno})."
                                ),
                                "suggested_fix": (
                                    "Pass `{ timeout: 30_000 }` to the SDK client constructor or request options."
                                ),
                            }
                        )
                else:
                    self.issues.append(
                        {
                            "rule": "COST-004",
                            "severity": "LOW",
                            "confidence": "unresolved",
                            "file": self.file_str,
                            "line": call_start_line,
                            "end_line": call_end_line,
                            "message": (
                                f"Advisory: '{endpoint}' sets no per-request 'timeout' and client "
                                f"`{receiver}` is not locally configured in this file."
                            ),
                            "suggested_fix": (
                                "Configure `{ timeout: 30_000 }` on the SDK client or pass `{ timeout: 30_000 }` per request."
                            ),
                        }
                    )

            model_match = re.search(r"""\bmodel\s*:\s*['"`]([^'"`]+)['"`]""", args_src)
            model_name = model_match.group(1) if model_match else None
            self.call_estimates.append(
                _build_call_estimate(
                    file_str=self.file_str,
                    line=call_start_line,
                    endpoint=endpoint,
                    model_name=model_name,
                    cap_value=cap_val,
                    loop_bound=loop_bound,
                )
            )

        # Standalone JS/TS client constructors without timeout
        if not any_calls:
            for name, c_info in clients.items():
                if c_info.timeout_state != "configured" and name not in flagged_clients:
                    self.issues.append(
                        {
                            "rule": "COST-004",
                            "severity": "LOW",
                            "confidence": "high",
                            "file": self.file_str,
                            "line": c_info.lineno,
                            "end_line": c_info.end_lineno,
                            "message": f"SDK client `{name}` ({c_info.provider}) is constructed without `timeout`.",
                            "suggested_fix": "Pass `{ timeout: 30_000 }` when constructing the SDK client.",
                        }
                    )

        return self.issues, self.call_estimates

    def _collect_clients(self) -> dict[str, ClientInfo]:
        out: dict[str, ClientInfo] = {}
        for m in self.CLIENT_RE.finditer(self.masked):
            var_name = m.group(1)
            cls_name = m.group(2)
            open_p = m.end() - 1
            close_p = _find_matching_delim(self.masked, open_p, "(", ")")
            args_src = self.source[open_p + 1 : close_p]
            has_timeout = bool(
                re.search(r"\btimeout\s*:\s*(?!null\b|undefined\b|0\b)\S+", args_src)
            )
            provider = (
                "openai"
                if "OpenAI" in cls_name
                else ("anthropic" if "Anthropic" in cls_name else "gemini")
            )
            out[var_name] = ClientInfo(
                provider=provider,
                lineno=self._line_of(m.start()),
                end_lineno=self._line_of(close_p),
                timeout_state="configured" if has_timeout else "missing",
            )
        return out

    def _collect_loops(self) -> list[dict[str, Any]]:
        loops: list[dict[str, Any]] = []
        for m in self.LOOP_RE.finditer(self.masked):
            kind = m.group(1)
            open_p = m.end() - 1
            close_p = _find_matching_delim(self.masked, open_p, "(", ")")
            header_src = self.source[open_p + 1 : close_p]

            # Locate loop body (`{ ... }` or single statement ending at `;`)
            rest_idx = close_p + 1
            while rest_idx < len(self.masked) and self.masked[rest_idx].isspace():
                rest_idx += 1
            if rest_idx < len(self.masked) and self.masked[rest_idx] == "{":
                end_idx = _find_matching_delim(self.masked, rest_idx, "{", "}")
                body_src = self.source[rest_idx + 1 : end_idx]
            else:
                semi = self.masked.find(";", rest_idx)
                end_idx = semi if semi != -1 else len(self.masked) - 1
                body_src = self.source[rest_idx : end_idx + 1]

            bounded, count = self._is_js_loop_bounded(kind, header_src, body_src)
            loops.append(
                {
                    "kind": kind,
                    "start": m.start(),
                    "end": end_idx,
                    "start_line": self._line_of(m.start()),
                    "end_line": self._line_of(end_idx),
                    "bounded": bounded,
                    "bound_count": count,
                }
            )
        return loops

    def _is_js_loop_bounded(
        self, kind: str, header_src: str, body_src: str
    ) -> tuple[bool, int | None]:
        if kind == "for":
            # Numeric C-style `let i = 0; i < 3; i++`
            num_match = re.search(r";\s*[A-Za-z_$][A-Za-z0-9_$]*\s*(<=|<)\s*(\d+)\s*;", header_src)
            if num_match:
                op, raw_n = num_match.group(1), int(num_match.group(2))
                bound = raw_n + (1 if op == "<=" else 0)
                if bound <= self.policy.max_loop_iterations:
                    return True, bound
                return False, None
            # `.slice(0, N)` in `for (const x of items.slice(0, 5))`
            slice_match = re.search(r"\.slice\s*\(\s*0\s*,\s*(\d+)\s*\)", header_src)
            if slice_match and int(slice_match.group(1)) <= self.policy.max_loop_iterations:
                return True, int(slice_match.group(1))

        if kind == "while":
            if re.search(r"\b(?:Date\.now|performance\.now)\s*\(\s*\)", header_src):
                return True, None
            w_num = re.search(r"\b([A-Za-z_$][A-Za-z0-9_$]*)\s*(<=|<)\s*(\d+)\b", header_src)
            if w_num:
                var_n, op, raw_n = w_num.group(1), w_num.group(2), int(w_num.group(3))
                bound = raw_n + (1 if op == "<=" else 0)
                if bound <= self.policy.max_loop_iterations and re.search(
                    rf"\b{re.escape(var_n)}\s*(?:\+\+|\+=|=\s*{re.escape(var_n)}\s*\+)", body_src
                ):
                    return True, bound

        # Check explicit break/return/throw guard inside loop body
        if re.search(r"\b(?:break|return|throw)\b", body_src):
            if re.search(
                r"\bif\s*\([^)]*(?:attempt|retr|step|count|budget|cost|token|deadline|Date\.now|performance\.now|max)[A-Za-z0-9_$]*",
                body_src,
                re.IGNORECASE,
            ):
                return True, None

        return False, None

    @staticmethod
    def _normalize_endpoint(method_chain: str) -> str:
        if "responses.create" in method_chain:
            return "openai.responses"
        if "messages." in method_chain:
            return "anthropic.messages"
        if "generateContent" in method_chain:
            return "gemini.generate_content"
        return "openai.chat.completions"

    def _check_js_token_cap(
        self,
        endpoint: str,
        args_src: str,
        args_masked: str,
        start_line: int,
        end_line: int,
    ) -> int | None:
        if endpoint == "openai.chat.completions":
            valid = ("max_completion_tokens", "max_tokens")
            wrong = ("max_output_tokens", "maxOutputTokens")
            fix = "Add `max_completion_tokens: 1024` to the request payload."
        elif endpoint == "openai.responses":
            valid = ("max_output_tokens",)
            wrong = ("max_tokens", "max_completion_tokens", "maxOutputTokens")
            fix = "Set `max_output_tokens: 1024` on `responses.create(...)`."
        elif endpoint == "anthropic.messages":
            valid = ("max_tokens",)
            wrong = ("max_output_tokens", "max_completion_tokens", "maxOutputTokens")
            fix = "Set `max_tokens: 1024` on `messages.create(...)`."
        else:
            valid = ("maxOutputTokens", "max_output_tokens")
            wrong = ("max_tokens", "max_completion_tokens")
            fix = "Set `config: { maxOutputTokens: 1024 }` on `generateContent(...)`."

        for field_name in valid:
            # Explicit `field: value`
            prop_match = re.search(rf"\b{field_name}\s*:\s*([^,\n}}]+)", args_masked)
            if prop_match:
                raw_val = prop_match.group(1).strip()
                num_str = raw_val.replace("_", "")
                if raw_val in {"null", "undefined"}:
                    self.issues.append(
                        {
                            "rule": "COST-003",
                            "severity": "MEDIUM",
                            "confidence": "high",
                            "file": self.file_str,
                            "line": start_line,
                            "end_line": end_line,
                            "message": f"JS/TS call '{endpoint}' sets `{field_name}: {raw_val}` (uncapped).",
                            "suggested_fix": fix,
                        }
                    )
                    return None
                if re.fullmatch(r"-?\d+", num_str):
                    int_val = int(num_str)
                    if int_val <= 0:
                        self.issues.append(
                            {
                                "rule": "COST-003",
                                "severity": "MEDIUM",
                                "confidence": "high",
                                "file": self.file_str,
                                "line": start_line,
                                "end_line": end_line,
                                "message": f"JS/TS call '{endpoint}' sets non-positive `{field_name}: {int_val}`.",
                                "suggested_fix": fix,
                            }
                        )
                        return None
                    if int_val > self.policy.max_output_tokens_limit:
                        self.issues.append(
                            {
                                "rule": "COST-003",
                                "severity": "MEDIUM",
                                "confidence": "high",
                                "file": self.file_str,
                                "line": start_line,
                                "end_line": end_line,
                                "message": (
                                    f"JS/TS call '{endpoint}' sets `{field_name}: {int_val}`, exceeding "
                                    f"policy max_output_tokens_limit={self.policy.max_output_tokens_limit}."
                                ),
                                "suggested_fix": fix,
                            }
                        )
                    return int_val
                return None

            # ES6 object property shorthand `{ model, max_completion_tokens }`
            if re.search(rf"[{{,]\s*{field_name}\s*[,}}]", args_masked):
                return None

        for wf in wrong:
            if re.search(rf"\b{wf}\s*:", args_masked):
                self.issues.append(
                    {
                        "rule": "COST-003",
                        "severity": "MEDIUM",
                        "confidence": "high",
                        "file": self.file_str,
                        "line": start_line,
                        "end_line": end_line,
                        "message": (
                            f"Endpoint cap mismatch on '{endpoint}': `{wf}` is ignored/rejected here; "
                            f"use `{valid[0]}` instead."
                        ),
                        "suggested_fix": fix,
                    }
                )
                return None

        self.issues.append(
            {
                "rule": "COST-003",
                "severity": "MEDIUM",
                "confidence": "high",
                "file": self.file_str,
                "line": start_line,
                "end_line": end_line,
                "message": f"JS/TS call '{endpoint}' is missing `{valid[0]}` output token cap.",
                "suggested_fix": fix,
            }
        )
        return None


# ---------------------------------------------------------------------------
# Notebook (.ipynb) & File Scanners
# ---------------------------------------------------------------------------


def _scan_notebook_text(
    raw_text: str, file_str: str, policy: PolicyConfig
) -> ScanResult:
    """Scan Jupyter notebook cells and stdout/error outputs for secrets and Python AST risks."""
    result = ScanResult()
    try:
        nb = json.loads(raw_text)
    except Exception:
        lines = {i: ln for i, ln in enumerate(raw_text.splitlines(), start=1)}
        issues, sup = _apply_policy_and_suppressions(
            _scan_lines_for_secrets(lines, file_str), raw_text, policy
        )
        return ScanResult(issues=issues, suppressed_count=sup)

    cells = nb.get("cells", [])
    if not isinstance(cells, list):
        return result

    for cell_idx, cell in enumerate(cells, start=1):
        if not isinstance(cell, dict):
            continue
        cell_type = cell.get("cell_type", "")
        src_raw = cell.get("source", [])
        src_text = "".join(src_raw) if isinstance(src_raw, list) else str(src_raw)

        # 1. Scan cell source for leaked keys
        src_lines = {i: ln for i, ln in enumerate(src_text.splitlines(), start=1)}
        cell_issues = _scan_lines_for_secrets(
            src_lines, file_str, location_note=f"notebook cell {cell_idx} source"
        )

        # 2. Scan cell outputs (stdout, text/plain, error tracebacks) for leaked keys
        outputs = cell.get("outputs", [])
        if isinstance(outputs, list):
            for out_idx, out_item in enumerate(outputs, start=1):
                if not isinstance(out_item, dict):
                    continue
                chunks: list[str] = []
                for field_key in ("text", "evalue", "traceback"):
                    val = out_item.get(field_key)
                    if isinstance(val, list):
                        chunks.extend(str(x) for x in val)
                    elif isinstance(val, str):
                        chunks.append(val)
                data_obj = out_item.get("data")
                if isinstance(data_obj, dict):
                    for mime_val in data_obj.values():
                        if isinstance(mime_val, list):
                            chunks.extend(str(x) for x in mime_val)
                        elif isinstance(mime_val, str):
                            chunks.append(mime_val)
                out_text = "\n".join(chunks)
                out_lines = {i: ln for i, ln in enumerate(out_text.splitlines(), start=1)}
                cell_issues.extend(
                    _scan_lines_for_secrets(
                        out_lines,
                        file_str,
                        location_note=f"notebook cell {cell_idx} output {out_idx}",
                    )
                )

        # 3. Run Python AST analysis on code cells (masking IPython magic lines)
        if cell_type == "code" and src_text.strip():
            sanitized_lines = [
                ("# " + ln if ln.lstrip().startswith(("%", "!")) else ln)
                for ln in src_text.splitlines()
            ]
            sanitized_code = "\n".join(sanitized_lines)
            py_issues, py_estimates = _PythonAstAnalyzer(
                sanitized_code, file_str, policy
            ).analyze()
            for iss in py_issues:
                iss["message"] = f"[cell {cell_idx}] {iss['message']}"
            cell_issues.extend(py_issues)
            result.call_estimates.extend(py_estimates)

        filtered, sup = _apply_policy_and_suppressions(cell_issues, src_text, policy)
        result.issues.extend(filtered)
        result.suppressed_count += sup

    return result


def scan_source_text(
    source: str,
    file_path: Path,
    policy: PolicyConfig | None = None,
) -> ScanResult:
    """Scan a single file's text content according to its extension."""
    eff_policy = policy or PolicyConfig()
    file_str = str(file_path)
    suffix = file_path.suffix.lower()
    is_dotenv = file_path.name == ".env" or file_path.name.startswith(".env.")

    if suffix in NOTEBOOK_SUFFIXES:
        return _scan_notebook_text(source, file_str, eff_policy)

    lines_map = {idx: ln for idx, ln in enumerate(source.splitlines(), start=1)}
    issues = _scan_lines_for_secrets(lines_map, file_str)
    estimates: list[dict[str, Any]] = []

    if suffix in PYTHON_SUFFIXES:
        ast_issues, ast_estimates = _PythonAstAnalyzer(source, file_str, eff_policy).analyze()
        issues.extend(ast_issues)
        estimates.extend(ast_estimates)
    elif suffix in JS_TS_SUFFIXES:
        js_issues, js_estimates = _JsTsScanner(source, file_str, eff_policy).analyze()
        issues.extend(js_issues)
        estimates.extend(js_estimates)
    elif not is_dotenv and suffix not in SECRET_ONLY_SUFFIXES:
        # Unknown plain-text file scanned directly: secrets only
        pass

    filtered, suppressed = _apply_policy_and_suppressions(issues, source, eff_policy)
    filtered.sort(key=lambda item: (int(item["line"]), str(item["rule"])))
    return ScanResult(issues=filtered, call_estimates=estimates, suppressed_count=suppressed)


def _iter_scannable_files(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    if not target.exists():
        return []
    discovered: list[Path] = []
    for p in sorted(target.rglob("*")):
        if not p.is_file():
            continue
        if set(p.parts) & SKIP_DIRS:
            continue
        suffix = p.suffix.lower()
        is_dotenv = p.name == ".env" or (
            p.name.startswith(".env.") and p.name not in {".env.example", ".env.sample", ".env.template"}
        )
        if suffix in CODE_SUFFIXES or is_dotenv:
            discovered.append(p)
    return discovered


def scan_path_detailed(
    target: Path, policy: PolicyConfig | None = None
) -> ScanResult:
    """Scan a file or directory and return issues, call estimates, and suppression counts."""
    eff_policy = policy or load_policy(root=target)
    aggregate = ScanResult()
    for fpath in _iter_scannable_files(target):
        text = fpath.read_text(encoding="utf-8", errors="ignore")
        sub = scan_source_text(text, fpath, eff_policy)
        aggregate.issues.extend(sub.issues)
        aggregate.call_estimates.extend(sub.call_estimates)
        aggregate.suppressed_count += sub.suppressed_count
    return aggregate


def scan_path(
    target: Path, policy: PolicyConfig | None = None
) -> list[dict[str, Any]]:
    """Scan a file or directory and return the list of detected issues."""
    return scan_path_detailed(target, policy=policy).issues


# ---------------------------------------------------------------------------
# Unified Diff Parser & Diff-Aware AST Gate (`--diff` and `--git-diff`)
# ---------------------------------------------------------------------------

HUNK_HEADER_RE = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@")


def parse_unified_diff(diff_text: str) -> list[FileDiff]:
    """Parse unified diff text into per-file added lines and deletion anchors."""
    files: list[FileDiff] = []
    current: FileDiff | None = None
    curr_new_line: int | None = None

    for raw_line in diff_text.splitlines():
        if raw_line.startswith("diff --git "):
            current = None
            curr_new_line = None
            continue

        if raw_line.startswith("--- "):
            old_raw = raw_line[4:].strip().split("\t")[0]
            old_path = None if old_raw == "/dev/null" else re.sub(r"^a/", "", old_raw)
            current = FileDiff(old_path=old_path, new_path=None, is_new_file=(old_path is None))
            files.append(current)
            curr_new_line = None
            continue

        if raw_line.startswith("+++ "):
            new_raw = raw_line[4:].strip().split("\t")[0]
            new_path = None if new_raw == "/dev/null" else re.sub(r"^b/", "", new_raw)
            if current is None:
                current = FileDiff(old_path=None, new_path=new_path, is_new_file=True)
                files.append(current)
            else:
                current.new_path = new_path
                current.is_deleted = new_path is None
            curr_new_line = None
            continue

        hunk_match = HUNK_HEADER_RE.match(raw_line)
        if hunk_match and current is not None:
            curr_new_line = int(hunk_match.group(3))
            continue

        if current is None or curr_new_line is None:
            continue

        if raw_line.startswith("+") and not raw_line.startswith("+++"):
            current.added_lines[curr_new_line] = raw_line[1:]
            curr_new_line += 1
        elif raw_line.startswith("-") and not raw_line.startswith("---"):
            current.deleted_lines.append((curr_new_line, raw_line[1:]))
        elif raw_line.startswith(" "):
            curr_new_line += 1
        elif raw_line.startswith("\\"):
            continue

    return files


def _issue_is_affected_by_diff(issue: dict[str, Any], fdiff: FileDiff) -> bool:
    """Return True if an AST/JS finding overlaps newly added lines or a removed safety bound."""
    if fdiff.is_new_file:
        return True

    start = int(issue.get("line", 1))
    end = int(issue.get("end_line", start))
    ctx_start = int(issue.get("context_start_line", start))
    ctx_end = int(issue.get("context_end_line", end))
    client_start = issue.get("client_start_line")
    client_end = issue.get("client_end_line")

    # 1. Any newly added line inside the call span or enclosing loop/decorator span
    for add_ln in fdiff.added_lines:
        if start <= add_ln <= end:
            return True
        if issue["rule"] == "COST-002" and ctx_start <= add_ln <= ctx_end:
            return True
        if (
            issue["rule"] == "COST-004"
            and isinstance(client_start, int)
            and isinstance(client_end, int)
            and client_start <= add_ln <= client_end
        ):
            return True

    # 2. Deleted safety cap / timeout / loop guard affecting an otherwise unchanged call
    for del_anchor, del_text in fdiff.deleted_lines:
        if start <= del_anchor <= end + 1:
            return True
        if (
            issue["rule"] == "COST-004"
            and isinstance(client_start, int)
            and isinstance(client_end, int)
            and client_start <= del_anchor <= client_end + 1
        ):
            return True
        if issue["rule"] == "COST-002" and ctx_start <= del_anchor <= ctx_end + 1:
            if re.search(
                r"\b(break|return|raise|throw|stop|max_tries|max_attempts|budget|deadline|timeout)\b",
                del_text,
            ):
                return True

    return False


def _read_staged_git_blob(repo_root: Path, rel_path: str) -> str | None:
    """Read exact staged content from git index (`:path`) when running in `--git-diff` mode."""
    try:
        proc = subprocess.run(
            ["git", "show", f":{rel_path}"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout
    except Exception:
        pass
    return None


def scan_diff(
    diff_text: str,
    repo_root: Path | None = None,
    policy: PolicyConfig | None = None,
    prefer_staged_index: bool = False,
) -> ScanResult:
    """Diff-aware scan combining added-line secret detection with full-file AST context."""
    root = repo_root or Path(".")
    eff_policy = policy or load_policy(root=root)
    parsed_files = parse_unified_diff(diff_text)
    aggregate = ScanResult()

    for fdiff in parsed_files:
        if fdiff.is_deleted or not fdiff.new_path:
            continue

        rel_path = fdiff.new_path
        full_path = root / rel_path
        suffix = Path(rel_path).suffix.lower()

        # 1. Always scan newly added diff lines for exposed AI API keys (COST-001)
        added_secret_issues = _scan_lines_for_secrets(fdiff.added_lines, rel_path)
        full_source: str | None = None
        if prefer_staged_index:
            full_source = _read_staged_git_blob(root, rel_path)
        if full_source is None and full_path.is_file():
            full_source = full_path.read_text(encoding="utf-8", errors="ignore")

        sup_source = full_source if full_source is not None else "\n".join(fdiff.added_lines.values())
        secret_filtered, secret_sup = _apply_policy_and_suppressions(
            added_secret_issues, sup_source, eff_policy
        )
        aggregate.issues.extend(secret_filtered)
        aggregate.suppressed_count += secret_sup

        # 2. For code files, require accessible full source for accurate AST analysis
        if suffix not in CODE_SUFFIXES:
            continue

        if full_source is None:
            first_line = min(fdiff.added_lines.keys()) if fdiff.added_lines else 1
            if "COST-000" not in eff_policy.disabled_rules:
                aggregate.issues.append(
                    {
                        "rule": "COST-000",
                        "severity": "MEDIUM",
                        "confidence": "incomplete_context",
                        "file": rel_path,
                        "line": first_line,
                        "end_line": first_line,
                        "message": (
                            "Incomplete diff context: full working-tree source is not accessible at "
                            f"'{rel_path}', so Python AST / JS loop and client-timeout resolution "
                            "could not be completed (added-line secret scan still ran)."
                        ),
                        "suggested_fix": (
                            "Run cost_guard.py from the repository checkout root so full file AST context is available."
                        ),
                    }
                )
            continue

        if suffix in NOTEBOOK_SUFFIXES:
            # Notebook cells have internal line numbers; scan full notebook if modified
            nb_res = _scan_notebook_text(full_source, rel_path, eff_policy)
            # Avoid duplicating COST-001 already caught on raw added lines
            existing_secret_lines = {i["line"] for i in secret_filtered}
            for iss in nb_res.issues:
                if iss["rule"] == "COST-001" and existing_secret_lines:
                    continue
                aggregate.issues.append(iss)
            aggregate.call_estimates.extend(nb_res.call_estimates)
            aggregate.suppressed_count += nb_res.suppressed_count
            continue

        full_scan = scan_source_text(full_source, Path(rel_path), eff_policy)
        aggregate.suppressed_count += full_scan.suppressed_count

        for iss in full_scan.issues:
            if iss["rule"] == "COST-001":
                continue  # Handled via added_lines check above
            if _issue_is_affected_by_diff(iss, fdiff):
                aggregate.issues.append(iss)

        for est in full_scan.call_estimates:
            est_line = int(est["line"])
            if fdiff.is_new_file or any(
                abs(est_line - ln) <= 5 for ln in fdiff.added_lines
            ) or any(
                abs(est_line - anchor) <= 5 for anchor, _ in fdiff.deleted_lines
            ):
                aggregate.call_estimates.append(est)

    aggregate.issues.sort(key=lambda i: (str(i["file"]), int(i["line"]), str(i["rule"])))
    return aggregate


def get_git_diff_text(repo_root: Path, git_ref: str | None = None) -> str:
    """Collect unified git diff (staged `--cached` by default for pre-commit)."""
    cmd = ["git", "diff", "--unified=0", "--no-color"]
    if git_ref:
        cmd.append(git_ref)
    else:
        cmd.append("--cached")
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            proc.stderr.strip() or f"`{' '.join(cmd)}` exited with status {proc.returncode}"
        )
    return proc.stdout


# ---------------------------------------------------------------------------
# Report Formatters (JSON, Text, Markdown + $GITHUB_STEP_SUMMARY)
# ---------------------------------------------------------------------------


def format_text_report(
    result: ScanResult, scan_label: str, blocking_severities: tuple[str, ...]
) -> str:
    if not result.issues:
        return f"ai-pr-cost-guard v{__version__} [{scan_label}]: 0 issues found."
    lines = [
        f"ai-pr-cost-guard v{__version__} [{scan_label}]: {len(result.issues)} issue(s) found"
    ]
    for iss in result.issues:
        fix = f" | Fix: {iss['suggested_fix']}" if iss.get("suggested_fix") else ""
        lines.append(
            f"{iss['file']}:{iss['line']}: [{iss['severity']}] {iss['rule']}: {iss['message']}{fix}"
        )
    blocking = sum(1 for i in result.issues if i["severity"] in blocking_severities)
    lines.append(f"Blocking issues ({','.join(blocking_severities)}): {blocking}")
    return "\n".join(lines)


def format_markdown_report(
    result: ScanResult,
    scan_label: str,
    blocking_severities: tuple[str, ...],
) -> str:
    counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    for iss in result.issues:
        sev = str(iss.get("severity", "LOW")).upper()
        counts[sev] = counts.get(sev, 0) + 1

    blocking_count = sum(
        1 for iss in result.issues if str(iss.get("severity", "")).upper() in blocking_severities
    )
    status_str = (
        f"❌ Blocking Violations Detected (`{blocking_count}` blocking)"
        if blocking_count > 0
        else "✅ Passed — No Blocking Violations"
    )

    md: list[str] = [
        f"## 🛡️ AI PR Cost Guard Summary (`v{__version__}`)",
        "",
        f"- **Status:** {status_str}",
        f"- **Scan Target:** `{scan_label}`",
        (
            f"- **Issues Found:** `{len(result.issues)}` "
            f"(`HIGH: {counts['HIGH']}`, `MEDIUM: {counts['MEDIUM']}`, `LOW: {counts['LOW']}`)"
        ),
    ]
    if result.suppressed_count:
        md.append(f"- **Suppressed Findings:** `{result.suppressed_count}`")
    md.append("")

    if result.issues:
        md.extend(
            [
                "### Findings",
                "",
                "| Severity | Rule | Location | Issue | Suggested Fix |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for iss in result.issues:
            loc = f"`{iss['file']}:{iss['line']}`"
            msg = str(iss["message"]).replace("|", "\\|")
            fix = str(iss.get("suggested_fix", "-")).replace("|", "\\|")
            md.append(
                f"| **{iss['severity']}** | `{iss['rule']}` | {loc} | {msg} | {fix} |"
            )
        md.append("")

    if result.call_estimates:
        md.extend(
            [
                "### Static Per-Call Output Ceiling (Offline Reference Pricing)",
                "",
                "| Location | Endpoint | Model | Output Cap | Loop Bound | Max Output Cost / Invocation |",
                "| :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for est in result.call_estimates:
            loc = f"`{est['file']}:{est['line']}`"
            cap_str = (
                f"`{est['max_output_tokens']}` tokens"
                if est["max_output_tokens"] is not None
                else "`MISSING`"
            )
            loop_str = (
                "**UNBOUNDED**"
                if est["loop_multiplier"] == "unbounded"
                else f"`{est['loop_multiplier']}x`"
            )
            if est["max_output_cost_usd"] is not None:
                cost_str = f"`${est['max_output_cost_usd']:.6f}`"
            elif est["bounded_status"] in {"UNBOUNDED_LOOP", "MISSING_OUTPUT_CAP"}:
                cost_str = f"**UNBOUNDED** (`{est['bounded_status']}`)"
            else:
                cost_str = "`unresolved model`"
            md.append(
                f"| {loc} | `{est['endpoint']}` | `{est['model']}` | {cap_str} | {loop_str} | {cost_str} |"
            )
        md.append("")

    md.append(
        "> **Scope Note:** Static output caps (`max_completion_tokens`, `max_output_tokens`, `max_tokens`) "
        "bound output tokens per request only — not input context size, prompt-caching misses, concurrency, "
        "or total traffic volume. Pair pre-merge AST checks with provider spend caps and Gitleaks/TruffleHog "
        "for full repository secret history."
    )
    return "\n".join(md) + "\n"


def _write_github_step_summary_if_set(markdown_text: str) -> None:
    summary_env = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if not summary_env:
        return
    summary_path = Path(summary_env)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("a", encoding="utf-8") as fh:
        fh.write(markdown_text)
        if not markdown_text.endswith("\n"):
            fh.write("\n")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cost-guard",
        description=(
            "Diff-aware Python AST & JS/TS static FinOps gate for unbounded LLM retry loops, "
            "missing output token caps, missing timeouts, and leaked AI API keys."
        ),
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="Files or directories to scan (default: current directory when not in diff mode).",
    )
    parser.add_argument(
        "--git-diff",
        action="store_true",
        help="Scan staged git changes (`git diff --cached`) for local pre-commit usage without GitHub Actions.",
    )
    parser.add_argument(
        "--git-ref",
        default=None,
        help="Optional git ref for `--git-diff` (e.g., HEAD~1 or origin/main...HEAD).",
    )
    parser.add_argument(
        "--diff",
        action="store_true",
        help="Read unified diff patch from stdin (`git diff | python3 cost_guard.py --diff`).",
    )
    parser.add_argument(
        "--diff-file",
        type=Path,
        default=None,
        help="Read unified diff patch from a file path instead of stdin.",
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Emit Markdown summary report (also appends to $GITHUB_STEP_SUMMARY if set).",
    )
    parser.add_argument(
        "--format",
        choices=("json", "text", "markdown"),
        default=None,
        help="Output format (default: markdown when --markdown is passed, else json).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to policy file (.cost-guard.json or pyproject.toml).",
    )
    parser.add_argument(
        "--fail-on",
        default=None,
        help="Comma-separated severities that return exit code 1 (default from policy: HIGH).",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"ai-pr-cost-guard {__version__}",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    base_root = Path(args.paths[0]) if args.paths else Path(".")
    policy = load_policy(config_path=args.config, root=base_root)
    if args.fail_on is not None:
        parsed_sev = tuple(
            s.strip().upper() for s in args.fail_on.split(",") if s.strip()
        )
        if parsed_sev:
            policy.fail_on_severities = parsed_sev

    if args.git_diff:
        repo_root = Path(args.paths[0]) if args.paths else Path(".")
        try:
            diff_text = get_git_diff_text(repo_root, git_ref=args.git_ref)
        except RuntimeError as exc:
            print(f"cost-guard error: {exc}", file=sys.stderr)
            return 2
        scan_label = f"git-diff ({args.git_ref or 'staged'})"
        result = scan_diff(
            diff_text,
            repo_root=repo_root,
            policy=policy,
            prefer_staged_index=(args.git_ref is None),
        )
        scanned_root_str = str(repo_root)
    elif args.diff or args.diff_file is not None:
        repo_root = Path(args.paths[0]) if args.paths else Path(".")
        diff_text = (
            args.diff_file.read_text(encoding="utf-8", errors="ignore")
            if args.diff_file is not None
            else sys.stdin.read()
        )
        scan_label = f"diff ({args.diff_file or 'stdin'})"
        result = scan_diff(diff_text, repo_root=repo_root, policy=policy)
        scanned_root_str = str(repo_root)
    else:
        targets = [Path(p) for p in args.paths] if args.paths else [Path(".")]
        result = ScanResult()
        for target in targets:
            sub = scan_path_detailed(target, policy=policy)
            result.issues.extend(sub.issues)
            result.call_estimates.extend(sub.call_estimates)
            result.suppressed_count += sub.suppressed_count
        scanned_root_str = ", ".join(str(t) for t in targets)
        scan_label = scanned_root_str

    output_format = args.format or ("markdown" if args.markdown else "json")
    md_report: str | None = None
    if args.markdown or output_format == "markdown":
        md_report = format_markdown_report(
            result, scan_label=scan_label, blocking_severities=policy.fail_on_severities
        )
        if args.markdown:
            _write_github_step_summary_if_set(md_report)

    if output_format == "markdown":
        assert md_report is not None
        sys.stdout.write(md_report)
    elif output_format == "text":
        print(
            format_text_report(
                result, scan_label=scan_label, blocking_severities=policy.fail_on_severities
            )
        )
    else:
        payload = {
            "version": __version__,
            "scan_mode": scan_label,
            "scanned_root": scanned_root_str,
            "issues_found": len(result.issues),
            "suppressed_count": result.suppressed_count,
            "issues": result.issues,
            "call_estimates": result.call_estimates,
        }
        print(json.dumps(payload, indent=2))

    has_blocking = any(
        str(i.get("severity", "")).upper() in policy.fail_on_severities
        for i in result.issues
    )
    return 1 if has_blocking else 0


if __name__ == "__main__":
    raise SystemExit(main())
