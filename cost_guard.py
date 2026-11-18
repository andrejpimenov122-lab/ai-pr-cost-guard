#!/usr/bin/env python3
"""AI PR Cost & Secret Guard v0.2.0 — Pre-merge AST & git-diff linter for LLM billing risks."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

KEY_PATTERNS = [
    ("COST-001", "HIGH", "Hardcoded OpenAI/Anthropic API key detected", re.compile(r"sk-(?:ant-|proj-)?[A-Za-z0-9\-_]{20,}")),
    ("COST-001", "HIGH", "Hardcoded Google Gemini API key detected", re.compile(r"AIzaSy[A-Za-z0-9\-_]{30,}")),
]

TS_CALL_RE = re.compile(r"\b(?:completions\.create|messages\.create|responses\.create|generateContent)\s*\(([\s\S]{0,300}?)\)")
TS_LOOP_RE = re.compile(r"\b(?:while|for)\s*\([^)]*\)\s*\{[\s\S]{0,400}?\b(?:completions\.create|messages\.create|responses\.create)")

LLM_METHODS = {
    "create": {"completions", "messages", "responses"},
    "generate_content": None,
}

OUTPUT_CAP_KWARGS = {"max_tokens", "max_completion_tokens", "max_output_tokens"}
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "tests"}


def _is_llm_call(node: ast.Call) -> tuple[bool, str]:
    func = node.func
    if isinstance(func, ast.Attribute):
        attr = func.attr
        if attr == "generate_content":
            return True, "generate_content"
        if attr == "create" and isinstance(func.value, ast.Attribute):
            parent_attr = func.value.attr
            if parent_attr in {"completions", "messages", "responses"}:
                return True, f"{parent_attr}.create"
    return False, ""


def _scan_python_ast(text: str, filepath: str) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    try:
        tree = ast.parse(text, filename=filepath)
    except SyntaxError:
        return issues

    parent_map: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        is_llm, endpoint = _is_llm_call(node)
        if not is_llm:
            continue

        kw_names = {kw.arg for kw in node.keywords if kw.arg}
        # Endpoint-aware output cap check (e.g. Responses API requires max_output_tokens, Chat/Messages uses max_tokens/max_completion_tokens)
        if endpoint == "responses.create":
            has_cap = "max_output_tokens" in kw_names
        else:
            has_cap = bool(kw_names & OUTPUT_CAP_KWARGS)

        if not has_cap:
            issues.append(
                {
                    "rule": "COST-003",
                    "severity": "MEDIUM",
                    "file": filepath,
                    "line": node.lineno,
                    "message": f"LLM call `{endpoint}()` missing explicit output token cap ({'max_output_tokens' if endpoint == 'responses.create' else 'max_tokens / max_completion_tokens'})",
                }
            )

        if "timeout" not in kw_names:
            issues.append(
                {
                    "rule": "COST-004",
                    "severity": "LOW",
                    "file": filepath,
                    "line": node.lineno,
                    "message": f"LLM call `{endpoint}()` has no per-request `timeout` argument",
                }
            )

        # Walk ancestors to detect enclosing while/for loops
        cur: ast.AST | None = parent_map.get(node)
        in_loop = False
        has_break = False
        while cur is not None:
            if isinstance(cur, (ast.While, ast.For, ast.AsyncFor)):
                in_loop = True
                has_break = any(isinstance(sub, ast.Break) for sub in ast.walk(cur))
                break
            cur = parent_map.get(cur)

        if in_loop and not has_break:
            issues.append(
                {
                    "rule": "COST-002",
                    "severity": "HIGH",
                    "file": filepath,
                    "line": node.lineno,
                    "message": f"Unbounded loop around `{endpoint}()` without explicit break guard (runaway API billing risk)",
                }
            )

    return issues


def scan_text(text: str, filepath: str, changed_lines: set[int] | None = None) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for rule_id, sev, msg, pat in KEY_PATTERNS:
        for m in pat.finditer(text):
            line_no = text[: m.start()].count("\n") + 1
            issues.append({"rule": rule_id, "severity": sev, "file": filepath, "line": line_no, "message": msg})

    if filepath.endswith(".py"):
        issues.extend(_scan_python_ast(text, filepath))
    elif filepath.endswith((".ts", ".tsx", ".js")):
        for m in TS_LOOP_RE.finditer(text):
            line_no = text[: m.start()].count("\n") + 1
            issues.append(
                {
                    "rule": "COST-002",
                    "severity": "HIGH",
                    "file": filepath,
                    "line": line_no,
                    "message": "LLM SDK call inside JS/TS loop (runaway API billing risk)",
                }
            )
        for m in TS_CALL_RE.finditer(text):
            args_blob = m.group(1)
            if not any(cap in args_blob for cap in OUTPUT_CAP_KWARGS | {"maxOutputTokens"}):
                line_no = text[: m.start()].count("\n") + 1
                issues.append(
                    {
                        "rule": "COST-003",
                        "severity": "MEDIUM",
                        "file": filepath,
                        "line": line_no,
                        "message": "JS/TS LLM call missing explicit output token cap",
                    }
                )

    if changed_lines is not None:
        issues = [i for i in issues if int(i["line"]) in changed_lines]
    return issues


def scan_path(target: Path) -> list[dict[str, Any]]:
    files = (
        [target]
        if target.is_file()
        else [
            p
            for p in sorted(target.rglob("*"))
            if p.is_file() and p.suffix in {".py", ".ts", ".js", ".tsx"} and not (set(p.parts) & SKIP_DIRS)
        ]
    )
    all_issues: list[dict[str, Any]] = []
    for f in files:
        all_issues.extend(scan_text(f.read_text(encoding="utf-8", errors="ignore"), str(f)))
    return all_issues


def parse_unified_diff(diff_text: str) -> dict[str, set[int]]:
    changed: dict[str, set[int]] = {}
    current_file: str | None = None
    new_line = 0
    for raw in diff_text.splitlines():
        if raw.startswith("+++ b/"):
            current_file = raw[6:].strip()
            changed.setdefault(current_file, set())
        elif raw.startswith("@@ ") and current_file:
            m = re.search(r"\+(\d+)", raw)
            new_line = int(m.group(1)) if m else 1
        elif current_file and not raw.startswith("---"):
            if raw.startswith("+"):
                changed[current_file].add(new_line)
                new_line += 1
            elif not raw.startswith("-"):
                new_line += 1
    return changed


def format_markdown(issues: list[dict[str, Any]]) -> str:
    if not issues:
        return "### ✅ AI PR Cost & Secret Guard: 0 issues found\n"
    lines = [
        f"### ⚠️ AI PR Cost & Secret Guard: {len(issues)} issue(s) found",
        "",
        "| Severity | Rule | Location | Finding |",
        "|---|---|---|---|",
    ]
    for i in issues:
        lines.append(f"| **{i['severity']}** | `{i['rule']}` | `{i['file']}:{i['line']}` | {i['message']} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-merge AST & diff linter for runaway LLM costs and leaked keys.")
    parser.add_argument("path", nargs="?", default=".", help="Directory or file to scan")
    parser.add_argument("--diff", action="store_true", help="Read unified git diff from stdin and scan changed lines")
    parser.add_argument("--markdown", action="store_true", help="Emit Markdown table (also writes to $GITHUB_STEP_SUMMARY)")
    args = parser.parse_args(argv)

    if args.diff:
        diff_map = parse_unified_diff(sys.stdin.read())
        issues: list[dict[str, Any]] = []
        for rel_path, line_set in diff_map.items():
            p = Path(rel_path)
            if p.exists() and p.is_file() and p.suffix in {".py", ".ts", ".js", ".tsx"}:
                issues.extend(scan_text(p.read_text(encoding="utf-8", errors="ignore"), rel_path, line_set))
    else:
        issues = scan_path(Path(args.path))

    if args.markdown:
        md = format_markdown(issues)
        print(md)
        summary_env = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary_env:
            with open(summary_env, "a", encoding="utf-8") as sf:
                sf.write(md)
    else:
        print(json.dumps({"scanned": args.path if not args.diff else "stdin-diff", "issues_found": len(issues), "issues": issues}, indent=2))

    return 1 if any(i["severity"] == "HIGH" for i in issues) else 0


if __name__ == "__main__":
    raise SystemExit(main())
