#!/usr/bin/env python3
"""Scans source code for expensive LLM anti-patterns and leaked AI API keys."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

RULES = [
    ("COST-001", "HIGH", "Hardcoded OpenAI/Anthropic API key detected", re.compile(r"sk-(?:ant-|proj-)?[A-Za-z0-9\-_]{20,}")),
    ("COST-002", "MEDIUM", "LLM API call inside `while True` loop (runaway billing risk)", re.compile(r"while\s+True:[\s\S]{0,240}\.(?:chat\.completions\.create|messages\.create)")),
    ("COST-003", "LOW", "Frontier expensive model hardcoded without env override", re.compile(r'model\s*=\s*["\'](?:gpt-4-32k|claude-3-opus-20240229)["\']')),
]

SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist"}


def scan_path(target: Path) -> list[dict[str, object]]:
    files = [target] if target.is_file() else [
        p for p in target.rglob("*")
        if p.is_file() and p.suffix in {".py", ".ts", ".js", ".tsx"} and not (set(p.parts) & SKIP_DIRS)
    ]
    issues: list[dict[str, object]] = []
    for f in files:
        text = f.read_text(encoding="utf-8", errors="ignore")
        for rule_id, sev, msg, pat in RULES:
            for m in pat.finditer(text):
                line_no = text[: m.start()].count("\n") + 1
                issues.append({"rule": rule_id, "severity": sev, "file": str(f), "line": line_no, "message": msg})
    return issues


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    root = Path(argv[0]) if argv else Path(".")
    issues = scan_path(root)
    print(json.dumps({"scanned_root": str(root), "issues_found": len(issues), "issues": issues}, indent=2))
    has_high = any(i["severity"] == "HIGH" for i in issues)
    return 1 if has_high else 0


if __name__ == "__main__":
    raise SystemExit(main())
