from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from cost_guard import (
    PolicyConfig,
    format_markdown_report,
    main,
    scan_diff,
    scan_path,
    scan_path_detailed,
)


class TestCostGuard(unittest.TestCase):
    def test_cost_001_detects_openai_anthropic_gemini_keys_and_redacts(self) -> None:
        openai_key = "sk-proj-" + ("A" * 26)
        anthropic_key = "sk-ant-api03-" + ("B" * 26)
        gemini_key = "AIzaSy" + ("C" * 33)

        with tempfile.TemporaryDirectory() as tmp:
            py_file = Path(tmp) / "secrets.py"
            py_file.write_text(
                f'OPENAI_KEY = "{openai_key}"\n'
                f'ANTHROPIC_KEY = "{anthropic_key}"\n',
                encoding="utf-8",
            )
            env_file = Path(tmp) / ".env"
            env_file.write_text(f"GEMINI_API_KEY={gemini_key}\n", encoding="utf-8")

            res = scan_path_detailed(Path(tmp))
            secret_issues = [i for i in res.issues if i["rule"] == "COST-001"]
            self.assertEqual(len(secret_issues), 3)
            self.assertTrue(all(i["severity"] == "HIGH" for i in secret_issues))

            serialized_json = json.dumps(res.issues)
            md_text = format_markdown_report(res, "tmp", ("HIGH",))
            for raw_secret in (openai_key, anthropic_key, gemini_key):
                self.assertNotIn(raw_secret, serialized_json)
                self.assertNotIn(raw_secret, md_text)
            self.assertIn("sk-proj-***REDACTED***", serialized_json)
            self.assertIn("sk-ant-***REDACTED***", serialized_json)
            self.assertIn("AIzaSy***REDACTED***", serialized_json)

    def test_cost_001_notebook_stdout_leak_and_code_cell_ast(self) -> None:
        leaked = "sk-proj-" + ("Z" * 28)
        notebook = {
            "cells": [
                {
                    "cell_type": "code",
                    "source": [
                        "%matplotlib inline\n",
                        "client.chat.completions.create(model='gpt-4o')\n",
                    ],
                    "outputs": [
                        {
                            "output_type": "stream",
                            "name": "stdout",
                            "text": [f"Loaded key: {leaked}\n"],
                        }
                    ],
                }
            ],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        with tempfile.TemporaryDirectory() as tmp:
            nb_path = Path(tmp) / "experiment.ipynb"
            nb_path.write_text(json.dumps(notebook), encoding="utf-8")
            issues = scan_path(nb_path)
            rules = {i["rule"] for i in issues}
            self.assertIn("COST-001", rules)
            self.assertIn("COST-003", rules)
            self.assertNotIn(leaked, json.dumps(issues))

    def test_cost_002_python_unbounded_while_and_for_loops(self) -> None:
        code = '''
import time
from tenacity import retry, wait_exponential
from openai import OpenAI

client = OpenAI(timeout=20.0)

def infinite_retry_with_cap():
    while True:
        resp = client.chat.completions.create(model="gpt-4o", max_completion_tokens=256)
        if resp.choices[0].finish_reason == "stop":
            break
        time.sleep(1)

def unbounded_for_fanout(prompts):
    for p in prompts:
        client.messages.create(model="claude-3-5-sonnet", max_tokens=256, messages=[{"role": "user", "content": p}])

@retry(wait=wait_exponential())
def unbounded_decorator():
    return client.responses.create(model="gpt-4.1", input="hello", max_output_tokens=128)
'''
        with tempfile.TemporaryDirectory() as tmp:
            fpath = Path(tmp) / "loops.py"
            fpath.write_text(code, encoding="utf-8")
            issues = scan_path(fpath)
            cost002 = [i for i in issues if i["rule"] == "COST-002"]
            self.assertEqual(len(cost002), 3)
            self.assertTrue(all(i["severity"] == "HIGH" for i in cost002))

    def test_cost_002_python_bounded_loops_and_decorators_not_flagged(self) -> None:
        code = '''
import time
from tenacity import retry, stop_after_attempt
from openai import OpenAI

client = OpenAI(timeout=30.0)

def bounded_range():
    for attempt in range(3):
        client.chat.completions.create(model="gpt-4o-mini", max_completion_tokens=200)

def bounded_slice(items):
    for item in items[:5]:
        client.chat.completions.create(model="gpt-4o-mini", max_completion_tokens=200)

def bounded_while_counter():
    attempts = 0
    while attempts < 3:
        attempts += 1
        client.chat.completions.create(model="gpt-4o-mini", max_completion_tokens=200)

def bounded_while_break_and_deadline(max_attempts: int):
    attempts = 0
    while True:
        attempts += 1
        if attempts >= max_attempts:
            break
        client.chat.completions.create(model="gpt-4o-mini", max_completion_tokens=200)

    deadline = time.monotonic() + 10.0
    while True:
        if time.monotonic() > deadline:
            break
        client.chat.completions.create(model="gpt-4o-mini", max_completion_tokens=200)

@retry(stop=stop_after_attempt(3))
def bounded_tenacity():
    return client.responses.create(model="gpt-4.1-mini", input="ok", max_output_tokens=100)

def unrelated_while():
    # while True: client.chat.completions.create(model="gpt-4o")
    x = 0
    while True:
        x += 1
        if x > 2:
            break
'''
        with tempfile.TemporaryDirectory() as tmp:
            fpath = Path(tmp) / "safe_loops.py"
            fpath.write_text(code, encoding="utf-8")
            issues = scan_path(fpath)
            self.assertEqual(issues, [])

    def test_cost_003_endpoint_aware_caps_and_mismatch(self) -> None:
        code = '''
from openai import OpenAI
from anthropic import Anthropic
from google import genai

oai = OpenAI(timeout=15.0)
ant = Anthropic(timeout=15.0)
gem = genai.Client(http_options={"timeout": 15000})

# 1. Wrong cap field on OpenAI Responses API (max_tokens instead of max_output_tokens)
oai.responses.create(model="gpt-4.1", input="hi", max_tokens=256)

# 2. Missing cap on Anthropic Messages API
ant.messages.create(model="claude-3-5-sonnet", messages=[])

# 3. Missing cap on Gemini generate_content
gem.models.generate_content(model="gemini-2.5-flash", contents="hello")

# 4. Valid Gemini generate_content cap (should NOT flag)
gem.models.generate_content(
    model="gemini-2.5-flash",
    contents="hello",
    config={"max_output_tokens": 512},
)

# 5. Policy-exceeding cap and explicit None cap
oai.chat.completions.create(model="gpt-4o", messages=[], max_completion_tokens=50000)
oai.chat.completions.create(model="gpt-4o", messages=[], max_completion_tokens=None)
'''
        with tempfile.TemporaryDirectory() as tmp:
            fpath = Path(tmp) / "caps.py"
            fpath.write_text(code, encoding="utf-8")
            issues = scan_path(fpath)
            c003 = [i for i in issues if i["rule"] == "COST-003"]
            self.assertEqual(len(c003), 5)
            # Check endpoint-specific guidance for Responses API mismatch
            self.assertTrue(
                any("max_output_tokens" in i["suggested_fix"] and "max_tokens" in i["message"] for i in c003)
            )
            # Check Anthropic message accurately describes validation requirement
            self.assertTrue(
                any("validation" in i["message"] for i in c003)
            )

    def test_cost_004_client_timeout_inheritance_aliases_and_async(self) -> None:
        code = '''
from openai import AsyncOpenAI, OpenAI

safe_client = AsyncOpenAI(timeout=30.0)
alias_client = safe_client
unsafe_client = OpenAI()

async def run_safe():
    await alias_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[],
        max_completion_tokens=128,
    )
    unsafe_client.with_options(timeout=10.0).chat.completions.create(
        model="gpt-4o-mini",
        messages=[],
        max_completion_tokens=128,
    )

def run_unsafe(external_client):
    unsafe_client.chat.completions.create(model="gpt-4o-mini", messages=[], max_completion_tokens=128)
    external_client.chat.completions.create(model="gpt-4o-mini", messages=[], max_completion_tokens=128)
'''
        with tempfile.TemporaryDirectory() as tmp:
            fpath = Path(tmp) / "timeouts.py"
            fpath.write_text(code, encoding="utf-8")
            issues = scan_path(fpath)
            c004 = [i for i in issues if i["rule"] == "COST-004"]
            self.assertEqual(len(c004), 2)
            self.assertTrue(all(i["severity"] == "LOW" for i in c004))
            confidences = {i["confidence"] for i in c004}
            self.assertEqual(confidences, {"high", "unresolved"})

    def test_dynamic_kwargs_uncertainty_vs_resolved_dict(self) -> None:
        code = '''
from openai import OpenAI

client = OpenAI(timeout=20.0)
STATIC_OPTS = {"model": "gpt-4o-mini", "max_completion_tokens": 256}

def resolved_call():
    return client.chat.completions.create(messages=[], **STATIC_OPTS)

def dynamic_call(user_kwargs):
    return client.chat.completions.create(messages=[], **user_kwargs)
'''
        with tempfile.TemporaryDirectory() as tmp:
            fpath = Path(tmp) / "dyn.py"
            fpath.write_text(code, encoding="utf-8")
            issues = scan_path(fpath)
            self.assertEqual(len(issues), 1)
            self.assertEqual(issues[0]["rule"], "COST-003")
            self.assertEqual(issues[0]["confidence"], "unresolved")

    def test_js_ts_scanning_all_rules_and_comment_masking(self) -> None:
        ant_key = "sk-ant-api03-" + ("D" * 25)
        bad_ts = f'''
import OpenAI from "openai";
const SECRET = "{ant_key}";
const client = new OpenAI();

export async function runBatch(prompts: string[]) {{
  for (const p of prompts) {{
    await client.chat.completions.create({{
      model: "gpt-4o",
      messages: [{{ role: "user", content: p }}],
    }});
  }}
}}
'''
        good_ts = '''
import OpenAI from "openai";
const client = new OpenAI({ timeout: 25_000 });

// Commented example must not trigger:
// while (true) { await client.chat.completions.create({ model: "gpt-4o" }); }

export async function safeCall() {
  for (let attempt = 0; attempt < 3; attempt++) {
    await client.chat.completions.create({
      model: "gpt-4o-mini",
      messages: [{ role: "user", content: "hello" }],
      max_completion_tokens: 300,
    });
  }
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "bad.ts"
            good_path = Path(tmp) / "good.ts"
            bad_path.write_text(bad_ts, encoding="utf-8")
            good_path.write_text(good_ts, encoding="utf-8")

            bad_issues = scan_path(bad_path)
            self.assertEqual(
                {i["rule"] for i in bad_issues},
                {"COST-001", "COST-002", "COST-003", "COST-004"},
            )
            self.assertEqual(scan_path(good_path), [])

    def test_diff_mode_added_risk_deleted_cap_and_unchanged_ignored(self) -> None:
        working_tree_py = '''from openai import OpenAI

client = OpenAI(timeout=30.0)

def legacy_untouched():
    return client.chat.completions.create(model="gpt-4o", messages=[])

def cap_was_deleted():
    return client.responses.create(
        model="gpt-4.1",
        input="summarize",
    )

def newly_added_loop():
    while True:
        client.chat.completions.create(model="gpt-4o-mini", messages=[], max_completion_tokens=100)
'''
        patch = '''diff --git a/service.py b/service.py
index 1111111..2222222 100644
--- a/service.py
+++ b/service.py
@@ -10,3 +10,2 @@ def cap_was_deleted():
         model="gpt-4.1",
         input="summarize",
-        max_output_tokens=300,
     )
@@ -13,0 +14,4 @@ def cap_was_deleted():
+def newly_added_loop():
+    while True:
+        client.chat.completions.create(model="gpt-4o-mini", messages=[], max_completion_tokens=100)
'''
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "service.py").write_text(working_tree_py, encoding="utf-8")

            res = scan_diff(patch, repo_root=root)
            rules_and_lines = {(i["rule"], i["line"]) for i in res.issues}
            # Deleted cap on responses.create (line 9) MUST be caught:
            self.assertIn(("COST-003", 9), rules_and_lines)
            # Newly added unbounded while loop (call on line 16) MUST be caught:
            self.assertIn(("COST-002", 16), rules_and_lines)
            # Unchanged legacy call on line 6 MUST NOT be flagged:
            self.assertFalse(any(i["line"] == 6 for i in res.issues))

    def test_diff_mode_incomplete_context_reported_when_source_missing(self) -> None:
        gem_key = "AIzaSy" + ("Q" * 33)
        patch = f'''diff --git a/missing_pkg/agent.py b/missing_pkg/agent.py
index 1111111..2222222 100644
--- a/missing_pkg/agent.py
+++ b/missing_pkg/agent.py
@@ -10,0 +11,2 @@
+API_KEY = "{gem_key}"
+client.chat.completions.create(model="gpt-4o")
'''
        with tempfile.TemporaryDirectory() as tmp:
            res = scan_diff(patch, repo_root=Path(tmp))
            rules = {i["rule"] for i in res.issues}
            self.assertIn("COST-001", rules)
            self.assertIn("COST-000", rules)
            ctx_issue = next(i for i in res.issues if i["rule"] == "COST-000")
            self.assertEqual(ctx_issue["confidence"], "incomplete_context")

    def test_git_diff_staged_pre_commit_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(["git", "init"], cwd=tmp, check=True, capture_output=True)
            subprocess.run(
                ["git", "config", "user.email", "test@example.com"],
                cwd=tmp,
                check=True,
                capture_output=True,
            )
            subprocess.run(
                ["git", "config", "user.name", "Test"],
                cwd=tmp,
                check=True,
                capture_output=True,
            )

            app_py = repo / "app.py"
            app_py.write_text(
                'from openai import OpenAI\n'
                'client = OpenAI(timeout=30.0)\n'
                'def existing_uncapped():\n'
                '    return client.chat.completions.create(model="gpt-4o", messages=[])\n',
                encoding="utf-8",
            )
            subprocess.run(["git", "add", "app.py"], cwd=tmp, check=True, capture_output=True)
            subprocess.run(
                ["git", "commit", "-m", "initial"],
                cwd=tmp,
                check=True,
                capture_output=True,
            )

            # Stage a new unbounded retry loop in app.py
            app_py.write_text(
                'from openai import OpenAI\n'
                'client = OpenAI(timeout=30.0)\n'
                'def existing_uncapped():\n'
                '    return client.chat.completions.create(model="gpt-4o", messages=[])\n'
                '\n'
                'def staged_runaway():\n'
                '    while True:\n'
                '        client.chat.completions.create(model="gpt-4o-mini", messages=[], max_completion_tokens=100)\n',
                encoding="utf-8",
            )
            subprocess.run(["git", "add", "app.py"], cwd=tmp, check=True, capture_output=True)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exit_code = main(["--git-diff", tmp])

            self.assertEqual(exit_code, 1)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["issues_found"], 1)
            self.assertEqual(payload["issues"][0]["rule"], "COST-002")
            self.assertEqual(payload["issues"][0]["line"], 8)

    def test_markdown_output_and_github_step_summary(self) -> None:
        fake_key = "sk-proj-" + ("M" * 24)
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "bad.py"
            summary_file = Path(tmp) / "step_summary.md"
            sample.write_text(
                f'KEY = "{fake_key}"\n'
                'while True:\n'
                '    client.chat.completions.create(model="gpt-4o")\n',
                encoding="utf-8",
            )

            buf = io.StringIO()
            with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary_file)}):
                with contextlib.redirect_stdout(buf):
                    rc = main(["--markdown", str(sample)])

            self.assertEqual(rc, 1)
            stdout_md = buf.getvalue()
            self.assertIn("AI PR Cost Guard Summary", stdout_md)
            self.assertIn("COST-001", stdout_md)
            self.assertIn("COST-002", stdout_md)
            self.assertIn("Static Per-Call Output Ceiling", stdout_md)
            self.assertNotIn(fake_key, stdout_md)
            self.assertTrue(summary_file.is_file())
            self.assertEqual(summary_file.read_text(encoding="utf-8"), stdout_md)

    def test_policy_config_and_inline_suppressions_require_reason(self) -> None:
        code = '''from openai import OpenAI
client = OpenAI(timeout=20.0)

# Suppressed WITH explicit reason:
client.chat.completions.create(model="gpt-4o-mini", messages=[])  # cost-guard: ignore COST-003 -- short classification output

# Missing reason -> must NOT suppress:
client.chat.completions.create(model="gpt-4o-mini", messages=[])  # cost-guard: ignore COST-003
'''
        with tempfile.TemporaryDirectory() as tmp:
            fpath = Path(tmp) / "sup.py"
            fpath.write_text(code, encoding="utf-8")
            res = scan_path_detailed(fpath, policy=PolicyConfig())
            self.assertEqual(res.suppressed_count, 1)
            self.assertEqual(len(res.issues), 1)
            self.assertEqual(res.issues[0]["line"], 8)
            self.assertIn("requires '-- <reason>'", res.issues[0]["message"])

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_default = main([str(fpath)])
                rc_strict = main(["--fail-on", "HIGH,MEDIUM", str(fpath)])
            self.assertEqual(rc_default, 0)
            self.assertEqual(rc_strict, 1)

    def test_multiplicative_sdk_retries_flagged(self) -> None:
        code = '''from openai import OpenAI
client = OpenAI(timeout=20.0, max_retries=5)

def amplified():
    for attempt in range(4):
        client.chat.completions.create(model="gpt-4o-mini", messages=[], max_completion_tokens=128)
'''
        with tempfile.TemporaryDirectory() as tmp:
            fpath = Path(tmp) / "amp.py"
            fpath.write_text(code, encoding="utf-8")
            issues = scan_path(fpath)
            self.assertEqual(len(issues), 1)
            self.assertEqual(issues[0]["rule"], "COST-002")
            self.assertIn("Multiplicative retry amplification", issues[0]["message"])

    def test_clean_repo_has_zero_issues(self) -> None:
        repo_dir = Path(__file__).resolve().parent.parent
        issues = scan_path(repo_dir)
        self.assertEqual(issues, [])


if __name__ == "__main__":
    unittest.main()
