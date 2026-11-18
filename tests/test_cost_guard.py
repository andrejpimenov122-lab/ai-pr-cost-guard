import tempfile
import unittest
from pathlib import Path

from cost_guard import format_markdown, parse_unified_diff, scan_path, scan_text


class TestCostGuardV2(unittest.TestCase):
    def test_detects_key_and_unbounded_ast_loop_and_missing_cap(self) -> None:
        fake_key = "sk-proj-" + ("A" * 24)
        code = (
            f'KEY = "{fake_key}"\n'
            "while True:\n"
            '    client.chat.completions.create(model="gpt-4o")\n'
        )
        issues = scan_text(code, "bad.py")
        rules = {i["rule"] for i in issues}
        self.assertIn("COST-001", rules)
        self.assertIn("COST-002", rules)
        self.assertIn("COST-003", rules)
        self.assertIn("COST-004", rules)

    def test_responses_api_requires_max_output_tokens(self) -> None:
        wrong_cap = 'client.responses.create(model="gpt-4.1", max_tokens=100, timeout=10)\n'
        right_cap = 'client.responses.create(model="gpt-4.1", max_output_tokens=100, timeout=10)\n'
        self.assertIn("COST-003", {i["rule"] for i in scan_text(wrong_cap, "r1.py")})
        self.assertNotIn("COST-003", {i["rule"] for i in scan_text(right_cap, "r2.py")})

    def test_loop_with_break_is_not_flagged_unbounded(self) -> None:
        safe_loop = (
            "for attempt in range(3):\n"
            '    res = client.messages.create(model="claude-3-7-sonnet", max_tokens=256, timeout=15)\n'
            "    if res:\n"
            "        break\n"
        )
        self.assertEqual(scan_text(safe_loop, "safe.py"), [])

    def test_typescript_loop_and_cap_detection(self) -> None:
        ts_code = 'while (retrying) { await openai.chat.completions.create({ model: "gpt-4o" }); }\n'
        rules = {i["rule"] for i in scan_text(ts_code, "agent.ts")}
        self.assertIn("COST-002", rules)
        self.assertIn("COST-003", rules)

    def test_unified_diff_parser_and_markdown(self) -> None:
        diff = "--- a/app.py\n+++ b/app.py\n@@ -10,0 +11,2 @@\n+x = 1\n+y = 2\n"
        parsed = parse_unified_diff(diff)
        self.assertEqual(parsed["app.py"], {11, 12})
        self.assertIn("0 issues", format_markdown([]))

    def test_self_scan_clean(self) -> None:
        repo_dir = Path(__file__).resolve().parent.parent
        self.assertEqual(scan_path(repo_dir / "cost_guard.py"), [])


if __name__ == "__main__":
    unittest.main()
