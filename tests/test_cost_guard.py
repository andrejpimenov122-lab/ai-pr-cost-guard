import unittest
from pathlib import Path
import tempfile

from cost_guard import scan_path


class TestCostGuard(unittest.TestCase):
    def test_detects_key_and_loop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "bad.py"
            fake_key = "sk-proj-" + ("A" * 24)
            sample.write_text(
                f'KEY = "{fake_key}"\nwhile True:\n    client.chat.completions.create(model="gpt-4o")\n',
                encoding="utf-8",
            )
            issues = scan_path(sample)
            rules = {i["rule"] for i in issues}
            self.assertIn("COST-001", rules)
            self.assertIn("COST-002", rules)

    def test_clean_repo_has_zero_issues(self) -> None:
        repo_dir = Path(__file__).resolve().parent.parent
        # Scan cost_guard.py itself
        issues = scan_path(repo_dir / "cost_guard.py")
        self.assertEqual(issues, [])


if __name__ == "__main__":
    unittest.main()
