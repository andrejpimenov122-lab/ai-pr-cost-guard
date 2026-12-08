"""Route source files to the dependency-free polyglot FinOps scanners."""

from collections.abc import Callable
from pathlib import PurePosixPath

from .agent_framework_guard import scan_agent_framework_code
from .csharp_scanner import scan_csharp_source
from .dockerfile_model_guard import scan_dockerfile
from .github_actions_ai_guard import scan_github_workflow
from .go_scanner import scan_go_source
from .java_scanner import scan_java_source
from .k8s_gpu_manifest_guard import scan_k8s_yaml
from .kotlin_scanner import scan_kotlin_source
from .php_scanner import scan_php_source
from .prompt_template_linter import lint_prompt_templates
from .ruby_scanner import scan_ruby_source
from .rust_scanner import scan_rust_source
from .sql_pgvector_guard import scan_sql_pgvector
from .swift_scanner import scan_swift_source
from .terraform_ai_finops import scan_terraform_hcl

__all__ = ["scan_any_file"]

_SCANNERS: dict[str, tuple[Callable[[str, str], list[dict]], ...]] = {
    ".go": (scan_go_source,),
    ".rs": (scan_rust_source,),
    ".java": (scan_java_source,),
    ".cs": (scan_csharp_source,),
    ".rb": (scan_ruby_source,),
    ".php": (scan_php_source,),
    ".kt": (scan_kotlin_source,),
    ".swift": (scan_swift_source,),
    ".tf": (scan_terraform_hcl,),
    ".yaml": (scan_k8s_yaml, scan_github_workflow),
    ".yml": (scan_k8s_yaml, scan_github_workflow),
    ".sql": (scan_sql_pgvector,),
    ".py": (scan_agent_framework_code, lint_prompt_templates),
}


def scan_any_file(path: str, content: str) -> list[dict]:
    """Scan in-memory content, preserving the original path in findings.

    Extensions and the Dockerfile basename are matched case-insensitively;
    both POSIX and Windows path separators are accepted. YAML runs both the
    Kubernetes and GitHub Actions checks, and Python runs both the agent and
    prompt-template checks. Unsupported files return an empty list. Findings
    are combined in source order without rewriting or suppressing them.
    """
    filename = PurePosixPath(path.replace("\\", "/"))
    scanners = (
        (scan_dockerfile,)
        if filename.name.lower() == "dockerfile"
        else _SCANNERS.get(filename.suffix.lower(), ())
    )
    findings = [finding for scanner in scanners for finding in scanner(content, path)]
    return sorted(
        findings,
        key=lambda finding: (
            finding.get("line", 0),
            finding.get("column", 0),
            finding.get("rule", ""),
        ),
    )
