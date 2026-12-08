"""Dependency-free Dockerfile secret & model-weight bloat scanner.

Performs a lexical scan of Dockerfile instructions (including line continuations,
``# escape=`` directives, ``ONBUILD`` prefixes, and exec-form ``RUN`` arrays)
to detect:

- ``COST-001``: AI provider API keys or key variables baked into image layers
  via ``ENV`` or ``ARG`` instructions.
- ``COST-005``: Unpinned or mutable-ref ``huggingface-cli download`` (and
  ``hf download``) steps that pull large model/dataset weights into image layers.

Findings never include raw secret values.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
import shlex

__all__ = ["scan_dockerfile"]

_ESCAPE_DIRECTIVE_RE = re.compile(r"^\s*#\s*escape\s*=\s*([\\`])\s*$", re.IGNORECASE)
_DIRECTIVE_RE = re.compile(r"^\s*#\s*[a-zA-Z]+\s*=")
_INSTRUCTION_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\b(.*)$")

_LITERAL_KEY_RE = re.compile(
    r"(?:"
    r"sk-(?:ant-|proj-|svcacct-)?[A-Za-z0-9_-]{20,}"
    r"|AIza[0-9A-Za-z_-]{35}"
    r"|hf_[A-Za-z0-9]{20,}"
    r"|gsk_[A-Za-z0-9]{20,}"
    r"|r8_[A-Za-z0-9]{20,}"
    r"|pplx-[A-Za-z0-9]{20,}"
    r"|xai-[A-Za-z0-9]{20,}"
    r")"
)

_AI_KEY_VAR_EXACT = frozenset(
    {
        "OPENAI_API_KEY",
        "OPENAI_KEY",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_KEY",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_KEY",
        "CLAUDE_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GOOGLE_AI_API_KEY",
        "VERTEX_API_KEY",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "HUGGINGFACE_TOKEN",
        "HUGGINGFACEHUB_API_TOKEN",
        "COHERE_API_KEY",
        "MISTRAL_API_KEY",
        "GROQ_API_KEY",
        "TOGETHER_API_KEY",
        "REPLICATE_API_TOKEN",
        "PERPLEXITY_API_KEY",
        "PPLX_API_KEY",
        "DEEPSEEK_API_KEY",
        "XAI_API_KEY",
        "FIREWORKS_API_KEY",
        "ANYSCALE_API_KEY",
        "OPENROUTER_API_KEY",
        "BEDROCK_API_KEY",
        "DASHSCOPE_API_KEY",
        "VOYAGE_API_KEY",
        "PINECONE_API_KEY",
        "WEAVIATE_API_KEY",
        "QDRANT_API_KEY",
    }
)

_AI_KEY_VAR_RE = re.compile(
    r"^(?:OPENAI|ANTHROPIC|CLAUDE|GEMINI|GOOGLE_AI|HF|HUGGINGFACE|HUGGING_FACE|"
    r"COHERE|MISTRAL|GROQ|TOGETHER|REPLICATE|PERPLEXITY|PPLX|DEEPSEEK|XAI|"
    r"FIREWORKS|ANYSCALE|OPENROUTER|AZURE_OPENAI|BEDROCK|DASHSCOPE|VOYAGE)"
    r"(?:_[A-Z0-9]+)*_(?:API_KEY|AUTH_TOKEN|ACCESS_TOKEN|SECRET_KEY|KEY|TOKEN)$"
)

_MUTABLE_REFS = frozenset({"main", "master", "latest", "head"})
_LARGE_MODEL_RE = re.compile(
    r"(?:^|[-_/.])(?:\d+(?:\.\d+)?[bBmM]|xl|xxl|large)(?:$|[-_/.])",
    re.IGNORECASE,
)
_FLAGS_WITH_VALUE = frozenset(
    {
        "--revision",
        "--repo-type",
        "--include",
        "--exclude",
        "--cache-dir",
        "--local-dir",
        "--local-dir-use-symlinks",
        "--token",
        "--max-workers",
        "--endpoint",
    }
)


@dataclass(frozen=True)
class _Instruction:
    name: str
    body: str
    line: int
    end_line: int
    column: int


def _detect_escape_char(lines: list[str]) -> str:
    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue
        if not stripped.startswith("#"):
            break
        match = _ESCAPE_DIRECTIVE_RE.match(raw)
        if match:
            return match.group(1)
        if not _DIRECTIVE_RE.match(raw):
            break
    return "\\"


def _parse_instructions(source: str) -> list[_Instruction]:
    lines = source.splitlines()
    escape = _detect_escape_char(lines)
    instructions: list[_Instruction] = []

    i = 0
    n = len(lines)
    while i < n:
        raw = lines[i]
        stripped = raw.lstrip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue

        start_line = i + 1
        column = len(raw) - len(stripped) + 1
        parts: list[str] = []

        line_text = raw
        while True:
            trimmed = line_text.rstrip()
            if trimmed.endswith(escape) and not trimmed.endswith(escape * 2):
                parts.append(trimmed[:-1])
                i += 1
                while i < n:
                    nxt = lines[i]
                    nxt_stripped = nxt.lstrip()
                    if nxt_stripped.startswith("#"):
                        i += 1
                        continue
                    break
                if i >= n:
                    end_line = n
                    break
                line_text = lines[i]
            else:
                parts.append(line_text)
                end_line = i + 1
                i += 1
                break

        joined = " ".join(part.strip() for part in parts if part.strip())
        match = _INSTRUCTION_RE.match(joined)
        if not match:
            continue

        name = match.group(1).upper()
        body = match.group(2).strip()
        if name == "ONBUILD" and body:
            sub_match = _INSTRUCTION_RE.match(body)
            if sub_match:
                name = sub_match.group(1).upper()
                body = sub_match.group(2).strip()

        instructions.append(
            _Instruction(
                name=name,
                body=body,
                line=start_line,
                end_line=end_line,
                column=column,
            )
        )
    return instructions


def _strip_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _parse_kv_assignments(body: str, allow_legacy_space: bool) -> list[tuple[str, str | None]]:
    """Parse ``KEY=VAL ...`` or legacy ``KEY VAL`` Dockerfile assignments."""
    if not body:
        return []

    if allow_legacy_space and "=" not in body.split(None, 1)[0]:
        parts = body.split(None, 1)
        key = parts[0]
        val = _strip_quotes(parts[1].strip()) if len(parts) > 1 else None
        return [(key, val)]

    pairs: list[tuple[str, str | None]] = []
    idx = 0
    length = len(body)
    while idx < length:
        while idx < length and body[idx].isspace():
            idx += 1
        if idx >= length:
            break

        start = idx
        while idx < length and not body[idx].isspace() and body[idx] != "=":
            idx += 1
        key = body[start:idx]
        if not key:
            idx += 1
            continue

        if idx >= length or body[idx] != "=":
            pairs.append((key, None))
            continue

        idx += 1  # skip '='
        if idx < length and body[idx] in {"'", '"'}:
            quote = body[idx]
            idx += 1
            val_chars: list[str] = []
            while idx < length:
                ch = body[idx]
                if ch == "\\" and quote == '"' and idx + 1 < length:
                    val_chars.append(body[idx + 1])
                    idx += 2
                    continue
                if ch == quote:
                    idx += 1
                    break
                val_chars.append(ch)
                idx += 1
            pairs.append((key, "".join(val_chars)))
        else:
            val_start = idx
            while idx < length and not body[idx].isspace():
                idx += 1
            pairs.append((key, body[val_start:idx]))

    return pairs


def _is_ai_key_var(name: str) -> bool:
    upper = name.strip().upper()
    return upper in _AI_KEY_VAR_EXACT or bool(_AI_KEY_VAR_RE.match(upper))


def _check_env_or_arg(inst: _Instruction, filename: str) -> list[dict]:
    findings: list[dict] = []
    assignments = _parse_kv_assignments(inst.body, allow_legacy_space=(inst.name == "ENV"))
    for var_name, value in assignments:
        has_literal_secret = bool(value and _LITERAL_KEY_RE.search(value))
        is_ai_var = _is_ai_key_var(var_name)

        if has_literal_secret:
            findings.append(
                {
                    "rule": "COST-001",
                    "severity": "CRITICAL",
                    "confidence": "high",
                    "file": filename,
                    "line": inst.line,
                    "end_line": inst.end_line,
                    "column": inst.column,
                    "instruction": inst.name,
                    "variable": var_name,
                    "message": (
                        f"Dockerfile {inst.name} '{var_name}' embeds a literal AI provider "
                        "API key into the image layer."
                    ),
                    "suggested_fix": (
                        "Remove the hardcoded key from the Dockerfile and inject it at runtime "
                        "or via BuildKit `--mount=type=secret` during build."
                    ),
                }
            )
        elif is_ai_var:
            if inst.name == "ENV" and (value is None or value == ""):
                continue
            findings.append(
                {
                    "rule": "COST-001",
                    "severity": "HIGH",
                    "confidence": "high",
                    "file": filename,
                    "line": inst.line,
                    "end_line": inst.end_line,
                    "column": inst.column,
                    "instruction": inst.name,
                    "variable": var_name,
                    "message": (
                        f"Dockerfile {inst.name} '{var_name}' exposes an AI API key "
                        "in image build history or layer metadata."
                    ),
                    "suggested_fix": (
                        "Avoid passing AI API keys via ARG/ENV; use BuildKit "
                        "`RUN --mount=type=secret,id=...` for build-time access or runtime env injection."
                    ),
                }
            )
    return findings


def _split_shell_segments(command: str) -> list[list[str]]:
    """Split a shell command string into token lists separated by ``&&``, ``||``, ``;``, or ``|``."""
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|")
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        tokens = command.split()

    segments: list[list[str]] = []
    current: list[str] = []
    for tok in tokens:
        if tok in {"&&", "||", ";", "|"}:
            if current:
                segments.append(current)
                current = []
        else:
            current.append(tok)
    if current:
        segments.append(current)
    return segments


def _extract_run_segments(body: str) -> list[list[str]]:
    if body.startswith("["):
        try:
            parsed = json.loads(body)
        except ValueError:
            parsed = None
        if isinstance(parsed, list) and all(isinstance(item, str) for item in parsed):
            if len(parsed) >= 3 and parsed[0] in {"sh", "/bin/sh", "bash", "/bin/bash"} and parsed[1] in {"-c", "-lc"}:
                return _split_shell_segments(parsed[2])
            return [parsed]
    return _split_shell_segments(body)


def _check_run(inst: _Instruction, filename: str) -> list[dict]:
    findings: list[dict] = []
    for tokens in _extract_run_segments(inst.body):
        dl_idx = None
        for idx in range(len(tokens) - 1):
            cmd = tokens[idx].rsplit("/", 1)[-1]
            if cmd in {"huggingface-cli", "hf"} and tokens[idx + 1] == "download":
                dl_idx = idx + 2
                break
        if dl_idx is None:
            continue

        revision: str | None = None
        repo_type = "model"
        has_filter = False
        repo_id: str | None = None

        j = dl_idx
        while j < len(tokens):
            tok = tokens[j]
            if "=" in tok and tok.startswith("--"):
                flag, val = tok.split("=", 1)
                if flag == "--revision":
                    revision = val
                elif flag == "--repo-type":
                    repo_type = val
                elif flag in {"--include", "--exclude"}:
                    has_filter = True
                j += 1
            elif tok in _FLAGS_WITH_VALUE:
                val = tokens[j + 1] if j + 1 < len(tokens) else ""
                if tok == "--revision":
                    revision = val
                elif tok == "--repo-type":
                    repo_type = val
                elif tok in {"--include", "--exclude"}:
                    has_filter = True
                j += 2
            elif tok.startswith("-"):
                j += 1
            else:
                if repo_id is None:
                    repo_id = tok
                j += 1

        is_missing_rev = revision is None or revision == ""
        is_mutable_rev = bool(revision and revision.lower() in _MUTABLE_REFS)
        if not is_missing_rev and not is_mutable_rev:
            continue

        is_large = (
            repo_type == "dataset"
            or not has_filter
            or bool(repo_id and _LARGE_MODEL_RE.search(repo_id))
        )
        severity = "HIGH" if is_large else "MEDIUM"
        target = repo_id or "<unknown-repo>"
        reason = (
            "is missing a pinned `--revision`"
            if is_missing_rev
            else f"uses mutable `--revision {revision}`"
        )
        findings.append(
            {
                "rule": "COST-005",
                "severity": severity,
                "confidence": "high",
                "file": filename,
                "line": inst.line,
                "end_line": inst.end_line,
                "column": inst.column,
                "instruction": inst.name,
                "repo_id": repo_id,
                "message": (
                    f"Dockerfile RUN `huggingface-cli download {target}` {reason}, "
                    "risking non-reproducible builds and unpinned model-weight bloat in image layers."
                ),
                "suggested_fix": (
                    "Pin `--revision <commit_sha_or_tag>`, filter unnecessary weight formats with "
                    "`--include`/`--exclude`, or mount weights at runtime instead of baking into layers."
                ),
            }
        )
    return findings


def scan_dockerfile(source: str, filename: str = "Dockerfile") -> list[dict]:
    """Scan a Dockerfile for baked-in AI API keys and unpinned HuggingFace weight downloads."""
    if not isinstance(source, str) or not source.strip():
        return []

    findings: list[dict] = []
    for inst in _parse_instructions(source):
        if inst.name in {"ENV", "ARG"}:
            findings.extend(_check_env_or_arg(inst, filename))
        elif inst.name == "RUN":
            findings.extend(_check_run(inst, filename))

    findings.sort(key=lambda item: (item["line"], item["column"], item["rule"]))
    return findings
