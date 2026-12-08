"""Stdlib-only Kubernetes GPU Manifest Quota Guard.

Scans single- and multi-document Kubernetes YAML (and JSON) manifests for
cost-explosion hazards without requiring PyYAML or external dependencies:

- K8S-GPU-001: ``nvidia.com/gpu`` (and other GPU extended-resource) pods or
  containers missing ``resources.limits`` or specifying an invalid GPU limit.
- K8S-GPU-002: ``Job`` / ``CronJob`` workloads missing a positive
  ``activeDeadlineSeconds`` bound.
- K8S-GPU-003: Replica / parallelism / HPA ``maxReplicas`` explosions,
  especially when multiplied by per-pod GPU allocations.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

__all__ = [
    "DEFAULT_MAX_GPU_REPLICAS",
    "DEFAULT_MAX_TOTAL_GPUS",
    "DEFAULT_MAX_REPLICAS",
    "DEFAULT_MAX_HPA_REPLICAS",
    "scan_k8s_yaml",
]

DEFAULT_MAX_GPU_REPLICAS = 8
DEFAULT_MAX_TOTAL_GPUS = 16
DEFAULT_MAX_REPLICAS = 50
DEFAULT_MAX_HPA_REPLICAS = 20

_GPU_RESOURCE_EXACT = frozenset(
    {
        "nvidia.com/gpu",
        "amd.com/gpu",
        "habana.ai/gaudi",
        "gpu.intel.com/i915",
        "gpu.intel.com/xe",
    }
)
_GPU_RESOURCE_PREFIXES = ("nvidia.com/mig-", "nvidia.com/gpu")
_REPLICA_WORKLOAD_KINDS = frozenset(
    {"Deployment", "StatefulSet", "ReplicaSet", "ReplicationController"}
)
_POD_TEMPLATE_KINDS = _REPLICA_WORKLOAD_KINDS | {"DaemonSet"}
_BLOCK_SCALAR_RE = re.compile(r"^[|>](?:[+-]\d*|\d+[+-]?)?$")
_INT_RE = re.compile(r"^[+-]?(?:0|[1-9]\d*)$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+[eE][+-]?\d+|\d+\.\d*[eE][+-]?\d+)$")


class _YamlMap(dict):
    """Dictionary preserving 1-based source line numbers for the map and its keys."""

    def __init__(self, line: int = 1) -> None:
        super().__init__()
        self.line: int = line
        self.key_lines: dict[str, int] = {}

    def set_key(self, key: str, value: Any, line: int) -> None:
        self[key] = value
        self.key_lines[key] = line

    def line_of(self, key: str, default: int | None = None) -> int:
        if key in self.key_lines:
            return self.key_lines[key]
        return self.line if default is None else default


class _YamlList(list):
    """List preserving 1-based source line numbers for the sequence and items."""

    def __init__(self, line: int = 1) -> None:
        super().__init__()
        self.line: int = line
        self.item_lines: list[int] = []

    def append_item(self, value: Any, line: int) -> None:
        self.append(value)
        self.item_lines.append(line)


# ---------------------------------------------------------------------------
# Minimal stdlib-only YAML 1.2 subset parser with 1-based line tracking
# ---------------------------------------------------------------------------


def _strip_inline_comment(text: str) -> str:
    """Remove a trailing YAML ``# comment`` outside single or double quotes."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if in_double:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            continue
        if in_single:
            if ch == "'":
                in_single = False
            continue
        if ch == '"':
            in_double = True
        elif ch == "'":
            in_single = True
        elif ch == "#" and (idx == 0 or text[idx - 1] in (" ", "\t")):
            return text[:idx].rstrip()
    return text.rstrip()


def _unquote(text: str) -> str:
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        inner = text[1:-1]
        return (
            inner.replace('\\"', '"')
            .replace("\\\\", "\\")
            .replace("\\n", "\n")
            .replace("\\t", "\t")
        )
    if len(text) >= 2 and text[0] == "'" and text[-1] == "'":
        return text[1:-1].replace("''", "'")
    return text


def _parse_scalar(raw: str) -> Any:
    text = raw.strip()
    if not text:
        return None
    if len(text) >= 2 and (
        (text[0] == '"' and text[-1] == '"') or (text[0] == "'" and text[-1] == "'")
    ):
        return _unquote(text)
    lower = text.lower()
    if lower in {"null", "~"}:
        return None
    if lower == "true":
        return True
    if lower == "false":
        return False
    if _INT_RE.match(text):
        try:
            return int(text)
        except ValueError:
            return text
    if _FLOAT_RE.match(text):
        try:
            val = float(text)
            if math.isfinite(val):
                return val
        except ValueError:
            pass
    return text


def _find_mapping_colon(text: str) -> int:
    """Return index of the key/value ``:`` separator outside quotes/flow brackets."""
    in_single = False
    in_double = False
    escaped = False
    depth = 0
    length = len(text)
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if in_double:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            continue
        if in_single:
            if ch == "'":
                in_single = False
            continue
        if ch == '"':
            in_double = True
        elif ch == "'":
            in_single = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]" and depth > 0:
            depth -= 1
        elif ch == ":" and depth == 0:
            if idx + 1 == length or text[idx + 1] in (" ", "\t"):
                return idx
    return -1


def _flow_balanced(text: str) -> bool:
    """Return True if all ``{`` and ``[`` brackets outside quotes are balanced."""
    in_single = False
    in_double = False
    escaped = False
    depth = 0
    for ch in text:
        if escaped:
            escaped = False
            continue
        if in_double:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            continue
        if in_single:
            if ch == "'":
                in_single = False
            continue
        if ch == '"':
            in_double = True
        elif ch == "'":
            in_single = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
    return depth <= 0


class _FlowParser:
    """Recursive-descent parser for YAML flow mappings ``{...}`` and lists ``[...]``."""

    def __init__(self, text: str, line: int) -> None:
        self.text = text
        self.line = line
        self.pos = 0
        self.length = len(text)

    def _skip_ws(self) -> None:
        while self.pos < self.length and self.text[self.pos] in " \t\r\n":
            self.pos += 1

    def parse(self) -> Any:
        self._skip_ws()
        if self.pos >= self.length:
            return None
        ch = self.text[self.pos]
        if ch == "{":
            return self._parse_map()
        if ch == "[":
            return self._parse_list()
        return self._parse_atom(stop_chars=set())

    def _parse_map(self) -> _YamlMap:
        result = _YamlMap(self.line)
        self.pos += 1  # consume '{'
        while True:
            self._skip_ws()
            if self.pos >= self.length:
                break
            if self.text[self.pos] == "}":
                self.pos += 1
                break
            key_raw = self._parse_atom(stop_chars={":", ",", "}"})
            key = str(key_raw) if key_raw is not None else ""
            self._skip_ws()
            if self.pos < self.length and self.text[self.pos] == ":":
                self.pos += 1
                self._skip_ws()
                if self.pos < self.length and self.text[self.pos] in ",}":
                    val: Any = None
                else:
                    val = self._parse_value(stop_chars={",", "}"})
            else:
                val = None
            if key:
                result.set_key(key, val, self.line)
            self._skip_ws()
            if self.pos < self.length and self.text[self.pos] == ",":
                self.pos += 1
                continue
            if self.pos < self.length and self.text[self.pos] == "}":
                self.pos += 1
                break
        return result

    def _parse_list(self) -> _YamlList:
        result = _YamlList(self.line)
        self.pos += 1  # consume '['
        while True:
            self._skip_ws()
            if self.pos >= self.length:
                break
            if self.text[self.pos] == "]":
                self.pos += 1
                break
            val = self._parse_value(stop_chars={",", "]"})
            result.append_item(val, self.line)
            self._skip_ws()
            if self.pos < self.length and self.text[self.pos] == ",":
                self.pos += 1
                continue
            if self.pos < self.length and self.text[self.pos] == "]":
                self.pos += 1
                break
        return result

    def _parse_value(self, stop_chars: set[str]) -> Any:
        self._skip_ws()
        if self.pos >= self.length:
            return None
        ch = self.text[self.pos]
        if ch == "{":
            return self._parse_map()
        if ch == "[":
            return self._parse_list()
        return self._parse_atom(stop_chars=stop_chars)

    def _parse_atom(self, stop_chars: set[str]) -> Any:
        self._skip_ws()
        if self.pos >= self.length:
            return None
        ch = self.text[self.pos]
        if ch in ('"', "'"):
            quote = ch
            start = self.pos
            self.pos += 1
            escaped = False
            while self.pos < self.length:
                cur = self.text[self.pos]
                if quote == '"':
                    if escaped:
                        escaped = False
                    elif cur == "\\":
                        escaped = True
                    elif cur == '"':
                        self.pos += 1
                        return _unquote(self.text[start : self.pos])
                else:
                    if cur == "'":
                        if self.pos + 1 < self.length and self.text[self.pos + 1] == "'":
                            self.pos += 2
                            continue
                        self.pos += 1
                        return _unquote(self.text[start : self.pos])
                self.pos += 1
            return _unquote(self.text[start : self.pos])

        start = self.pos
        while self.pos < self.length:
            cur = self.text[self.pos]
            if cur in stop_chars:
                if cur == ":" and self.pos + 1 < self.length and self.text[self.pos + 1] not in " \t\r\n,}]":
                    self.pos += 1
                    continue
                break
            self.pos += 1
        return _parse_scalar(self.text[start : self.pos])


def _wrap_json(obj: Any, line: int) -> Any:
    if isinstance(obj, dict):
        m = _YamlMap(line)
        for k, v in obj.items():
            m.set_key(str(k), _wrap_json(v, line), line)
        return m
    if isinstance(obj, list):
        seq = _YamlList(line)
        for item in obj:
            seq.append_item(_wrap_json(item, line), line)
        return seq
    return obj


class _YamlParser:
    """Line-oriented YAML block parser with line-number retention."""

    def __init__(self, lines: list[tuple[int, str]]) -> None:
        self.lines = lines
        self.idx = 0
        self.total = len(lines)

    def _peek_nonempty(self) -> tuple[int, int, str] | None:
        """Return ``(indent, lineno, stripped_text)`` for next meaningful line."""
        while self.idx < self.total:
            lineno, raw = self.lines[self.idx]
            cleaned = _strip_inline_comment(raw.replace("\t", "  "))
            if not cleaned.strip():
                self.idx += 1
                continue
            indent = len(cleaned) - len(cleaned.lstrip(" "))
            return indent, lineno, cleaned.lstrip(" ")
        return None

    def _consume_block_scalar(self, parent_indent: int) -> str:
        chunks: list[str] = []
        block_indent: int | None = None
        while self.idx < self.total:
            _lineno, raw = self.lines[self.idx]
            expanded = raw.replace("\t", "  ")
            if not expanded.strip():
                chunks.append("")
                self.idx += 1
                continue
            indent = len(expanded) - len(expanded.lstrip(" "))
            if indent <= parent_indent:
                break
            if block_indent is None:
                block_indent = indent
            chunks.append(expanded[min(block_indent, indent) :])
            self.idx += 1
        return "\n".join(chunks).rstrip("\n")

    def _consume_flow_value(self, initial: str, lineno: int) -> Any:
        parts = [initial]
        while not _flow_balanced(" ".join(parts)) and self.idx < self.total:
            _ln, raw = self.lines[self.idx]
            self.idx += 1
            cleaned = _strip_inline_comment(raw.replace("\t", "  ")).strip()
            if cleaned:
                parts.append(cleaned)
        return _FlowParser(" ".join(parts), lineno).parse()

    def parse_document(self) -> Any:
        nxt = self._peek_nonempty()
        if nxt is None:
            return None
        indent, lineno, text = nxt
        if text.startswith("{") or text.startswith("["):
            self.idx += 1
            return self._consume_flow_value(text, lineno)
        if text == "-" or text.startswith("- "):
            return self._parse_sequence(indent)
        if _find_mapping_colon(text) != -1:
            return self._parse_mapping(indent)
        self.idx += 1
        return _parse_scalar(text)

    def _parse_value_after_colon(self, val_str: str, parent_indent: int, lineno: int) -> Any:
        if val_str:
            if _BLOCK_SCALAR_RE.match(val_str):
                return self._consume_block_scalar(parent_indent)
            if val_str[0] in "{[":
                return self._consume_flow_value(val_str, lineno)
            return _parse_scalar(val_str)

        nxt = self._peek_nonempty()
        if nxt is None:
            return None
        next_indent, next_lineno, next_text = nxt
        if next_indent > parent_indent:
            if next_text == "-" or next_text.startswith("- "):
                return self._parse_sequence(next_indent)
            if next_text[0] in "{[":
                self.idx += 1
                return self._consume_flow_value(next_text, next_lineno)
            if _find_mapping_colon(next_text) != -1:
                return self._parse_mapping(next_indent)
            self.idx += 1
            return _parse_scalar(next_text)
        # YAML allows a block sequence at the same indentation as its mapping key.
        if next_indent == parent_indent and (next_text == "-" or next_text.startswith("- ")):
            return self._parse_sequence(next_indent)
        return None

    def _parse_mapping(self, base_indent: int, initial_map: _YamlMap | None = None) -> _YamlMap:
        result = initial_map if initial_map is not None else _YamlMap(1)
        has_line = initial_map is not None
        while True:
            nxt = self._peek_nonempty()
            if nxt is None:
                break
            indent, lineno, text = nxt
            if indent < base_indent:
                break
            if indent > base_indent:
                # Unexpected extra indentation; skip defensively so we never loop.
                self.idx += 1
                continue
            if text == "-" or text.startswith("- "):
                break
            colon = _find_mapping_colon(text)
            if colon == -1:
                break
            if not has_line:
                result.line = lineno
                has_line = True
            key_raw = text[:colon].strip()
            key = str(_parse_scalar(key_raw)) if key_raw else ""
            val_str = text[colon + 1 :].strip()
            self.idx += 1
            val = self._parse_value_after_colon(val_str, base_indent, lineno)
            if key:
                result.set_key(key, val, lineno)
        return result

    def _parse_sequence(self, base_indent: int) -> _YamlList:
        result = _YamlList(1)
        has_line = False
        while True:
            nxt = self._peek_nonempty()
            if nxt is None:
                break
            indent, lineno, text = nxt
            if indent < base_indent:
                break
            if indent > base_indent:
                self.idx += 1
                continue
            if not (text == "-" or text.startswith("- ")):
                break
            if not has_line:
                result.line = lineno
                has_line = True

            self.idx += 1
            if text == "-":
                item = self._parse_value_after_colon("", base_indent, lineno)
                result.append_item(item, lineno)
                continue

            # Compute exact column of the content after "- "
            after_dash = text[1:]
            spaces = len(after_dash) - len(after_dash.lstrip(" "))
            rest = after_dash.lstrip(" ")
            item_indent = base_indent + 1 + spaces

            if not rest:
                item = self._parse_value_after_colon("", base_indent, lineno)
                result.append_item(item, lineno)
            elif rest[0] in "{[":
                item = self._consume_flow_value(rest, lineno)
                result.append_item(item, lineno)
            elif _BLOCK_SCALAR_RE.match(rest):
                item = self._consume_block_scalar(base_indent)
                result.append_item(item, lineno)
            else:
                colon = _find_mapping_colon(rest)
                if colon != -1:
                    item_map = _YamlMap(lineno)
                    key_raw = rest[:colon].strip()
                    key = str(_parse_scalar(key_raw)) if key_raw else ""
                    val_str = rest[colon + 1 :].strip()
                    val = self._parse_value_after_colon(val_str, item_indent, lineno)
                    if key:
                        item_map.set_key(key, val, lineno)
                    self._parse_mapping(item_indent, initial_map=item_map)
                    result.append_item(item_map, lineno)
                else:
                    result.append_item(_parse_scalar(rest), lineno)
        return result


def _split_yaml_documents(source: str) -> list[list[tuple[int, str]]]:
    """Split a multi-document YAML stream into lists of ``(1-based lineno, line)``."""
    docs: list[list[tuple[int, str]]] = []
    current: list[tuple[int, str]] = []
    in_block_scalar = False
    block_parent_indent = -1

    for lineno, raw_line in enumerate(source.splitlines(), start=1):
        expanded = raw_line.replace("\t", "  ")
        stripped = expanded.strip()
        indent = len(expanded) - len(expanded.lstrip(" "))

        if in_block_scalar:
            if stripped and indent <= block_parent_indent:
                in_block_scalar = False
            else:
                current.append((lineno, raw_line))
                continue

        if re.match(r"^---(?:\s|$)", stripped):
            if current:
                docs.append(current)
                current = []
            continue
        if re.match(r"^\.\.\.(?:\s|$)", stripped):
            if current:
                docs.append(current)
                current = []
            continue

        cleaned = _strip_inline_comment(expanded)
        colon = _find_mapping_colon(cleaned.lstrip(" "))
        if colon != -1:
            after = cleaned.lstrip(" ")[colon + 1 :].strip()
            if _BLOCK_SCALAR_RE.match(after):
                in_block_scalar = True
                block_parent_indent = indent

        current.append((lineno, raw_line))

    if current:
        docs.append(current)
    return docs


def _parse_yaml_documents(source: str) -> list[Any]:
    """Parse YAML or JSON manifest text into Python structures with line numbers."""
    stripped = source.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            loaded = json.loads(source)
            return [_wrap_json(loaded, 1)]
        except json.JSONDecodeError:
            pass

    parsed_docs: list[Any] = []
    for doc_lines in _split_yaml_documents(source):
        doc = _YamlParser(doc_lines).parse_document()
        if doc is not None:
            parsed_docs.append(doc)
    return parsed_docs


# ---------------------------------------------------------------------------
# Kubernetes manifest inspection helpers
# ---------------------------------------------------------------------------


def _line_of(obj: Any, key: str | None = None, default: int = 1) -> int:
    if isinstance(obj, _YamlMap):
        if key is not None:
            return obj.line_of(key, default=obj.line)
        return obj.line
    if isinstance(obj, _YamlList):
        return obj.line
    return default


def _is_gpu_resource_key(key: str) -> bool:
    low = key.strip().lower()
    if low in _GPU_RESOURCE_EXACT:
        return True
    return any(low.startswith(prefix) for prefix in _GPU_RESOURCE_PREFIXES)


def _parse_positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, float):
        if math.isfinite(value) and value > 0 and value.is_integer():
            return int(value)
        return None
    if isinstance(value, str):
        text = value.strip()
        if _INT_RE.match(text):
            n = int(text)
            return n if n > 0 else None
    return None


def _parse_int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if _INT_RE.match(text):
            return int(text)
    return None


def _parse_gpu_quantity(value: Any) -> float | None:
    """Parse a positive GPU resource quantity (int, numeric string, or float)."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) and value > 0 else None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            num = float(text)
            return num if math.isfinite(num) and num > 0 else None
        except ValueError:
            return None
    return None


def _pod_spec_targets_gpu_nodes(pod_spec: dict[str, Any]) -> bool:
    """Return True if nodeSelector or tolerations explicitly target GPU nodes."""
    node_selector = pod_spec.get("nodeSelector")
    if isinstance(node_selector, dict):
        for k, v in node_selector.items():
            joined = f"{k}={v}".lower()
            if "nvidia.com/gpu" in joined or "gpu.present" in joined:
                return True

    tolerations = pod_spec.get("tolerations")
    if isinstance(tolerations, list):
        for tol in tolerations:
            if isinstance(tol, dict):
                key = str(tol.get("key", "")).lower()
                if "nvidia.com/gpu" in key or "amd.com/gpu" in key:
                    return True
    return False


def _extract_pod_spec(doc: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Return ``(pod_spec, job_spec)`` for a Kubernetes workload document."""
    kind = str(doc.get("kind") or "")
    spec = doc.get("spec")
    if not isinstance(spec, dict):
        return None, None

    if kind == "Pod":
        return spec, None

    if kind == "Job":
        template = spec.get("template")
        pod_spec = template.get("spec") if isinstance(template, dict) else None
        return (pod_spec if isinstance(pod_spec, dict) else None), spec

    if kind == "CronJob":
        job_tpl = spec.get("jobTemplate")
        job_spec = job_tpl.get("spec") if isinstance(job_tpl, dict) else None
        if isinstance(job_spec, dict):
            template = job_spec.get("template")
            pod_spec = template.get("spec") if isinstance(template, dict) else None
            return (pod_spec if isinstance(pod_spec, dict) else None), job_spec
        return None, None

    if kind in _POD_TEMPLATE_KINDS or isinstance(spec.get("template"), dict):
        template = spec.get("template")
        pod_spec = template.get("spec") if isinstance(template, dict) else None
        return (pod_spec if isinstance(pod_spec, dict) else None), None

    return None, None


def _analyze_pod_gpus(pod_spec: dict[str, Any] | None) -> tuple[bool, float]:
    """Return ``(uses_gpu, total_gpus_per_pod)`` across all containers."""
    if not isinstance(pod_spec, dict):
        return False, 0.0

    uses_gpu = _pod_spec_targets_gpu_nodes(pod_spec)
    total_gpus = 0.0

    for section in ("containers", "initContainers", "ephemeralContainers"):
        containers = pod_spec.get(section)
        if not isinstance(containers, list):
            continue
        for container in containers:
            if not isinstance(container, dict):
                continue
            resources = container.get("resources")
            if not isinstance(resources, dict):
                continue
            limits = resources.get("limits")
            requests = resources.get("requests")
            container_gpu = 0.0

            if isinstance(limits, dict):
                for k, v in limits.items():
                    if _is_gpu_resource_key(str(k)):
                        uses_gpu = True
                        qty = _parse_gpu_quantity(v)
                        if qty is not None:
                            container_gpu = max(container_gpu, qty)

            if isinstance(requests, dict):
                for k, v in requests.items():
                    if _is_gpu_resource_key(str(k)):
                        uses_gpu = True
                        qty = _parse_gpu_quantity(v)
                        if qty is not None and container_gpu == 0.0:
                            container_gpu = qty

            for k, v in resources.items():
                if _is_gpu_resource_key(str(k)):
                    uses_gpu = True
                    qty = _parse_gpu_quantity(v)
                    if qty is not None and container_gpu == 0.0:
                        container_gpu = qty

            if section == "containers":
                total_gpus += container_gpu

    return uses_gpu, total_gpus


def _flatten_manifests(docs: list[Any]) -> list[dict[str, Any]]:
    """Expand ``kind: List`` / ``*List`` wrapper objects into individual resources."""
    resources: list[dict[str, Any]] = []
    for doc in docs:
        if not isinstance(doc, dict):
            continue
        kind = str(doc.get("kind") or "")
        items = doc.get("items")
        if kind.endswith("List") and isinstance(items, list):
            for item in items:
                if isinstance(item, dict):
                    resources.append(item)
        else:
            resources.append(doc)
    return resources


def _make_finding(
    *,
    rule: str,
    severity: str,
    filename: str,
    line: int,
    kind: str,
    resource: str,
    message: str,
    suggested_fix: str,
    container: str | None = None,
    confidence: str = "high",
) -> dict[str, Any]:
    return {
        "rule": rule,
        "severity": severity,
        "confidence": confidence,
        "file": filename,
        "line": max(1, int(line)),
        "kind": kind,
        "resource": resource,
        "container": container,
        "message": message,
        "suggested_fix": suggested_fix,
    }


def _check_gpu_limits(
    *,
    pod_spec: dict[str, Any],
    kind: str,
    resource_name: str,
    filename: str,
    doc_line: int,
    findings: list[dict[str, Any]],
) -> None:
    targets_gpu_nodes = _pod_spec_targets_gpu_nodes(pod_spec)

    for section in ("containers", "initContainers", "ephemeralContainers"):
        containers = pod_spec.get(section)
        if not isinstance(containers, list):
            continue
        for idx, container in enumerate(containers):
            if not isinstance(container, dict):
                continue
            cname = str(container.get("name") or f"{section}[{idx}]")
            cline = _line_of(container, "resources", default=_line_of(container, default=doc_line))
            resources = container.get("resources")

            if not isinstance(resources, dict):
                if targets_gpu_nodes and section == "containers":
                    findings.append(
                        _make_finding(
                            rule="K8S-GPU-001",
                            severity="HIGH",
                            filename=filename,
                            line=cline,
                            kind=kind,
                            resource=resource_name,
                            container=cname,
                            message=(
                                f"{kind} '{resource_name}' container '{cname}' schedules on GPU "
                                "nodes (nvidia.com/gpu) but is missing resources.limits."
                            ),
                            suggested_fix=(
                                "Add resources.limits with an explicit positive nvidia.com/gpu "
                                "quota (and memory/cpu bounds)."
                            ),
                        )
                    )
                continue

            limits = resources.get("limits")
            requests = resources.get("requests")

            req_gpu_keys = [
                str(k)
                for k in (requests.keys() if isinstance(requests, dict) else ())
                if _is_gpu_resource_key(str(k))
            ]
            lim_gpu_keys = [
                str(k)
                for k in (limits.keys() if isinstance(limits, dict) else ())
                if _is_gpu_resource_key(str(k))
            ]
            misplaced_gpu_keys = [
                str(k) for k in resources.keys() if _is_gpu_resource_key(str(k))
            ]

            has_valid_limits_dict = isinstance(limits, dict) and len(limits) > 0

            # Case 1: Container requests nvidia.com/gpu (or misplaced GPU key) without limits.
            if req_gpu_keys or misplaced_gpu_keys:
                gpu_keys = req_gpu_keys or misplaced_gpu_keys
                primary_key = gpu_keys[0]
                if not has_valid_limits_dict:
                    req_line = (
                        _line_of(requests, primary_key, default=cline)
                        if isinstance(requests, dict) and req_gpu_keys
                        else _line_of(resources, primary_key, default=cline)
                    )
                    findings.append(
                        _make_finding(
                            rule="K8S-GPU-001",
                            severity="HIGH",
                            filename=filename,
                            line=req_line,
                            kind=kind,
                            resource=resource_name,
                            container=cname,
                            message=(
                                f"{kind} '{resource_name}' container '{cname}' references "
                                f"'{primary_key}' but is missing resources.limits."
                            ),
                            suggested_fix=(
                                f"Set resources.limits['{primary_key}'] to a positive integer "
                                "matching your GPU quota."
                            ),
                        )
                    )
                    continue

                # limits exists, but verify each requested GPU key is bounded in limits.
                missing_in_limits = [k for k in gpu_keys if k not in limits]
                if missing_in_limits:
                    miss_key = missing_in_limits[0]
                    findings.append(
                        _make_finding(
                            rule="K8S-GPU-001",
                            severity="HIGH",
                            filename=filename,
                            line=_line_of(limits, default=cline),
                            kind=kind,
                            resource=resource_name,
                            container=cname,
                            message=(
                                f"{kind} '{resource_name}' container '{cname}' requests "
                                f"'{miss_key}' without a matching resources.limits entry."
                            ),
                            suggested_fix=(
                                f"Add '{miss_key}' with a positive integer value under "
                                "resources.limits."
                            ),
                        )
                    )
                    continue

            # Case 2: GPU key is present in limits, but value is zero/negative/null/invalid.
            if isinstance(limits, dict) and lim_gpu_keys:
                for gk in lim_gpu_keys:
                    if _parse_gpu_quantity(limits.get(gk)) is None:
                        findings.append(
                            _make_finding(
                                rule="K8S-GPU-001",
                                severity="HIGH",
                                filename=filename,
                                line=_line_of(limits, gk, default=cline),
                                kind=kind,
                                resource=resource_name,
                                container=cname,
                                message=(
                                    f"{kind} '{resource_name}' container '{cname}' has a "
                                    f"non-positive or invalid resources.limits['{gk}'] value "
                                    f"({limits.get(gk)!r})."
                                ),
                                suggested_fix=(
                                    f"Set resources.limits['{gk}'] to a positive integer GPU count."
                                ),
                            )
                        )
                continue

            # Case 3: Pod targets GPU nodes via nodeSelector/tolerations, container has no limits.
            if targets_gpu_nodes and section == "containers" and not has_valid_limits_dict:
                findings.append(
                    _make_finding(
                        rule="K8S-GPU-001",
                        severity="HIGH",
                        filename=filename,
                        line=cline,
                        kind=kind,
                        resource=resource_name,
                        container=cname,
                        message=(
                            f"{kind} '{resource_name}' container '{cname}' runs on a GPU-targeted "
                            "pod but is missing resources.limits."
                        ),
                        suggested_fix=(
                            "Define resources.limits including an explicit nvidia.com/gpu limit."
                        ),
                    )
                )


def _check_job_deadline(
    *,
    kind: str,
    resource_name: str,
    job_spec: dict[str, Any] | None,
    uses_gpu: bool,
    filename: str,
    doc_line: int,
    findings: list[dict[str, Any]],
) -> None:
    if kind not in {"Job", "CronJob"}:
        return

    severity = "HIGH" if uses_gpu else "MEDIUM"
    if not isinstance(job_spec, dict):
        findings.append(
            _make_finding(
                rule="K8S-GPU-002",
                severity=severity,
                filename=filename,
                line=doc_line,
                kind=kind,
                resource=resource_name,
                message=(
                    f"{kind} '{resource_name}' is missing spec.activeDeadlineSeconds; "
                    "stalled pods can accrue unbounded compute charges."
                ),
                suggested_fix=(
                    "Set spec.activeDeadlineSeconds (or spec.jobTemplate.spec.activeDeadlineSeconds "
                    "for CronJob) to a positive timeout in seconds."
                ),
            )
        )
        return

    deadline = job_spec.get("activeDeadlineSeconds")
    if _parse_positive_int(deadline) is None:
        line = _line_of(job_spec, "activeDeadlineSeconds", default=_line_of(job_spec, default=doc_line))
        if deadline is None:
            detail = "is missing activeDeadlineSeconds"
        else:
            detail = f"has non-positive or invalid activeDeadlineSeconds ({deadline!r})"
        gpu_note = " on a GPU workload" if uses_gpu else ""
        findings.append(
            _make_finding(
                rule="K8S-GPU-002",
                severity=severity,
                filename=filename,
                line=line,
                kind=kind,
                resource=resource_name,
                message=(
                    f"{kind} '{resource_name}' {detail}{gpu_note}, risking runaway execution costs."
                ),
                suggested_fix=(
                    "Set activeDeadlineSeconds to a positive integer bound (e.g., 3600 or 14400)."
                ),
            )
        )


def _check_replica_explosion(
    *,
    doc: dict[str, Any],
    kind: str,
    resource_name: str,
    job_spec: dict[str, Any] | None,
    uses_gpu: bool,
    gpus_per_pod: float,
    gpu_targets: dict[tuple[str, str], float],
    filename: str,
    doc_line: int,
    max_gpu_replicas: int,
    max_total_gpus: int,
    max_replicas: int,
    max_hpa_replicas: int,
    findings: list[dict[str, Any]],
) -> None:
    spec = doc.get("spec")
    if not isinstance(spec, dict):
        return

    # 1. Deployment / StatefulSet / ReplicaSet / ReplicationController
    if kind in _REPLICA_WORKLOAD_KINDS:
        replicas = _parse_int_or_none(spec.get("replicas"))
        if replicas is not None and replicas > 0:
            line = _line_of(spec, "replicas", default=doc_line)
            if uses_gpu:
                effective_gpus = gpus_per_pod if gpus_per_pod > 0 else 1.0
                total_gpus = replicas * effective_gpus
                if replicas > max_gpu_replicas or total_gpus > max_total_gpus:
                    severity = "CRITICAL" if (total_gpus > max_total_gpus * 2 or replicas > max_gpu_replicas * 2) else "HIGH"
                    findings.append(
                        _make_finding(
                            rule="K8S-GPU-003",
                            severity=severity,
                            filename=filename,
                            line=line,
                            kind=kind,
                            resource=resource_name,
                            message=(
                                f"{kind} '{resource_name}' requests {replicas} GPU replicas "
                                f"(~{total_gpus:g} total GPUs), exceeding safe GPU quota bounds "
                                f"(max_gpu_replicas={max_gpu_replicas}, max_total_gpus={max_total_gpus})."
                            ),
                            suggested_fix=(
                                f"Reduce spec.replicas to <= {max_gpu_replicas} and total GPUs to "
                                f"<= {max_total_gpus}, or guard scaling with a bounded HPA and ResourceQuota."
                            ),
                        )
                    )
            elif replicas > max_replicas:
                severity = "CRITICAL" if replicas > max_replicas * 4 else "HIGH"
                findings.append(
                    _make_finding(
                        rule="K8S-GPU-003",
                        severity=severity,
                        filename=filename,
                        line=line,
                        kind=kind,
                        resource=resource_name,
                        message=(
                            f"{kind} '{resource_name}' sets spec.replicas={replicas}, "
                            f"exceeding the replica explosion threshold ({max_replicas})."
                        ),
                        suggested_fix=(
                            f"Lower spec.replicas to <= {max_replicas} or confirm cluster quota "
                            "and autoscaling limits."
                        ),
                    )
                )

    # 2. Job / CronJob parallelism explosion
    if kind in {"Job", "CronJob"} and isinstance(job_spec, dict):
        parallelism = _parse_int_or_none(job_spec.get("parallelism"))
        if parallelism is not None and parallelism > 0:
            line = _line_of(job_spec, "parallelism", default=doc_line)
            if uses_gpu:
                effective_gpus = gpus_per_pod if gpus_per_pod > 0 else 1.0
                total_gpus = parallelism * effective_gpus
                if parallelism > max_gpu_replicas or total_gpus > max_total_gpus:
                    severity = "CRITICAL" if total_gpus > max_total_gpus * 2 else "HIGH"
                    findings.append(
                        _make_finding(
                            rule="K8S-GPU-003",
                            severity=severity,
                            filename=filename,
                            line=line,
                            kind=kind,
                            resource=resource_name,
                            message=(
                                f"{kind} '{resource_name}' sets parallelism={parallelism} "
                                f"(~{total_gpus:g} concurrent GPUs), causing a GPU replica explosion."
                            ),
                            suggested_fix=(
                                f"Cap parallelism to <= {max_gpu_replicas} and concurrent GPUs "
                                f"to <= {max_total_gpus}."
                            ),
                        )
                    )
            elif parallelism > max_replicas:
                findings.append(
                    _make_finding(
                        rule="K8S-GPU-003",
                        severity="HIGH",
                        filename=filename,
                        line=line,
                        kind=kind,
                        resource=resource_name,
                        message=(
                            f"{kind} '{resource_name}' sets parallelism={parallelism}, "
                            f"exceeding the safe parallelism threshold ({max_replicas})."
                        ),
                        suggested_fix=f"Lower spec.parallelism to <= {max_replicas}.",
                    )
                )

    # 3. HorizontalPodAutoscaler maxReplicas explosion
    if kind == "HorizontalPodAutoscaler":
        max_rep = _parse_int_or_none(spec.get("maxReplicas"))
        line = _line_of(spec, "maxReplicas", default=_line_of(spec, default=doc_line))
        scale_ref = spec.get("scaleTargetRef")
        target_key: tuple[str, str] | None = None
        if isinstance(scale_ref, dict):
            t_kind = str(scale_ref.get("kind") or "")
            t_name = str(scale_ref.get("name") or "")
            if t_kind and t_name:
                target_key = (t_kind, t_name)

        if max_rep is None or max_rep <= 0:
            findings.append(
                _make_finding(
                    rule="K8S-GPU-003",
                    severity="HIGH",
                    filename=filename,
                    line=line,
                    kind=kind,
                    resource=resource_name,
                    message=(
                        f"HorizontalPodAutoscaler '{resource_name}' is missing a valid positive "
                        "spec.maxReplicas cap."
                    ),
                    suggested_fix=(
                        f"Set spec.maxReplicas to a bounded positive integer (<= {max_hpa_replicas})."
                    ),
                )
            )
        elif target_key is not None and target_key in gpu_targets:
            target_gpus = gpu_targets[target_key]
            effective_gpus = target_gpus if target_gpus > 0 else 1.0
            total_gpus = max_rep * effective_gpus
            if max_rep > max_gpu_replicas or total_gpus > max_total_gpus:
                severity = "CRITICAL" if total_gpus > max_total_gpus * 2 else "HIGH"
                findings.append(
                    _make_finding(
                        rule="K8S-GPU-003",
                        severity=severity,
                        filename=filename,
                        line=line,
                        kind=kind,
                        resource=resource_name,
                        message=(
                            f"HorizontalPodAutoscaler '{resource_name}' allows maxReplicas={max_rep} "
                            f"on GPU target {target_key[0]}/{target_key[1]} (~{total_gpus:g} max GPUs), "
                            "creating a GPU replica explosion risk."
                        ),
                        suggested_fix=(
                            f"Reduce spec.maxReplicas so peak GPUs stay <= {max_total_gpus} "
                            f"and replicas stay <= {max_gpu_replicas}."
                        ),
                    )
                )
        elif max_rep > max_hpa_replicas:
            severity = "CRITICAL" if max_rep > max_hpa_replicas * 5 else "HIGH"
            findings.append(
                _make_finding(
                    rule="K8S-GPU-003",
                    severity=severity,
                    filename=filename,
                    line=line,
                    kind=kind,
                    resource=resource_name,
                    message=(
                        f"HorizontalPodAutoscaler '{resource_name}' sets spec.maxReplicas={max_rep}, "
                        f"exceeding the autoscaling replica explosion threshold ({max_hpa_replicas})."
                    ),
                    suggested_fix=(
                        f"Cap spec.maxReplicas to <= {max_hpa_replicas} or pair with a namespace ResourceQuota."
                    ),
                )
            )


def scan_k8s_yaml(
    source: str,
    filename: str = "deploy.yaml",
    *,
    max_gpu_replicas: int = DEFAULT_MAX_GPU_REPLICAS,
    max_total_gpus: int = DEFAULT_MAX_TOTAL_GPUS,
    max_replicas: int = DEFAULT_MAX_REPLICAS,
    max_hpa_replicas: int = DEFAULT_MAX_HPA_REPLICAS,
) -> list[dict]:
    """Scan Kubernetes YAML/JSON manifest source for GPU quota and cost hazards.

    Checks performed:
    - ``K8S-GPU-001``: ``nvidia.com/gpu`` pods/containers missing ``resources.limits``
      (or specifying an invalid/non-positive GPU limit).
    - ``K8S-GPU-002``: ``Job`` and ``CronJob`` resources missing a positive
      ``activeDeadlineSeconds`` bound.
    - ``K8S-GPU-003``: Replica, Job parallelism, or HPA ``maxReplicas`` explosions.

    Returns a list of finding dicts sorted by ``(line, rule, resource)``.
    """
    if not isinstance(source, str) or not source.strip():
        return []

    raw_docs = _parse_yaml_documents(source)
    manifests = _flatten_manifests(raw_docs)
    if not manifests:
        return []

    # First pass: index GPU workloads so HPAs in the same manifest stream can cross-reference them.
    gpu_targets: dict[tuple[str, str], float] = {}
    parsed_meta: list[tuple[dict[str, Any], str, str, int, dict[str, Any] | None, dict[str, Any] | None, bool, float]] = []

    for doc in manifests:
        kind = str(doc.get("kind") or "").strip()
        if not kind:
            continue
        metadata = doc.get("metadata")
        resource_name = (
            str(metadata.get("name")).strip()
            if isinstance(metadata, dict) and metadata.get("name")
            else "<unnamed>"
        )
        doc_line = _line_of(doc, "kind", default=_line_of(doc, default=1))
        pod_spec, job_spec = _extract_pod_spec(doc)
        uses_gpu, gpus_per_pod = _analyze_pod_gpus(pod_spec)
        if uses_gpu and resource_name != "<unnamed>":
            gpu_targets[(kind, resource_name)] = gpus_per_pod
        parsed_meta.append(
            (doc, kind, resource_name, doc_line, pod_spec, job_spec, uses_gpu, gpus_per_pod)
        )

    findings: list[dict[str, Any]] = []
    for doc, kind, resource_name, doc_line, pod_spec, job_spec, uses_gpu, gpus_per_pod in parsed_meta:
        if pod_spec is not None:
            _check_gpu_limits(
                pod_spec=pod_spec,
                kind=kind,
                resource_name=resource_name,
                filename=filename,
                doc_line=doc_line,
                findings=findings,
            )

        _check_job_deadline(
            kind=kind,
            resource_name=resource_name,
            job_spec=job_spec,
            uses_gpu=uses_gpu,
            filename=filename,
            doc_line=doc_line,
            findings=findings,
        )

        _check_replica_explosion(
            doc=doc,
            kind=kind,
            resource_name=resource_name,
            job_spec=job_spec,
            uses_gpu=uses_gpu,
            gpus_per_pod=gpus_per_pod,
            gpu_targets=gpu_targets,
            filename=filename,
            doc_line=doc_line,
            max_gpu_replicas=max_gpu_replicas,
            max_total_gpus=max_total_gpus,
            max_replicas=max_replicas,
            max_hpa_replicas=max_hpa_replicas,
            findings=findings,
        )

    findings.sort(key=lambda f: (f["line"], f["rule"], f["resource"], f["container"] or ""))
    return findings
