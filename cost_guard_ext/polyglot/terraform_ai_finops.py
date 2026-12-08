"""Scan Terraform HCL for provisioned AI throughput and unmonitored GPU spend."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterator
from typing import NamedTuple

__all__ = ["scan_terraform_hcl"]

_LEX = re.compile(
    r"(?P<comment>\#[^\n]*|//[^\n]*|/\*[\s\S]*?(?:\*/|$))"
    r"|(?P<heredoc><<-?(?P<marker>[A-Za-z_][\w-]*)[ \t]*\r?\n)"
    r'|(?P<quote>")|(?P<word>[A-Za-z_][\w-]*)|(?P<symbol>\n|\S)'
)
_STRING_PART = re.compile(r'\\[^\n]|\$\$\{|%%\{|[$%]\{|"|\n')
_CLOSE = {"{": "}", "[": "]", "(": ")"}

_PTU_SKUS = {"ProvisionedManaged", "GlobalProvisionedManaged", "DataZoneProvisionedManaged"}
_AWS_GPU = re.compile(r"[gp]\d+[a-z0-9]*\.[a-z0-9]+", re.IGNORECASE)
_AZURE_GPU = re.compile(r"Standard_N(?:C|D|G|V)[A-Za-z0-9_-]+", re.IGNORECASE)
_GOOGLE_GPU = re.compile(r"(?:a[234]|g[24])-[a-z0-9-]+", re.IGNORECASE)
_AWS_COMPUTE = {"aws_instance", "aws_spot_instance_request", "aws_launch_template", "aws_launch_configuration"}
_AZURE_COMPUTE = {
    "azurerm_virtual_machine", "azurerm_linux_virtual_machine", "azurerm_windows_virtual_machine",
    "azurerm_virtual_machine_scale_set", "azurerm_linux_virtual_machine_scale_set",
    "azurerm_windows_virtual_machine_scale_set",
}
_GOOGLE_COMPUTE = {"google_compute_instance", "google_compute_instance_template", "google_compute_region_instance_template"}


class _Token(NamedTuple):
    kind: str
    value: str
    offset: int


class _Member(NamedTuple):
    labels: tuple[str, ...]
    head: int
    start: int
    end: int
    block: bool


def _string_end(source: str, start: int) -> tuple[int, bool]:
    """Skip a quoted template, including quoted strings in interpolations."""
    stack = ['"']
    pos = start + 1
    template = False
    while stack:
        if stack[-1] == '"':
            match = _STRING_PART.search(source, pos)
            if match is None:
                return len(source), False
            part = match[0]
            if part == '\n':
                return match.start(), False
            if part == '"':
                stack.pop()
            elif part in {"${", "%{"}:
                stack.append("}")
                template = True
            elif part.startswith(("\\", "$$", "%%")):
                template = True
        else:
            match = _LEX.search(source, pos)
            if match is None:
                return len(source), False
            if match.lastgroup == "heredoc":
                pos = _heredoc_end(source, match)
                continue
            if match[0] == "}":
                stack.pop()
            elif match[0] in {'"', "{"}:
                stack.append('"' if match[0] == '"' else "}")
        pos = match.end()
    return pos, not template


def _heredoc_end(source: str, header: re.Match[str]) -> int:
    indent = r"[ \t]*" if header[0].startswith("<<-") else ""
    closing = re.compile(r"^" + indent + re.escape(header["marker"]) + r"[ \t]*\r?$", re.MULTILINE)
    match = closing.search(source, header.end())
    return match.end() if match else len(source)


def _tokenize(source: str) -> list[_Token]:
    tokens = []
    pos = 0
    while match := _LEX.search(source, pos):
        start, pos = match.span()
        kind = match.lastgroup
        if kind == "comment":
            newline = source.find("\n", start, pos)
            if newline >= 0:
                tokens.append(_Token("symbol", "\n", newline))
            continue
        if kind == "heredoc":
            pos = _heredoc_end(source, match)
            tokens.append(_Token("opaque", "", start))
        elif kind == "quote":
            pos, literal = _string_end(source, start)
            tokens.append(_Token("literal" if literal else "opaque", source[start + 1:pos - 1] if literal else "", start))
        else:
            tokens.append(_Token(kind or "symbol", match[0], start))
    return tokens


class _Hcl:
    def __init__(self, source: str) -> None:
        self.tokens = _tokenize(source)
        self.pairs: dict[int, int] = {}
        stack: list[int] = []
        for index, (kind, value, _) in enumerate(self.tokens):
            if kind != "symbol":
                continue
            if value in _CLOSE:
                stack.append(index)
            elif stack and value == _CLOSE[self.tokens[stack[-1]].value]:
                self.pairs[stack.pop()] = index

    def members(self, start: int, end: int) -> Iterator[_Member]:
        """Yield only direct attributes and blocks in this body or object."""
        i = start
        while i < end:
            head = i
            token = self.tokens[i]
            if token.kind not in {"word", "literal"}:
                i = self.pairs.get(i, i) + 1
                continue
            labels = [token.value]
            i += 1
            while i < end and self.tokens[i].kind in {"word", "literal"}:
                labels.append(self.tokens[i].value)
                i += 1
            if i == end:
                break
            separator = self.tokens[i]
            if separator.kind == "symbol" and separator.value == "{" and i in self.pairs:
                close = self.pairs[i]
                yield _Member(tuple(labels), head, i + 1, close, True)
                i = close + 1
            elif separator.kind == "symbol" and separator.value in {"=", ":"} and len(labels) == 1:
                value_start = i = i + 1
                while i < end:
                    current = self.tokens[i]
                    if current.kind == "symbol" and current.value in {"\n", ","}:
                        break
                    if (i > value_start and current.kind in {"word", "literal"} and i + 1 < end
                            and self.tokens[i + 1].kind == "symbol" and self.tokens[i + 1].value in {"=", ":"}):
                        break
                    i = self.pairs.get(i, i) + 1
                yield _Member(tuple(labels), head, value_start, i, False)
            elif separator.kind == "symbol" and separator.value in _CLOSE:
                i = self.pairs.get(i, end - 1) + 1

    def blocks(self, parent: _Member, name: str) -> Iterator[_Member]:
        return (m for m in self.members(parent.start, parent.end) if m.block and m.labels == (name,))

    def attribute(self, parent: _Member, name: str) -> tuple[tuple[str, str], ...]:
        for member in self.members(parent.start, parent.end):
            if not member.block and member.labels == (name,):
                return tuple((t.kind, t.value) for t in self.tokens[member.start:member.end]
                             if t[:2] != ("symbol", "\n"))
        return ()

    def literal(self, parent: _Member, name: str) -> str:
        expr = self.attribute(parent, name)
        return expr[0][1] if len(expr) == 1 and expr[0][0] == "literal" else ""

    def objects(self, parent: _Member, name: str) -> Iterator[_Member]:
        yield from self.blocks(parent, name)
        for member in self.members(parent.start, parent.end):
            if (not member.block and member.labels == (name,) and member.start < member.end
                    and self.tokens[member.start][:2] == ("symbol", "{")
                    and self.pairs.get(member.start) == member.end - 1):
                yield member._replace(start=member.start + 1, end=member.end - 1)


def _disabled(hcl: _Hcl, resource: _Member) -> bool:
    return hcl.attribute(resource, "count") == (("symbol", "0"),) or hcl.attribute(resource, "for_each") == (
        ("symbol", "{"), ("symbol", "}"),
    )


def _provisioned(hcl: _Hcl, resource: _Member) -> bool:
    resource_type = resource.labels[1]
    if resource_type == "aws_bedrock_provisioned_model_throughput":
        return True
    if resource_type == "azurerm_cognitive_deployment":
        return any(hcl.literal(sku, field) in _PTU_SKUS
                   for block, field in (("sku", "name"), ("scale", "type"))
                   for sku in hcl.objects(resource, block))
    if resource_type == "azapi_resource":
        arm_type = hcl.literal(resource, "type").partition("@")[0].lower()
        if arm_type == "microsoft.cognitiveservices/accounts/deployments":
            return any(hcl.literal(sku, "name") in _PTU_SKUS for body in hcl.objects(resource, "body")
                       for sku in hcl.objects(body, "sku"))
    return False


def _gpu_provider(hcl: _Hcl, resource: _Member) -> str:
    resource_type = resource.labels[1]
    if resource_type in _AWS_COMPUTE and _AWS_GPU.fullmatch(hcl.literal(resource, "instance_type")):
        return "aws"
    if resource_type in _AZURE_COMPUTE:
        size = hcl.literal(resource, "size") or hcl.literal(resource, "vm_size") or hcl.literal(resource, "sku")
        if not size:
            size = next((hcl.literal(sku, "name") for sku in hcl.objects(resource, "sku")), "")
        if _AZURE_GPU.fullmatch(size):
            return "azurerm"
    if resource_type in _GOOGLE_COMPUTE:
        machine = hcl.literal(resource, "machine_type").rsplit("/", 1)[-1]
        if _GOOGLE_GPU.fullmatch(machine) or any(
            hcl.attribute(accelerator, "count") != (("symbol", "0"),)
            for accelerator in hcl.blocks(resource, "guest_accelerator")
        ):
            return "google"
    return ""


def _configured(hcl: _Hcl, member: _Member, *names: str) -> bool:
    empty = {(), (("symbol", "["), ("symbol", "]")), (("word", "null"),), (("literal", ""),)}
    return any(hcl.attribute(member, name) not in empty for name in names)


def _budget_scope(hcl: _Hcl, resource: _Member) -> str:
    """Return the provider for a recognizable, active billing alert."""
    resource_type = resource.labels[1]
    disabled = (("word", "false"),)
    if resource_type == "aws_budgets_budget" and hcl.literal(resource, "budget_type") == "COST":
        if (not _configured(hcl, resource, "account_id", "billing_view_arn", "cost_filters", "filter_expression")
                and not any(hcl.blocks(resource, "cost_filter"))
                and not any(hcl.blocks(resource, "filter_expression"))):
            if any(_configured(hcl, n, "subscriber_email_addresses", "subscriber_sns_topic_arns")
                   for n in hcl.blocks(resource, "notification")):
                return "aws"
    if resource_type == "aws_cloudwatch_metric_alarm":
        if (hcl.literal(resource, "namespace") == "AWS/Billing"
                and hcl.literal(resource, "metric_name") == "EstimatedCharges"
                and hcl.literal(resource, "comparison_operator").startswith("GreaterThan")
                and hcl.attribute(resource, "actions_enabled") != disabled
                and not any(_configured(hcl, d, "LinkedAccount", "ServiceName")
                            for d in hcl.objects(resource, "dimensions"))
                and _configured(hcl, resource, "alarm_actions")):
            return "aws"
    if resource_type in {"azurerm_consumption_budget_subscription", "azurerm_consumption_budget_resource_group"}:
        if not any(hcl.blocks(resource, "filter")) and any(
            hcl.attribute(n, "enabled") != disabled and _configured(hcl, n, "contact_emails", "contact_roles", "contact_groups")
            for n in hcl.blocks(resource, "notification")
        ):
            return "azurerm"
    if resource_type == "google_billing_budget" and not any(hcl.blocks(resource, "budget_filter")):
        rule = next(hcl.blocks(resource, "all_updates_rule"), None)
        if any(hcl.blocks(resource, "threshold_rules")) and (
            rule is None or hcl.attribute(rule, "disable_default_iam_recipients") != (("word", "true"),)
            or _configured(hcl, rule, "monitoring_notification_channels")
        ):
            return "google"
    return ""


def _resource_group_matches(hcl: _Hcl, gpu: _Member, budget: _Member, groups: list[_Member]) -> bool:
    group_id = hcl.attribute(budget, "resource_group_id")
    group_name = hcl.attribute(gpu, "resource_group_name")
    for group in groups:
        ref = (("word", "azurerm_resource_group"), ("symbol", "."), ("word", group.labels[2]), ("symbol", "."))
        if group_id == ref + (("word", "id"),) and group_name:
            return group_name in (ref + (("word", "name"),), hcl.attribute(group, "name"))
    return False


def scan_terraform_hcl(source: str, filename: str = 'main.tf') -> list[dict]:
    """Return provisioned throughput and GPU budget findings in source order.

    Provisioned capacity is flagged independently of alerts. GPU coverage is
    inferred from recognizable alerts under the same provider configuration in
    this source. Review scopes and any alerts managed elsewhere before acting.
    Variable values, modules, dynamic blocks and deployed infrastructure are
    outside this literal scan.
    """
    if not isinstance(source, str) or not source.strip():
        return []
    hcl = _Hcl(source)
    resources = [m for m in hcl.members(0, len(hcl.tokens)) if m.block and len(m.labels) == 3
                 and m.labels[0] == "resource" and not _disabled(hcl, m)]
    groups = [m for m in resources if m.labels[1] == "azurerm_resource_group"]
    budgets: dict[str, list[_Member]] = {}
    for resource in resources:
        if provider := _budget_scope(hcl, resource):
            budgets.setdefault(provider, []).append(resource)

    newlines = [-1, *(m.start() for m in re.finditer("\n", source))]
    findings = []
    for resource in resources:
        _, resource_type, resource_name = resource.labels
        address = f"{resource_type}.{resource_name}"
        if _provisioned(hcl, resource):
            rule = "A109-PROVISIONED-THROUGHPUT"
            message = f"{address} provisions billable model throughput."
            fix = "Review provisioned capacity and expected spend before applying."
        elif provider := _gpu_provider(hcl, resource):
            provider_config = hcl.attribute(resource, "provider")
            if any(hcl.attribute(budget, "provider") == provider_config and (
                budget.labels[1] != "azurerm_consumption_budget_resource_group"
                or _resource_group_matches(hcl, resource, budget, groups)
            ) for budget in budgets.get(provider, ())):
                continue
            rule = "A109-GPU-NO-BUDGET"
            message = f"{address} configures GPUs without a matching budget alert visible in this file."
            fix = "Configure a billing alert with a spending threshold and notification recipients for this workload."
        else:
            continue
        offset = hcl.tokens[resource.head].offset
        line = bisect_right(newlines, offset)
        findings.append({
            "rule": rule, "severity": "HIGH", "confidence": "high", "file": filename,
            "line": line, "column": offset - newlines[line - 1],
            "end_line": bisect_right(newlines, hcl.tokens[resource.end].offset),
            "message": message, "suggested_fix": fix, "resource_type": resource_type,
            "resource_name": resource_name,
        })
    return findings
