"""Offline tests for the Terraform, Kubernetes, Actions, and Dockerfile scanners."""

from textwrap import dedent

import pytest

from cost_guard_ext.polyglot.dockerfile_model_guard import scan_dockerfile
from cost_guard_ext.polyglot.github_actions_ai_guard import scan_github_workflow
from cost_guard_ext.polyglot.k8s_gpu_manifest_guard import scan_k8s_yaml
from cost_guard_ext.polyglot.terraform_ai_finops import scan_terraform_hcl


def test_terraform_reports_provisioned_throughput_in_source_order():
    source = dedent("""\
        # Provisioned capacity is billable across both providers.
        resource "aws_bedrock_provisioned_model_throughput" "inference" {
          model_units = 1
        }
        resource "azurerm_cognitive_deployment" "inference" {
          sku { name = "GlobalProvisionedManaged" }
        }
        resource "azurerm_cognitive_deployment" "on_demand" {
          sku { name = "GlobalStandard" }
        }
        """)

    findings = scan_terraform_hcl(source, filename="inference.tf")

    assert [(f["resource_type"], f["line"], f["end_line"]) for f in findings] == [
        ("aws_bedrock_provisioned_model_throughput", 2, 4),
        ("azurerm_cognitive_deployment", 5, 7),
    ]
    assert all(f["rule"] == "A109-PROVISIONED-THROUGHPUT" for f in findings)
    assert all(f["severity"] == "HIGH" and f["file"] == "inference.tf" for f in findings)


def test_terraform_budget_covers_only_matching_provider_configuration():
    source = dedent("""\
        resource "aws_instance" "covered" {
          provider = aws.training
          instance_type = "g5.xlarge"
        }
        resource "aws_instance" "uncovered" {
          instance_type = "g5.xlarge"
        }
        resource "aws_budgets_budget" "training" {
          provider = aws.training
          budget_type = "COST"
          notification { subscriber_email_addresses = ["billing@example.invalid"] }
        }
        """)

    finding, = scan_terraform_hcl(source)

    assert finding["rule"] == "A109-GPU-NO-BUDGET"
    assert finding["resource_name"] == "uncovered"
    assert finding["line"] == 5


def test_terraform_ignores_disabled_gpu_resources_and_heredoc_examples():
    source = dedent("""\
        locals {
          example = <<-HCL
            resource "aws_instance" "example" { instance_type = "g5.xlarge" }
          HCL
        }
        resource "aws_instance" "disabled" {
          count = 0
          instance_type = "g5.xlarge"
        }
        resource "google_compute_instance" "disabled" {
          for_each = {}
          machine_type = "g2-standard-8"
        }
        resource "aws_instance" "cpu" { instance_type = "m7i.large" }
        """)

    assert scan_terraform_hcl(source) == []


def test_k8s_reports_gpu_request_without_matching_limit():
    source = dedent("""\
        apiVersion: v1
        kind: Pod
        metadata: {name: trainer}
        spec:
          containers:
            - name: worker
              resources:
                requests:
                  nvidia.com/gpu: 1
        """)

    finding, = scan_k8s_yaml(source, filename="trainer.yaml")

    assert (finding["rule"], finding["severity"]) == ("K8S-GPU-001", "HIGH")
    assert (finding["kind"], finding["resource"], finding["container"]) == (
        "Pod", "trainer", "worker",
    )
    assert (finding["file"], finding["line"]) == ("trainer.yaml", 9)


@pytest.mark.parametrize("deadline", ["0", "true", "300"])
def test_k8s_cronjob_requires_positive_integer_deadline(deadline):
    source = dedent(f"""\
        apiVersion: batch/v1
        kind: CronJob
        metadata: {{name: batch-inference}}
        spec:
          schedule: '0 * * * *'
          jobTemplate:
            spec:
              activeDeadlineSeconds: {deadline}
              template:
                spec:
                  restartPolicy: Never
                  containers:
                    - name: worker
                      resources:
                        limits: {{nvidia.com/gpu: 1}}
        """)

    findings = scan_k8s_yaml(source)

    expected = [] if deadline == "300" else [("K8S-GPU-002", "HIGH", 8)]
    assert [(f["rule"], f["severity"], f["line"]) for f in findings] == expected


@pytest.mark.parametrize(
    ("replica_cap", "expected_severities"), [(4, []), (5, ["HIGH"]), (9, ["CRITICAL"])]
)
def test_k8s_hpa_multiplies_gpu_limit_across_documents(replica_cap, expected_severities):
    source = dedent(f"""\
        apiVersion: autoscaling/v2
        kind: HorizontalPodAutoscaler
        metadata: {{name: inference-scaler}}
        spec:
          maxReplicas: {replica_cap}
          scaleTargetRef: {{apiVersion: apps/v1, kind: Deployment, name: inference}}
        ---
        apiVersion: apps/v1
        kind: Deployment
        metadata: {{name: inference}}
        spec:
          replicas: 1
          template:
            spec:
              containers:
                - name: server
                  resources:
                    limits: {{nvidia.com/gpu: 4}}
        """)

    findings = scan_k8s_yaml(source, max_gpu_replicas=10, max_total_gpus=16)

    assert [(f["rule"], f["resource"], f["line"], f["severity"]) for f in findings] == [
        ("K8S-GPU-003", "inference-scaler", 5, severity) for severity in expected_severities
    ]


def test_actions_reports_paid_secret_references_in_target_workflow():
    source = dedent("""\
        'on': [push, pull_request_target]
        jobs:
          review:
            runs-on: ubuntu-latest
            env:
              MODEL_KEY: ${{ secrets['ANTHROPIC_API_KEY'] }}
            steps:
              - name: Review summary
                env:
                  MODEL_KEY: ${{ secrets.OPENAI_API_KEY }}
                run: echo review
        """)

    findings = scan_github_workflow(source, filename=".github/workflows/review.yml")

    assert [(f["job"], f["step"], f["secret"], f["line"]) for f in findings] == [
        ("review", "", "ANTHROPIC_API_KEY", 6),
        ("review", "Review summary", "OPENAI_API_KEY", 10),
    ]
    assert all(f["rule"] == "A111" and f["severity"] == "HIGH" for f in findings)
    assert all(f["file"] == ".github/workflows/review.yml" for f in findings)


def test_actions_excludes_guarded_jobs_and_individual_steps():
    source = dedent("""\
        on: pull_request_target
        jobs:
          internal:
            if: github.event.pull_request.head.repo.full_name == github.repository
            runs-on: ubuntu-latest
            env:
              MODEL_KEY: ${{ secrets.OPENAI_API_KEY }}
            steps:
              - run: echo internal
          review:
            runs-on: ubuntu-latest
            steps:
              - name: Internal summary
                if: ${{ !github.event.pull_request.head.repo.fork }}
                env:
                  MODEL_KEY: ${{ secrets.OPENAI_API_KEY }}
                run: echo summary
              - name: Public summary
                if: github.event.pull_request.head.repo.full_name == github.repository || always()
                env:
                  MODEL_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
                run: echo summary
        """)

    finding, = scan_github_workflow(source)

    assert (finding["job"], finding["step"], finding["secret"]) == (
        "review", "Public summary", "ANTHROPIC_API_KEY",
    )


def test_actions_ordinary_pull_request_does_not_trigger_target_rule():
    source = dedent("""\
        on:
          pull_request:
        jobs:
          review:
            runs-on: ubuntu-latest
            env:
              MODEL_KEY: ${{ secrets.OPENAI_API_KEY }}
            steps:
              - run: echo review
        """)

    assert scan_github_workflow(source) == []


def test_dockerfile_detects_and_redacts_synthetic_key_in_generic_env():
    fake_key = "sk-" + "synthetic" * 3
    source = f'FROM scratch\n  ENV APP_TOKEN="{fake_key}"\n'

    finding, = scan_dockerfile(source, filename="Dockerfile.inference")

    assert (finding["rule"], finding["severity"]) == ("COST-001", "CRITICAL")
    assert (finding["instruction"], finding["variable"]) == ("ENV", "APP_TOKEN")
    assert (finding["file"], finding["line"], finding["column"]) == (
        "Dockerfile.inference", 2, 3,
    )
    assert fake_key not in repr(finding)


def test_dockerfile_flags_onbuild_arg_and_ignores_empty_env():
    source = dedent("""\
        FROM scratch
        ENV OPENAI_API_KEY=""
        ONBUILD ARG ANTHROPIC_API_KEY
        """)

    finding, = scan_dockerfile(source)

    assert (finding["rule"], finding["severity"], finding["line"]) == ("COST-001", "HIGH", 3)
    assert (finding["instruction"], finding["variable"]) == ("ARG", "ANTHROPIC_API_KEY")


def test_dockerfile_reports_continued_download_and_accepts_pinned_exec_form():
    source = dedent("""\
        # escape=`
        FROM python:3.12-slim
        RUN hf download org/model-7b `
            --revision main
        RUN ["hf", "download", "org/model-7b", "--revision", "0123456789abcdef0123456789abcdef01234567"]
        """)

    finding, = scan_dockerfile(source)

    assert (finding["rule"], finding["severity"]) == ("COST-005", "HIGH")
    assert (finding["repo_id"], finding["line"], finding["end_line"]) == ("org/model-7b", 3, 4)
    assert "mutable" in finding["message"]
