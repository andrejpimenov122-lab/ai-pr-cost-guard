"""Deterministic offline unit tests for compiled-language polyglot FinOps scanners."""

from __future__ import annotations

from cost_guard_ext.polyglot.csharp_scanner import scan_csharp_source
from cost_guard_ext.polyglot.go_scanner import scan_go_source
from cost_guard_ext.polyglot.java_scanner import scan_java_source
from cost_guard_ext.polyglot.rust_scanner import scan_rust_source


def test_go_empty_and_whitespace_return_empty() -> None:
    assert scan_go_source("") == []
    assert scan_go_source("   \n\t  ") == []


def test_go_detects_all_rules_and_decodes_escaped_key() -> None:
    # \x73\x6b- decodes to "sk-"
    source = """package main

import (
    "context"
    "github.com/sashabaranov/go-openai"
)

func run(client *openai.Client) {
    key := "\\x73\\x6b-proj-abcdefghijklmnopqrstuvwxyz123456"
    _ = key
    for {
        req := openai.ChatCompletionRequest{
            Model: "gpt-4o",
        }
        client.CreateChatCompletion(context.Background(), req)
    }
}
"""
    findings = scan_go_source(source, filename="bot.go")
    rules = [f["rule"] for f in findings]
    assert rules == ["COST-001", "COST-002", "COST-003", "COST-004"]
    assert all(f["file"] == "bot.go" for f in findings)
    assert findings[0]["sdk"] == "openai"
    assert findings[1]["call"] == "CreateChatCompletion"


def test_go_safe_anthropic_with_timeout_cap_and_placeholder_key() -> None:
    source = """package main

import (
    "context"
    "time"
)

func ask(client any) {
    placeholder := "sk-ant-xxxxxxxxxxxxxxxxxxxxxxxxxxxx"
    _ = placeholder
    ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
    defer cancel()
    derived, stop := context.WithCancel(ctx)
    defer stop()
    params := MessageNewParams{MaxTokens: anthropic.Int(512)}
    client.Messages.New(derived, params)
}
"""
    assert scan_go_source(source, filename="safe.go") == []


def test_go_zero_timeout_and_field_override_cap() -> None:
    source = """package main

import (
    "context"
    "time"
)

func call(client any) {
    ctx, cancel := context.WithTimeout(context.Background(), 0*time.Second)
    defer cancel()
    req := ChatCompletionRequest{}
    req.MaxTokens = 256
    client.CreateChatCompletion(ctx, req)
}
"""
    findings = scan_go_source(source)
    assert [f["rule"] for f in findings] == ["COST-004"]


def test_rust_detects_secrets_unbounded_retry_loop_and_missing_max_tokens() -> None:
    source = """use async_openai::types::CreateChatCompletionRequestArgs;

fn main() {
    let client = openai::Client::new("__RUST_KEY__");
    let req = CreateChatCompletionRequestArgs::default()
        .model("gpt-4o")
        .build()
        .unwrap();
    loop {
        let _ = client.chat().create(req.clone()).retry(10);
    }
}
""".replace("__RUST_KEY__", "sk-" + "live1234567890abcdefghijklmnop")  # split so self-scan of tests/ stays clean
    findings = scan_rust_source(source, filename="src/main.rs")
    rules = {f["rule"] for f in findings}
    assert rules == {"COST-001", "COST-002", "COST-003"}
    cost002_calls = {f["call"] for f in findings if f["rule"] == "COST-002"}
    assert "chat().create" in cost002_calls
    assert "retry" in cost002_calls


def test_rust_safe_rig_and_bounded_retry_and_struct_cap() -> None:
    source = """use async_openai::types::CreateChatCompletionRequest;

fn run(client: &RigClient) {
    let placeholder = "AIzaSyYOUR_API_KEY_PLACEHOLDER_123456";
    let _ = placeholder;
    let req = CreateChatCompletionRequest {
        model: "gpt-4o".into(),
        max_tokens: Some(1024),
    };
    let _ = req;
    let agent = client.agent("gpt-4o").max_tokens(512).build();
    for _ in 0..3 {
        let _ = agent.prompt("hi").retry(ExponentialBackoff::from_millis(10).take(3));
    }
}
"""
    assert scan_rust_source(source, filename="lib.rs") == []


def test_rust_rig_completion_request_in_while_true_and_missing_cap() -> None:
    source = """fn poll(model: &Model) {
    while true {
        let _ = model.completion_request("ping").send();
    }
}
"""
    findings = scan_rust_source(source)
    assert [f["rule"] for f in findings] == ["COST-002", "COST-003"]
    assert all(f["sdk"] == "rig" for f in findings)


def test_java_spring_ai_detects_loop_missing_max_tokens_and_timeout() -> None:
    source = """import org.springframework.ai.chat.client.ChatClient;

public class Service {
    public void run(ChatClient chatClient) {
        while (true) {
            chatClient.prompt().user("hello").call().content();
        }
    }
}
"""
    findings = scan_java_source(source, filename="Service.java")
    assert [f["rule"] for f in findings] == ["COST-002", "COST-003", "COST-004"]
    assert all(f["sdk"] == "spring-ai" for f in findings)
    assert all(f["language"] == "java" for f in findings)


def test_java_langchain4j_safe_bounded_loop_with_max_tokens_and_timeout() -> None:
    source = """import dev.langchain4j.model.openai.OpenAiChatModel;
import java.time.Duration;

public class SafeService {
    public void run() {
        OpenAiChatModel model = OpenAiChatModel.builder()
            .maxTokens(256)
            .timeout(Duration.ofSeconds(30))
            .build();
        for (int attempt = 0; attempt < 3; attempt++) {
            model.chat("hello");
        }
    }
}
"""
    assert scan_java_source(source, filename="SafeService.java") == []


def test_java_inline_suppression_ignores_specified_rule() -> None:
    source = """import dev.langchain4j.model.openai.OpenAiChatModel;
import java.time.Duration;

public class Suppressed {
    public void build() {
        // cost-guard: ignore COST-003
        OpenAiChatModel model = OpenAiChatModel.builder()
            .timeout(Duration.ofSeconds(15))
            .build();
    }
}
"""
    assert scan_java_source(source) == []


def test_csharp_detects_hardcoded_key_unbounded_loop_and_missing_max_tokens() -> None:
    source = """using Microsoft.SemanticKernel;
using Microsoft.SemanticKernel.Connectors.OpenAI;
using Azure;

public class Worker {
    public async Task RunAsync(Kernel kernel) {
        var builder = Kernel.CreateBuilder();
        builder.AddAzureOpenAIChatCompletion(
            "gpt-4o",
            "https://example.openai.azure.com",
            new AzureKeyCredential("super-secret-azure-key-value")
        );
        var settings = new OpenAIPromptExecutionSettings { Temperature = 0.2 };
        while (true) {
            await kernel.InvokePromptAsync("hello");
        }
    }
}
"""
    findings = scan_csharp_source(source, filename="Worker.cs")
    assert [f["rule"] for f in findings] == ["COST-001", "COST-003", "COST-002"]
    assert all(f["file"] == "Worker.cs" for f in findings)
    assert all(f["sdk"] == "semantic-kernel" for f in findings)


def test_csharp_safe_bounded_loop_and_property_max_tokens() -> None:
    source = """using Microsoft.SemanticKernel;
using Microsoft.SemanticKernel.Connectors.OpenAI;

public class SafeWorker {
    public async Task RunAsync(Kernel kernel) {
        var settings = new OpenAIPromptExecutionSettings();
        settings.MaxTokens = 512;
        for (int i = 0; i < 3; i++) {
            await kernel.InvokePromptAsync("hello");
        }
    }
}
"""
    assert scan_csharp_source(source, filename="SafeWorker.cs") == []
