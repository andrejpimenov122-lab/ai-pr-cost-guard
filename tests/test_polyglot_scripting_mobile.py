"""Deterministic offline unit tests for Ruby, PHP, Kotlin, and Swift polyglot scanners."""

from __future__ import annotations

import json

from cost_guard_ext.polyglot import scan_any_file
from cost_guard_ext.polyglot.kotlin_scanner import scan_kotlin_source
from cost_guard_ext.polyglot.php_scanner import scan_php_source
from cost_guard_ext.polyglot.ruby_scanner import scan_ruby_source
from cost_guard_ext.polyglot.swift_scanner import scan_swift_source


# ---------------------------------------------------------------------------
# Ruby scanner tests (ruby_scanner.py)
# ---------------------------------------------------------------------------


def test_ruby_openai_loop_do_missing_max_tokens_and_timeout() -> None:
    source = """\
client = OpenAI::Client.new(access_token: ENV.fetch("OPENAI_API_KEY"))

loop do
  response = client.chat(
    parameters: {
      model: "gpt-4o",
      messages: [{ role: "user", content: "Ping" }]
    }
  )
  break if response.nil?
end
"""
    findings = scan_ruby_source(source, filename="app/workers/chat_worker.rb")
    rules = [f["rule"] for f in findings]
    assert rules == ["COST-002", "COST-003", "COST-004"]

    by_rule = {f["rule"]: f for f in findings}
    assert by_rule["COST-002"]["severity"] == "HIGH"
    assert by_rule["COST-002"]["sdk"] == "openai"
    assert by_rule["COST-002"]["language"] == "ruby"
    assert by_rule["COST-002"]["file"] == "app/workers/chat_worker.rb"
    assert by_rule["COST-002"]["call"] == "client.chat"
    assert "loop do" in by_rule["COST-002"]["message"]

    assert by_rule["COST-003"]["severity"] == "MEDIUM"
    assert by_rule["COST-004"]["severity"] == "LOW"


def test_ruby_anthropic_global_configure_and_bounded_call_clean() -> None:
    source = """\
# loop do client.messages(parameters: { model: "claude" }) end
=begin
client.chat(parameters: { model: "gpt-4o" })
=end

Anthropic.configure do |config|
  config.request_timeout = 30
end

prompt_doc = <<~PROMPT
  client.messages.create(model: "claude-3-5-sonnet")
PROMPT

anthropic = Anthropic::Client.new
anthropic.messages.create(
  model: "claude-3-5-sonnet-latest",
  max_tokens: 1024,
  messages: [{ role: "user", content: prompt_doc }]
)
"""
    assert scan_ruby_source(source, filename="anthropic_service.rb") == []


def test_ruby_invalid_controls_postfix_loop_and_standalone_client() -> None:
    source = """\
unused_client = Anthropic::Client.new(timeout: 0)
runner.chat.completions.create(model: "gpt-4o", max_tokens: 0, request_timeout: nil) while keep_running
"""
    findings = scan_ruby_source(source, filename="batch.rb")
    assert [(f["line"], f["rule"], f["sdk"]) for f in findings] == [
        (1, "COST-004", "anthropic"),
        (2, "COST-002", "openai"),
        (2, "COST-003", "openai"),
        (2, "COST-004", "openai"),
    ]
    postfix_finding = next(f for f in findings if f["rule"] == "COST-002")
    assert "postfix while" in postfix_finding["message"]


def test_ruby_local_hash_parameters_and_empty_input() -> None:
    assert scan_ruby_source("") == []
    assert scan_ruby_source("   \n# only comments\n") == []

    source = """\
params = { model: "o3-mini", max_completion_tokens: 512 }
opts = { timeout: 20 }
client = OpenAI::Client.new
client.responses(parameters: params, request_options: opts)
"""
    assert scan_ruby_source(source, filename="responses.rb") == []


# ---------------------------------------------------------------------------
# PHP scanner tests (php_scanner.py)
# ---------------------------------------------------------------------------


def test_php_openai_client_missing_cap_and_timeout() -> None:
    source = """\
<?php
$client = OpenAI::client(getenv('OPENAI_API_KEY'));
$result = $client->chat()->create([
    'model' => 'gpt-4o-mini',
    'messages' => [['role' => 'user', 'content' => 'Hello']],
]);
"""
    findings = scan_php_source(source, filename="src/ChatController.php")
    assert [f["rule"] for f in findings] == ["COST-003", "COST-004"]
    assert all(f["sdk"] == "openai" for f in findings)
    assert all(f["call"] == "$client" for f in findings)
    assert all(f["file"] == "src/ChatController.php" for f in findings)


def test_php_prism_fluent_controls_clean_vs_non_positive() -> None:
    safe_source = """\
<?php
$reply = Prism::text()
    ->using('anthropic', 'claude-3-5-sonnet')
    ->maxTokens(512)
    ->withTimeout(30)
    ->generate();
"""
    assert scan_php_source(safe_source, filename="SafePrism.php") == []

    unsafe_source = """\
<?php
$reply = Prism::text()
    ->using('anthropic', 'claude-3-5-sonnet')
    ->maxTokens(0)
    ->withTimeout(false)
    ->asText();
"""
    findings = scan_php_source(unsafe_source, filename="UnsafePrism.php")
    assert [f["rule"] for f in findings] == ["COST-003", "COST-004"]
    assert all(f["sdk"] == "prism" for f in findings)


def test_php_comments_heredocs_and_unused_root_client() -> None:
    assert scan_php_source("   ") == []

    source = """\
<?php
// OpenAI::client('ignored');
$doc = <<<'EOD'
OpenAI::client('ignored_in_nowdoc');
Prism::text()->generate();
EOD;
OpenAI::client($apiKey);
"""
    findings = scan_php_source(source, filename="bootstrap.php")
    assert [f["rule"] for f in findings] == ["COST-003", "COST-004"]
    assert all(f["call"] == "OpenAI::client" for f in findings)
    assert all(f["line"] == 7 for f in findings)


# ---------------------------------------------------------------------------
# Kotlin scanner tests (kotlin_scanner.py)
# ---------------------------------------------------------------------------


def test_kotlin_hardcoded_key_redacted_and_while_true_openai_call() -> None:
    fake_secret = "sk-proj-" + ("K9mP2xQ7vL4n" * 2)
    source = f"""\
val apiKey = "{fake_secret}"
val client = OpenAI(token = apiKey)

suspend fun runLoop() {{
    while (true) {{
        client.chatCompletion(
            ChatCompletionRequest(model = ModelId("gpt-4o"))
        )
    }}
}}
"""
    findings = scan_kotlin_source(source, filename="src/AgentRunner.kt")
    rules = [f["rule"] for f in findings]
    assert "COST-001" in rules
    assert "COST-002" in rules
    assert "COST-003" in rules
    assert "COST-004" in rules

    serialized = json.dumps(findings)
    assert fake_secret not in serialized

    loop_finding = next(f for f in findings if f["rule"] == "COST-002")
    assert loop_finding["sdk"] == "openai-kotlin"
    assert loop_finding["severity"] == "HIGH"
    assert loop_finding["context_start_line"] == 5


def test_kotlin_openai_with_timeout_and_max_tokens_clean() -> None:
    source = """\
/* Nested comment check:
   /* OpenAI("__KT_KEY__") */
   while (true) { client.chatCompletion(req) }
*/
val client = OpenAI(
    token = System.getenv("OPENAI_API_KEY"),
    timeout = Timeout(socket = 30.seconds)
)
val req = chatCompletionRequest {
    model = ModelId("gpt-4o")
    maxTokens = 512
}
suspend fun ask() = client.chatCompletion(req)
""".replace("__KT_KEY__", "sk-" + "proj-123456789012345678901234")  # split so self-scan of tests/ stays clean
    assert scan_kotlin_source(source, filename="CleanClient.kt") == []
    assert scan_kotlin_source("", filename="Empty.kt") == []


def test_kotlin_koog_do_while_true_and_zero_ktor_timeout() -> None:
    source = """\
import ai.koog.prompt.executor.clients.openai.OpenAILLMClient

val ktor = HttpClient {
    install(HttpTimeout) {
        requestTimeoutMillis = 0
    }
}
val executor = OpenAILLMClient(apiKey = envKey, baseClient = ktor)

suspend fun spin() {
    do {
        executor.execute(prompt("loop") { })
    } while (!false)
}
"""
    findings = scan_kotlin_source(source, filename="KoogWorker.kt")
    by_rule = {f["rule"]: f for f in findings}
    assert set(by_rule) == {"COST-002", "COST-003", "COST-004"}
    assert by_rule["COST-002"]["sdk"] == "koog"
    assert by_rule["COST-003"]["sdk"] == "koog"
    assert by_rule["COST-004"]["sdk"] == "koog"


# ---------------------------------------------------------------------------
# Swift scanner tests (swift_scanner.py)
# ---------------------------------------------------------------------------


def test_swift_mobile_key_embedding_concatenation_joined_and_redaction() -> None:
    ant_tail = "A1b2C3d4E5f6G7h8J9k0"
    proj_tail = "Z9y8X7w6V5u4T3s2R1q0"
    source = f"""\
import Foundation

let joinedKey = ["sk", "ant", "{ant_tail}"].joined(separator: "-")
let partA = "sk-proj-"
let partB = "{proj_tail}"
let service = SwiftOpenAI(apiKey: partA + partB)
let headers = ["Authorization": "Bearer " + joinedKey]
"""
    findings = scan_swift_source(source, filename="ios/LLMClient.swift")
    key_findings = [f for f in findings if f["rule"] == "COST-001"]
    assert len(key_findings) >= 2
    assert all(f["severity"] == "CRITICAL" for f in key_findings)
    assert {f["sdk"] for f in key_findings} >= {"anthropic", "openai"}

    serialized = json.dumps(findings)
    assert ant_tail not in serialized
    assert proj_tail not in serialized


def test_swift_placeholders_and_inline_suppression_ignored() -> None:
    fake_gemini = "AIzaSy" + ("D4e5F6g7H8j9K0l1M2n3P4q5"[:24])
    source = f"""\
let placeholder = "sk-your-api-key-placeholder"
let masked = "sk-proj-xxxxxxxxxxxxxxxxxxxx"
// cost-guard: ignore COST-001 -- unit test fixture key
let suppressed = "{fake_gemini}"
"""
    assert scan_swift_source(source, filename="ConfigFixtures.swift") == []
    assert scan_swift_source("   \n", filename="Blank.swift") == []


def test_swift_unbounded_loops_combine_retry_and_recursive_catch() -> None:
    source = """\
import Combine

func streamRetries(pub: AnyPublisher<Data, Error>) -> AnyPublisher<Data, Error> {
    return pub.retry(Int.max)
}

func runForever(client: OpenAI, anthropic: AnthropicService) async throws {
    while true {
        _ = try await client.chats(query: query)
    }
    for step in 0... {
        _ = try await anthropic.createMessage(params)
    }
}

func retryRecursively(client: OpenAI) async throws {
    do {
        _ = try await client.chats(query: query)
    } catch {
        try await retryRecursively(client: client)
    }
}
"""
    findings = scan_swift_source(source, filename="ios/RetryService.swift")
    assert [f["rule"] for f in findings] == ["COST-002", "COST-002", "COST-002", "COST-002"]
    calls = {f["call"] for f in findings}
    assert calls == {"retry", "chats", "createMessage", "retryRecursively"}
    sdks = {f["sdk"] for f in findings}
    assert sdks == {"combine", "openai", "anthropic", "swift"}


def test_swift_bounded_loops_and_async_stream_clean() -> None:
    source = """\
func boundedRetries(client: OpenAI, pub: AnyPublisher<Data, Error>) async throws {
    _ = pub.retry(3)

    var attempt = 0
    while attempt < 3 {
        attempt += 1
        _ = try await client.chats(query: query)
    }

    for try await chunk in client.chatsStream(query: query) {
        print(chunk)
    }
}
"""
    assert scan_swift_source(source, filename="ios/SafeChat.swift") == []


# ---------------------------------------------------------------------------
# Polyglot router tests (polyglot/__init__.py)
# ---------------------------------------------------------------------------


def test_scan_any_file_routes_ruby_php_kotlin_and_swift() -> None:
    rb_findings = scan_any_file("scripts\\worker.RB", "OpenAI::Client.new\n")
    assert [f["rule"] for f in rb_findings] == ["COST-004"]
    assert rb_findings[0]["file"] == "scripts\\worker.RB"

    php_findings = scan_any_file("app/Service.PHP", "<?php\nPrism::text()->maxTokens(256)->generate();\n")
    assert [f["rule"] for f in php_findings] == ["COST-004"]
    assert php_findings[0]["sdk"] == "prism"

    kt_findings = scan_any_file("app/Main.kt", "val c = OpenAI(token = envToken)\n")
    assert [f["rule"] for f in kt_findings] == ["COST-004"]

    swift_findings = scan_any_file("Mobile\\App.SWIFT", "let p = pub.retry()\n")
    assert [f["rule"] for f in swift_findings] == ["COST-002"]
    assert swift_findings[0]["file"] == "Mobile\\App.SWIFT"
