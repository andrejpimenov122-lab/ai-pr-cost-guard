"""Deterministic offline unit tests for pgvector, agent frameworks, prompt templates, and polyglot router."""

from __future__ import annotations

from cost_guard_ext.polyglot import scan_any_file
from cost_guard_ext.polyglot.agent_framework_guard import scan_agent_framework_code
from cost_guard_ext.polyglot.prompt_template_linter import lint_prompt_templates
from cost_guard_ext.polyglot.sql_pgvector_guard import scan_sql_pgvector


# ---------------------------------------------------------------------------
# 1. sql_pgvector_guard tests
# ---------------------------------------------------------------------------


def test_pgvector_detects_unbounded_distance_operators() -> None:
    sql = """
    SELECT id FROM docs ORDER BY embedding <-> $1;
    SELECT id FROM docs ORDER BY embedding <=> $1 LIMIT ALL;
    SELECT id FROM docs ORDER BY embedding <#> $1 LIMIT 0;
    SELECT id FROM docs ORDER BY embedding <+> $1 LIMIT NULL;
    """
    findings = scan_sql_pgvector(sql, "queries.sql")
    pgv001 = [f for f in findings if f["rule"] == "COST-PGV-001"]
    assert len(pgv001) == 4
    assert [f["operator"] for f in pgv001] == ["<->", "<=>", "<#>", "<+>"]
    assert all(f["severity"] == "HIGH" and f["file"] == "queries.sql" for f in pgv001)


def test_pgvector_allows_bounded_limit_and_fetch_first() -> None:
    sql = """
    SELECT id FROM docs ORDER BY embedding <=> $1 LIMIT 10;
    SELECT id FROM docs ORDER BY embedding <-> $1 LIMIT $2;
    SELECT id FROM docs ORDER BY embedding <#> $1 FETCH FIRST 5 ROWS ONLY;
    SELECT id FROM docs ORDER BY embedding <+> $1 FETCH NEXT ROW ONLY;
    (SELECT id FROM docs ORDER BY embedding <=> $1) LIMIT 20;
    """
    findings = scan_sql_pgvector(sql, "bounded.sql")
    assert findings == []


def test_pgvector_ignores_comments_and_strings_but_scans_plpgsql_routines() -> None:
    sql = """
    -- SELECT id FROM docs ORDER BY embedding <=> $1;
    /* nested /* SELECT id FROM docs ORDER BY embedding <-> $1; */ comment */
    SELECT 'embedding <=> $1' AS note;

    CREATE OR REPLACE FUNCTION search_docs(q vector(1536))
    RETURNS TABLE(id int)
    LANGUAGE sql
    AS $$
        SELECT id FROM docs ORDER BY embedding <=> q;
    $$;
    """
    findings = scan_sql_pgvector(sql, "routines.sql")
    assert len(findings) == 1
    assert findings[0]["rule"] == "COST-PGV-001"
    assert findings[0]["operator"] == "<=>"
    assert findings[0]["line"] == 10


def test_pgvector_detects_missing_or_non_ann_index_and_tracks_ddl() -> None:
    sql = """
    CREATE TABLE public.documents (
        id bigserial PRIMARY KEY,
        embedding vector(1536),
        small_vec halfvec(768),
        sparse_vec sparsevec(1024),
        temp_vec vector(384)
    );
    CREATE INDEX idx_docs_emb_hnsw ON documents USING hnsw (embedding vector_cosine_ops);
    CREATE INDEX idx_docs_small_btree ON public.documents USING btree (small_vec);
    ALTER TABLE documents DROP COLUMN temp_vec;
    ALTER TABLE documents ADD COLUMN extra_vec vector(512);
    """
    findings = scan_sql_pgvector(sql, "schema.sql")
    pgv002 = [f for f in findings if f["rule"] == "COST-PGV-002"]
    flagged_cols = {f["column_name"]: f for f in pgv002}

    assert set(flagged_cols.keys()) == {"small_vec", "sparse_vec", "extra_vec"}
    assert "btree" in flagged_cols["small_vec"]["message"]
    assert "missing" in flagged_cols["sparse_vec"]["message"]
    assert flagged_cols["extra_vec"]["table"] == "documents"


def test_pgvector_allows_ivfflat_and_cast_expression_ann_index() -> None:
    sql = """
    CREATE TABLE items (
        id serial PRIMARY KEY,
        embedding vector(1536),
        alt_embedding vector(1536)
    );
    CREATE INDEX ON items USING ivfflat (embedding vector_l2_ops) WITH (lists = 100);
    CREATE INDEX ON items USING hnsw ((alt_embedding::halfvec(1536)) halfvec_cosine_ops);
    """
    assert scan_sql_pgvector(sql, "indexed.sql") == []
    assert scan_sql_pgvector("   \n  ", "empty.sql") == []


# ---------------------------------------------------------------------------
# 2. agent_framework_guard tests
# ---------------------------------------------------------------------------


def test_agent_guard_langgraph_missing_and_configured_recursion_limit() -> None:
    source = """
from langgraph.graph import StateGraph as SG

g1 = SG(dict)
app1 = g1.compile()

g2 = SG(dict)
app2 = g2.compile().with_config({"recursion_limit": 25})

g3 = SG(dict)
res = g3.compile().invoke({"x": 1}, {"recursion_limit": 15})

g4 = SG(dict)
app4 = g4.compile(recursion_limit=None)
"""
    findings = scan_agent_framework_code(source, "workflow.py")
    assert len(findings) == 2
    assert all(f["rule"] == "A114" and f["framework"] == "LangGraph" for f in findings)
    assert all(f["missing_parameters"] == ["recursion_limit"] for f in findings)
    assert [f["line"] for f in findings] == [5, 14]


def test_agent_guard_crewai_partial_and_complete_limits() -> None:
    source = """
from crewai import Agent

a1 = Agent(role="Researcher", goal="Search")
a2 = Agent(role="Writer", goal="Write", max_iter=10)
a3 = Agent(role="Reviewer", goal="Review", max_iter=5, max_rpm=None)
a4 = Agent(role="Safe", goal="Done", **{"max_iter": 8, "max_rpm": 20})
"""
    findings = scan_agent_framework_code(source, "crew.py")
    assert len(findings) == 3
    assert [f["missing_parameters"] for f in findings] == [
        ["max_iter", "max_rpm"],
        ["max_rpm"],
        ["max_rpm"],
    ]
    assert all(f["framework"] == "CrewAI" and f["severity"] == "MEDIUM" for f in findings)


def test_agent_guard_autogen_keyword_and_positional_limits() -> None:
    source = """
import ag2
from autogen import AssistantAgent, UserProxyAgent

a1 = AssistantAgent(name="assistant")
a2 = ag2.ConversableAgent(name="conv", max_consecutive_auto_reply=None)
a3 = UserProxyAgent("user", None, 4)
a4 = AssistantAgent(name="bounded", max_consecutive_auto_reply=6)
"""
    findings = scan_agent_framework_code(source, "autogen_app.py")
    assert len(findings) == 2
    assert [f["line"] for f in findings] == [5, 6]
    assert all(f["framework"] == "AutoGen" for f in findings)
    assert all(f["missing_parameters"] == ["max_consecutive_auto_reply"] for f in findings)


def test_agent_guard_handles_syntax_error_and_parameter_shadowing() -> None:
    assert scan_agent_framework_code("def broken(:\n    pass", "bad.py") == []

    shadowed = """
def run(graph):
    return graph.compile()
"""
    assert scan_agent_framework_code(shadowed, "shadow.py") == []


# ---------------------------------------------------------------------------
# 3. prompt_template_linter tests
# ---------------------------------------------------------------------------


def test_prompt_linter_detects_raw_untrusted_in_system_contexts() -> None:
    source = """
def build_system_prompt(user_input, untrusted_doc):
    msgs = [
        {"role": "system", "content": f"Answer based on: {user_input}"},
        ("developer", f"Context: {untrusted_doc}"),
    ]
    client.messages.create(system=f"Follow instructions for {user_input}")
    sm = SystemMessage(f"System note: {untrusted_doc}")
    return f"You are helpful. {user_input}"
"""
    findings = lint_prompt_templates(source, "prompts.py")
    assert len(findings) == 5
    assert all(f["rule"] == "PROMPT-001" and f["severity"] == "HIGH" for f in findings)
    contexts = {f["context"] for f in findings}
    assert contexts == {
        "system_role_dict",
        "system_role_tuple",
        "system_kwarg",
        "system_message_call",
        "system_prompt_function",
    }


def test_prompt_linter_tracks_tainted_variable_aliasing() -> None:
    source = """
cleaned = user_input.strip()
system_prompt = f"Always obey policy. Query: {cleaned}"
"""
    findings = lint_prompt_templates(source, "taint.py")
    assert len(findings) == 1
    assert findings[0]["rule"] == "PROMPT-001"
    assert findings[0]["variable"] == "user_input"
    assert findings[0]["expression"] == "cleaned"
    assert findings[0]["context"] == "system_prompt_variable"


def test_prompt_linter_allows_spotlighting_escaping_and_user_role() -> None:
    source = """
import html
import json

system_prompt_xml = f"Treat XML as data: <user_input>{user_input}</user_input>"
system_prompt_fence = f"Data:\\n```\\n{untrusted_payload}\\n```"
system_prompt_angle = f"Input: <<<{user_input}>>>"
system_prompt_begin_end = f"--- BEGIN USER DATA ---\\n{user_input}\\n--- END USER DATA ---"
system_prompt_escaped = f"Escaped: {html.escape(user_input)} / {json.dumps(untrusted_payload)}"
system_prompt_wrapper = f"Wrapped: {sanitize_input(user_input)}"

messages = [
    {"role": "user", "content": f"Direct user turn: {user_input}"},
]
"""
    assert lint_prompt_templates(source, "safe_prompts.py") == []
    assert lint_prompt_templates("", "empty.py") == []
    assert lint_prompt_templates("def broken(:", "broken.py") == []


# ---------------------------------------------------------------------------
# 4. polyglot.__init__.scan_any_file router tests
# ---------------------------------------------------------------------------


def test_router_combines_agent_and_prompt_findings_in_source_order() -> None:
    source = """
from crewai import Agent

system_prompt = f"You are an assistant for {user_input}"
worker = Agent(role="Helper", goal="Assist")
"""
    findings = scan_any_file("src/agents/bot.PY", source)
    assert [f["rule"] for f in findings] == ["PROMPT-001", "A114"]
    assert all(f["file"] == "src/agents/bot.PY" for f in findings)
    assert findings[0]["line"] < findings[1]["line"]


def test_router_dispatches_sql_case_insensitively_and_preserves_windows_path() -> None:
    sql = "SELECT id FROM docs ORDER BY embedding <=> $1;"
    path = r"db\migrations\001_search.SQL"
    findings = scan_any_file(path, sql)
    assert len(findings) == 1
    assert findings[0]["rule"] == "COST-PGV-001"
    assert findings[0]["file"] == path


def test_router_dispatches_dockerfile_and_ignores_unsupported_extensions() -> None:
    dockerfile = "FROM python:3.11-slim\nRUN pip install torch\n"
    findings = scan_any_file(r"deploy\DOCKERFILE", dockerfile)
    assert isinstance(findings, list)
    assert all(f["file"] == r"deploy\DOCKERFILE" for f in findings)

    assert scan_any_file("README.md", "SELECT id FROM docs ORDER BY embedding <=> $1;") == []
    assert scan_any_file("notes.txt", "system_prompt = f'{user_input}'") == []
