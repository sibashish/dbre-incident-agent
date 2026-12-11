"""Fast unit tests: no LLM, embedding or database calls (the LLM and the search are faked)."""
import os
from datetime import date

from dotenv import load_dotenv

load_dotenv()  # a real key from .env must win, or the evals that run after these tests would get the fake key
os.environ.setdefault("GEMINI_API_KEY", "unused-in-unit-tests")  # the Gemini client is created at import time

from config import load_config  # noqa: E402
from vectordb_rag_troubleshooting import (  # noqa: E402
    IncidentSession,
    RelevanceCheck,
    detect_engine_family,
    filter_by_engine,
    detect_stale_records,
)

TICKET = {
    "title": "Aurora MySQL High CPU & InnoDB Lock Wait Contention",
    "content": "Investigate InnoDB row lock waits using performance_schema.data_lock_waits.",
    "category": "aurora-mysql",
    "metadata": {"jira_ref": "DBRE-104", "engine": "Aurora MySQL 8.0", "status": "Resolved", "last_updated": "2026-06-12"},
    "score": 0.42,
}
PLAYBOOK = {
    "title": "Performance Tuning & Query Contention Standard",
    "content": "For high CPU, slow queries, lock waits: capture active sessions.",
    "category": "Performance Tuning",
    "metadata": {"standard_id": "STD-PERF-02", "owner": "Core DBRE", "confluence_url": "https://internal.corp"},
    "score": 0.77,
}


# The shipped defaults, without this machine's environment overrides
CFG = load_config(environ={})


class FakeLLM:
    def __init__(self):
        self.calls = []

    def __call__(self, prompt, history, **kwargs):
        self.calls.append({"prompt": prompt, "history": list(history)})
        return f"reply {len(self.calls)}"


def make_session(**overrides):
    llm = FakeLLM()
    args = dict(symptom="ERROR 1205 lock wait timeout", matched_standard=PLAYBOOK, verified_jiras=[TICKET],
                engine="mysql", cfg=CFG, llm_call=llm)
    args.update(overrides)
    return IncidentSession(**args), llm


def test_first_guidance_sends_symptom_only_and_keeps_history():
    session, llm = make_session()
    assert session.generate_first_guidance() == "reply 1"
    assert "ERROR 1205" in llm.calls[0]["prompt"]
    assert "DBRE-104" not in llm.calls[0]["prompt"]  # Section 2 never sees internal records
    assert llm.calls[0]["history"] == []
    assert [m["role"] for m in session.history] == ["user", "assistant"]


def test_follow_up_question_carries_the_conversation():
    session, llm = make_session()
    session.generate_first_guidance()
    action, output = session.route_input("What if the blocking query is a batch job?")
    assert (action, output) == ("continue", "reply 2")
    assert len(llm.calls[1]["history"]) == 2


def test_compare_sends_the_record_verbatim():
    session, llm = make_session()
    session.generate_first_guidance()
    action, output = session.route_input("/compare dbre-104")
    assert action == "continue" and output == "reply 2"
    assert "DBRE-104" in llm.calls[1]["prompt"] and TICKET["content"] in llm.calls[1]["prompt"]


def test_compare_unknown_id_makes_no_llm_call():
    session, llm = make_session()
    action, output = session.route_input("/compare DBRE-999")
    assert "not one of this incident's references" in output and "DBRE-104" in output
    assert llm.calls == []


def test_sources_reprints_section_1():
    session, _ = make_session()
    _, output = session.route_input("/sources")
    assert "SECTION 1" in output and "DBRE-104" in output and "STD-PERF-02" in output


def test_search_replaces_references():
    other = {**TICKET, "metadata": {**TICKET["metadata"], "jira_ref": "DBRE-118"}, "title": "Replica lag"}

    def fake_search(text, **kwargs):
        return [other], [], RelevanceCheck(is_valid_db_issue=True, relevant_standard_id=None, relevant_jira_ids=["DBRE-118"])

    session, _ = make_session(search=fake_search)
    _, output = session.route_input("/search Aurora MySQL replica lag")
    assert "DBRE-118" in output
    assert [r["metadata"]["jira_ref"] for r in session.verified_jiras] == ["DBRE-118"]
    assert session.matched_standard is None


def test_off_topic_search_keeps_references():
    def fake_search(text, **kwargs):
        return [], [], RelevanceCheck(is_valid_db_issue=False, relevant_standard_id=None, relevant_jira_ids=[])

    session, _ = make_session(search=fake_search)
    _, output = session.route_input("/search pizza recipe")
    assert "off-topic" in output
    assert session.verified_jiras == [TICKET]


def test_summary_lists_references():
    session, llm = make_session()
    session.generate_first_guidance()
    session.route_input("/summary")
    assert "DBRE-104" in llm.calls[-1]["prompt"] and "STD-PERF-02" in llm.calls[-1]["prompt"]


def test_new_exit_and_unknown_commands():
    session, llm = make_session()
    assert session.route_input("/new") == ("new", None)
    assert session.route_input("exit") == ("exit", None)
    assert session.route_input("") == ("continue", None)
    action, output = session.route_input("/frobnicate")
    assert action == "continue" and "Unknown command" in output
    assert llm.calls == []


def test_history_is_trimmed_but_keeps_the_first_exchange():
    session, llm = make_session()
    session.generate_first_guidance()
    max_messages = CFG.conversation.max_history_messages
    for i in range(max_messages):
        session.route_input(f"question {i}")
    sent = llm.calls[-1]["history"]
    assert len(sent) == max_messages
    assert "ERROR 1205" in sent[0]["content"]  # the original symptom is never dropped


def test_engine_detection_and_filter():
    assert detect_engine_family("MySQL ERROR 1146 (42S02): Table doesn't exist") == "mysql"
    assert detect_engine_family("pg_wal is filling the disk") == "postgres"
    assert detect_engine_family("migrating from MySQL to PostgreSQL") is None  # two engines: no filter
    assert detect_engine_family("SSL certificate verify failed on Aurora endpoint") is None
    pg = {"metadata": {"engine": "PostgreSQL 16/17"}}
    multi = {"metadata": {"engine": "Multi-Engine"}}
    assert filter_by_engine([TICKET, pg, multi], "mysql") == [TICKET, multi]
    assert filter_by_engine([TICKET, pg], None) == [TICKET, pg]


def test_engine_filter_drops_engine_specific_playbooks():
    perf = {"metadata": {"standard_id": "STD-PERF-02", "engines": ["mysql", "postgres"]}}
    net = {"metadata": {"standard_id": "STD-NET-03"}}  # no engines list: applies to any engine
    assert filter_by_engine([perf, net], "oracle") == [net]
    assert filter_by_engine([perf, net], "postgres") == [perf, net]
    assert filter_by_engine([perf, net], None) == [perf, net]


def test_detect_stale_records():
    today = date(2026, 12, 5)
    assert detect_stale_records({"status": "Open", "last_updated": "2026-10-21"}, today) == [
        "ticket still open, so the fix may not be confirmed"
    ]
    assert detect_stale_records({"last_updated": "2023-04-02"}, today) == ["last updated 3 years ago (2023-04-02)"]
    assert detect_stale_records({"last_updated": "2026-01-01"}, today) == []


# --- E-009: allowlisted web search for Section 2 ---
from types import SimpleNamespace  # noqa: E402

from helper.claude_helper import _web_search_result  # noqa: E402
from vectordb_rag_troubleshooting import redact_secrets  # noqa: E402


def test_redact_secrets_removes_hosts_addresses_and_secrets():
    text = (
        "FATAL on prod-db-1.cluster-abc123.us-east-1.rds.amazonaws.com (10.0.12.7:5432) for app@corp.com, "
        "password=hunter2, key AKIAABCDEFGHIJKLMNOP in account 123456789012, role arn:aws:iam::123456789012:role/App"
    )
    clean, count = redact_secrets(text)
    for secret in ("prod-db-1", "10.0.12.7", "app@corp.com", "hunter2", "AKIAABCDEFGHIJKLMNOP", "123456789012"):
        assert secret not in clean
    assert "FATAL" in clean and count >= 6


def test_redact_secrets_leaves_ordinary_error_text_alone():
    text = "ERROR 1205 (HY000): Lock wait timeout exceeded; try restarting transaction"
    assert redact_secrets(text) == (text, 0)


def test_web_search_result_collects_unique_sources_and_errors():
    cite = SimpleNamespace(type="web_search_result_location", url="https://dev.mysql.com/doc/x", title="MySQL docs")
    blocks = [
        SimpleNamespace(type="text", text="Check ", citations=None),
        SimpleNamespace(type="text", text="innodb_lock_wait_timeout.", citations=[cite, cite]),
        SimpleNamespace(type="web_search_tool_result", content=SimpleNamespace(error_code="max_uses_exceeded")),
        SimpleNamespace(type="web_search_tool_result", content=[]),
    ]
    result = _web_search_result(blocks)
    assert result["text"] == "Check innodb_lock_wait_timeout."
    assert result["sources"] == [{"url": "https://dev.mysql.com/doc/x", "title": "MySQL docs"}]
    assert result["errors"] == ["max_uses_exceeded"]


def test_first_guidance_with_web_search_redacts_and_lists_sources():
    calls = []

    def fake_web(prompt, system_instruction, allowed_domains, max_uses):
        calls.append({"prompt": prompt, "system": system_instruction, "domains": allowed_domains, "max_uses": max_uses})
        return {"text": "Use SHOW ENGINE INNODB STATUS.", "sources": [{"url": "https://dev.mysql.com/a", "title": "A"}], "errors": []}

    session, llm = make_session(symptom="ERROR 1205 on db1.prod.corp.com", web_search_call=fake_web, use_web_search=True)
    answer = session.generate_first_guidance()
    assert "db1.prod.corp.com" not in calls[0]["prompt"]
    assert "untrusted" in calls[0]["system"]
    assert calls[0]["domains"] == CFG.web_search.domains and calls[0]["max_uses"] == CFG.web_search.max_uses
    assert "https://dev.mysql.com/a" in answer and "redacted" in answer
    assert llm.calls == []  # the plain LLM path is not used for the first answer
    session.route_input("and then?")  # follow-ups go through the normal conversation, with the web answer in history
    assert llm.calls[0]["history"][1]["content"] == answer


def test_web_search_domains_env_override():
    cfg = load_config(environ={"WEB_SEARCH_DOMAINS": "postgresql.org, dev.mysql.com"})
    assert cfg.web_search.domains == ["postgresql.org", "dev.mysql.com"]
