"""The graph fans out one search per source and merges them; no database, embeddings or LLM calls."""
import incident_agent_langgraph as agent
from config import load_config
from incident_agent_langgraph import SearchSource, build_incident_graph, merge_hits
from vectordb_rag_troubleshooting import RelevanceCheck

CFG = load_config(environ={})


def _hit(hit_id: str) -> dict:
    return {"id": hit_id, "title": hit_id, "category": "", "content": hit_id, "metadata": {"jira_ref": hit_id}, "score": 1.0}


def _fake(monkeypatch, calls: list[str]):
    def fake_query(symptom, table_name, **kwargs):
        calls.append(table_name)
        return [_hit(table_name)]

    monkeypatch.setattr(agent, "query_candidates", fake_query)
    monkeypatch.setattr(agent, "is_reranker_enabled", lambda requested: False)
    monkeypatch.setattr(
        agent,
        "check_relevance",
        lambda *a, **k: RelevanceCheck(is_valid_db_issue=False, relevant_standard_id=None, relevant_jira_ids=[]),
    )


def test_merge_hits_keeps_both_branches():
    assert merge_hits({"tickets": [1]}, {"documents": [2]}) == {"tickets": [1], "documents": [2]}


def test_each_source_is_searched_and_joined(monkeypatch):
    calls: list[str] = []
    _fake(monkeypatch, calls)
    state = build_incident_graph(CFG, with_guidance=False).invoke({"symptom": "MySQL replica lag keeps growing"})
    assert sorted(calls) == sorted([CFG.store.tickets_table, CFG.store.documents_table])
    assert state["ticket_hits"][0]["id"] == CFG.store.tickets_table
    assert state["document_hits"][0]["id"] == CFG.store.documents_table


def test_extra_source_needs_no_graph_change(monkeypatch):
    calls: list[str] = []
    _fake(monkeypatch, calls)
    scans = SearchSource("scans", "kb_scans", "dense", top_k=3)
    graph = build_incident_graph(CFG, with_guidance=False, sources=[*agent.search_sources(CFG), scans])
    state = graph.invoke({"symptom": "MySQL replica lag keeps growing"})
    assert "kb_scans" in calls
    assert set(state["hits"]) == {"tickets", "documents", "scans"}


# Follow-ups (step B): the same graph on the same thread, with a checkpointer and a fake LLM

from langgraph.checkpoint.memory import MemorySaver  # noqa: E402


def _fake_valid_incident(monkeypatch, llm_calls: list[dict]):
    _fake(monkeypatch, [])
    monkeypatch.setattr(
        agent, "check_relevance",
        lambda *a, **k: RelevanceCheck(is_valid_db_issue=True, relevant_standard_id=None, relevant_jira_ids=["DBRE-1"]),
    )
    monkeypatch.setattr(agent, "query_sources", lambda doc_ids, store: [{"doc_id": d, "owner": "Core DBRE"} for d in doc_ids])

    def fake_llm(prompt, history=None, **kwargs):
        llm_calls.append({"prompt": prompt, "history": list(history or []), "system": kwargs.get("system_instruction", "")})
        return f"reply {len(llm_calls)}"

    monkeypatch.setattr(agent, "call_llm", fake_llm)


def test_followup_continues_the_incident_on_the_same_thread(monkeypatch):
    llm_calls: list[dict] = []
    _fake_valid_incident(monkeypatch, llm_calls)
    graph = build_incident_graph(CFG, checkpointer=MemorySaver())
    state = agent.run_incident("MySQL replica lag keeps growing", CFG, graph=graph, thread_id="t1")
    assert state["source_rows"] == [{"doc_id": "DBRE-1", "owner": "Core DBRE"}]
    assert agent.run_followup(graph, "Which setting first?", thread_id="t1") == "reply 2"
    assert [turn["role"] for turn in llm_calls[1]["history"]] == ["user", "assistant"]
    assert agent.run_followup(graph, "And then?", thread_id="t1") == "reply 3"
    assert len(llm_calls[2]["history"]) == 4


def test_threads_are_separate_incidents(monkeypatch):
    llm_calls: list[dict] = []
    _fake_valid_incident(monkeypatch, llm_calls)
    graph = build_incident_graph(CFG, checkpointer=MemorySaver())
    agent.run_incident("MySQL replica lag keeps growing", CFG, graph=graph, thread_id="a")
    assert agent.run_followup(graph, "hello?", thread_id="b") == agent.NO_INCIDENT_MESSAGE


def test_long_conversation_is_summarised_and_the_first_exchange_stays(monkeypatch):
    llm_calls: list[dict] = []
    _fake_valid_incident(monkeypatch, llm_calls)
    cfg = load_config(environ={}, overrides=["conversation.summarize_after=6", "conversation.keep_last_messages=2"])
    graph = build_incident_graph(cfg, checkpointer=MemorySaver())
    agent.run_incident("MySQL replica lag keeps growing", cfg, graph=graph, thread_id="t")
    for n in range(3):
        agent.run_followup(graph, f"question {n}", thread_id="t")   # 8 messages: over 6 -> summarised
    state = graph.get_state({"configurable": {"thread_id": "t"}}).values
    assert state["summary"]
    assert len(state["messages"]) == 4                              # first exchange + the last 2
    assert state["messages"][0].content == agent.build_guidance_prompt("MySQL replica lag keeps growing")
    agent.run_followup(graph, "after the summary", thread_id="t")
    assert agent.SUMMARY_PREFIX in llm_calls[-1]["system"]


def test_select_window_keeps_first_exchange_and_newest():
    from langchain_core.messages import AIMessage, HumanMessage
    messages = [m for n in range(5) for m in (HumanMessage(f"q{n}"), AIMessage(f"a{n}"))]
    window = agent.select_window(messages, 6)
    assert [m.content for m in window] == ["q0", "a0", "q3", "a3", "q4", "a4"]


# ReAct follow-up (step C): a scripted chat model decides the tool calls; the tools run for real on fake stores

from langchain_core.messages import AIMessage, ToolMessage  # noqa: E402


class ScriptedChatModel:
    """Stands in for the LangChain chat model: replays the given AI messages and records what it was shown."""

    def __init__(self, replies: list[AIMessage]):
        self.replies, self.seen, self.bound_tools = list(replies), [], []

    def bind_tools(self, tools, tool_choice=None):
        self.bound_tools.append((len(tools), tool_choice))
        return self

    def invoke(self, messages):
        self.seen.append(list(messages))
        return self.replies.pop(0)


def _react_graph(monkeypatch, model: ScriptedChatModel, overrides: list[str] | None = None):
    llm_calls: list[dict] = []
    _fake_valid_incident(monkeypatch, llm_calls)
    ticket = {"id": 1, "title": "Replica lag fix", "category": "mysql", "content": "Raise parallel workers.",
              "metadata": {"jira_ref": "DBRE-1", "engine": "MySQL", "status": "Resolved"}, "score": 1.0}
    monkeypatch.setattr(agent, "query_candidates", lambda symptom, table_name, **kw: [ticket] if "tickets" in table_name else [])
    monkeypatch.setattr(agent, "init_chat_model", lambda name: model)
    cfg = load_config(environ={}, overrides=["conversation.followup_mode=react", *(overrides or [])])
    graph = build_incident_graph(cfg, checkpointer=MemorySaver())
    agent.run_incident("MySQL replica lag keeps growing", cfg, graph=graph, thread_id="t")
    return graph, llm_calls


def test_react_followup_calls_get_ticket_then_answers(monkeypatch):
    call = AIMessage("", tool_calls=[{"name": "get_ticket", "args": {"record_id": "dbre-1"}, "id": "c1"}])
    model = ScriptedChatModel([call, AIMessage("DBRE-1 agrees with my advice.")])
    graph, _ = _react_graph(monkeypatch, model)
    assert agent.run_followup(graph, "compare DBRE-1", thread_id="t") == "DBRE-1 agrees with my advice."
    tool_result = next(m for m in model.seen[1] if isinstance(m, ToolMessage))
    assert "DBRE-1" in tool_result.content and "Raise parallel workers" in tool_result.content


def test_react_get_ticket_refuses_a_record_that_is_not_a_reference(monkeypatch):
    call = AIMessage("", tool_calls=[{"name": "get_ticket", "args": {"record_id": "DBRE-999"}, "id": "c1"}])
    model = ScriptedChatModel([call, AIMessage("done")])
    graph, _ = _react_graph(monkeypatch, model)
    agent.run_followup(graph, "show DBRE-999", thread_id="t")
    tool_result = next(m for m in model.seen[1] if isinstance(m, ToolMessage))
    assert "not one of this incident's references" in tool_result.content


def test_react_search_tool_returns_unvetted_candidates(monkeypatch):
    call = AIMessage("", tool_calls=[{"name": "search_runbooks", "args": {"query": "gtid gap"}, "id": "c1"}])
    model = ScriptedChatModel([call, AIMessage("found one")])
    graph, _ = _react_graph(monkeypatch, model)
    agent.run_followup(graph, "any ticket about gtid gaps?", thread_id="t")
    tool_result = next(m for m in model.seen[1] if isinstance(m, ToolMessage))
    assert tool_result.content.startswith("DBRE-1 | Resolved | Replica lag fix")


def test_react_tools_are_taken_away_after_max_rounds(monkeypatch):
    call = lambda n: AIMessage("", tool_calls=[{"name": "search_runbooks", "args": {"query": "q"}, "id": f"c{n}"}])
    model = ScriptedChatModel([call(1), call(2), AIMessage("final")])
    graph, _ = _react_graph(monkeypatch, model, overrides=["conversation.max_tool_rounds=2"])
    assert agent.run_followup(graph, "keep searching", thread_id="t") == "final"
    assert model.bound_tools == [(4, None), (4, None), (4, {"type": "none"})]   # the third turn may not call tools


def test_split_for_summary_never_cuts_a_tool_exchange():
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    messages = [HumanMessage("q0"), AIMessage("a0"), HumanMessage("q1"),
                AIMessage("", tool_calls=[{"name": "t", "args": {}, "id": "x"}]), ToolMessage("r", tool_call_id="x"),
                AIMessage("a1"), HumanMessage("q2"), AIMessage("a2")]
    assert [m.content for m in agent.split_for_summary(messages, keep_last=4)] == ["q1", "", "r", "a1"]
    assert [m.content for m in agent.split_for_summary(messages, keep_last=6)] == []


# The shell (step D): slash commands are plain code on top of the graph

def _shell(monkeypatch):
    llm_calls: list[dict] = []
    _fake_valid_incident(monkeypatch, llm_calls)
    ticket = {"id": 1, "title": "Replica lag fix", "category": "mysql", "content": "Raise parallel workers.",
              "metadata": {"jira_ref": "DBRE-1", "engine": "MySQL", "status": "Resolved"}, "score": 1.0}
    monkeypatch.setattr(agent, "query_candidates", lambda symptom, table_name, **kw: [ticket] if "tickets" in table_name else [])
    graph = build_incident_graph(CFG, checkpointer=MemorySaver())
    agent.run_incident("MySQL replica lag keeps growing", CFG, graph=graph, thread_id="t")
    return graph, llm_calls


def test_shell_commands_without_the_llm(monkeypatch):
    graph, llm_calls = _shell(monkeypatch)
    before = len(llm_calls)
    assert agent.run_command(graph, "t", CFG, "") == ("continue", None)
    assert agent.run_command(graph, "t", CFG, "exit") == ("exit", None)
    assert agent.run_command(graph, "t", CFG, "/new") == ("new", None)
    assert agent.run_command(graph, "t", CFG, "/help")[1] == agent.SHELL_HELP
    assert "DBRE-1" in agent.run_command(graph, "t", CFG, "/sources")[1]
    assert agent.run_command(graph, "t", CFG, "/compare DBRE-9")[1].startswith("'DBRE-9' is not one of")
    assert agent.run_command(graph, "t", CFG, "/search")[1] == "Usage: /search <text>"
    assert agent.run_command(graph, "t", CFG, "/nope")[1].startswith("Unknown command /nope")
    assert len(llm_calls) == before


def test_shell_compare_and_summary_go_through_the_conversation(monkeypatch):
    graph, llm_calls = _shell(monkeypatch)
    _, reply = agent.run_command(graph, "t", CFG, "/compare dbre-1")
    assert reply == "reply 2" and "Raise parallel workers." in llm_calls[-1]["prompt"]
    _, reply = agent.run_command(graph, "t", CFG, "/summary")
    assert reply == "reply 3" and "DBRE-1: Replica lag fix" in llm_calls[-1]["prompt"]
    assert agent.run_command(graph, "t", CFG, "plain question") == ("continue", "reply 4")


def test_shell_search_replaces_references_and_keeps_the_conversation(monkeypatch):
    graph, _ = _shell(monkeypatch)
    new_ticket = {"id": 2, "title": "Deadlock fix", "category": "mysql", "content": "Shorten transactions.",
                  "metadata": {"jira_ref": "DBRE-2", "engine": "MySQL", "status": "Resolved"}, "score": 1.0}
    monkeypatch.setattr(
        agent, "run_retrieval_and_gate",
        lambda text, cfg: ([new_ticket], [], RelevanceCheck(is_valid_db_issue=True, relevant_standard_id=None, relevant_jira_ids=["DBRE-2"])),
    )
    _, output = agent.run_command(graph, "t", CFG, "/search ERROR 1213 deadlock")
    assert "References updated" in output and "DBRE-2" in output
    values = graph.get_state({"configurable": {"thread_id": "t"}}).values
    assert "DBRE-2" in values["references"] and len(values["messages"]) == 2
    assert agent.run_command(graph, "t", CFG, "/compare DBRE-2")[1].startswith("reply")


# Web search in the guidance node (step E)

def test_guidance_redacts_the_symptom_before_the_web_search(monkeypatch):
    llm_calls: list[dict] = []
    _fake_valid_incident(monkeypatch, llm_calls)
    seen = {}

    def fake_web(prompt, system_instruction, allowed_domains, max_uses):
        seen.update(prompt=prompt, domains=allowed_domains, max_uses=max_uses)
        return {"text": "web answer", "sources": [{"title": "MySQL docs", "url": "https://dev.mysql.com/x"}], "errors": []}

    monkeypatch.setattr(agent, "call_claude_web_search", fake_web)
    cfg = load_config(environ={}, overrides=["web_search.enabled=true", "llm.provider=claude"])
    graph = build_incident_graph(cfg, checkpointer=MemorySaver())
    state = agent.run_incident("replica db01.prod.corp lag at 10.0.3.7 password=hunter2", cfg, graph=graph, thread_id="t")
    assert "hunter2" not in seen["prompt"] and "10.0.3.7" not in seen["prompt"] and "db01.prod.corp" not in seen["prompt"]
    assert seen["domains"] == cfg.web_search.domains and seen["max_uses"] == cfg.web_search.max_uses
    assert "https://dev.mysql.com/x" in state["guidance"] and "redacted" in state["guidance"]
    assert llm_calls == []                                            # the web-search call replaced the plain one
    assert "hunter2" not in graph.get_state({"configurable": {"thread_id": "t"}}).values["messages"][0].content


def test_web_search_is_skipped_for_gemini(monkeypatch):
    llm_calls: list[dict] = []
    _fake_valid_incident(monkeypatch, llm_calls)
    monkeypatch.setattr(agent, "call_claude_web_search", lambda **k: (_ for _ in ()).throw(AssertionError("no web search")))
    cfg = load_config(environ={}, overrides=["web_search.enabled=true", "llm.provider=gemini"])
    assert agent.run_incident("MySQL replica lag", cfg)["guidance"] == "reply 1"


def test_limit_tool_calls_drops_the_extra_calls_and_their_content_blocks():
    from langchain_core.messages import AIMessage
    calls = [{"name": "search_runbooks", "args": {"query": f"q{i}"}, "id": f"c{i}"} for i in range(3)]
    blocks = [{"type": "text", "text": "searching"}] + [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["args"]} for c in calls]
    limited = agent.limit_tool_calls(AIMessage(content=blocks, tool_calls=calls), 2)
    assert [c["id"] for c in limited.tool_calls] == ["c0", "c1"]
    assert [b.get("id") for b in limited.content if b["type"] == "tool_use"] == ["c0", "c1"]
    assert len(agent.limit_tool_calls(AIMessage("x", tool_calls=calls[:1]), 2).tool_calls) == 1


def test_react_tool_calls_are_capped_across_one_round(monkeypatch):
    many = AIMessage("", tool_calls=[{"name": "search_runbooks", "args": {"query": f"q{i}"}, "id": f"c{i}"} for i in range(5)])
    model = ScriptedChatModel([many, AIMessage("final")])
    graph, _ = _react_graph(monkeypatch, model, overrides=["conversation.max_tool_calls=2"])
    assert agent.run_followup(graph, "search a lot", thread_id="t") == "final"
    results = [m for m in model.seen[1] if isinstance(m, ToolMessage)]
    assert len(results) == 2
    assert model.bound_tools == [(4, None), (4, {"type": "none"})]   # the second turn had no calls left


def test_strip_old_thinking_keeps_only_the_current_questions_blocks():
    from langchain_core.messages import AIMessage, HumanMessage
    thinking = {"type": "thinking", "thinking": "hmm", "signature": "sig"}
    text = {"type": "text", "text": "answer"}
    messages = [HumanMessage("q0"), AIMessage(content=[thinking, text]), HumanMessage("q1"), AIMessage(content=[thinking, text])]
    cleaned = agent.strip_old_thinking(messages)
    assert cleaned[1].content == [text]
    assert cleaned[3].content == [thinking, text]
    assert messages[1].content == [thinking, text]      # the stored conversation is not changed


def test_budget_note_goes_in_a_trailing_message_not_the_system_prompt(monkeypatch):
    many = AIMessage("", tool_calls=[{"name": "search_runbooks", "args": {"query": "q"}, "id": "c1"}])
    model = ScriptedChatModel([many, AIMessage("final")])
    graph, _ = _react_graph(monkeypatch, model, overrides=["conversation.max_tool_calls=1"])
    agent.run_followup(graph, "search", thread_id="t")
    first_system, last_system = model.seen[0][0], model.seen[1][0]
    assert first_system == last_system and agent.TOOL_BUDGET_SPENT_NOTE not in str(last_system)
    assert model.seen[1][-1].content == agent.TOOL_BUDGET_SPENT_NOTE


def test_empty_final_answer_gets_a_fallback(monkeypatch):
    model = ScriptedChatModel([AIMessage(content=[{"type": "thinking", "thinking": "x", "signature": "s"}])])
    graph, _ = _react_graph(monkeypatch, model)
    assert agent.run_followup(graph, "anything", thread_id="t") == agent.EMPTY_ANSWER_MESSAGE
