"""Section 1 and 2 of the incident assistant as a LangGraph graph (E-017, steps 1-5).

Each node wraps the same step functions as run_retrieval_and_gate() and run_query() in
vectordb_rag_troubleshooting.py; the graph only decides the order. Design sketch: docs/incident-graph.md.
Section 3 (follow-ups, step B): every question is another run of the same graph on the same thread_id; the checkpointer
keeps the incident (references, messages, summary) between runs. The ReAct version of the follow-up is step C.

    python incident_agent_langgraph.py "MySQL replica lag keeps growing"
    python incident_agent_langgraph.py --draw
"""
import contextvars
import logging
import uuid
from typing import Annotated, Literal, TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage, RemoveMessage, ToolMessage, trim_messages
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import InjectedState, ToolNode
from langgraph.runtime import RunControl
from langgraph.types import Command, Send, interrupt

from config import AppConfig, load_config
from tenancy import current_tenant, tenant_scope
from dbre.engines import VERSION_QUESTIONS
from dbre.inventory import load_inventory
from addendum import compose_addendum, compose_addendum_page, to_addendum_row
from checks import DocumentCheck, TicketCheck
from document_check import check_document as run_document_check, compose_document_check
from helper.checkpoint_helper import build_checkpointer
from helper.claude_helper import call_claude_web_search
from helper.llm import call_llm
from helper.reranker_helper import is_reranker_enabled, is_reranker_installed
from live_check import LiveCheck, live_line
from ticket_check import check_ticket as run_ticket_check, compose_ticket_check
from vectordb_rag_troubleshooting import (
    GUIDANCE_SYSTEM_INSTRUCTION,
    VERSION_AMBIGUOUS,
    VERSION_PATTERNS,
    WEB_GUIDANCE_RULES,
    RelevanceCheck,
    SearchSource,
    build_cli_parser,
    build_compare_prompt,
    build_guidance_prompt,
    build_summary_prompt,
    check_relevance,
    compose_internal_references,
    compose_web_sources,
    detect_engine_family,
    detect_engine_version,
    parse_version_answer,
    query_sources,
    redact_secrets,
    run_search_and_gate,
    search_one_source,
    search_sources,
    select_approved,
    UNTRUSTED_NOTE,
    to_overrides,
    to_untrusted_block,
    verify_stores_ready,
    verify_target_available,
)

NO_INCIDENT_MESSAGE = "There is no open incident on this thread. Start with a symptom."
FOLLOWUP_TOOL_RULES = (
    "You can look things up with read-only tools. Use them only when the question needs internal records or a new "
    "search; otherwise answer from the conversation. Search results are unvetted candidates: say which record each "
    "statement comes from and that it may be outdated. Records returned by get_ticket are the gate-approved ones. "
    "The first answer in this conversation was told not to cite ticket numbers; that applied to it only. In follow-ups, "
    "always name the ID of every record you mention. " + UNTRUSTED_NOTE
)
TOOL_BUDGET_SPENT_NOTE = (
    "Your tool budget for this question is used up. Answer now from the results above, and say plainly which of the "
    "requested lookups were not run."
)
EMPTY_ANSWER_MESSAGE = "I could not finish this lookup within the tool budget. Ask again with a narrower question."
SUMMARY_PREFIX = "Summary of the earlier part of this incident conversation:\n"
OFF_TOPIC_MESSAGE = "Off-topic query detected: This assistant only handles database and cloud infrastructure troubleshooting."


def merge_hits(current: dict[str, list[dict]], new: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Reducer: parallel searches each return {source name: hits}; merging by key makes the result independent of finish order."""
    return {**current, **new}


class IncidentState(TypedDict, total=False):
    """What flows between the nodes; each node returns only the keys it sets."""
    tenant_id: str                                      # whose incident this is; every search and every later run on the thread uses it
    symptom: str
    chosen_sources: list[str]                           # input: the optional (checkbox) sources the request ticked
    searched: list[str]                                 # the sources this incident searched: every non-optional one plus the ticked ones
    engine: str | None
    engine_version: str | None                          # from the symptom, the inventory or the engineer's answer; None = unknown
    cluster: str | None                                 # the inventory cluster the symptom names, if exactly one
    ticket_check: TicketCheck                           # the check of the top approved ticket (absent when skipped or failed)
    ticket_check_id: str                                # that ticket's key
    ticket_live: str                                    # which copy of the ticket the check read (live_check.live_line), "" without a live lookup
    document_check: DocumentCheck                       # the check of the approved playbook (absent when skipped or failed)
    document_check_id: str                              # that playbook's standard_id
    document_live: str                                  # which copy of the playbook the check read
    addendum: list[dict]                                # approved records that were not checked, one row each (addendum.py)
    addendum_shown: int                                 # how many of those rows /more has already shown
    source: SearchSource                               # input of one search_source branch (set by Send)
    hits: Annotated[dict[str, list[dict]], merge_hits]  # written by the parallel searches
    ticket_hits: list[dict]
    document_hits: list[dict]
    gate: RelevanceCheck
    references: str
    source_rows: list[dict]                             # kb_sources rows of the approved records (lifecycle, owner)
    guidance: str
    rejection: str
    question: str                                       # a follow-up question; set on every follow-up run
    messages: Annotated[list[AnyMessage], add_messages]  # Section 2 and the follow-up conversation
    summary: str                                        # older messages, summarised by summarize_history
    reply: str                                          # the answer to the latest question


def to_history(messages: list[BaseMessage]) -> list[dict]:
    """LangChain messages as the {"role", "content"} turns that call_llm sends."""
    return [{"role": "user" if isinstance(m, HumanMessage) else "assistant", "content": m.content} for m in messages]


def select_window(messages: list[BaseMessage], max_messages: int) -> list[BaseMessage]:
    """The first exchange plus the newest messages, at most max_messages in all (same rule as IncidentSession)."""
    if len(messages) <= max_messages:
        return messages
    newest = trim_messages(
        messages[2:], max_tokens=max_messages - 2, token_counter=len, strategy="last", start_on="human",
    )
    return messages[:2] + newest


def split_for_summary(messages: list[BaseMessage], keep_last: int) -> list[BaseMessage]:
    """The messages a summary replaces: everything after the first exchange except the newest turns.
    The cut sits before a human message, so a tool call is never separated from its tool result."""
    start = max(2, len(messages) - keep_last)
    while start < len(messages) and not isinstance(messages[start], HumanMessage):
        start += 1
    return messages[2:start] if start < len(messages) else []


def limit_tool_calls(message: AIMessage, allowed: int) -> AIMessage:
    """Keeps the first `allowed` tool calls of a model turn. The dropped calls also leave the content blocks, because
    Claude rejects a tool_use block that has no tool result."""
    if len(message.tool_calls) <= allowed:
        return message
    kept = message.tool_calls[:allowed]
    kept_ids = {call["id"] for call in kept}
    content = message.content
    if isinstance(content, list):
        content = [b for b in content if not (isinstance(b, dict) and b.get("type") == "tool_use" and b.get("id") not in kept_ids)]
    return AIMessage(content=content, tool_calls=kept, id=message.id)


def strip_old_thinking(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Claude signs each thinking block against the system prompt and tools of its own request, so blocks from earlier
    questions (whose system prompt may have differed, for example before a summary) are rejected. Only the current
    question's blocks, which a tool loop needs, are kept; the API ignores earlier ones anyway."""
    last_human = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1)
    cleaned = []
    for i, message in enumerate(messages):
        if i < last_human and isinstance(message, AIMessage) and isinstance(message.content, list):
            blocks = [b for b in message.content if not (isinstance(b, dict) and b.get("type") in ("thinking", "redacted_thinking"))]
            message = AIMessage(content=blocks, tool_calls=message.tool_calls, id=message.id)
        cleaned.append(message)
    return cleaned


def to_text(content) -> str:
    """Message content as plain text (Claude returns a list of blocks when it has used a tool)."""
    if isinstance(content, str):
        return content
    return "".join(block.get("text", "") for block in content if isinstance(block, dict) and block.get("type") == "text")


def split_approved(approved: dict[str, list[dict]]) -> tuple[dict | None, list[dict]]:
    """Section 1 shows the playbook and the tickets: (the approved playbook or None, the approved tickets)."""
    return next(iter(approved.get("documents", [])), None), approved.get("tickets", [])


def to_candidate_line(hit: dict) -> str:
    meta = hit["metadata"]
    record_id = meta.get("jira_ref") or meta.get("standard_id") or "N/A"
    status = f" | {meta['status']}" if meta.get("status") else ""
    return f"{record_id}{status} | {hit['title']}: {hit['content'][:300].strip()}"


def build_followup_tools(cfg: AppConfig) -> list:
    """The read-only tools of the follow-up agent. None of them writes anything, and none changes this incident's references."""
    sources_list = search_sources(cfg)
    sources = {source.name: source for source in sources_list}

    def engine_of(text: str) -> str | None:
        return detect_engine_family(text) if cfg.retrieval.engine_filter.enabled else None

    @tool
    def search_runbooks(query: str) -> str:
        """Search past tickets (runbooks) with a new query. Returns unvetted candidates: id, status, title, excerpt."""
        hits = search_one_source(cfg, sources["tickets"], query, engine_of(query))
        return to_untrusted_block("\n".join(to_candidate_line(hit) for hit in hits)) if hits else "No matching tickets."

    @tool
    def search_playbooks(query: str) -> str:
        """Search the standard playbooks with a new query. Returns unvetted candidates: id, title, excerpt."""
        hits = search_one_source(cfg, sources["documents"], query, engine_of(query))
        return to_untrusted_block("\n".join(to_candidate_line(hit) for hit in hits)) if hits else "No matching playbooks."

    @tool
    def get_ticket(record_id: str, state: Annotated[dict, InjectedState]) -> str:
        """The full text of one reference of this incident (ticket or playbook ID, for example DBRE-104), as stored."""
        wanted = record_id.strip().upper()
        standard, tickets = split_approved(select_approved(state["gate"], sources_list, state["hits"]))
        for record in ([standard] if standard else []) + tickets:
            meta = record["metadata"]
            if wanted in (str(meta.get("jira_ref", "")).upper(), str(meta.get("standard_id", "")).upper()):
                return to_untrusted_block(compose_internal_references(
                    record if standard is record else None, [] if standard is record else [record],
                    engine=state.get("engine"), stale_after_days=cfg.display.stale_after_days,
                ))
        ids = ", ".join(r["metadata"].get("jira_ref") or r["metadata"].get("standard_id") for r in ([standard] if standard else []) + tickets)
        return f"'{record_id}' is not one of this incident's references ({ids or 'none'}). Use search_runbooks or search_playbooks."

    @tool
    def new_search(text: str) -> str:
        """Run a full new retrieval and relevance gate for another symptom (for example a new error found). Returns its approved records; this incident's own references stay unchanged."""
        hits, decision = run_search_and_gate(text, cfg)
        if not decision.is_valid_db_issue:
            return "That text is not a database issue; nothing was approved."
        standard, tickets = split_approved(select_approved(decision, sources_list, hits))
        return to_untrusted_block(compose_internal_references(
            standard, tickets, engine=engine_of(text), stale_after_days=cfg.display.stale_after_days,
        ))

    return [search_runbooks, search_playbooks, get_ticket, new_search]


def build_incident_graph(cfg: AppConfig, with_guidance: bool = True, sources: list[SearchSource] | None = None,
                         checkpointer=None, live: LiveCheck | None = None):
    """Wires the nodes and edges; cfg is captured by each node so the state stays small.

    with_guidance=False makes the guidance node a no-op, so the evals (which score retrieval and the gate only)
    finish every run normally without spending an LLM call per case.
    sources defaults to search_sources(cfg); tests pass more to show that the graph does not change.
    checkpointer keeps one incident per thread_id between runs; follow-ups need it (the evals run without one).
    live looks the approved records up at Jira and Confluence before the checks (A6b); used only when checks.live_check is on."""
    sources = search_sources(cfg) if sources is None else sources

    def refresh_record(record: dict) -> dict:
        return live.refresh(record) if live and cfg.checks.live_check else record

    def route_start(state: IncidentState) -> Literal["plan", "no_incident", "followup", "ask"]:
        """A first run carries a symptom; every later run on the same thread carries a question."""
        if not state.get("question"):
            return "plan"
        if "gate" not in state or not state["gate"].is_valid_db_issue:
            return "no_incident"
        return "ask" if cfg.conversation.followup_mode == "react" else "followup"

    def active_sources(state: IncidentState) -> list[SearchSource]:
        """Every non-optional source plus the optional ones the request ticked."""
        chosen = set(state.get("chosen_sources") or [])
        return [source for source in sources if not source.optional or source.name in chosen]

    def plan(state: IncidentState) -> IncidentState:
        """Engine detection: the one thing every search needs to agree on; and which sources this incident searches."""
        engine_on = cfg.retrieval.engine_filter.enabled
        return {"engine": detect_engine_family(state["symptom"]) if engine_on else None,
                "searched": [source.name for source in active_sources(state)]}

    def fan_out(state: IncidentState) -> list[Send]:
        """One search_source branch per searched source; LangGraph runs them in parallel."""
        return [Send("search_source", {**state, "source": source}) for source in active_sources(state)]

    def search_source(state: IncidentState) -> IncidentState:
        source = state["source"]
        return {"hits": {source.name: search_one_source(cfg, source, state["symptom"], state["engine"])}}

    def join(state: IncidentState) -> IncidentState:
        """All searches are done: expose the two sources the gate and Section 1 read today under their own keys."""
        return {"ticket_hits": state["hits"].get("tickets", []), "document_hits": state["hits"].get("documents", [])}

    def gate(state: IncidentState) -> IncidentState:
        """RelevanceCheck: database issue or not, which tickets solve it, at most one playbook."""
        decision = check_relevance(
            state["symptom"],
            sources=active_sources(state),
            hits=state["hits"],
            implementation=cfg.gate.implementation,
            langchain_model=cfg.gate.langchain_model,
            llm_provider=cfg.llm.provider,
        )
        return {"gate": decision}

    def route_after_gate(state: IncidentState) -> Literal["ensure_version", "reject"]:
        return "ensure_version" if state["gate"].is_valid_db_issue else "reject"

    can_ask_version = checkpointer is not None and cfg.checks.ask_version   # interrupt() needs a checkpointer

    inventory = load_inventory(cfg.checks.inventory_file)

    def ensure_version(state: IncidentState) -> IncidentState:
        """The database version: typed in the symptom, else from the inventory cluster the symptom names, else asked
        of the engineer (only when the symptom has none or two). After the gate, so an off-topic question never gets a prompt."""
        engine = state.get("engine")
        update: IncidentState = {}
        cluster = inventory.find(state["symptom"]).cluster   # a name that matches two clusters counts as no match
        if cluster and engine is None:
            engine = update["engine"] = cluster.engine       # "orders-db is lagging": the inventory knows the engine
        if cluster and cluster.engine == engine:
            update["cluster"] = cluster.name
        if engine not in VERSION_PATTERNS:   # no checks for this engine (or none detected): nothing to ask
            return update
        version = detect_engine_version(state["symptom"], engine)
        if version not in (None, VERSION_AMBIGUOUS):
            return {**update, "engine_version": version}
        if cluster and cluster.engine == engine and cluster.version:
            return {**update, "engine_version": cluster.version}
        if not can_ask_version:
            return {**update, "engine_version": None}
        reason = "ambiguous" if version == VERSION_AMBIGUOUS else "missing"
        # the node runs again from the top when resumed; the detection above is cheap and gives the same result
        answer = interrupt({"needs_version": True, "engine": engine, "reason": reason, "question": VERSION_QUESTIONS[reason].format(engine=engine)})
        return {**update, "engine_version": parse_version_answer(answer)}

    def check_top_ticket(state: IncidentState) -> IncidentState:
        """Design 8a step 4: one LLM call on the top gate-approved ticket. It only adds to Section 1, so a failed call
        leaves the answer as it was."""
        if not (with_guidance and cfg.checks.ticket_check):
            return {}
        _, tickets = split_approved(select_approved(state["gate"], sources, state["hits"]))
        if not tickets:
            return {}
        record = refresh_record(tickets[0])
        try:
            check = run_ticket_check(record, state["symptom"], state.get("engine"), state.get("engine_version"),
                                     cfg.llm.provider, llm=call_llm)
        except Exception as error:   # noqa: BLE001 (a provider error, a refusal or a bad schema must not stop the incident)
            logging.warning("ticket check failed for %s: %s", record["metadata"].get("jira_ref"), error)
            return {}
        return {"ticket_check": check, "ticket_check_id": record["metadata"].get("jira_ref", "N/A"), "ticket_live": live_line(record)}

    def check_top_document(state: IncidentState) -> IncidentState:
        """Design 8a step 5: does the approved playbook apply to the engineer's version? One LLM call unless `applies_to`
        already rules it out. Like the ticket check, it only adds to Section 1."""
        if not (with_guidance and cfg.checks.document_check):
            return {}
        standard, _ = split_approved(select_approved(state["gate"], sources, state["hits"]))
        if not standard:
            return {}
        record = refresh_record(standard)
        try:
            check = run_document_check(record, state["symptom"], state.get("engine"), state.get("engine_version"),
                                       cfg.llm.provider, cfg.display.stale_after_days, llm=call_llm)
        except Exception as error:   # noqa: BLE001 (a provider error, a refusal or a bad schema must not stop the incident)
            logging.warning("document check failed for %s: %s", record["metadata"].get("standard_id"), error)
            return {}
        return {"document_check": check, "document_check_id": record["metadata"].get("standard_id", "N/A"), "document_live": live_line(record)}

    def references(state: IncidentState) -> IncidentState:
        """Section 1: only what the gate picked from the retrieved candidates, shown as stored; the ticket check
        (design 8a) is appended below it when it ran."""
        matched_standard, verified_jiras = split_approved(select_approved(state["gate"], sources, state["hits"]))
        rows: list[dict] = []
        if state.get("ticket_check") and len(verified_jiras) > 1:   # the top ticket is checked; the others get one line each
            rows = [to_addendum_row(record) for record in verified_jiras[1:]]
            verified_jiras = verified_jiras[:1]
        text = compose_internal_references(
            matched_standard,
            verified_jiras,
            engine=state["engine"],
            stale_after_days=cfg.display.stale_after_days,
        )
        if state.get("ticket_check"):
            text += "\n" + compose_ticket_check(state["ticket_check_id"], state["ticket_check"], state.get("ticket_live", ""))
        if state.get("document_check"):
            text += "\n" + compose_document_check(state["document_check_id"], state["document_check"], state.get("document_live", ""))
        text += compose_addendum(rows, 0, cfg.display.page_size)
        return {"references": text, "addendum": rows, "addendum_shown": min(len(rows), cfg.display.page_size)}

    def lookup_sources(state: IncidentState) -> IncidentState:
        """kb_sources: link, lifecycle and owner of the records the gate approved (Postgres targets only)."""
        return {"source_rows": query_sources(state["gate"].all_ids(), store=cfg.store)}

    def guidance(state: IncidentState) -> IncidentState:
        """Section 2: general model knowledge from the symptom only, so a stale runbook cannot leak in.
        With web search on (Claude only) the symptom is redacted first and only allowlisted sites are searched."""
        if not with_guidance:
            return {}
        if cfg.web_search.enabled and cfg.llm.provider == "claude":
            safe_symptom, redactions = redact_secrets(state["symptom"])
            prompt = build_guidance_prompt(safe_symptom)
            result = call_claude_web_search(
                prompt=prompt,
                system_instruction=GUIDANCE_SYSTEM_INSTRUCTION + " " + WEB_GUIDANCE_RULES,
                allowed_domains=cfg.web_search.domains,
                max_uses=cfg.web_search.max_uses,
            )
            # Follow-ups stay plain: the conversation keeps the answer text with its source list, not the search blocks
            answer = result["text"] + "\n" + compose_web_sources(result["sources"], result["errors"], redactions)
        else:
            prompt = build_guidance_prompt(state["symptom"])
            answer = call_llm(
                prompt=prompt,
                system_instruction=GUIDANCE_SYSTEM_INSTRUCTION,
                temperature=0.1,
                provider=cfg.llm.provider,
            )
        return {"guidance": answer, "messages": [HumanMessage(prompt), AIMessage(answer)]}

    def no_incident(state: IncidentState) -> IncidentState:
        """A question on a thread with no approved incident (new thread, or the symptom was rejected)."""
        return {"reply": state.get("rejection", NO_INCIDENT_MESSAGE)}

    def followup(state: IncidentState) -> IncidentState:
        """Section 3, plain mode: one question about this incident, answered by one LLM call. Internal records are not injected; they stay in Section 1."""
        window = select_window(state.get("messages", []), cfg.conversation.max_history_messages)
        system_instruction = GUIDANCE_SYSTEM_INSTRUCTION
        if state.get("summary"):
            system_instruction += "\n\n" + SUMMARY_PREFIX + state["summary"]
        reply = call_llm(
            prompt=state["question"],
            history=to_history(window),
            system_instruction=system_instruction,
            temperature=0.1,
            provider=cfg.llm.provider,
        )
        return {"reply": reply, "messages": [HumanMessage(state["question"]), AIMessage(reply)]}

    tools = build_followup_tools(cfg)

    def ask(state: IncidentState) -> IncidentState:
        """Section 3, react mode: the question enters the conversation, then the agent decides whether to use a tool."""
        return {"messages": [HumanMessage(state["question"])]}

    def agent(state: IncidentState) -> IncidentState:
        """One model turn: answer, or call tools. After max_tool_rounds or max_tool_calls tool use is switched off (tool_choice none) to force an answer; calls beyond the budget are dropped."""
        messages = state["messages"]
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        turn_calls = [m for m in messages[last_human:] if isinstance(m, AIMessage) and m.tool_calls]
        calls_left = cfg.conversation.max_tool_calls - sum(len(m.tool_calls) for m in turn_calls)
        agent_model = init_chat_model(cfg.conversation.agent_model)
        tools_allowed = len(turn_calls) < cfg.conversation.max_tool_rounds and calls_left > 0
        # The tools list stays the same on every turn (Claude binds its thinking blocks to it); an exhausted budget forbids calls instead
        model = agent_model.bind_tools(tools) if tools_allowed else agent_model.bind_tools(tools, tool_choice={"type": "none"})
        system = GUIDANCE_SYSTEM_INSTRUCTION + "\n\n" + FOLLOWUP_TOOL_RULES
        if state.get("summary"):
            system += "\n\n" + SUMMARY_PREFIX + state["summary"]
        window = strip_old_thinking(select_window(messages, cfg.conversation.max_history_messages))
        if not tools_allowed:   # a trailing message, not the system prompt: Claude binds thinking blocks to the system prompt and tools
            window = [*window, HumanMessage(TOOL_BUDGET_SPENT_NOTE)]
        answer = limit_tool_calls(model.invoke([("system", system), *window]), max(calls_left, 0))
        update: IncidentState = {"messages": [answer]}
        if not answer.tool_calls:
            update["reply"] = to_text(answer.content).strip() or EMPTY_ANSWER_MESSAGE
        return update

    def route_after_followup(state: IncidentState) -> Literal["summarize_history", "__end__"]:
        too_long = len(state.get("messages", [])) > cfg.conversation.summarize_after
        return "summarize_history" if too_long else END

    def route_after_agent(state: IncidentState) -> Literal["tools", "summarize_history", "__end__"]:
        return "tools" if state["messages"][-1].tool_calls else route_after_followup(state)

    def summarize_history(state: IncidentState) -> IncidentState:
        """Long conversation: summarise the middle (not the first exchange, not the newest messages) and remove it."""
        messages = state["messages"]
        old = split_for_summary(messages, cfg.conversation.keep_last_messages)
        if not old:
            return {}
        previous = f"{state['summary']}\n\n" if state.get("summary") else ""
        transcript = "\n".join(f"{m.type}: {m.content}" for m in old)
        summary = call_llm(
            prompt=(
                "Summarise this part of a database incident conversation in under 150 words: symptoms, findings, "
                f"actions suggested, open questions.\n\n{previous}{transcript}"
            ),
            temperature=0.1,
            provider=cfg.llm.provider,
        )
        return {"summary": summary, "messages": [RemoveMessage(id=m.id) for m in old]}

    def reject(state: IncidentState) -> IncidentState:
        return {"rejection": OFF_TOPIC_MESSAGE}

    graph = StateGraph(IncidentState)
    graph.add_node("plan", plan)
    graph.add_node("no_incident", no_incident)
    graph.add_node("followup", followup)
    graph.add_node("ask", ask)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("summarize_history", summarize_history)
    graph.add_node("lookup_sources", lookup_sources)
    graph.add_node("search_source", search_source)
    graph.add_node("join", join)
    graph.add_node("gate", gate)
    graph.add_node("ensure_version", ensure_version)
    graph.add_node("check_top_ticket", check_top_ticket)
    graph.add_node("check_top_document", check_top_document)
    graph.add_node("references", references)
    graph.add_node("guidance", guidance)
    graph.add_node("reject", reject)

    graph.add_conditional_edges(START, route_start, ["plan", "no_incident", "followup", "ask"])
    graph.add_conditional_edges("plan", fan_out, ["search_source"])
    graph.add_edge("search_source", "join")
    graph.add_edge("join", "gate")
    graph.add_conditional_edges("gate", route_after_gate, {"ensure_version": "ensure_version", "reject": "reject"})
    graph.add_edge("ensure_version", "check_top_ticket")
    graph.add_edge("check_top_ticket", "check_top_document")
    graph.add_edge("check_top_document", "references")
    graph.add_edge("references", "lookup_sources")
    graph.add_edge("lookup_sources", "guidance")
    graph.add_edge("guidance", END)
    graph.add_edge("reject", END)
    graph.add_edge("no_incident", END)
    graph.add_conditional_edges("followup", route_after_followup, {"summarize_history": "summarize_history", END: END})
    graph.add_edge("ask", "agent")
    graph.add_conditional_edges("agent", route_after_agent, {"tools": "tools", "summarize_history": "summarize_history", END: END})
    graph.add_edge("tools", "agent")
    graph.add_edge("summarize_history", END)
    return graph.compile(checkpointer=checkpointer)


# The worker sets one RunControl per run here; asking it to drain stops the graph at the next step boundary with the
# checkpoint saved (cancel, or a SIGTERM during a deploy). Unset (CLI, evals, synchronous API): the run goes to the end.
run_control: contextvars.ContextVar[RunControl | None] = contextvars.ContextVar("run_control", default=None)
run_label: contextvars.ContextVar[str | None] = contextvars.ContextVar("run_label", default=None)   # the run id; stamped on its checkpoints


def invoke_graph(graph, graph_input, thread_id: str):
    """graph.invoke on the thread, stoppable between steps by the current run_control (raises GraphDrained). The run's id
    goes into the checkpoint metadata, so a later attempt can tell which run left steps pending. The tenant goes there too and
    into the trace tags (build tracker A10)."""
    tenant = current_tenant()
    # metadata and tags go to the LangSmith run and every child run under it (the `@traceable` steps too): filter traces by tenant
    config = {"configurable": {"thread_id": thread_id}, "metadata": {"run_id": run_label.get(), "tenant_id": tenant}, "tags": [f"tenant:{tenant}"]}
    owner = graph.get_state({"configurable": {"thread_id": thread_id}}).values.get("tenant_id") if graph.checkpointer else None
    if owner is not None and owner != tenant:
        raise PermissionError(f"Thread {thread_id} belongs to another tenant.")   # callers answer 404: never confirm the thread exists
    return graph.invoke(graph_input, config=config, control=run_control.get())


def has_pending_steps(graph, thread_id: str, run_id: str) -> bool:
    """True when this run was stopped part-way (drained, or its worker died) and can continue from its checkpoint. Steps
    left by another run (a cancelled one) are not continued, and a thread waiting for the version answer needs the answer."""
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    return bool(snapshot.next) and not snapshot.interrupts and snapshot.metadata.get("run_id") == run_id


def continue_incident(graph, thread_id: str) -> IncidentState:
    """Carries on a stopped run from its last checkpoint; nothing already done is run again."""
    return invoke_graph(graph, None, thread_id)


def run_incident(symptom: str, cfg: AppConfig, graph=None, thread_id: str = "incident-1", chosen_sources: list[str] | None = None) -> IncidentState:
    """One incident through the graph (Sections 1 and 2). Pass a graph built with a checkpointer to ask follow-ups later.
    chosen_sources: the optional (checkbox) sources to search as well; the choice is part of the graph input, so it is in the trace."""
    graph = graph or build_incident_graph(cfg)
    return invoke_graph(graph, {"symptom": symptom, "tenant_id": current_tenant(), "chosen_sources": chosen_sources or []}, thread_id)


def pending_question(state: dict) -> dict | None:
    """The version question a run stopped at (`needs_version`, `engine`, `reason`, `question`), or None when it finished."""
    interrupts = state.get("__interrupt__")
    return interrupts[0].value if interrupts else None


def saved_question(graph, thread_id: str) -> dict | None:
    """The same question for a thread that is waiting from an earlier session or request."""
    interrupts = graph.get_state({"configurable": {"thread_id": thread_id}}).interrupts
    return interrupts[0].value if interrupts else None


def resume_incident(graph, thread_id: str, version: str | None) -> IncidentState:
    """Answer the version question ("8.0.36", or anything without a number for "I don't know") and run on to Section 2."""
    return invoke_graph(graph, Command(resume=version or ""), thread_id)


def run_followup(graph, question: str, thread_id: str = "incident-1") -> str:
    """One follow-up question on an open incident; the checkpointer supplies the incident and its conversation."""
    result = invoke_graph(graph, {"question": question}, thread_id)
    return result["reply"]


# The command-line shell. Slash commands are plain code, not something the LLM routes: they are exact and free.
SHELL_HELP = (
    "Follow-up questions continue this incident. Commands:\n"
    "  /sources          show Section 1 (the internal references) again\n"
    "  /search <text>    run a new search and gate; the references of this incident are replaced\n"
    "  /compare <ID>     send one reference (ticket or playbook ID) to the AI and compare it with its advice\n"
    "  /summary          summarise this incident for a ticket or postmortem\n"
    "  /more             show the next page of the approved records that were not checked\n"
    "  /new              start a new incident\n"
    "  /help             this list\n"
    "  exit              quit"
)


def replace_references(graph, thread_id: str, text: str, cfg: AppConfig) -> str:
    """/search: new retrieval and gate for `text`; on success the thread's references are replaced (the conversation stays)."""
    hits, decision = run_search_and_gate(text, cfg)
    if not decision.is_valid_db_issue:
        return "That search looks off-topic, so the references were not changed."
    engine = detect_engine_family(text) if cfg.retrieval.engine_filter.enabled else None
    standard, tickets = split_approved(select_approved(decision, search_sources(cfg), hits))
    references = compose_internal_references(standard, tickets, engine=engine, stale_after_days=cfg.display.stale_after_days)
    update = {
        "engine": engine, "hits": hits, "ticket_hits": hits.get("tickets", []), "document_hits": hits.get("documents", []),
        "gate": decision, "references": references, "source_rows": query_sources(decision.all_ids(), store=cfg.store),
        "addendum": [], "addendum_shown": 0,   # a new search lists every approved ticket in full, so nothing is left for /more
    }
    graph.update_state({"configurable": {"thread_id": thread_id}}, update, as_node="guidance")   # guidance -> END: nothing pending
    return f"References updated for: {text}\n\n{references}"


def show_more(graph, thread_id: str, state: IncidentState, cfg: AppConfig) -> str:
    """/more: the next page of the addendum. No LLM, nothing fetched again; the position is kept in the thread."""
    rows, shown = state.get("addendum", []), state.get("addendum_shown", 0)
    page = compose_addendum_page(rows, shown, cfg.display.page_size)
    if not page:
        return "No more related records."
    graph.update_state({"configurable": {"thread_id": thread_id}},
                       {"addendum_shown": min(len(rows), shown + cfg.display.page_size)}, as_node="guidance")
    return "Other approved records (not checked, no AI used):\n" + page


def run_command(graph, thread_id: str, cfg: AppConfig, line: str) -> tuple[str, str | None]:
    """One line typed after Section 2. Returns (action, output); action is "continue", "new" or "exit". Never calls input()."""
    text = line.strip()
    if not text:
        return "continue", None
    if text.lower() in ("exit", "quit", "q"):
        return "exit", None
    if not text.startswith("/"):
        return "continue", run_followup(graph, text, thread_id)

    command, _, arg = text.partition(" ")
    command, arg = command.lower(), arg.strip()
    state = graph.get_state({"configurable": {"thread_id": thread_id}}).values
    if command == "/new":
        return "new", None
    if command == "/help":
        return "continue", SHELL_HELP
    if command == "/sources":
        return "continue", state["references"]
    if command == "/more":
        return "continue", show_more(graph, thread_id, state, cfg)
    if command == "/search":
        return "continue", replace_references(graph, thread_id, arg, cfg) if arg else "Usage: /search <text>"
    standard, tickets = split_approved(select_approved(state["gate"], search_sources(cfg), state["hits"]))
    records = ([standard] if standard else []) + tickets
    if command == "/compare":
        wanted = arg.upper()
        record = next((r for r in records if wanted in (str(r["metadata"].get("jira_ref", "")).upper(), str(r["metadata"].get("standard_id", "")).upper())), None)
        if record is None:
            ids = ", ".join(r["metadata"].get("jira_ref") or r["metadata"].get("standard_id") for r in records) or "none"
            return "continue", f"'{arg}' is not one of this incident's references ({ids}). Use /sources to see them."
        return "continue", run_followup(graph, build_compare_prompt(record), thread_id)
    if command == "/summary":
        labels = [f"{r['metadata'].get('jira_ref') or r['metadata'].get('standard_id')}: {r['title']}" for r in records]
        return "continue", run_followup(graph, build_summary_prompt(labels), thread_id)
    return "continue", f"Unknown command {command}.\n" + SHELL_HELP


def ask_symptom() -> str | None:
    """The symptom of the next incident, or None to quit."""
    try:
        symptom = input("\nEnter the symptom of the database error: ").strip()
    except EOFError:
        return None
    return None if not symptom or symptom.lower() in ("exit", "quit", "q") else symptom


def show_incident(state: IncidentState, cfg: AppConfig) -> bool:
    """Prints Sections 1 and 2 (or the rejection). Returns False when there is no incident to follow up."""
    if "rejection" in state:
        print("\n" + state["rejection"])
        return False
    print("\n" + state["references"])
    use_web = cfg.web_search.enabled and cfg.llm.provider == "claude"
    guidance_label = "general model knowledge + allowlisted web sources" if use_web else "general model knowledge"
    print(f"\n=== SECTION 2: AI GUIDANCE ({guidance_label}, NOT verified against internal sources) ===\n")
    print(state["guidance"])
    print("\n=== SECTION 3: CONVERSATION ===")
    print(SHELL_HELP)
    return True


def run_conversation(graph, thread_id: str, cfg: AppConfig) -> str:
    """Reads lines until /new or exit. Returns "new" or "exit"."""
    while True:
        try:
            line = input("\n[follow-up] > ")
        except EOFError:
            return "exit"
        action, output = run_command(graph, thread_id, cfg, line)
        if output:
            print("\n" + output)
        if action in ("new", "exit"):
            return action


def answer_version_question(graph, thread_id: str, pending: dict, ask=input) -> IncidentState:
    """Asks the engineer the version question until the graph has none left; returns the finished state."""
    while pending:
        try:
            answer = ask(f"\n{pending['question']} ")
        except EOFError:
            answer = ""
        state = resume_incident(graph, thread_id, answer)
        pending = pending_question(state)
    return state


def run_shell(cfg: AppConfig, graph, first_symptom: str | None = None, resume_thread: str | None = None) -> None:
    """One incident per symptom, each on its own thread, then its follow-up conversation.
    resume_thread reopens an incident saved by the postgres checkpointer instead of starting a new one."""
    if resume_thread:
        saved = graph.get_state({"configurable": {"thread_id": resume_thread}}).values
        if not saved:
            print(f"No saved incident named {resume_thread} (conversation.checkpointer must be postgres).")
            return
        waiting = saved_question(graph, resume_thread)
        if waiting:   # the earlier session stopped at the version question
            saved = answer_version_question(graph, resume_thread, waiting)
        if show_incident(saved, cfg) and run_conversation(graph, resume_thread, cfg) == "exit":
            print("Exiting the incident assistant.")
            return
        print("\n" + "-" * 65)
    symptom = None if resume_thread else first_symptom
    symptom = symptom or ask_symptom()
    while symptom:
        thread_id = f"incident-{uuid.uuid4().hex[:8]}"
        print(f"Incident thread: {thread_id} (reopen later with --resume {thread_id} and conversation.checkpointer=postgres)")
        state = run_incident(symptom, cfg, graph=graph, thread_id=thread_id)
        if pending := pending_question(state):
            state = answer_version_question(graph, thread_id, pending)
        if show_incident(state, cfg) and run_conversation(graph, thread_id, cfg) == "exit":
            break
        print("\n" + "-" * 65)
        symptom = ask_symptom()
    print("Exiting the incident assistant.")


def parse_cli_args(argv: list[str] | None = None):
    parser = build_cli_parser(
        prog="incident_agent_langgraph.py",
        description="DBRE incident assistant as a LangGraph graph. Defaults come from config/default.yaml; "
                    "environment variables and these flags override them.",
        epilog='Example:  python incident_agent_langgraph.py --llm-provider claude --set conversation.followup_mode=react "MySQL replica lag keeps growing"',
    )
    parser.add_argument("symptom", nargs="*", help="Symptom of the first incident (asked for when left out).")
    parser.add_argument("--draw", action="store_true", help="Print the graph as a Mermaid diagram and exit.")
    parser.add_argument("--resume", metavar="THREAD", help="Reopen a saved incident (needs --set conversation.checkpointer=postgres).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_cli_args(argv)
    cfg = load_config(overrides=to_overrides(args))
    if args.draw:
        print(build_incident_graph(cfg).get_graph().draw_mermaid())
        return
    verify_target_available(cfg.store.target)
    if cfg.reranker.enabled and not is_reranker_installed():
        print("Note: the reranker needs `pip install -r requirements-reranker.txt`. Continuing without it.")
    if cfg.web_search.enabled and cfg.llm.provider != "claude":
        print("Note: web search needs the Claude provider (Gemini search grounding has no domain allowlist). Continuing without it.")
    reranker_state = "BGE" if is_reranker_enabled(cfg.reranker.enabled) else "OFF"
    print(f"Active Vector DB Target: {cfg.store.target.upper()} | LLM Provider: {cfg.llm.provider.upper()} | "
          f"Reranker: {reranker_state} | Follow-ups: {cfg.conversation.followup_mode} | Checkpointer: {cfg.conversation.checkpointer}")
    verify_stores_ready(store=cfg.store)
    graph = build_incident_graph(cfg, checkpointer=build_checkpointer(cfg))
    with tenant_scope(cfg.tenancy.default_tenant):
        run_shell(cfg, graph, first_symptom=" ".join(args.symptom).strip() or None, resume_thread=args.resume)


if __name__ == "__main__":
    main()
