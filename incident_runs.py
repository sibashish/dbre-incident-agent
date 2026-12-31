"""What one request does, shared by the API (answers at once) and the worker (runs it from the queue): the request
models, the checks that turn a bad request into a 404 or 409, and the call into the incident graph."""
import uuid
from datetime import datetime, timezone

from pydantic import BaseModel, Field

from config import AppConfig, load_config, resolve_control_target
from helper.vector_database_helper_gemini import LEGACY_TENANT
from tenancy import current_tenant, tenant_scope
from helper.run_store import PostgresRunStore
from incident_agent_langgraph import (continue_incident, has_pending_steps, pending_question, resume_incident, run_command,
                                      run_incident, saved_question)
from vectordb_rag_troubleshooting import to_pg_table_name

MAX_TEXT_CHARS = 4000


class SymptomRequest(BaseModel):
    symptom: str = Field(min_length=3, max_length=MAX_TEXT_CHARS)
    sources: list[str] = Field(default_factory=list, max_length=20, description="The boxes with a checkbox that are ticked (GET /sources); the always-searched boxes need no entry.")


class MessageRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS, description="A follow-up question, or /sources, /more, /search <text>, /compare <ID>, /summary.")


class VersionRequest(BaseModel):
    version: str = Field(max_length=40, description='A version such as "8.0.36"; anything without a number means "I don\'t know".')


class IncidentResponse(BaseModel):
    thread_id: str
    is_incident: bool = Field(description="False when the gate rejected the symptom as off-topic; there is nothing to follow up then.")
    needs_version: bool = Field(False, description="True while the incident waits for the database version: answer with POST /incidents/{thread_id}/version. No references or guidance yet.")
    version_question: str | None = None
    rejection: str | None = None
    references: str | None = Field(None, description="Section 1: internal playbook and tickets, verbatim, with staleness warnings.")
    guidance: str | None = Field(None, description="Section 2: general model knowledge, not verified against internal sources.")


class MessageResponse(BaseModel):
    thread_id: str
    reply: str


class RunAccepted(BaseModel):
    run_id: str
    thread_id: str
    status: str = Field(description="queued. Poll GET /runs/{run_id} until it is done, failed or cancelled.")


class RunStatus(BaseModel):
    run_id: str
    thread_id: str
    kind: str
    status: str
    result: IncidentResponse | MessageResponse | None = Field(None, description="The same body the synchronous endpoint returns; set when status is done.")
    error: dict | None = Field(None, description="status and detail of the failure, as the synchronous endpoint would have answered; set when status is failed.")


class RunError(Exception):
    """A request the incident cannot take now; `status` is the HTTP code the synchronous endpoint answers with."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


def default_config() -> AppConfig:
    """The service keeps incidents in the control database (Postgres) so they survive a restart. A Pinecone store with no
    control.target set has no Postgres to use, so incidents stay in memory."""
    cfg = load_config()
    try:
        resolve_control_target(cfg.store, cfg.control)
    except ValueError:
        return cfg
    if cfg.conversation.checkpointer == "postgres":
        return cfg
    return load_config(overrides=["conversation.checkpointer=postgres"])


def build_run_store(cfg: AppConfig) -> PostgresRunStore:
    store = PostgresRunStore(to_pg_table_name(cfg.control.runs_table, cfg.control.schema_name), resolve_control_target(cfg.store, cfg.control))
    store.setup()
    return store


def new_thread_id() -> str:
    return f"incident-{uuid.uuid4().hex[:8]}"


def to_incident_response(thread_id: str, state: dict, pending: dict | None = None) -> IncidentResponse:
    if pending:
        return IncidentResponse(thread_id=thread_id, is_incident=True, needs_version=True, version_question=pending["question"])
    if "rejection" in state:
        return IncidentResponse(thread_id=thread_id, is_incident=False, rejection=state["rejection"])
    return IncidentResponse(thread_id=thread_id, is_incident=True, references=state["references"], guidance=state["guidance"])


def saved_state(graph, thread_id: str) -> dict:
    state = graph.get_state({"configurable": {"thread_id": thread_id}}).values
    if not state or state.get("tenant_id", LEGACY_TENANT) != current_tenant():   # another tenant's thread looks the same as no thread
        raise RunError(404, f"No saved incident named {thread_id}.")
    return state


def start_incident(symptom: str, cfg: AppConfig, graph, thread_id: str, sources: list[str] | None = None) -> IncidentResponse:
    state = run_incident(symptom, cfg, graph=graph, thread_id=thread_id, chosen_sources=sources)
    return to_incident_response(thread_id, state, pending_question(state))


def answer_version(version: str, graph, thread_id: str) -> IncidentResponse:
    saved_state(graph, thread_id)
    if not saved_question(graph, thread_id):
        raise RunError(409, "This incident is not waiting for a version.")
    state = resume_incident(graph, thread_id, version)
    return to_incident_response(thread_id, state, pending_question(state))


def send_message(text: str, cfg: AppConfig, graph, thread_id: str) -> MessageResponse:
    state = saved_state(graph, thread_id)
    if saved_question(graph, thread_id):
        raise RunError(409, "This incident is waiting for the database version: answer with POST /incidents/{thread_id}/version first.")
    if "rejection" in state:
        raise RunError(409, "This symptom was rejected as off-topic, so there is no incident to follow up. Start a new one.")
    action, output = run_command(graph, thread_id, cfg, text)
    if action != "continue":
        raise RunError(400, "/new and exit belong to the CLI; start a new incident with POST /incidents.")
    return MessageResponse(thread_id=thread_id, reply=output or "")


def queue_reingest(get_store):
    """A LiveCheck `on_newer` that queues a `reingest` run for the tenant in scope. `get_store` is called at the time, because
    the run store is built after the graph. With no run store (no control database) nothing is queued: the next scheduled
    sync picks the change up. One run per record and hour."""
    def queue(source: str, scope: str, doc_id: str) -> None:
        store = get_store()
        if store is None:
            return
        hour = datetime.now(timezone.utc).strftime("%Y%m%d%H")
        store.enqueue("reingest", f"reingest:{source}:{scope}", {"source": source, "scope": scope, "doc_id": doc_id},
                      tenant_id=current_tenant(), idempotency_key=f"reingest:{doc_id}:{hour}")
    return queue


def run_reingest(payload: dict, cfg: AppConfig) -> dict:
    """The queued re-ingest: an incremental sync of the record's project or space, which the changed record is part of."""
    from ingestion import run_ingestion
    from live_check import build_connector
    from sources.base import Tenant
    source = payload["source"]
    connector = build_connector(source, payload["scope"])
    table = cfg.store.tickets_table if source == "jira" else cfg.store.documents_table
    report = run_ingestion(connector, Tenant(current_tenant(), connector.base_url), cfg.store, table, cfg.ingestion, control=cfg.control)
    return {"source": source, "mode": report.mode, "fetched": report.fetched, "ingested": report.ingested}


def execute_run(run: dict, cfg: AppConfig, graph) -> dict:
    """Runs one claimed run (the row of the run store) and returns the response body as a plain dict. Raises RunError."""
    with tenant_scope(run["tenant_id"]):
        return _execute(run, cfg, graph)


def _execute(run: dict, cfg: AppConfig, graph) -> dict:
    kind, thread_id, payload = run["kind"], run["thread_id"], run["payload"]
    if kind == "reingest":
        return run_reingest(payload, cfg)
    if kind in ("incident", "version", "message") and has_pending_steps(graph, thread_id, run["run_id"]):
        # an earlier attempt stopped part-way (its worker died or shut down): carry on from the checkpoint, don't start over
        state = continue_incident(graph, thread_id)
        if kind == "message":
            return MessageResponse(thread_id=thread_id, reply=state.get("reply") or "").model_dump()
        return to_incident_response(thread_id, state, pending_question(state)).model_dump()
    if kind == "incident":
        response = start_incident(payload["symptom"], cfg, graph, thread_id, payload.get("sources"))
    elif kind == "version":
        response = answer_version(payload["version"], graph, thread_id)
    elif kind == "message":
        response = send_message(payload["text"], cfg, graph, thread_id)
    else:
        raise RunError(400, f"Unknown run kind '{kind}'.")
    return response.model_dump()
