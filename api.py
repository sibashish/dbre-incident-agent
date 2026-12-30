"""This is the FastAPI implementation for this project: the web layer in front of the incident graph.

HTTP API for the incident graph (E-018 alternative to the LangSmith Agent Server): the same graph and checkpointer
as the CLI, so a thread started here can be reopened with `--resume <thread>` and the other way round.

    uvicorn api:app --port 8000        # then open http://localhost:8000/docs

Set INCIDENT_API_KEY to require an `X-API-Key` header on every endpoint except /healthz.
LangSmith tracing needs no code here: LANGSMITH_TRACING=true, LANGSMITH_API_KEY and LANGSMITH_PROJECT in the environment.
"""
import hmac
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from config import AppConfig, load_config
from helper.checkpoint_helper import build_checkpointer
from secret_resolver import env_secret
from incident_agent_langgraph import (
    build_incident_graph,
    pending_question,
    resume_incident,
    run_command,
    run_incident,
    saved_question,
)
from vectordb_rag_troubleshooting import verify_stores_ready, verify_target_available

MAX_TEXT_CHARS = 4000


class SymptomRequest(BaseModel):
    symptom: str = Field(min_length=3, max_length=MAX_TEXT_CHARS)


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


def default_config() -> AppConfig:
    """The service keeps incidents in Postgres so they survive a restart; Pinecone has no checkpointer, so it stays in memory."""
    cfg = load_config()
    if cfg.store.target == "pinecone" or cfg.conversation.checkpointer == "postgres":
        return cfg
    return load_config(overrides=["conversation.checkpointer=postgres"])


def to_incident_response(thread_id: str, state: dict, pending: dict | None = None) -> IncidentResponse:
    if pending:
        return IncidentResponse(thread_id=thread_id, is_incident=True, needs_version=True, version_question=pending["question"])
    if "rejection" in state:
        return IncidentResponse(thread_id=thread_id, is_incident=False, rejection=state["rejection"])
    return IncidentResponse(thread_id=thread_id, is_incident=True, references=state["references"], guidance=state["guidance"])


def require_api_key(x_api_key: str | None = Header(None)) -> None:
    expected = env_secret("INCIDENT_API_KEY", default="")
    if expected and not hmac.compare_digest(x_api_key or "", expected):
        raise HTTPException(status_code=401, detail="Missing or wrong X-API-Key.")


def create_app(cfg: AppConfig | None = None, graph=None) -> FastAPI:
    """Tests pass cfg and a graph built on a MemorySaver; the service builds both at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.cfg = cfg or default_config()
        if graph is None:
            verify_target_available(app.state.cfg.store.target)
            verify_stores_ready(store=app.state.cfg.store)
            app.state.graph = build_incident_graph(app.state.cfg, checkpointer=build_checkpointer(app.state.cfg))
        else:
            app.state.graph = graph
        yield

    app = FastAPI(title="DBRE incident assistant", lifespan=lifespan)

    def saved_state(request: Request, thread_id: str) -> dict:
        state = request.app.state.graph.get_state({"configurable": {"thread_id": thread_id}}).values
        if not state:
            raise HTTPException(status_code=404, detail=f"No saved incident named {thread_id}.")
        return state

    # Plain `def` endpoints: FastAPI runs them in a thread pool, so the blocking graph calls do not stall the server.
    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok"}

    @app.post("/incidents", response_model=IncidentResponse, status_code=201, dependencies=[Depends(require_api_key)])
    def create_incident(body: SymptomRequest, request: Request) -> IncidentResponse:
        thread_id = f"incident-{uuid.uuid4().hex[:8]}"
        state = run_incident(body.symptom, request.app.state.cfg, graph=request.app.state.graph, thread_id=thread_id)
        return to_incident_response(thread_id, state, pending_question(state))

    @app.get("/incidents/{thread_id}", response_model=IncidentResponse, dependencies=[Depends(require_api_key)])
    def get_incident(thread_id: str, request: Request) -> IncidentResponse:
        state = saved_state(request, thread_id)
        return to_incident_response(thread_id, state, saved_question(request.app.state.graph, thread_id))

    @app.post("/incidents/{thread_id}/version", response_model=IncidentResponse, dependencies=[Depends(require_api_key)])
    def answer_version(thread_id: str, body: VersionRequest, request: Request) -> IncidentResponse:
        saved_state(request, thread_id)
        if not saved_question(request.app.state.graph, thread_id):
            raise HTTPException(status_code=409, detail="This incident is not waiting for a version.")
        state = resume_incident(request.app.state.graph, thread_id, body.version)
        return to_incident_response(thread_id, state, pending_question(state))

    @app.post("/incidents/{thread_id}/messages", response_model=MessageResponse, dependencies=[Depends(require_api_key)])
    def send_message(thread_id: str, body: MessageRequest, request: Request) -> MessageResponse:
        state = saved_state(request, thread_id)
        if saved_question(request.app.state.graph, thread_id):
            raise HTTPException(status_code=409, detail="This incident is waiting for the database version: answer with POST /incidents/{thread_id}/version first.")
        if "rejection" in state:
            raise HTTPException(status_code=409, detail="This symptom was rejected as off-topic, so there is no incident to follow up. Start a new one.")
        action, output = run_command(request.app.state.graph, thread_id, request.app.state.cfg, body.text)
        if action != "continue":
            raise HTTPException(status_code=400, detail="/new and exit belong to the CLI; start a new incident with POST /incidents.")
        return MessageResponse(thread_id=thread_id, reply=output or "")

    return app


app = create_app()
