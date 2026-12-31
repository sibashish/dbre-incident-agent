"""This is the FastAPI implementation for this project: the web layer in front of the incident graph.

HTTP API for the incident graph (E-018 alternative to the LangSmith Agent Server): the same graph and checkpointer
as the CLI, so a thread started here can be reopened with `--resume <thread>` and the other way round.

    uvicorn api:app --port 8000        # then open http://localhost:8000/docs

The POST endpoints answer at once (201 or 200), or with `?mode=async` queue the request (202 and a run id) for a worker
(`python worker.py`); poll GET /runs/{run_id}, cancel with POST /runs/{run_id}/cancel. An `Idempotency-Key` header on a queued POST makes a retry return the first run instead of starting another. Every endpoint except /healthz needs an `X-API-Key` when INCIDENT_API_KEY or INCIDENT_API_KEYS is set; the key decides the tenant:
INCIDENT_API_KEYS is a JSON object {"<key>": "<tenant>"}, INCIDENT_API_KEY opens the default tenant (tenancy.default_tenant).
LangSmith tracing needs no code here: LANGSMITH_TRACING=true, LANGSMITH_API_KEY and LANGSMITH_PROJECT in the environment.
"""
import hmac
import json
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from config import AppConfig
from contract import AnswerResponse, BoxResponse, SourcesResponse, UnknownBox, build_answer, build_box, check_chosen, list_sources
from helper.checkpoint_helper import build_checkpointer
from incident_runs import (
    IncidentResponse,
    MessageRequest,
    MessageResponse,
    RunAccepted,
    RunError,
    RunStatus,
    SymptomRequest,
    VersionRequest,
    answer_version,
    build_run_store,
    default_config,
    new_thread_id,
    saved_question,
    saved_state,
    send_message,
    start_incident,
    to_incident_response,
)
from incident_agent_langgraph import build_incident_graph
from live_check import build_live_check
from incident_runs import queue_reingest
from secret_resolver import env_secret
from tenancy import tenant_scope
from vectordb_rag_troubleshooting import verify_stores_ready, verify_target_available

Mode = Literal["sync", "async"]
MODE = Query("sync", description="sync answers in the response; async queues the request and returns 202 with a run id (needs a worker).")


def tenant_of_request(request: Request, x_api_key: str | None = Header(None)) -> str:
    """The tenant is whoever the API key belongs to, never something the request says (per-user tokens replace this in C10).
    INCIDENT_API_KEYS is a JSON object {"<key>": "<tenant>"}; else INCIDENT_API_KEY opens the default tenant; with neither
    set the API is open and acts as the default tenant (local use)."""
    default_tenant = request.app.state.cfg.tenancy.default_tenant
    keys = json.loads(env_secret("INCIDENT_API_KEYS", default="") or "{}")
    if keys:
        for key, tenant in keys.items():
            if hmac.compare_digest(x_api_key or "", key):
                return tenant
        raise HTTPException(status_code=401, detail="Missing or wrong X-API-Key.")
    expected = env_secret("INCIDENT_API_KEY", default="")
    if expected and not hmac.compare_digest(x_api_key or "", expected):
        raise HTTPException(status_code=401, detail="Missing or wrong X-API-Key.")
    return default_tenant


def create_app(cfg: AppConfig | None = None, graph=None, run_store=None) -> FastAPI:
    """Tests pass cfg, a graph built on a MemorySaver and an InMemoryRunStore; the service builds all three at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.cfg = cfg or default_config()
        if graph is None:
            verify_target_available(app.state.cfg.store.target)
            verify_stores_ready(store=app.state.cfg.store)
            app.state.graph = build_incident_graph(app.state.cfg, checkpointer=build_checkpointer(app.state.cfg),
                                                   live=build_live_check(on_newer=queue_reingest(lambda: app.state.run_store)))
        else:
            app.state.graph = graph
        app.state.run_store = run_store
        if run_store is None:
            try:
                app.state.run_store = build_run_store(app.state.cfg)
            except ValueError:
                pass   # no Postgres for the control database: ?mode=async answers 503
        yield

    app = FastAPI(title="DBRE incident assistant", lifespan=lifespan)

    def failing(error: RunError) -> HTTPException:
        return HTTPException(status_code=error.status, detail=error.detail)

    def queue(request: Request, tenant: str, kind: str, thread_id: str, payload: dict) -> JSONResponse:
        store = request.app.state.run_store
        if store is None:
            raise HTTPException(status_code=503, detail="Queued runs need the control database: set control.target to docker or aurora.")
        key = request.headers.get("Idempotency-Key")
        run_id = store.enqueue(kind, thread_id, payload, tenant_id=tenant, idempotency_key=key)
        run = store.get(run_id)      # a repeated key answers with the first run, whatever this request carried
        accepted = RunAccepted(run_id=run_id, thread_id=run["thread_id"], status=run["status"])
        return JSONResponse(accepted.model_dump(), status_code=202, headers={"Location": f"/runs/{run_id}"})

    def own_run(request: Request, tenant: str, run_id: str) -> dict:
        """A run of this tenant, else 404: another tenant's run looks the same as no run."""
        store = request.app.state.run_store
        run = store.get(run_id) if store else None
        if run is None or run["tenant_id"] != tenant:
            raise HTTPException(status_code=404, detail=f"No run named {run_id}.")
        return run

    def thread_must_exist(request: Request, thread_id: str) -> None:
        try:
            saved_state(request.app.state.graph, thread_id)
        except RunError as error:
            raise failing(error) from None

    # Plain `def` endpoints: FastAPI runs them in a thread pool, so the blocking graph calls do not stall the server.
    # Each one runs inside tenant_scope(tenant): everything below it reads the tenant from there.
    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok"}

    @app.post("/incidents", response_model=IncidentResponse, status_code=201, responses={202: {"model": RunAccepted}})
    def create_incident(body: SymptomRequest, request: Request, mode: Mode = MODE, tenant: str = Depends(tenant_of_request)):
        thread_id = new_thread_id()
        try:
            chosen = check_chosen(request.app.state.cfg, body.sources)
        except UnknownBox as error:
            raise HTTPException(status_code=422, detail=str(error)) from None
        if mode == "async":
            return queue(request, tenant, "incident", thread_id, {"symptom": body.symptom, "sources": chosen})
        with tenant_scope(tenant):
            return start_incident(body.symptom, request.app.state.cfg, request.app.state.graph, thread_id, chosen)

    @app.get("/sources", response_model=SourcesResponse)
    def get_sources(request: Request, tenant: str = Depends(tenant_of_request)) -> SourcesResponse:
        """The boxes of the screen: the always-searched ones and the ones with a checkbox."""
        return list_sources(request.app.state.cfg)

    @app.get("/incidents/{thread_id}/boxes/{box}", response_model=BoxResponse)
    def get_box(thread_id: str, box: str, request: Request, tenant: str = Depends(tenant_of_request)) -> BoxResponse:
        """One box of the left side: its records as stored, with the check beside the one that was checked."""
        with tenant_scope(tenant):
            try:
                return build_box(thread_id, box, saved_state(request.app.state.graph, thread_id), request.app.state.cfg)
            except RunError as error:
                raise failing(error) from None
            except UnknownBox as error:
                raise HTTPException(status_code=404, detail=str(error)) from None

    @app.get("/incidents/{thread_id}/answer", response_model=AnswerResponse)
    def get_answer(thread_id: str, request: Request, tenant: str = Depends(tenant_of_request)) -> AnswerResponse:
        """The right side: the AI answer, labelled by the page as not checked against the internal records."""
        with tenant_scope(tenant):
            try:
                state = saved_state(request.app.state.graph, thread_id)
            except RunError as error:
                raise failing(error) from None
            return build_answer(thread_id, state, request.app.state.cfg)

    @app.get("/incidents/{thread_id}", response_model=IncidentResponse)
    def get_incident(thread_id: str, request: Request, tenant: str = Depends(tenant_of_request)) -> IncidentResponse:
        with tenant_scope(tenant):
            try:
                state = saved_state(request.app.state.graph, thread_id)
            except RunError as error:
                raise failing(error) from None
            return to_incident_response(thread_id, state, saved_question(request.app.state.graph, thread_id))

    @app.post("/incidents/{thread_id}/version", response_model=IncidentResponse, responses={202: {"model": RunAccepted}})
    def post_version(thread_id: str, body: VersionRequest, request: Request, mode: Mode = MODE, tenant: str = Depends(tenant_of_request)):
        with tenant_scope(tenant):
            thread_must_exist(request, thread_id)
            if mode == "async":
                return queue(request, tenant, "version", thread_id, {"version": body.version})
            try:
                return answer_version(body.version, request.app.state.graph, thread_id)
            except RunError as error:
                raise failing(error) from None

    @app.post("/incidents/{thread_id}/messages", response_model=MessageResponse, responses={202: {"model": RunAccepted}})
    def post_message(thread_id: str, body: MessageRequest, request: Request, mode: Mode = MODE, tenant: str = Depends(tenant_of_request)):
        with tenant_scope(tenant):
            thread_must_exist(request, thread_id)
            if mode == "async":
                return queue(request, tenant, "message", thread_id, {"text": body.text})
            try:
                return send_message(body.text, request.app.state.cfg, request.app.state.graph, thread_id)
            except RunError as error:
                raise failing(error) from None

    @app.get("/runs/{run_id}", response_model=RunStatus)
    def get_run(run_id: str, request: Request, tenant: str = Depends(tenant_of_request)) -> RunStatus:
        run = own_run(request, tenant, run_id)
        return RunStatus(run_id=run["run_id"], thread_id=run["thread_id"], kind=run["kind"], status=run["status"],
                         result=run["result"], error=run["error"])

    @app.post("/runs/{run_id}/cancel", response_model=RunStatus)
    def cancel_run(run_id: str, request: Request, tenant: str = Depends(tenant_of_request)) -> RunStatus:
        """A queued run is cancelled at once. A running one is asked to stop at the next step of the graph, so the status may
        still read `running` for a moment; poll GET /runs/{run_id}. A run that already finished cannot be cancelled."""
        own_run(request, tenant, run_id)
        status = request.app.state.run_store.request_cancel(run_id)
        if status in ("done", "failed"):
            raise HTTPException(status_code=409, detail=f"The run already finished ({status}).")
        return get_run(run_id, request, tenant)

    return app


app = create_app()
