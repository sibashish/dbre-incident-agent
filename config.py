"""Settings: config/default.yaml, then environment variables, then command-line overrides, validated by Pydantic.

Load once, as the first step of main(), and pass the object (or one section of it) down:
    cfg = load_config(overrides=["reranker.enabled=false"])
Importing this module reads nothing.
"""

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

import secret_resolver

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config" / "default.yaml"


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")      # a misspelt key in the YAML is an error, not silently ignored


class StoreConfig(_Section):
    target: Literal["docker", "aurora", "pinecone"]
    schema_name: str = "knowledge"
    tickets_table: str
    documents_table: str
    sources_table: str


class ControlConfig(_Section):
    """The control database: what the service itself keeps (incident checkpoints, sync cursors and locks, later runs).
    It is always Postgres, whatever holds the vectors. "store" means the store's own database (docker or aurora)."""
    target: Literal["store", "docker", "aurora"] = "store"
    schema_name: str = "knowledge"
    sync_state_table: str = "sync_state"        # one row per tenant, source and project or space: the sync cursor
    runs_table: str = "runs"                    # the run queue: one row per accepted request


def resolve_control_target(store: StoreConfig, control: ControlConfig) -> Literal["docker", "aurora"]:
    """The Postgres target for the control database. With a Pinecone store it must be named: control.target=docker|aurora."""
    if control.target != "store":
        return control.target
    if store.target == "pinecone":
        raise ValueError("The store is Pinecone, which cannot hold checkpoints, cursors or locks: set control.target to docker or aurora "
                         "(--set control.target=docker, or CONTROL_TARGET=docker).")
    return store.target


class LlmConfig(_Section):
    provider: Literal["gemini", "claude"]


class SearchConfig(_Section):
    search_mode: Literal["dense", "sparse", "hybrid", "hybrid_rerank"]
    top_k: int
    category: str | None = None    # search only records of this category (Postgres only); None: all


class EngineFilterConfig(_Section):
    enabled: bool
    overfetch_factor: int


class ContextConfig(_Section):
    strategies: list[Literal["sentence_window", "auto_merge"]]   # applied together; an empty list sends the matched leaf only
    window: int              # sentence_window: sentences added on each side of the matched leaf
    merge_ratio: float       # auto_merge: replace the matched leaves by their parent when more than this share matched
    fetch_k: int             # leaves fetched before they are grouped into documents


class RetrievalConfig(_Section):
    tickets: SearchConfig
    documents: SearchConfig
    engine_filter: EngineFilterConfig
    context: ContextConfig


class RerankerConfig(_Section):
    enabled: bool
    model: str
    revision: str | None
    fetch_k: int


class GateConfig(_Section):
    implementation: Literal["hand", "langchain"]
    langchain_model: str


class WebSearchConfig(_Section):
    enabled: bool
    max_uses: int
    domains: list[str]


class DisplayConfig(_Section):
    stale_after_days: int
    page_size: int                      # records the addendum shows at once; /more shows the next page


class ConversationConfig(_Section):
    checkpointer: Literal["memory", "postgres"]
    max_history_messages: int
    summarize_after: int
    keep_last_messages: int
    followup_mode: Literal["plain", "react"]
    agent_model: str
    max_tool_rounds: int
    max_tool_calls: int


class ChecksConfig(_Section):
    ask_version: bool                   # ask the engineer for the database version when the symptom has none (needs a checkpointer)
    ticket_check: bool                  # one LLM call on the top approved ticket: verdict from its comments, notes (design 8a)
    document_check: bool                # one LLM call on the approved playbook: does it apply to the engineer's version (design 8a)
    live_check: bool                    # before the checks, fetch the approved records' current state from Jira and Confluence (A6b)
    inventory_file: str | None          # cluster inventory YAML; a missing file or null turns the lookup off


class IngestionConfig(_Section):
    chunk_tokens: int
    parent_tokens: int
    ticket_tokens: int
    exclude_title_prefixes: list[str]
    exclude_titles: list[str]
    category_rules: dict[str, str]      # page title prefix -> how_to | standard | supporting
    obsolete_label: str                 # records carrying this label at the source are stored as obsolete and never retrieved
    max_delete_fraction: float          # a delete check that would remove more than this share of the stored records stops instead
    sync_overlap_minutes: int           # an incremental sync starts this long before its cursor, so late-landing changes are caught
    category_llm: bool                  # last resort for pages with no label and no matching rule


class SecretsConfig(_Section):
    cache_ttl_seconds: int              # Vault and Secrets Manager values are kept in memory this long (secret_resolver.py)


class TenancyConfig(_Section):
    default_tenant: str = "acme"        # who the CLI, the seed script and the evals act as; the API takes the tenant from the API key


class RunsConfig(_Section):
    poll_seconds: float = 1.0           # an idle worker asks the queue for work this often
    heartbeat_seconds: float = 10.0     # a worker reports it is alive, and sees a cancel request, this often while it runs
    stale_after_seconds: float = 60.0   # a running run with no heartbeat for this long is taken as lost and re-queued
    max_attempts: int = 3               # a run that was started this many times and still did not finish is failed, not re-queued
    watchdog_seconds: float = 30.0      # every worker looks for lost runs this often


class AppConfig(_Section):
    store: StoreConfig
    control: ControlConfig = ControlConfig()
    runs: RunsConfig = RunsConfig()
    tenancy: TenancyConfig = TenancyConfig()
    llm: LlmConfig
    retrieval: RetrievalConfig
    reranker: RerankerConfig
    gate: GateConfig
    web_search: WebSearchConfig
    display: DisplayConfig
    conversation: ConversationConfig
    checks: ChecksConfig
    ingestion: IngestionConfig
    secrets: SecretsConfig


# Environment variables that still work (docs, evals and older commands use them) -> the setting they change
ENV_OVERRIDES = {
    "DB_TARGET": "store.target",
    "DB_SCHEMA": "store.schema",
    "TENANT_ID": "tenancy.default_tenant",                  # the tenant the CLI, seed.py and the evals act as
    "CONTROL_TARGET": "control.target",                     # store | docker | aurora
    "LLM_PROVIDER": "llm.provider",
    "ENGINE_FILTER": "retrieval.engine_filter.enabled",     # on | off
    "RERANKER": "reranker.enabled",                         # bge | off
    "RERANKER_MODEL": "reranker.model",
    "RERANKER_REVISION": "reranker.revision",
    "RERANK_FETCH_K": "reranker.fetch_k",
    "GATE_IMPL": "gate.implementation",
    "GATE_LC_MODEL": "gate.langchain_model",
    "WEB_SEARCH": "web_search.enabled",                     # on | off
    "WEB_SEARCH_DOMAINS": "web_search.domains",             # comma-separated
}


def load_config(path: str | Path = DEFAULT_CONFIG_PATH, overrides: list[str] | None = None,
                environ: dict[str, str] | None = None) -> AppConfig:
    """Reads the YAML, applies environment overrides, then "section.key=value" overrides, and validates."""
    data = yaml.safe_load(Path(path).read_text())
    environ = os.environ if environ is None else environ
    for env_name, dotted in ENV_OVERRIDES.items():
        if environ.get(env_name, "").strip():
            _set_dotted(data, dotted, _from_env(env_name, environ[env_name]))
    for item in overrides or []:
        dotted, _, raw = item.partition("=")
        _set_dotted(data, dotted.strip(), yaml.safe_load(raw))
    data["store"]["schema_name"] = data["store"].pop("schema")   # "schema" is a reserved name on Pydantic models
    if "schema" in data.get("control", {}):
        data["control"]["schema_name"] = data["control"].pop("schema")
    cfg = AppConfig.model_validate(data)
    secret_resolver.configure(cfg.secrets.cache_ttl_seconds)
    return cfg


def _from_env(env_name: str, raw: str):
    value = raw.strip()
    if env_name == "RERANKER":
        return value.lower() != "off"
    if env_name in ("ENGINE_FILTER", "WEB_SEARCH"):
        return value.lower() in ("on", "true", "1", "yes")
    if env_name == "WEB_SEARCH_DOMAINS":
        return [d.strip() for d in value.split(",") if d.strip()]
    return yaml.safe_load(value)


def _set_dotted(data: dict, dotted: str, value) -> None:
    *parents, key = dotted.split(".")
    node = data
    for part in parents:
        if part not in node:
            raise KeyError(f"Unknown setting: {dotted}")
        node = node[part]
    if key not in node:
        raise KeyError(f"Unknown setting: {dotted}")
    node[key] = value
