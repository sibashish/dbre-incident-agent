"""Config layers: YAML defaults, environment overrides, then command-line overrides (no I/O beyond the YAML)."""
import pytest

from config import load_config


def test_defaults_come_from_the_yaml():
    cfg = load_config(environ={})
    assert cfg.store.target == "docker" and cfg.store.schema_name == "knowledge"
    assert cfg.reranker.enabled and cfg.reranker.fetch_k == 9
    assert cfg.gate.implementation == "hand" and not cfg.web_search.enabled


def test_environment_overrides_the_yaml():
    cfg = load_config(environ={"RERANKER": "off", "LLM_PROVIDER": "claude", "ENGINE_FILTER": "off", "WEB_SEARCH": "on"})
    assert not cfg.reranker.enabled and cfg.llm.provider == "claude"
    assert not cfg.retrieval.engine_filter.enabled and cfg.web_search.enabled


def test_command_line_overrides_win_over_the_environment():
    cfg = load_config(environ={"DB_TARGET": "aurora"}, overrides=["store.target=pinecone", "retrieval.tickets.top_k=5"])
    assert cfg.store.target == "pinecone" and cfg.retrieval.tickets.top_k == 5


def test_unknown_or_invalid_settings_are_rejected():
    with pytest.raises(KeyError):
        load_config(environ={}, overrides=["reranker.enabeld=false"])
    with pytest.raises(ValueError):
        load_config(environ={}, overrides=["store.target=mongodb"])


def test_cli_flags_become_overrides():
    from vectordb_rag_troubleshooting import parse_cli_overrides

    assert parse_cli_overrides(["--db-target", "aurora", "--reranker", "off", "--set", "display.stale_after_days=365"]) == [
        "store.target=aurora", "reranker.enabled=false", "display.stale_after_days=365"]
