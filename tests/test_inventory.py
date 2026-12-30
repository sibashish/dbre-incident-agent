import textwrap

from langgraph.checkpoint.memory import MemorySaver

import incident_agent_langgraph as agent
import vectordb_rag_troubleshooting as rag
from config import load_config
from dbre.inventory import load_inventory
from incident_agent_langgraph import build_incident_graph, pending_question, run_incident
from vectordb_rag_troubleshooting import to_relevance_check

YAML = textwrap.dedent("""\
    clusters:
      - name: orders-prod
        engine: mysql
        version: "8.0.36"
        endpoint: orders.cluster-abc123.us-east-1.rds.amazonaws.com
        aliases: [orders-db.prod.example.com]
        short_name: ordersdb
      - name: billing-prod
        engine: postgres
        aliases: [billing-db.prod.example.com]
        short_name: billingdb
      - name: orders-stage
        engine: mysql
        version: "5.7.44"
        aliases: [orders-db.stage.example.com]
        short_name: ordersdb
""")


def _inventory(tmp_path):
    path = tmp_path / "inventory.yaml"
    path.write_text(YAML)
    return path


def test_a_cname_an_a_record_and_the_endpoint_all_find_the_cluster(tmp_path):
    inv = load_inventory(str(_inventory(tmp_path)))
    for text in ("lag on ORDERS-DB.prod.example.com:3306 keeps growing", "billingdb is slow", "orders.cluster-abc123.us-east-1.rds.amazonaws.com is slow",
                 "orders-prod is down.", "billing-db.prod.example.com. refuses connections"):
        assert inv.find(text).cluster is not None, text
    assert inv.find("billing-db.prod.example.com is slow").cluster.engine == "postgres"


def test_no_name_means_no_match_and_two_clusters_are_ambiguous(tmp_path):
    inv = load_inventory(str(_inventory(tmp_path)))
    assert inv.find("replica lag keeps growing").clusters == ()
    both = inv.find("orders-db.prod.example.com and orders-db.stage.example.com disagree")
    assert both.ambiguous and both.cluster is None
    assert inv.find("ordersdb is slow").ambiguous   # prod and stage share the short name


def test_a_missing_or_unset_file_is_an_empty_inventory(tmp_path):
    assert load_inventory(None).find("orders-db").clusters == ()
    assert load_inventory(str(tmp_path / "nope.yaml")).find("orders-db").clusters == ()


def _graph(monkeypatch, tmp_path):
    hit = {"id": "DBRE-1", "title": "DBRE-1", "category": "", "content": "x", "metadata": {"jira_ref": "DBRE-1"}, "score": 1.0}
    monkeypatch.setattr(rag, "query_candidates", lambda symptom, table_name, **kwargs: [hit])
    monkeypatch.setattr(rag, "is_reranker_enabled", lambda requested: False)
    monkeypatch.setattr(agent, "check_relevance", lambda *a, **k: to_relevance_check(True, tickets=["DBRE-1"]))
    monkeypatch.setattr(agent, "query_sources", lambda doc_ids, store: [])
    monkeypatch.setattr(agent, "call_llm", lambda prompt, history=None, **kw: "guidance")
    cfg = load_config(overrides=["checks.inventory_file=" + str(_inventory(tmp_path))], environ={})
    return cfg, build_incident_graph(cfg, checkpointer=MemorySaver())


def test_the_graph_takes_engine_and_version_from_the_inventory_without_asking(monkeypatch, tmp_path):
    cfg, graph = _graph(monkeypatch, tmp_path)
    state = run_incident("orders-db.prod.example.com replica lag keeps growing", cfg, graph=graph)
    assert pending_question(state) is None
    assert (state["engine"], state["engine_version"], state["cluster"]) == ("mysql", "8.0.36", "orders-prod")


def test_a_typed_version_beats_the_inventory_and_an_unknown_version_is_still_asked(monkeypatch, tmp_path):
    cfg, graph = _graph(monkeypatch, tmp_path)
    state = run_incident("MySQL 8.0.40 on orders-db.prod.example.com lags", cfg, graph=graph)
    assert state["engine_version"] == "8.0.40"
    state = run_incident("billing-db.prod.example.com is slow", cfg, graph=graph)   # postgres, no version in the inventory
    assert pending_question(state)["engine"] == "postgres"
    state = run_incident("MySQL ordersdb is slow", cfg, graph=graph)   # prod and stage share the short name: no guess, ask
    assert pending_question(state)["needs_version"]
