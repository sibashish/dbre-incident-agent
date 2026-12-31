"""Obsolete records are never retrieved: the SQL of every search mode carries the lifecycle filter."""
import pytest

from helper import vector_database_helper_gemini as db


class FakeCursor:
    def __init__(self, log):
        self.log = log

    def __enter__(self): return self
    def __exit__(self, *exc): return False
    def execute(self, sql, params=None): self.log.append(sql)
    def fetchall(self): return []


class FakeConnection:
    def __init__(self, log):
        self.log = log

    def __enter__(self): return self
    def __exit__(self, *exc): return False
    def cursor(self, **kwargs): return FakeCursor(self.log)


@pytest.mark.parametrize("mode", ["dense", "sparse", "hybrid"])
@pytest.mark.parametrize("category", [None, "standard"])
def test_every_search_mode_filters_out_obsolete_records(monkeypatch, mode, category):
    log = []
    monkeypatch.setattr(db, "build_pg_connection", lambda *a, **k: FakeConnection(log))
    monkeypatch.setattr(db, "embed_text", lambda *a, **k: [0.0] * 768)
    db.query_pg_vectors("replica lag", search_type=mode, category_filter=category, table_name="knowledge.kb_tickets", tenant_id="acme")
    sql = " ".join(log)
    assert "(metadata->>'lifecycle') IS DISTINCT FROM 'obsolete'" in sql
    assert ("AND category = %s" in sql) == (category is not None)
    assert "WHERE tenant_id = %s" in sql      # and every search mode is limited to the tenant
