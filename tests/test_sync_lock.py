"""sync_lock: the SQL it runs and when it releases. A fake connection; the real lock is Postgres's."""
import pytest

from helper import ingestion_store as store


class FakeCursor:
    def __init__(self, conn): self.conn = conn
    def __enter__(self): return self
    def __exit__(self, *exc): return False
    def execute(self, sql, params=None): self.conn.log.append((sql, params))
    def fetchone(self): return (self.conn.acquired,)


class FakeConnection:
    def __init__(self, acquired): self.acquired, self.log = acquired, []
    def __enter__(self): return self
    def __exit__(self, *exc): return False
    def cursor(self): return FakeCursor(self)
    def commit(self): self.log.append(("commit", None))


def lock_with(monkeypatch, acquired):
    conn = FakeConnection(acquired)
    monkeypatch.setattr(store, "build_pg_connection", lambda *a, **k: conn)
    return conn


def test_the_lock_is_taken_held_and_released(monkeypatch):
    conn = lock_with(monkeypatch, True)
    with store.sync_lock("sync:acme:jira:DBRE") as got:
        assert got is True and "pg_try_advisory_lock" in conn.log[0][0] and conn.log[1] == ("commit", None)
    assert any("pg_advisory_unlock" in sql for sql, _ in conn.log)


def test_it_is_released_when_the_run_fails(monkeypatch):
    conn = lock_with(monkeypatch, True)
    with pytest.raises(RuntimeError):
        with store.sync_lock("k"):
            raise RuntimeError("boom")
    assert any("pg_advisory_unlock" in sql for sql, _ in conn.log)


def test_a_lock_someone_else_holds_is_not_taken_and_not_released(monkeypatch):
    conn = lock_with(monkeypatch, False)
    with store.sync_lock("k") as got:
        assert got is False
    assert not any("pg_advisory_unlock" in sql for sql, _ in conn.log)
