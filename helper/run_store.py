"""The run queue (A14): one row per request the service has accepted, in the control database.

A run is queued by the API, claimed by one worker, and finished as done or failed. The columns for heartbeat and cancel
are created here and used by A15 (cancel, shutdown drain, watchdog). PostgresRunStore is the real one; InMemoryRunStore
has the same methods for tests and a single-process demo.
"""
import itertools
import threading
import uuid
from datetime import datetime, timezone

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from helper.vector_database_helper_gemini import DbTarget, build_pg_connection

STATUSES = ("queued", "running", "cancelled", "done", "failed")
COLUMNS = ("run_id, thread_id, kind, status, payload, result, error, attempts, worker_id, "
           "created_at, started_at, finished_at, heartbeat_at, cancel_requested")


class PostgresRunStore:
    def __init__(self, table: str, db_target: DbTarget | None = None):
        self.table, self.db_target = table, db_target

    def _connect(self):
        return build_pg_connection(register_vec=False, db_target=self.db_target)

    def setup(self) -> None:
        with self._connect() as conn:
            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {self.table} (
                    seq BIGSERIAL,
                    run_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued'
                        CHECK (status IN ('queued', 'running', 'cancelled', 'done', 'failed')),
                    payload JSONB NOT NULL,
                    result JSONB,
                    error JSONB,
                    attempts INT NOT NULL DEFAULT 0,
                    worker_id TEXT,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    started_at TIMESTAMPTZ,
                    finished_at TIMESTAMPTZ,
                    heartbeat_at TIMESTAMPTZ,
                    cancel_requested BOOLEAN NOT NULL DEFAULT FALSE
                );""")
            conn.execute(f"CREATE INDEX IF NOT EXISTS {self.table.replace('.', '_')}_status_seq ON {self.table} (status, seq);")
            conn.commit()

    def enqueue(self, kind: str, thread_id: str, payload: dict) -> str:
        run_id = f"run-{uuid.uuid4().hex[:12]}"
        with self._connect() as conn:
            conn.execute(f"INSERT INTO {self.table} (run_id, thread_id, kind, payload) VALUES (%s, %s, %s, %s);",
                         (run_id, thread_id, kind, Jsonb(payload)))
            conn.commit()
        return run_id

    def claim(self, worker_id: str) -> dict | None:
        """The oldest queued run whose thread has no run going, marked running for this worker; None when there is none.
        FOR UPDATE SKIP LOCKED lets several workers claim at once without waiting on each other's rows. The claim lock
        serialises only the claims themselves (a few milliseconds), so two workers can never pick two runs of one thread:
        a thread's runs go one at a time, in order, because they share one checkpoint."""
        with self._connect() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s));", (f"claim:{self.table}",))
                cur.execute(f"""
                    WITH next AS (
                        SELECT q.run_id FROM {self.table} q
                        WHERE q.status = 'queued'
                          AND NOT EXISTS (SELECT 1 FROM {self.table} r WHERE r.thread_id = q.thread_id AND r.status = 'running')
                        ORDER BY q.seq
                        FOR UPDATE SKIP LOCKED
                        LIMIT 1)
                    UPDATE {self.table} t
                    SET status = 'running', worker_id = %s, started_at = now(), heartbeat_at = now(), attempts = t.attempts + 1
                    FROM next WHERE t.run_id = next.run_id
                    RETURNING {', '.join('t.' + c.strip() for c in COLUMNS.split(','))};""", (worker_id,))
                row = cur.fetchone()
            conn.commit()
            return row

    def finish(self, run_id: str, status: str, result: dict | None = None, error: dict | None = None) -> bool:
        """done or failed, only while the run is still running (a run cancelled meanwhile stays cancelled)."""
        assert status in ("done", "failed")
        with self._connect() as conn:
            cur = conn.execute(
                f"UPDATE {self.table} SET status = %s, result = %s, error = %s, finished_at = now(), heartbeat_at = now() "
                f"WHERE run_id = %s AND status = 'running';",
                (status, Jsonb(result) if result is not None else None, Jsonb(error) if error is not None else None, run_id))
            conn.commit()
            return cur.rowcount == 1

    def get(self, run_id: str) -> dict | None:
        with self._connect() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(f"SELECT {COLUMNS} FROM {self.table} WHERE run_id = %s;", (run_id,))
                return cur.fetchone()


class InMemoryRunStore:
    """Same contract as PostgresRunStore, in one process (tests, demos)."""

    def __init__(self):
        self.rows: dict[str, dict] = {}
        self._seq = itertools.count(1)
        self._lock = threading.Lock()

    def setup(self) -> None:
        pass

    def enqueue(self, kind: str, thread_id: str, payload: dict) -> str:
        run_id = f"run-{uuid.uuid4().hex[:12]}"
        with self._lock:
            self.rows[run_id] = {"run_id": run_id, "thread_id": thread_id, "kind": kind, "status": "queued", "payload": payload,
                                 "result": None, "error": None, "attempts": 0, "worker_id": None, "seq": next(self._seq),
                                 "created_at": _now(), "started_at": None, "finished_at": None, "heartbeat_at": None,
                                 "cancel_requested": False}
        return run_id

    def claim(self, worker_id: str) -> dict | None:
        with self._lock:
            busy = {r["thread_id"] for r in self.rows.values() if r["status"] == "running"}
            queued = sorted((r for r in self.rows.values() if r["status"] == "queued" and r["thread_id"] not in busy), key=lambda r: r["seq"])
            if not queued:
                return None
            row = queued[0]
            row.update(status="running", worker_id=worker_id, started_at=_now(), heartbeat_at=_now(), attempts=row["attempts"] + 1)
            return dict(row)

    def finish(self, run_id: str, status: str, result: dict | None = None, error: dict | None = None) -> bool:
        with self._lock:
            row = self.rows[run_id]
            if row["status"] != "running":
                return False
            row.update(status=status, result=result, error=error, finished_at=_now(), heartbeat_at=_now())
            return True

    def get(self, run_id: str) -> dict | None:
        with self._lock:
            row = self.rows.get(run_id)
            return dict(row) if row else None


def _now() -> datetime:
    return datetime.now(timezone.utc)
