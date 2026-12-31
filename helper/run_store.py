"""The run queue (A14): one row per request the service has accepted, in the control database.

A run is queued by the API, claimed by one worker, and finished as done or failed. The columns for heartbeat and cancel
are created here and used by A15 (cancel, shutdown drain, watchdog). PostgresRunStore is the real one; InMemoryRunStore
has the same methods for tests and a single-process demo.
"""
import itertools
import threading
import uuid
from datetime import datetime, timedelta, timezone

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from helper.vector_database_helper_gemini import LEGACY_TENANT, DbTarget, build_pg_connection

STATUSES = ("queued", "running", "cancelled", "done", "failed")
COLUMNS = ("run_id, tenant_id, thread_id, kind, status, payload, result, error, attempts, worker_id, "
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
                    cancel_requested BOOLEAN NOT NULL DEFAULT FALSE,
                    idempotency_key TEXT,
                    tenant_id TEXT
                );""")
            conn.execute(f"ALTER TABLE {self.table} ADD COLUMN IF NOT EXISTS idempotency_key TEXT;")   # tables made before A16
            conn.execute(f"ALTER TABLE {self.table} ADD COLUMN IF NOT EXISTS tenant_id TEXT;")         # and before A9
            conn.execute(f"UPDATE {self.table} SET tenant_id = %s WHERE tenant_id IS NULL;", (LEGACY_TENANT,))
            conn.execute(f"DROP INDEX IF EXISTS {self.table.replace('.', '_')}_idem;")
            conn.execute(f"CREATE UNIQUE INDEX IF NOT EXISTS {self.table.replace('.', '_')}_idem_tenant ON {self.table} (tenant_id, idempotency_key) "
                         f"WHERE idempotency_key IS NOT NULL;")
            conn.execute(f"CREATE INDEX IF NOT EXISTS {self.table.replace('.', '_')}_status_seq ON {self.table} (status, seq);")
            conn.commit()

    def enqueue(self, kind: str, thread_id: str, payload: dict, tenant_id: str, idempotency_key: str | None = None) -> str:
        """Queues a run for a tenant and returns its id. With an `idempotency_key` that the tenant used before, nothing is
        queued and the id of the first run comes back: a client that retries a request it did not see the answer to does not
        start a second job."""
        run_id = f"run-{uuid.uuid4().hex[:12]}"
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(f"INSERT INTO {self.table} (run_id, thread_id, kind, payload, idempotency_key, tenant_id) VALUES (%s, %s, %s, %s, %s, %s) "
                            f"ON CONFLICT (tenant_id, idempotency_key) WHERE idempotency_key IS NOT NULL DO NOTHING RETURNING run_id;",
                            (run_id, thread_id, kind, Jsonb(payload), idempotency_key, tenant_id))
                if cur.fetchone() is None:
                    cur.execute(f"SELECT run_id FROM {self.table} WHERE idempotency_key = %s AND tenant_id = %s;", (idempotency_key, tenant_id))
                    run_id = cur.fetchone()[0]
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

    def finish(self, run_id: str, status: str, result: dict | None = None, error: dict | None = None,
               worker_id: str | None = None) -> bool:
        """done or failed, only while the run is still running and, when `worker_id` is given, still this worker's: a slow
        worker whose run was re-queued and taken by another cannot overwrite that run."""
        assert status in ("done", "failed")
        with self._connect() as conn:
            cur = conn.execute(
                f"UPDATE {self.table} SET status = %s, result = %s, error = %s, finished_at = now(), heartbeat_at = now() "
                f"WHERE run_id = %s AND status = 'running' AND (%s::text IS NULL OR worker_id = %s);",
                (status, Jsonb(result) if result is not None else None, Jsonb(error) if error is not None else None,
                 run_id, worker_id, worker_id))
            conn.commit()
            return cur.rowcount == 1

    def heartbeat(self, run_id: str, worker_id: str) -> dict | None:
        """Says the worker is alive. Returns {"cancel_requested": bool}, or None when the run is no longer running under this worker."""
        with self._connect() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(f"UPDATE {self.table} SET heartbeat_at = now() WHERE run_id = %s AND status = 'running' AND worker_id = %s "
                            f"RETURNING cancel_requested;", (run_id, worker_id))
                row = cur.fetchone()
            conn.commit()
            return row

    def request_cancel(self, run_id: str) -> str | None:
        """A queued run is cancelled at once; a running one gets its cancel flag set and stops at the next step boundary.
        Returns the status afterwards, or None for an unknown run. A finished run is left as it is."""
        with self._connect() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(f"UPDATE {self.table} SET status = CASE WHEN status = 'queued' THEN 'cancelled' ELSE status END, "
                            f"cancel_requested = cancel_requested OR status IN ('queued', 'running'), "
                            f"finished_at = CASE WHEN status = 'queued' THEN now() ELSE finished_at END "
                            f"WHERE run_id = %s RETURNING status;", (run_id,))
                row = cur.fetchone()
            conn.commit()
            return row["status"] if row else None

    def mark_cancelled(self, run_id: str, worker_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(f"UPDATE {self.table} SET status = 'cancelled', finished_at = now() "
                               f"WHERE run_id = %s AND status = 'running' AND worker_id = %s;", (run_id, worker_id))
            conn.commit()
            return cur.rowcount == 1

    def release(self, run_id: str, worker_id: str) -> bool:
        """A worker that is shutting down hands its half-done run back to the queue (without using up an attempt); another worker continues it from the checkpoint."""
        with self._connect() as conn:
            cur = conn.execute(f"UPDATE {self.table} SET status = 'queued', worker_id = NULL, attempts = GREATEST(attempts - 1, 0) "
                               f"WHERE run_id = %s AND status = 'running' AND worker_id = %s;", (run_id, worker_id))
            conn.commit()
            return cur.rowcount == 1

    def requeue_stale(self, stale_after_seconds: float, max_attempts: int) -> dict[str, list[str]]:
        """The watchdog: running runs with no heartbeat for `stale_after_seconds` lost their worker. They go back to the queue,
        unless they were already started `max_attempts` times, then they fail (a run that kills its worker every time)."""
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(f"SELECT pg_advisory_xact_lock(hashtext(%s));", (f"claim:{self.table}",))
                lost = f"status = 'running' AND heartbeat_at < now() - make_interval(secs => %s)"
                cur.execute(f"UPDATE {self.table} SET status = 'failed', finished_at = now(), "
                            f"error = %s WHERE {lost} AND attempts >= %s RETURNING run_id;",
                            (Jsonb({"status": 500, "detail": f"The run lost its worker {max_attempts} times; giving up."}),
                             stale_after_seconds, max_attempts))
                failed = [r[0] for r in cur.fetchall()]
                cur.execute(f"UPDATE {self.table} SET status = 'queued', worker_id = NULL WHERE {lost} RETURNING run_id;",
                            (stale_after_seconds,))
                requeued = [r[0] for r in cur.fetchall()]
            conn.commit()
            return {"requeued": requeued, "failed": failed}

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

    def enqueue(self, kind: str, thread_id: str, payload: dict, tenant_id: str, idempotency_key: str | None = None) -> str:
        run_id = f"run-{uuid.uuid4().hex[:12]}"
        with self._lock:
            if idempotency_key is not None:
                for row in self.rows.values():
                    if row.get("idempotency_key") == idempotency_key and row["tenant_id"] == tenant_id:
                        return row["run_id"]
            self.rows[run_id] = {"run_id": run_id, "tenant_id": tenant_id, "thread_id": thread_id, "kind": kind, "status": "queued", "payload": payload,
                                 "result": None, "error": None, "attempts": 0, "worker_id": None, "seq": next(self._seq),
                                 "created_at": _now(), "started_at": None, "finished_at": None, "heartbeat_at": None,
                                 "cancel_requested": False, "idempotency_key": idempotency_key}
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

    def finish(self, run_id: str, status: str, result: dict | None = None, error: dict | None = None,
               worker_id: str | None = None) -> bool:
        with self._lock:
            row = self.rows[run_id]
            if row["status"] != "running" or (worker_id is not None and row["worker_id"] != worker_id):
                return False
            row.update(status=status, result=result, error=error, finished_at=_now(), heartbeat_at=_now())
            return True

    def heartbeat(self, run_id: str, worker_id: str) -> dict | None:
        with self._lock:
            row = self.rows.get(run_id)
            if not row or row["status"] != "running" or row["worker_id"] != worker_id:
                return None
            row["heartbeat_at"] = _now()
            return {"cancel_requested": row["cancel_requested"]}

    def request_cancel(self, run_id: str) -> str | None:
        with self._lock:
            row = self.rows.get(run_id)
            if row is None:
                return None
            if row["status"] == "queued":
                row.update(status="cancelled", cancel_requested=True, finished_at=_now())
            elif row["status"] == "running":
                row["cancel_requested"] = True
            return row["status"]

    def mark_cancelled(self, run_id: str, worker_id: str) -> bool:
        with self._lock:
            row = self.rows[run_id]
            if row["status"] != "running" or row["worker_id"] != worker_id:
                return False
            row.update(status="cancelled", finished_at=_now())
            return True

    def release(self, run_id: str, worker_id: str) -> bool:
        with self._lock:
            row = self.rows[run_id]
            if row["status"] != "running" or row["worker_id"] != worker_id:
                return False
            row.update(status="queued", worker_id=None, attempts=max(row["attempts"] - 1, 0))   # a deploy does not use up attempts
            return True

    def requeue_stale(self, stale_after_seconds: float, max_attempts: int) -> dict[str, list[str]]:
        cutoff = _now() - timedelta(seconds=stale_after_seconds)
        out = {"requeued": [], "failed": []}
        with self._lock:
            for row in self.rows.values():
                if row["status"] == "running" and row["heartbeat_at"] < cutoff:
                    if row["attempts"] >= max_attempts:
                        row.update(status="failed", finished_at=_now(),
                                   error={"status": 500, "detail": f"The run lost its worker {max_attempts} times; giving up."})
                        out["failed"].append(row["run_id"])
                    else:
                        row.update(status="queued", worker_id=None)
                        out["requeued"].append(row["run_id"])
        return out

    def get(self, run_id: str) -> dict | None:
        with self._lock:
            row = self.rows.get(run_id)
            return dict(row) if row else None


def _now() -> datetime:
    return datetime.now(timezone.utc)
