"""The queue worker (A14, A15): claims runs from the control database one at a time and runs them against the incident graph.

    python worker.py                 # runs until stopped
    python worker.py --once          # handles what is queued now, then exits (tests, cron-style use)

Several workers can run side by side; each claim goes to exactly one of them, and one thread's runs go one at a time.
While a run goes, the worker reports a heartbeat and watches for a cancel request; either a cancel or SIGTERM (a deploy)
stops the graph at the next step boundary with its checkpoint saved. A cancelled run ends `cancelled`; a run interrupted by
SIGTERM goes back to the queue and another worker continues it. Every worker also looks for runs whose worker vanished
(no heartbeat) and re-queues them, so a crash costs one step, not the incident.
"""
import argparse
import logging
import signal
import socket
import threading
import time
import uuid

from langgraph.errors import GraphDrained
from langgraph.runtime import RunControl

from config import AppConfig, RunsConfig
from incident_agent_langgraph import run_control, run_label
from incident_runs import RunError, build_run_store, default_config, execute_run

logger = logging.getLogger("worker")


class Worker:
    def __init__(self, store, cfg: AppConfig, graph, worker_id: str, settings: RunsConfig | None = None):
        self.store, self.cfg, self.graph, self.worker_id = store, cfg, graph, worker_id
        self.settings = settings or cfg.runs
        self.stopping = threading.Event()          # set by SIGTERM: finish the step in hand, claim nothing more
        self._control: RunControl | None = None
        self._last_watchdog = 0.0

    def stop(self) -> None:
        """SIGTERM: stop claiming, and ask the run in hand to stop at its next step boundary."""
        self.stopping.set()
        if self._control is not None:
            self._control.request_drain("shutdown")

    def watchdog(self) -> dict:
        """Re-queues runs whose worker stopped heartbeating; any worker may do it, and doing it twice is harmless."""
        lost = self.store.requeue_stale(self.settings.stale_after_seconds, self.settings.max_attempts)
        for run_id in lost["requeued"]:
            logger.warning("run %s lost its worker; queued again", run_id)
        for run_id in lost["failed"]:
            logger.error("run %s lost its worker %d times; failed", run_id, self.settings.max_attempts)
        return lost

    def _heartbeats(self, run_id: str, control: RunControl, done: threading.Event) -> None:
        while not done.wait(self.settings.heartbeat_seconds):
            try:
                beat = self.store.heartbeat(run_id, self.worker_id)
            except Exception:                      # a database blip must not kill the run; the next beat tries again
                logger.exception("heartbeat of %s failed", run_id)
                continue
            if beat is None:                       # not ours any more (re-queued by a watchdog): stop, the other worker has it
                control.request_drain("lost")
                return
            if beat["cancel_requested"]:
                control.request_drain("cancel")

    def process_one(self) -> bool:
        """Claims and runs one run; False when nothing was claimable."""
        run = self.store.claim(self.worker_id)
        if run is None:
            return False
        run_id = run["run_id"]
        control = RunControl()
        self._control = control
        if self.stopping.is_set():
            control.request_drain("shutdown")
        done = threading.Event()
        beat = threading.Thread(target=self._heartbeats, args=(run_id, control, done), daemon=True)
        beat.start()
        token, label = run_control.set(control), run_label.set(run_id)
        try:
            result = execute_run(run, self.cfg, self.graph)
        except GraphDrained as drained:
            self._after_drain(run_id, drained.reason)
        except RunError as error:
            self.store.finish(run_id, "failed", error={"status": error.status, "detail": error.detail}, worker_id=self.worker_id)
        except Exception as error:   # a bug or a provider failure: the run fails, the worker keeps going
            logger.exception("run %s failed", run_id)
            self.store.finish(run_id, "failed", error={"status": 500, "detail": f"{type(error).__name__}: {error}"}, worker_id=self.worker_id)
        else:
            self.store.finish(run_id, "done", result=result, worker_id=self.worker_id)
        finally:
            run_control.reset(token)
            run_label.reset(label)
            done.set()
            beat.join(timeout=2)
            self._control = None
        return True

    def _after_drain(self, run_id: str, reason: str) -> None:
        if reason == "cancel":
            self.store.mark_cancelled(run_id, self.worker_id)
        elif reason == "shutdown":
            self.store.release(run_id, self.worker_id)     # another worker continues it from the checkpoint
        # "lost": the run is already someone else's

    def run(self, once: bool = False) -> int:
        handled = 0
        while not self.stopping.is_set():
            if time.monotonic() - self._last_watchdog >= self.settings.watchdog_seconds:
                self._last_watchdog = time.monotonic()
                self.watchdog()
            if self.process_one():
                handled += 1
            elif once:
                break
            else:
                self.stopping.wait(self.settings.poll_seconds)
        return handled


def run_worker(store, cfg: AppConfig, graph, worker_id: str, poll_seconds: float, once: bool = False) -> int:
    """Kept for callers that only want the loop; settings other than the poll interval come from cfg.runs."""
    settings = cfg.runs.model_copy(update={"poll_seconds": poll_seconds})
    return Worker(store, cfg, graph, worker_id, settings).run(once=once)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--once", action="store_true", help="exit when nothing is queued")
    args = parser.parse_args(argv)
    from helper.checkpoint_helper import build_checkpointer
    from incident_agent_langgraph import build_incident_graph
    from incident_runs import queue_reingest
    from live_check import build_live_check
    from vectordb_rag_troubleshooting import verify_stores_ready, verify_target_available

    cfg = default_config()
    verify_target_available(cfg.store.target)
    verify_stores_ready(store=cfg.store)
    store = build_run_store(cfg)
    graph = build_incident_graph(cfg, checkpointer=build_checkpointer(cfg), live=build_live_check(on_newer=queue_reingest(lambda: store)))
    worker = Worker(store, cfg, graph, f"{socket.gethostname()}-{uuid.uuid4().hex[:6]}")
    signal.signal(signal.SIGTERM, lambda *_: worker.stop())
    signal.signal(signal.SIGINT, lambda *_: worker.stop())
    logger.info("worker %s started", worker.worker_id)
    worker.run(once=args.once)
    logger.info("worker %s stopped", worker.worker_id)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
