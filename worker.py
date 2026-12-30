"""The queue worker (A14): claims runs from the control database one at a time and runs them against the incident graph.

    python worker.py                 # runs until stopped
    python worker.py --once          # handles what is queued now, then exits (tests, cron-style use)

Several workers can run side by side; each claim goes to exactly one of them, and one thread's runs go one at a time.
"""
import argparse
import logging
import socket
import time
import uuid

from config import AppConfig
from incident_runs import RunError, build_run_store, default_config, execute_run

logger = logging.getLogger("worker")


def process_one(store, cfg: AppConfig, graph, worker_id: str) -> bool:
    """Claims and runs one run; False when nothing was claimable."""
    run = store.claim(worker_id)
    if run is None:
        return False
    try:
        result = execute_run(run, cfg, graph)
    except RunError as error:
        store.finish(run["run_id"], "failed", error={"status": error.status, "detail": error.detail})
    except Exception as error:   # a bug or a provider failure: the run fails, the worker keeps going
        logger.exception("run %s failed", run["run_id"])
        store.finish(run["run_id"], "failed", error={"status": 500, "detail": f"{type(error).__name__}: {error}"})
    else:
        store.finish(run["run_id"], "done", result=result)
    return True


def run_worker(store, cfg: AppConfig, graph, worker_id: str, poll_seconds: float, once: bool = False) -> int:
    handled = 0
    while True:
        if process_one(store, cfg, graph, worker_id):
            handled += 1
        elif once:
            return handled
        else:
            time.sleep(poll_seconds)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--once", action="store_true", help="exit when nothing is queued")
    args = parser.parse_args(argv)
    from helper.checkpoint_helper import build_checkpointer
    from incident_agent_langgraph import build_incident_graph
    from vectordb_rag_troubleshooting import verify_stores_ready, verify_target_available

    cfg = default_config()
    verify_target_available(cfg.store.target)
    verify_stores_ready(store=cfg.store)
    graph = build_incident_graph(cfg, checkpointer=build_checkpointer(cfg))
    worker_id = f"{socket.gethostname()}-{uuid.uuid4().hex[:6]}"
    logger.info("worker %s started", worker_id)
    run_worker(build_run_store(cfg), cfg, graph, worker_id, cfg.runs.poll_seconds, once=args.once)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
