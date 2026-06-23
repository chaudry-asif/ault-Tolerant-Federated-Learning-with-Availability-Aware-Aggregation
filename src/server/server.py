"""
Flower server entrypoint — ZooKeeper edition.

This server integrates Apache ZooKeeper leader election so that a
PRIMARY and a BACKUP coordinator can both run simultaneously. Only
the one that wins the ZooKeeper election actually starts the Flower
gRPC server and runs FL rounds. The other stays in standby, watching
the ZooKeeper leader node. If the primary crashes, ZooKeeper detects
the session loss, deletes the ephemeral leader node, and the backup
immediately wins the election, loads the latest checkpoint from the
shared volume, and resumes training from where the primary left off.

Architecture
------------

  ZooKeeper
      |
  [PRIMARY]  ←─── wins /ftfl/coordinator/leader (ephemeral)
  [BACKUP]   ←─── watches /ftfl/coordinator/leader (standby)

  Both share:
    - /app/checkpoints  (Docker volume) for model state
    - /ftfl/coordinator/checkpoint (ZNode) for round number

Environment variables
---------------------
  ZK_HOSTS             ZooKeeper connection string (default: zookeeper:2181)
  COORDINATOR_ID       Unique name: "primary" or "backup" (default: hostname)
  USE_ZOOKEEPER        Set to "0" to fall back to simple supervisor mode
  NUM_CLIENTS, NUM_ROUNDS, MIN_FIT_CLIENTS, MIN_AVAILABLE,
  FRACTION_FIT, SERVER_PORT, CHECKPOINT_DIR, RESULTS_DIR, DATA_DIR,
  RESUME               (same as before)
"""

from __future__ import annotations

import json
import os
import sys
import logging

import flwr as fl

sys.path.insert(0, "/app/src")  # noqa: E402
from server.strategy import AvailabilityAwareFedAvg  # noqa: E402
from server.evaluation import make_evaluate_fn  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="[%(coordinator_id)s][Server] %(message)s",
)
logger = logging.getLogger(__name__)


def get_env(name, default, cast=str):
    return cast(os.environ.get(name, default))


NUM_CLIENTS = get_env("NUM_CLIENTS", "5", int)
NUM_ROUNDS = get_env("NUM_ROUNDS", "10", int)
MIN_FIT_CLIENTS = get_env("MIN_FIT_CLIENTS", str(NUM_CLIENTS), int)
MIN_AVAILABLE = get_env("MIN_AVAILABLE", str(NUM_CLIENTS), int)
FRACTION_FIT = get_env("FRACTION_FIT", "1.0", float)
SERVER_PORT = get_env("SERVER_PORT", "8080", int)
CHECKPOINT_DIR = get_env("CHECKPOINT_DIR", "/app/checkpoints", str)
RESULTS_DIR = get_env("RESULTS_DIR", "/app/results", str)
DATA_DIR = get_env("DATA_DIR", "/app/data", str)
RESUME = get_env("RESUME", "1", str) == "1"
USE_ZOOKEEPER = get_env("USE_ZOOKEEPER", "1", str) == "1"
COORDINATOR_ID = get_env("COORDINATOR_ID", "primary", str)

# Availability-aware / diversity-preserving aggregation hyperparameters.
BETA = get_env("BETA", "0.8", float)
STALENESS_TAU = get_env("STALENESS_TAU", "5.0", float)
LAMBDA_DIV = get_env("LAMBDA_DIV", "1.0", float)
TAU_FRESH = get_env("TAU_FRESH", "2.0", float)
MAX_STALE_ROUNDS = get_env("MAX_STALE_ROUNDS", "3", int)
UNIVERSAL_INCLUSION = get_env("UNIVERSAL_INCLUSION", "1", str) == "1"

_log_extra = {"coordinator_id": COORDINATOR_ID}


class _DefaultCoordinatorIDFilter(logging.Filter):
    """Ensure every log record (including Flower/gRPC/kazoo internals that
    propagate to the root logger) carries a `coordinator_id`, so the root
    formatter `[%(coordinator_id)s][Server]` never raises."""

    def filter(self, record):
        if not hasattr(record, "coordinator_id"):
            record.coordinator_id = COORDINATOR_ID
        return True


for _h in logging.getLogger().handlers:
    _h.addFilter(_DefaultCoordinatorIDFilter())


def build_and_run_fl_server(election=None) -> None:
    """
    Build the Flower strategy + server and run all FL rounds.
    Called either directly (no ZooKeeper) or as the on_elected
    callback from CoordinatorElection.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    eval_history_path = os.path.join(RESULTS_DIR, "eval_history.json")
    eval_history: list = []
    if os.path.exists(eval_history_path):
        with open(eval_history_path) as f:
            eval_history = json.load(f)

    base_evaluate_fn = make_evaluate_fn(data_dir=DATA_DIR)

    def evaluate_fn(server_round, parameters, config):
        loss, metrics = base_evaluate_fn(server_round, parameters, config)
        eval_history.append((server_round, loss, metrics))
        with open(eval_history_path, "w") as f:
            json.dump(eval_history, f, indent=2)
        # Also update the ZooKeeper checkpoint ZNode (non-critical)
        if election is not None:
            try:
                election.update_checkpoint_znode(server_round)
            except Exception:  # noqa: BLE001
                pass
        return loss, metrics

    strategy = AvailabilityAwareFedAvg(
        num_clients=NUM_CLIENTS,
        checkpoint_dir=CHECKPOINT_DIR,
        metrics_path=os.path.join(RESULTS_DIR, "metrics.jsonl"),
        beta=BETA,
        staleness_tau=STALENESS_TAU,
        lambda_div=LAMBDA_DIV,
        tau_fresh=TAU_FRESH,
        max_stale_rounds=MAX_STALE_ROUNDS,
        universal_inclusion=UNIVERSAL_INCLUSION,
        fraction_fit=FRACTION_FIT,
        fraction_evaluate=FRACTION_FIT,
        min_fit_clients=MIN_FIT_CLIENTS,
        min_evaluate_clients=MIN_FIT_CLIENTS,
        min_available_clients=MIN_AVAILABLE,
        evaluate_fn=evaluate_fn,
    )

    if RESUME:
        params = strategy.load_latest_parameters()
        if params is not None:
            strategy.initial_parameters = params
            logger.info(
                "Resuming training from round %d", strategy.current_round,
                extra=_log_extra,
            )

    remaining_rounds = max(1, NUM_ROUNDS - strategy.current_round)
    logger.info(
        "Starting Flower server | clients=%d rounds_remaining=%d port=%d",
        NUM_CLIENTS, remaining_rounds, SERVER_PORT,
        extra=_log_extra,
    )

    fl.server.start_server(
        server_address=f"0.0.0.0:{SERVER_PORT}",
        config=fl.server.ServerConfig(num_rounds=remaining_rounds),
        strategy=strategy,
    )

    logger.info("FL server finished all rounds.", extra=_log_extra)


def main():
    if USE_ZOOKEEPER:
        from coordinator.election import CoordinatorElection  # noqa: E402

        logger.info(
            "ZooKeeper mode enabled — connecting to ZooKeeper for leader election.",
            extra=_log_extra,
        )

        election = CoordinatorElection(
            on_elected=lambda: build_and_run_fl_server(election=election),
        )

        try:
            election.start()   # blocks until all rounds done or crash
        finally:
            election.stop()

    else:
        logger.info(
            "ZooKeeper disabled — running in simple single-server mode.",
            extra=_log_extra,
        )
        build_and_run_fl_server(election=None)


if __name__ == "__main__":
    main()
