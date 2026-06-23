#!/bin/bash
# Coordinator supervisor implementing simple "replicated coordinator with
# failover" semantics for a single-node demo:
#
#   - Runs the Flower server (server.py).
#   - If the server process crashes (non-zero exit) before completing all
#     rounds, it is automatically restarted; because the strategy persists
#     its state (reliability scores, round counter, global model) to the
#     shared CHECKPOINT_DIR after every round, the restarted process
#     resumes from the last completed round instead of starting over.
#   - A controlled crash can be injected for testing via the
#     CRASH_AFTER_ROUND env var (handled inside strategy via a sentinel
#     file checked by this script -- see scripts/inject_crash.sh).
#
# This script is the entrypoint for the `server` service in docker-compose.
set -euo pipefail

MAX_RESTARTS="${MAX_RESTARTS:-5}"
attempt=0

while true; do
    attempt=$((attempt + 1))
    echo "[supervisor] Starting coordinator (attempt $attempt/$MAX_RESTARTS)..."

    set +e
    python3 /app/src/server/server.py
    exit_code=$?
    set -e

    if [ $exit_code -eq 0 ]; then
        echo "[supervisor] Coordinator finished successfully."
        exit 0
    fi

    echo "[supervisor] Coordinator exited with code $exit_code."

    if [ $attempt -ge $MAX_RESTARTS ]; then
        echo "[supervisor] Max restarts ($MAX_RESTARTS) reached. Giving up."
        exit $exit_code
    fi

    echo "[supervisor] Restarting from latest checkpoint in 3s..."
    sleep 3
done
