#!/bin/bash
# Single-command launcher: builds images, starts ZooKeeper + primary +
# backup + 5 clients, runs NUM_ROUNDS FL rounds, then generates plots.
#
# Usage: ./scripts/run_experiment.sh [num_rounds]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

NUM_ROUNDS="${1:-10}"

echo "=== Fault-Tolerant FL with ZooKeeper Failover ==="
echo "Rounds: $NUM_ROUNDS"

mkdir -p results checkpoints data zk-data zk-logs

if [ "${RESUME:-0}" != "1" ]; then
    echo "Clearing previous run (set RESUME=1 to keep checkpoints)..."
    rm -rf checkpoints/* results/* zk-data/* zk-logs/*
fi

export NUM_ROUNDS

echo "Building Docker image..."
docker compose -f deploy/docker-compose.yml build

echo ""
echo "Starting ZooKeeper + coordinators + clients..."
echo "(Primary and Backup both start immediately — only one will win election)"
echo ""

docker compose -f deploy/docker-compose.yml up \
    --abort-on-container-exit \
    --exit-code-from server-primary

echo ""
echo "Run complete. Generating plots..."
python3 scripts/plot_results.py \
    --metrics results/metrics.jsonl \
    --eval-history results/eval_history.json \
    --out results/plots

echo "Done. Plots in results/plots/"
