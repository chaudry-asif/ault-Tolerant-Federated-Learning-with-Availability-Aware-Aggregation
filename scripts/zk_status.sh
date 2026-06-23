#!/bin/bash
# Check the current state of the ZooKeeper ensemble and coordinator election.
# Run this at any time while the system is running to see who is primary/backup.
#
# Usage: ./scripts/zk_status.sh

set -euo pipefail

ZK_CONTAINER="ftfl-zookeeper"

echo "=== ZooKeeper cluster status ==="
docker exec "$ZK_CONTAINER" sh -c "echo stat | nc -w 2 localhost 2181" 2>/dev/null | grep -E "Mode|Latency|Connections" || echo "(ZooKeeper not running)"

echo ""
echo "=== Leader election ZNodes ==="
echo "Current leader (/ftfl/coordinator/leader):"
docker exec "$ZK_CONTAINER" sh -c \
    "zkCli.sh -server localhost:2181 get /ftfl/coordinator/leader 2>/dev/null | tail -1" \
    2>/dev/null || echo "  (node not found — no active coordinator)"

echo ""
echo "Checkpoint round (/ftfl/coordinator/checkpoint):"
docker exec "$ZK_CONTAINER" sh -c \
    "zkCli.sh -server localhost:2181 get /ftfl/coordinator/checkpoint 2>/dev/null | tail -1" \
    2>/dev/null || echo "  (no checkpoint recorded yet)"

echo ""
echo "=== Container status ==="
docker ps --filter "name=ftfl" --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"

echo ""
echo "=== Quick log tail: primary ==="
docker logs --tail 5 ftfl-server-primary 2>/dev/null || echo "  (primary not running)"
echo ""
echo "=== Quick log tail: backup ==="
docker logs --tail 5 ftfl-server-backup 2>/dev/null || echo "  (backup not running)"
