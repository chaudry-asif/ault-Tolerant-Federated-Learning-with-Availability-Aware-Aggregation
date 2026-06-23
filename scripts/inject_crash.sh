#!/bin/bash
# Injects a crash into the PRIMARY coordinator to demonstrate ZooKeeper
# failover. The BACKUP server (already running and watching ZooKeeper)
# detects the primary's session expiry and immediately takes over.
#
# Usage: ./scripts/inject_crash.sh
#
# Expected behaviour (watch with: docker logs -f ftfl-server-backup):
#   [backup][Server] ZooKeeper mode enabled — connecting...
#   [ZK] backup is STANDBY — watching for leader failure...
#   ... (primary crashes) ...
#   [ZK] Leader node disappeared — backup entering election.
#   [ZK] *** backup WON ELECTION — now ACTIVE coordinator ***
#   [backup][Server] Resuming training from round N
set -euo pipefail

PRIMARY="ftfl-server-primary"

echo "Injecting crash into $PRIMARY to trigger ZooKeeper failover..."
docker exec "$PRIMARY" sh -c "pkill -f server/server.py" || {
    echo "Could not find server process (already crashed/finished?)."
    exit 1
}

echo ""
echo "Primary crashed. ZooKeeper will detect the session loss within ~10s."
echo "Watch the backup take over:"
echo ""
echo "  docker logs -f ftfl-server-backup"
echo ""
echo "You should see: '*** backup WON ELECTION — now ACTIVE coordinator ***'"
