#!/bin/bash
# Apply tc (traffic control) latency/bandwidth shaping to a client's
# network interface, simulating heterogeneous network conditions
# (e.g., a rural/edge client on a slow, high-latency link vs. an
# institutional client on a fast, low-latency link).
#
# Usage: net_emulate.sh <delay_ms> <jitter_ms> <rate_mbit>
#
# Requires NET_ADMIN capability (granted via docker-compose cap_add).
set -e

DELAY_MS="${1:-0}"
JITTER_MS="${2:-0}"
RATE_MBIT="${3:-0}"

IFACE="eth0"

if [ "$DELAY_MS" -gt 0 ] || [ "$RATE_MBIT" -gt 0 ]; then
    echo "[net_emulate] Applying tc on $IFACE: delay=${DELAY_MS}ms jitter=${JITTER_MS}ms rate=${RATE_MBIT}mbit"

    if [ "$RATE_MBIT" -gt 0 ]; then
        tc qdisc add dev $IFACE root handle 1: tbf rate ${RATE_MBIT}mbit burst 32kbit latency 400ms || true
        if [ "$DELAY_MS" -gt 0 ]; then
            tc qdisc add dev $IFACE parent 1:1 handle 10: netem delay ${DELAY_MS}ms ${JITTER_MS}ms || true
        fi
    elif [ "$DELAY_MS" -gt 0 ]; then
        tc qdisc add dev $IFACE root netem delay ${DELAY_MS}ms ${JITTER_MS}ms || true
    fi
else
    echo "[net_emulate] No shaping requested, skipping tc setup."
fi

shift 3
exec "$@"
