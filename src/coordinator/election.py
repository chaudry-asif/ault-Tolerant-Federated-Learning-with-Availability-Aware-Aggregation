"""
ZooKeeper-based leader election for the FL coordinator.

How it works
------------
Both the PRIMARY and BACKUP server containers run this module on startup.
They both connect to the same ZooKeeper ensemble and compete to create an
*ephemeral* ZNode at /ftfl/coordinator/leader.

  - Whoever wins becomes the ACTIVE coordinator and starts the Flower server.
  - The loser becomes the STANDBY: it watches the /ftfl/coordinator/leader
    node. ZooKeeper ephemeral nodes are automatically deleted when their
    creator's session dies (crash, network partition, etc.).
  - When the active coordinator crashes, ZooKeeper deletes the ephemeral
    node. The standby's watcher fires, it re-runs the election, wins, loads
    the latest checkpoint, and starts the Flower server.

This gives you TRUE standby failover:
  - Backup server is ALREADY RUNNING and connected to ZooKeeper.
  - Failover latency = ZooKeeper session timeout (default 10 s, tunable).
  - No manual intervention required.
  - The shared checkpoint volume means the backup picks up from the last
    completed FL round, not from round 0.

ZNode layout
------------
/ftfl/
  coordinator/
    leader          ← ephemeral; held by the active coordinator
    checkpoint      ← persistent; stores round number for quick read
  clients/
    <cid>           ← ephemeral; each FL client registers here

Environment variables
---------------------
ZK_HOSTS          - comma-separated ZooKeeper hosts (default: zookeeper:2181)
COORDINATOR_ID    - unique name for this instance (primary / backup)
ZK_SESSION_TIMEOUT - session timeout in seconds (default: 10)
"""

from __future__ import annotations

import logging
import os
import socket
import time
import threading
from typing import Callable

from kazoo.client import KazooClient
from kazoo.exceptions import NodeExistsError, NoNodeError
from kazoo.recipe.lock import Lock

logger = logging.getLogger(__name__)

ZK_HOSTS = os.environ.get("ZK_HOSTS", "zookeeper:2181")
COORDINATOR_ID = os.environ.get("COORDINATOR_ID", socket.gethostname())
ZK_SESSION_TIMEOUT = int(os.environ.get("ZK_SESSION_TIMEOUT", "10"))

# ZNode paths
ZK_ROOT = "/ftfl"
ZK_COORD_PATH = "/ftfl/coordinator"
ZK_LEADER_PATH = "/ftfl/coordinator/leader"
ZK_CHECKPOINT_PATH = "/ftfl/coordinator/checkpoint"
ZK_CLIENTS_PATH = "/ftfl/clients"


def _wait_for_zookeeper(zk: KazooClient, max_wait: int = 60) -> None:
    """Block until ZooKeeper is reachable (gives ZK container time to start)."""
    deadline = time.time() + max_wait
    while time.time() < deadline:
        try:
            zk.start(timeout=5)
            logger.info("[ZK] Connected to ZooKeeper at %s", ZK_HOSTS)
            return
        except Exception as exc:  # noqa: BLE001
            logger.warning("[ZK] Waiting for ZooKeeper... (%s)", exc)
            time.sleep(3)
    raise RuntimeError(f"ZooKeeper not reachable at {ZK_HOSTS} after {max_wait}s")


def _ensure_paths(zk: KazooClient) -> None:
    """Create permanent ZNode hierarchy if not already present."""
    for path in [ZK_ROOT, ZK_COORD_PATH, ZK_CLIENTS_PATH]:
        zk.ensure_path(path)


class CoordinatorElection:
    """
    Manages ZooKeeper leader election for the FL coordinator.

    Usage
    -----
        def run_fl_server():
            ... start Flower ...

        election = CoordinatorElection(on_elected=run_fl_server)
        election.start()          # blocks until this process exits
    """

    def __init__(self, on_elected: Callable[[], None]):
        self.on_elected = on_elected
        self.zk = KazooClient(
            hosts=ZK_HOSTS,
            timeout=ZK_SESSION_TIMEOUT,
        )
        self._stop_event = threading.Event()
        self._leader_thread: threading.Thread | None = None

    def start(self) -> None:
        """Connect to ZooKeeper and begin election loop (blocking)."""
        _wait_for_zookeeper(self.zk)
        _ensure_paths(self.zk)
        self._register_self()
        self._election_loop()

    def _register_self(self) -> None:
        """Register this coordinator instance as alive in ZooKeeper."""
        path = f"{ZK_COORD_PATH}/{COORDINATOR_ID}"
        try:
            self.zk.create(
                path,
                value=COORDINATOR_ID.encode(),
                ephemeral=True,
                makepath=True,
            )
            logger.info("[ZK] Registered coordinator instance: %s", COORDINATOR_ID)
        except NodeExistsError:
            logger.info("[ZK] Instance node already exists: %s", COORDINATOR_ID)

    def _try_become_leader(self) -> bool:
        """
        Attempt to create the ephemeral leader ZNode.
        Returns True if this instance is now the leader.
        """
        try:
            self.zk.create(
                ZK_LEADER_PATH,
                value=COORDINATOR_ID.encode(),
                ephemeral=True,
                makepath=True,
            )
            logger.info(
                "[ZK] *** %s WON ELECTION — now ACTIVE coordinator ***",
                COORDINATOR_ID,
            )
            return True
        except NodeExistsError:
            try:
                owner = self.zk.get(ZK_LEADER_PATH)[0].decode()
                logger.info(
                    "[ZK] %s is STANDBY — leader is currently: %s",
                    COORDINATOR_ID,
                    owner,
                )
            except NoNodeError:
                pass  # node disappeared between exists check and get — retry
            return False

    def _election_loop(self) -> None:
        """
        Main loop:
          - Try to win the election.
          - If we win: run the FL server. When it exits (or crashes),
            release leadership and re-run (in case there are remaining rounds).
          - If we lose: watch the leader node; when it disappears (primary
            crashed), re-enter the election immediately.
        """
        while not self._stop_event.is_set():
            if self._try_become_leader():
                self._run_as_leader()
                # After FL server exits (all rounds done or exception),
                # delete our own leader node so any waiting standby can exit
                # cleanly too (avoids them waiting for session timeout).
                try:
                    self.zk.delete(ZK_LEADER_PATH)
                except NoNodeError:
                    pass
                logger.info("[ZK] %s released leadership. Exiting.", COORDINATOR_ID)
                break  # all rounds done — exit

            else:
                # We are standby — block until the leader node disappears.
                self._wait_as_standby()
                # Leader is gone — loop back and try to win.

    def _run_as_leader(self) -> None:
        """Called only on the active coordinator: runs the Flower FL server."""
        logger.info("[ZK] %s starting FL server (active coordinator).", COORDINATOR_ID)
        try:
            self.on_elected()
        except Exception as exc:  # noqa: BLE001
            logger.error("[ZK] FL server exited with error: %s", exc)

    def _wait_as_standby(self) -> None:
        """
        Block until the ZK_LEADER_PATH node disappears.
        Uses a threading.Event + ZooKeeper DataWatch for efficiency
        (no polling).
        """
        leader_gone = threading.Event()

        @self.zk.DataWatch(ZK_LEADER_PATH)
        def watch_leader(data, stat, event=None):  # noqa: ANN001
            if data is None or event is not None and event.type == "DELETED":
                logger.info(
                    "[ZK] Leader node disappeared — %s entering election.",
                    COORDINATOR_ID,
                )
                leader_gone.set()
                return False  # unregister this watcher

        logger.info("[ZK] %s is STANDBY — watching for leader failure...", COORDINATOR_ID)
        leader_gone.wait()  # blocks here until primary crashes

    def update_checkpoint_znode(self, round_number: int) -> None:
        """
        Write the latest completed FL round number to a persistent ZNode
        so any standby can quickly read the current state without touching
        the filesystem checkpoint.
        """
        data = str(round_number).encode()
        try:
            if self.zk.exists(ZK_CHECKPOINT_PATH):
                self.zk.set(ZK_CHECKPOINT_PATH, data)
            else:
                self.zk.create(ZK_CHECKPOINT_PATH, data, makepath=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[ZK] Could not update checkpoint ZNode: %s", exc)

    def get_checkpoint_round(self) -> int:
        """Read the latest completed round number from ZooKeeper (fast path)."""
        try:
            data, _ = self.zk.get(ZK_CHECKPOINT_PATH)
            return int(data.decode())
        except Exception:  # noqa: BLE001
            return 0

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self.zk.stop()
            self.zk.close()
        except Exception:  # noqa: BLE001
            pass
