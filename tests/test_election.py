"""
Tests for the ZooKeeper leader election module.
Uses unittest.mock to avoid needing a real ZooKeeper instance.
"""

import threading
import time
from unittest.mock import MagicMock, patch, call
import pytest

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


class TestCoordinatorElectionLogic:
    """Tests the election logic without a real ZooKeeper server."""

    def test_try_become_leader_success(self):
        """Instance should win election when leader node does not exist."""
        from coordinator.election import CoordinatorElection
        from kazoo.exceptions import NodeExistsError

        election = CoordinatorElection(on_elected=lambda: None)
        election.zk = MagicMock()
        election.zk.create.return_value = "/ftfl/coordinator/leader"

        result = election._try_become_leader()

        assert result is True
        election.zk.create.assert_called_once()

    def test_try_become_leader_already_taken(self):
        """Instance should lose election when leader node exists."""
        from coordinator.election import CoordinatorElection
        from kazoo.exceptions import NodeExistsError

        election = CoordinatorElection(on_elected=lambda: None)
        election.zk = MagicMock()
        election.zk.create.side_effect = NodeExistsError()
        election.zk.get.return_value = (b"primary", MagicMock())

        result = election._try_become_leader()

        assert result is False

    def test_on_elected_called_when_leader(self):
        """on_elected callback must be called when this instance wins."""
        from coordinator.election import CoordinatorElection

        called = []
        election = CoordinatorElection(on_elected=lambda: called.append(True))
        election._run_as_leader()
        assert called == [True]

    def test_on_elected_exception_does_not_propagate(self):
        """Exceptions inside on_elected should be caught and logged, not re-raised."""
        from coordinator.election import CoordinatorElection

        def bad_server():
            raise RuntimeError("FL server crashed")

        election = CoordinatorElection(on_elected=bad_server)
        # Should not raise
        election._run_as_leader()

    def test_update_checkpoint_znode_creates_if_missing(self):
        """update_checkpoint_znode should create the ZNode if it doesn't exist."""
        from coordinator.election import CoordinatorElection

        election = CoordinatorElection(on_elected=lambda: None)
        election.zk = MagicMock()
        election.zk.exists.return_value = False

        election.update_checkpoint_znode(round_number=5)

        election.zk.create.assert_called_once()
        args = election.zk.create.call_args
        assert b"5" in args[0][1]  # data argument contains round number

    def test_update_checkpoint_znode_sets_if_exists(self):
        """update_checkpoint_znode should update existing ZNode."""
        from coordinator.election import CoordinatorElection

        election = CoordinatorElection(on_elected=lambda: None)
        election.zk = MagicMock()
        election.zk.exists.return_value = True

        election.update_checkpoint_znode(round_number=7)

        election.zk.set.assert_called_once()
        args = election.zk.set.call_args
        assert b"7" in args[0][1]

    def test_get_checkpoint_round_returns_zero_on_missing(self):
        """get_checkpoint_round should return 0 if ZNode missing."""
        from coordinator.election import CoordinatorElection
        from kazoo.exceptions import NoNodeError

        election = CoordinatorElection(on_elected=lambda: None)
        election.zk = MagicMock()
        election.zk.get.side_effect = NoNodeError()

        result = election.get_checkpoint_round()
        assert result == 0

    def test_get_checkpoint_round_returns_correct_value(self):
        """get_checkpoint_round should return the stored round number."""
        from coordinator.election import CoordinatorElection

        election = CoordinatorElection(on_elected=lambda: None)
        election.zk = MagicMock()
        election.zk.get.return_value = (b"4", MagicMock())

        result = election.get_checkpoint_round()
        assert result == 4
