"""
Reliability / fault-injection utilities.

Each client is assigned a "reliability profile" representing real-world
heterogeneity in device/connectivity quality (e.g., a low-end phone on a
shaky mobile connection vs. an institutional server with stable fibre).

A profile controls:
  - drop_prob: probability the client fails to return an update this round
               (simulates connection loss / device shutdown)
  - straggler_prob: probability the client is a "straggler" this round
               (it computes its update but takes much longer)
  - base_delay / straggler_delay: simulated computation+communication delay
               in seconds, used for logging / timeout decisions
  - reliability_score: a slowly time-varying EWMA-tracked score in [0, 1]
               derived from the client's recent participation history,
               used by the server's availability-aware aggregation.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class ReliabilityProfile:
    client_id: int
    drop_prob: float = 0.1
    straggler_prob: float = 0.1
    base_delay: float = 0.5
    straggler_delay: float = 4.0
    seed: int | None = None

    def __post_init__(self):
        self._rng = random.Random(
            self.seed if self.seed is not None else self.client_id
        )

    def sample_round_outcome(self) -> dict:
        """
        Sample this round's behaviour for the client.

        Returns a dict with:
          - dropped (bool): if True, the client should not return an update
          - is_straggler (bool)
          - simulated_delay (float, seconds)
        """
        dropped = self._rng.random() < self.drop_prob
        is_straggler = (not dropped) and (self._rng.random() < self.straggler_prob)
        delay = self.straggler_delay if is_straggler else self.base_delay
        # Add small jitter for realism
        delay += self._rng.uniform(0.0, 0.3)
        return {
            "dropped": dropped,
            "is_straggler": is_straggler,
            "simulated_delay": delay,
        }


# Predefined heterogeneous client profiles (mirrors "universal inclusion"
# scenario: a mix of stable institutional nodes and unreliable edge devices).
DEFAULT_PROFILES = {
    # client_id -> (drop_prob, straggler_prob, base_delay, straggler_delay)
    "stable": (0.02, 0.05, 0.3, 1.5),
    "moderate": (0.10, 0.15, 0.5, 3.0),
    "fragile": (0.30, 0.30, 0.8, 6.0),
}


def profile_for_client(
    client_id: int, num_clients: int, seed: int = 42
) -> ReliabilityProfile:
    """
    Deterministically assign each client one of the DEFAULT_PROFILES so that
    roughly 1/3 are stable, 1/3 moderate, 1/3 fragile -- regardless of how
    many total clients there are.
    """
    categories = list(DEFAULT_PROFILES.keys())
    category = categories[client_id % len(categories)]
    drop_prob, straggler_prob, base_delay, straggler_delay = DEFAULT_PROFILES[category]
    return ReliabilityProfile(
        client_id=client_id,
        drop_prob=drop_prob,
        straggler_prob=straggler_prob,
        base_delay=base_delay,
        straggler_delay=straggler_delay,
        seed=seed + client_id,
    )
