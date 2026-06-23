"""
Unit tests for the new contributions:
  - data-diversity score V_i (JS-divergence based bonus)
  - universal-inclusion stale buffer (no client permanently dropped)
These exercise AvailabilityAwareFedAvg.aggregate_updates directly (no Flower).
"""
import os
import sys
import tempfile
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from server.strategy import AvailabilityAwareFedAvg, js_divergence  # noqa: E402


def _mk_strategy(tmp):
    return AvailabilityAwareFedAvg(
        num_clients=3,
        checkpoint_dir=os.path.join(tmp, "ckpt"),
        metrics_path=os.path.join(tmp, "metrics.jsonl"),
        lambda_div=1.0, tau_fresh=2.0, max_stale_rounds=3,
        universal_inclusion=True,
    )


def _update(cid, hist, delay=0.5, val=1.0):
    # single-layer "model" so aggregation is trivial to reason about
    return {
        "client_id": cid, "ndarrays": [np.full((2, 2), float(val))],
        "num_samples": int(sum(hist)), "simulated_delay": delay,
        "is_straggler": False, "train_loss": 0.1, "train_accuracy": 0.9,
        "label_hist": hist,
    }


def test_js_divergence_bounds():
    p = [1, 0, 0]
    assert abs(js_divergence(p, p)) < 1e-9          # identical -> 0
    assert 0.0 <= js_divergence([1, 0, 0], [0, 0, 1]) <= 1.0 + 1e-9
    assert js_divergence([1, 0, 0], [0, 0, 1]) > 0.9  # disjoint -> ~1


def test_diversity_bonus_rewards_rare_clients():
    with tempfile.TemporaryDirectory() as tmp:
        s = _mk_strategy(tmp)
        # client 0 & 1 uniform-ish, client 2 highly skewed (rare distribution)
        updates = [
            _update(0, [10, 10, 10]),
            _update(1, [10, 10, 10]),
            _update(2, [30, 0, 0]),
        ]
        s.aggregate_updates(1, updates)
        v_uniform = s._diversity_bonus(0)
        v_rare = s._diversity_bonus(2)
        assert v_rare > v_uniform >= 1.0
        assert v_rare <= 1.0 + s.lambda_div + 1e-9


def test_universal_inclusion_reinjects_dropped_client():
    with tempfile.TemporaryDirectory() as tmp:
        s = _mk_strategy(tmp)
        hist = [10, 10, 10]
        # Round 1: all three respond -> all buffered.
        _, rec1 = s.aggregate_updates(1, [_update(0, hist), _update(1, hist), _update(2, hist)])
        assert rec1["inclusion_rate"] == 1.0
        assert rec1["num_stale_included"] == 0
        # Round 2: client 2 drops. Universal inclusion must re-inject it.
        _, rec2 = s.aggregate_updates(2, [_update(0, hist), _update(1, hist)])
        assert rec2["num_responses"] == 2
        assert rec2["num_stale_included"] == 1
        assert rec2["inclusion_rate"] == 1.0  # nobody skipped
        included = {c["client_id"] for c in rec2["clients"]}
        assert included == {0, 1, 2}


def test_stale_update_expires_after_max_rounds():
    with tempfile.TemporaryDirectory() as tmp:
        s = _mk_strategy(tmp)
        hist = [10, 10, 10]
        s.aggregate_updates(1, [_update(0, hist), _update(1, hist), _update(2, hist)])
        # client 2 drops for rounds 2..6; it should be re-injected only while
        # age <= max_stale_rounds (3), then expire.
        ages_included = []
        for rnd in range(2, 7):
            _, rec = s.aggregate_updates(rnd, [_update(0, hist), _update(1, hist)])
            included = {c["client_id"] for c in rec["clients"]}
            ages_included.append(2 in included)
        # rounds 2,3,4 (age 1,2,3) included; rounds 5,6 (age 4,5) expired
        assert ages_included == [True, True, True, False, False]


if __name__ == "__main__":
    test_js_divergence_bounds()
    test_diversity_bonus_rewards_rare_clients()
    test_universal_inclusion_reinjects_dropped_client()
    test_stale_update_expires_after_max_rounds()
    print("All universal-inclusion / diversity tests PASSED.")
