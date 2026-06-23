import numpy as np
import pytest
from unittest.mock import MagicMock

from flwr.common import ndarrays_to_parameters

from src.server.strategy import AvailabilityAwareFedAvg


def _make_fit_res(
    num_examples, client_id, simulated_delay=0.5, is_straggler=False, weight_value=1.0
):
    arrays = [np.full((2, 2), weight_value, dtype=np.float32)]
    parameters = ndarrays_to_parameters(arrays)
    fit_res = MagicMock()
    fit_res.parameters = parameters
    fit_res.num_examples = num_examples
    fit_res.metrics = {
        "client_id": client_id,
        "train_loss": 0.5,
        "train_accuracy": 0.8,
        "is_straggler": is_straggler,
        "simulated_delay": simulated_delay,
        "timestamp": 0.0,
        "round": 1,
    }
    return fit_res


@pytest.fixture
def strategy(tmp_path):
    return AvailabilityAwareFedAvg(
        num_clients=3,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        metrics_path=str(tmp_path / "metrics.jsonl"),
        min_fit_clients=1,
        min_evaluate_clients=1,
        min_available_clients=1,
    )


def test_reliability_initialized_to_one(strategy):
    assert all(v == 1.0 for v in strategy.reliability.values())


def test_aggregate_fit_basic_weighted_average(strategy):
    fit_res_0 = _make_fit_res(num_examples=10, client_id=0, weight_value=2.0)
    fit_res_1 = _make_fit_res(num_examples=10, client_id=1, weight_value=4.0)

    results = [(MagicMock(), fit_res_0), (MagicMock(), fit_res_1)]
    params, metrics = strategy.aggregate_fit(
        server_round=1, results=results, failures=[]
    )

    assert params is not None
    assert metrics["num_responses"] == 2
    assert metrics["participation_rate"] == pytest.approx(2 / 3)


def test_non_responding_client_reliability_decreases(strategy):
    fit_res_0 = _make_fit_res(num_examples=10, client_id=0)
    fit_res_1 = _make_fit_res(num_examples=10, client_id=1)
    # client 2 does not respond
    results = [(MagicMock(), fit_res_0), (MagicMock(), fit_res_1)]

    strategy.aggregate_fit(server_round=1, results=results, failures=[MagicMock()])

    assert strategy.reliability[0] == pytest.approx(1.0)  # participated, stays at 1.0
    assert strategy.reliability[1] == pytest.approx(1.0)
    assert strategy.reliability[2] < 1.0  # did not participate -> reliability drops
    assert strategy.failure_count[2] == 1


def test_checkpoint_persists_and_reloads(tmp_path):
    ckpt_dir = tmp_path / "checkpoints"
    strategy1 = AvailabilityAwareFedAvg(
        num_clients=2,
        checkpoint_dir=str(ckpt_dir),
        metrics_path=str(tmp_path / "metrics.jsonl"),
        min_fit_clients=1,
        min_evaluate_clients=1,
        min_available_clients=1,
    )

    fit_res_0 = _make_fit_res(num_examples=10, client_id=0, weight_value=3.0)
    fit_res_1 = _make_fit_res(num_examples=10, client_id=1, weight_value=5.0)
    results = [(MagicMock(), fit_res_0), (MagicMock(), fit_res_1)]
    strategy1.aggregate_fit(server_round=1, results=results, failures=[])

    # Simulate a fresh process loading the same checkpoint dir
    strategy2 = AvailabilityAwareFedAvg(
        num_clients=2,
        checkpoint_dir=str(ckpt_dir),
        metrics_path=str(tmp_path / "metrics.jsonl"),
        min_fit_clients=1,
        min_evaluate_clients=1,
        min_available_clients=1,
    )

    assert strategy2.current_round == 1
    assert strategy2.reliability == strategy1.reliability

    loaded_params = strategy2.load_latest_parameters()
    assert loaded_params is not None


def test_all_failures_returns_none(strategy):
    params, metrics = strategy.aggregate_fit(
        server_round=1, results=[], failures=[MagicMock()]
    )
    assert params is None
    assert metrics == {}
    # All clients' reliability should have decreased
    assert all(v < 1.0 for v in strategy.reliability.values())
