"""
Smoke test for the full FL pipeline using Flower's simulation API with
synthetic (random) data, since Fashion-MNIST download may be unavailable
in restricted/offline environments. This validates:
  - client.fit / client.evaluate plumbing
  - AvailabilityAwareFedAvg aggregation across real Flower client objects
  - checkpoint save/resume across two separate `start_simulation` calls
"""

import os
import shutil
import sys
from collections import OrderedDict

import flwr as fl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from common.models import get_model  # noqa: E402
from server.strategy import AvailabilityAwareFedAvg  # noqa: E402

NUM_CLIENTS = 3


def make_loaders():
    x = torch.randn(64, 1, 28, 28)
    y = torch.randint(0, 10, (64,))
    ds = TensorDataset(x, y)
    train_loader = DataLoader(ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(ds, batch_size=16, shuffle=False)
    return train_loader, val_loader


def get_parameters(model):
    return [val.cpu().numpy() for _, val in model.state_dict().items()]


def set_parameters(model, parameters):
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    model.load_state_dict(state_dict, strict=True)


class SyntheticClient(fl.client.NumPyClient):
    def __init__(self, cid):
        self.cid = cid
        self.model = get_model()
        self.train_loader, self.val_loader = make_loaders()

    def get_parameters(self, config):
        return get_parameters(self.model)

    def fit(self, parameters, config):
        set_parameters(self.model, parameters)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)
        self.model.train()
        total_loss, total_correct, total_samples = 0.0, 0, 0
        for images, labels in self.train_loader:
            optimizer.zero_grad()
            out = self.model(images)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            total_correct += (out.argmax(1) == labels).sum().item()
            total_samples += labels.size(0)

        metrics = {
            "client_id": self.cid,
            "train_loss": total_loss / total_samples,
            "train_accuracy": total_correct / total_samples,
            "is_straggler": False,
            "simulated_delay": 0.1 * (self.cid + 1),
            "timestamp": 0.0,
            "round": 1,
        }
        return get_parameters(self.model), total_samples, metrics

    def evaluate(self, parameters, config):
        set_parameters(self.model, parameters)
        criterion = nn.CrossEntropyLoss()
        self.model.eval()
        total_loss, total_correct, total_samples = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in self.val_loader:
                out = self.model(images)
                loss = criterion(out, labels)
                total_loss += loss.item() * labels.size(0)
                total_correct += (out.argmax(1) == labels).sum().item()
                total_samples += labels.size(0)
        return (
            total_loss / total_samples,
            total_samples,
            {"accuracy": total_correct / total_samples},
        )


def client_fn(cid: str):
    return SyntheticClient(int(cid))


def run(checkpoint_dir, num_rounds, resume):
    strategy = AvailabilityAwareFedAvg(
        num_clients=NUM_CLIENTS,
        checkpoint_dir=checkpoint_dir,
        metrics_path=os.path.join(checkpoint_dir, "metrics.jsonl"),
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=NUM_CLIENTS,
        min_evaluate_clients=NUM_CLIENTS,
        min_available_clients=NUM_CLIENTS,
    )

    if resume:
        params = strategy.load_latest_parameters()
        if params is not None:
            strategy.initial_parameters = params

    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
        client_resources={"num_cpus": 1},
        ray_init_args={"include_dashboard": False, "log_to_driver": False},
    )
    return strategy, history


def main():
    tmp_dir = "/tmp/ftfl_smoke_checkpoints"
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)
    os.makedirs(tmp_dir)

    print("=== Run 1: 2 rounds ===")
    strategy1, history1 = run(tmp_dir, num_rounds=2, resume=False)
    print("current_round after run1:", strategy1.current_round)
    print("reliability after run1:", strategy1.reliability)

    print("\n=== Run 2: resume, 1 more round ===")
    strategy2, history2 = run(tmp_dir, num_rounds=1, resume=True)
    print("current_round after run2:", strategy2.current_round)
    print("reliability after run2:", strategy2.reliability)

    assert strategy2.current_round >= strategy1.current_round
    print("\nSmoke test PASSED.")


if __name__ == "__main__":
    main()
