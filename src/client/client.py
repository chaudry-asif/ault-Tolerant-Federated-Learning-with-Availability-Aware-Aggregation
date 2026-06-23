"""
Flower client for the Fault-Tolerant Federated Learning project.

Each client:
  1. Trains a local SmallCNN on its non-IID Fashion-MNIST partition.
  2. Reports training metrics plus metadata used by the server's
     availability-aware aggregation strategy (timestamp, sample count,
     simulated reliability info).
  3. May simulate a "dropout" (raise an exception so the server marks it
     as unavailable for the round) or a "straggler" delay, according to
     its ReliabilityProfile.

Environment variables (set via docker-compose):
  CLIENT_ID         - integer client identifier (0-indexed)
  NUM_CLIENTS       - total number of clients in the federation
  SERVER_ADDRESS    - host:port of the Flower server
  DATA_DIR          - path to dataset cache
  DIRICHLET_ALPHA   - non-IID skew parameter (lower = more skewed)
  LOCAL_EPOCHS      - local training epochs per round
  BATCH_SIZE        - local batch size
  LR                - local learning rate
  SEED              - global RNG seed for reproducibility
"""

from __future__ import annotations

import os
import sys
import json
import time
import logging

import flwr as fl
import numpy as np
import torch
import torch.nn as nn
from collections import OrderedDict

sys.path.insert(0, "/app/src")  # noqa: E402 (container path)
from common.models import get_model  # noqa: E402
from common.data import build_client_loaders  # noqa: E402
from common.reliability import profile_for_client  # noqa: E402

logging.basicConfig(level=logging.INFO, format="[Client %(client_id)s] %(message)s")


def get_env(name: str, default, cast=str):
    val = os.environ.get(name, default)
    return cast(val)


CLIENT_ID = get_env("CLIENT_ID", "0", int)
NUM_CLIENTS = get_env("NUM_CLIENTS", "5", int)
SERVER_ADDRESS = get_env("SERVER_ADDRESS", "server:8080", str)
DATA_DIR = get_env("DATA_DIR", "/app/data", str)
DIRICHLET_ALPHA = get_env("DIRICHLET_ALPHA", "0.3", float)
LOCAL_EPOCHS = get_env("LOCAL_EPOCHS", "1", int)
BATCH_SIZE = get_env("BATCH_SIZE", "32", int)
LR = get_env("LR", "0.01", float)
SEED = get_env("SEED", "42", int)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

logger = logging.getLogger(__name__)
_log_extra = {"client_id": CLIENT_ID}


class _DefaultClientIDFilter(logging.Filter):
    """Ensure every log record (including Flower/gRPC internals that propagate
    to the root logger) carries a `client_id`, so the root formatter
    `[Client %(client_id)s]` never raises KeyError/ValueError."""

    def filter(self, record):
        if not hasattr(record, "client_id"):
            record.client_id = CLIENT_ID
        return True


for _h in logging.getLogger().handlers:
    _h.addFilter(_DefaultClientIDFilter())


def set_parameters(model: nn.Module, parameters: list) -> None:
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    model.load_state_dict(state_dict, strict=True)


def get_parameters(model: nn.Module) -> list:
    return [val.cpu().numpy() for _, val in model.state_dict().items()]


def train(model, train_loader, epochs, lr):
    model.to(DEVICE)
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)

    total_loss, total_correct, total_samples = 0.0, 0, 0
    for _ in range(epochs):
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            total_correct += (outputs.argmax(1) == labels).sum().item()
            total_samples += labels.size(0)

    return {
        "loss": total_loss / max(1, total_samples),
        "accuracy": total_correct / max(1, total_samples),
        "num_samples": total_samples,
    }


def evaluate(model, val_loader):
    model.to(DEVICE)
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss, total_correct, total_samples = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)
            total_correct += (outputs.argmax(1) == labels).sum().item()
            total_samples += labels.size(0)

    return {
        "loss": total_loss / max(1, total_samples),
        "accuracy": total_correct / max(1, total_samples),
        "num_samples": total_samples,
    }


class FaultTolerantClient(fl.client.NumPyClient):
    """Flower client wrapping a SmallCNN with simulated reliability behaviour."""

    def __init__(self, client_id: int, num_clients: int):
        self.client_id = client_id
        self.model = get_model()
        self.train_loader, self.val_loader = build_client_loaders(
            client_id=client_id,
            num_clients=num_clients,
            data_dir=DATA_DIR,
            alpha=DIRICHLET_ALPHA,
            batch_size=BATCH_SIZE,
            seed=SEED,
        )
        self.profile = profile_for_client(client_id, num_clients, seed=SEED)
        self.round_counter = 0

        # Local label histogram, reported to the server so it can compute this
        # client's data-diversity score V_i (statistical uniqueness of the
        # local label distribution vs. the global average).
        try:
            subset = self.train_loader.dataset
            targets = np.array(subset.dataset.targets)[np.array(subset.indices)]
            self.label_hist = np.bincount(targets, minlength=10).tolist()
        except Exception:
            self.label_hist = [0] * 10

        logger.info(
            "Initialized: %d train batches, %d val batches, profile drop=%.2f straggler=%.2f",
            len(self.train_loader),
            len(self.val_loader),
            self.profile.drop_prob,
            self.profile.straggler_prob,
            extra=_log_extra,
        )

    def get_parameters(self, config):
        return get_parameters(self.model)

    def fit(self, parameters, config):
        self.round_counter += 1
        outcome = self.profile.sample_round_outcome()

        if outcome["dropped"]:
            logger.warning(
                "Round %d: simulating DROPOUT (client unavailable).",
                self.round_counter,
                extra=_log_extra,
            )
            # Raising forces the Flower server to treat this as a failure
            # for this round, exercising the fault-tolerant aggregation path.
            raise RuntimeError(
                f"client {self.client_id} simulated dropout in round {self.round_counter}"
            )

        if outcome["is_straggler"]:
            logger.info(
                "Round %d: STRAGGLER - simulating extra delay of %.2fs",
                self.round_counter,
                outcome["simulated_delay"],
                extra=_log_extra,
            )
            time.sleep(outcome["simulated_delay"])
        else:
            time.sleep(outcome["simulated_delay"])

        set_parameters(self.model, parameters)
        metrics = train(self.model, self.train_loader, LOCAL_EPOCHS, LR)

        metrics_out = {
            "client_id": self.client_id,
            "train_loss": metrics["loss"],
            "train_accuracy": metrics["accuracy"],
            "is_straggler": outcome["is_straggler"],
            "simulated_delay": outcome["simulated_delay"],
            "label_hist": json.dumps(self.label_hist),
            "timestamp": time.time(),
            "round": self.round_counter,
        }

        logger.info(
            "Round %d: trained on %d samples | loss=%.4f acc=%.4f",
            self.round_counter,
            metrics["num_samples"],
            metrics["loss"],
            metrics["accuracy"],
            extra=_log_extra,
        )

        return get_parameters(self.model), metrics["num_samples"], metrics_out

    def evaluate(self, parameters, config):
        set_parameters(self.model, parameters)
        metrics = evaluate(self.model, self.val_loader)
        logger.info(
            "Local eval | loss=%.4f acc=%.4f (n=%d)",
            metrics["loss"],
            metrics["accuracy"],
            metrics["num_samples"],
            extra=_log_extra,
        )
        return (
            metrics["loss"],
            metrics["num_samples"],
            {"accuracy": metrics["accuracy"]},
        )


def main():
    client = FaultTolerantClient(CLIENT_ID, NUM_CLIENTS)

    while True:
        try:
            logger.info(
                "Connecting to %s",
                SERVER_ADDRESS,
                extra=_log_extra,
            )

            fl.client.start_numpy_client(
                server_address=SERVER_ADDRESS,
                client=client,
            )

        except Exception as e:
            logger.warning(
                "Connection lost: %s",
                e,
                extra=_log_extra,
            )
            logger.warning(
                "Retrying in 5 seconds...",
                extra=_log_extra,
            )
            time.sleep(5)


if __name__ == "__main__":
    main()
