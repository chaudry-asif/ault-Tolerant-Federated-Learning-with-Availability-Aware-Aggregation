"""
Centralized (server-side) evaluation of the global model on the held-out
Fashion-MNIST test set. Used by the strategy's `evaluate_fn` to produce
the global convergence curve (independent of per-client local evaluation).
"""

from __future__ import annotations

import sys
from collections import OrderedDict

import torch
import torch.nn as nn

sys.path.insert(0, "/app/src")  # noqa: E402
from common.models import get_model  # noqa: E402
from common.data import build_central_test_loader  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_evaluate_fn(data_dir: str = "/app/data", batch_size: int = 256):
    test_loader = build_central_test_loader(data_dir=data_dir, batch_size=batch_size)
    model = get_model().to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    def evaluate(server_round, parameters, config):
        params_dict = zip(model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        model.load_state_dict(state_dict, strict=True)
        model.eval()

        total_loss, total_correct, total_samples = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                loss = criterion(outputs, labels)
                total_loss += loss.item() * labels.size(0)
                total_correct += (outputs.argmax(1) == labels).sum().item()
                total_samples += labels.size(0)

        avg_loss = total_loss / total_samples
        accuracy = total_correct / total_samples
        return avg_loss, {"accuracy": accuracy, "round": server_round}

    return evaluate
