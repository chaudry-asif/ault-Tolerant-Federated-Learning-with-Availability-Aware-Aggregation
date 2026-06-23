"""
Flower-free, single-process federated simulation used to produce the honest
evaluation numbers reported in the paper. It exercises the SAME aggregation
logic the Dockerized server uses (AvailabilityAwareFedAvg.aggregate_updates),
including the multi-factor contribution score, the data-diversity bonus, and
the universal-inclusion stale buffer, on the real Fashion-MNIST non-IID
partitions.

Outputs (matching the format consumed by scripts/plot_results.py):
  results/metrics.jsonl      - per-round aggregation metrics
  results/eval_history.json  - [round, test_loss, {accuracy, round}] per round
  checkpoints/global_model_round_*.pt
"""
import json
import os
import sys
import copy
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from common.models import get_model                       # noqa: E402
from common.data import build_client_loaders, build_central_test_loader  # noqa: E402
from common.reliability import profile_for_client          # noqa: E402
from server.strategy import AvailabilityAwareFedAvg         # noqa: E402

NUM_CLIENTS = 5
NUM_ROUNDS = 10
LOCAL_EPOCHS = 1
LR = 0.01
ALPHA = 0.3
SEED = 42
DATA_DIR = os.path.join(ROOT, "data")
CKPT_DIR = os.path.join(ROOT, "checkpoints")
RESULTS = os.path.join(ROOT, "results")

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(max(1, os.cpu_count() or 1))
DEVICE = torch.device("cpu")


def get_params(model):
    return [v.cpu().numpy() for _, v in model.state_dict().items()]


def set_params(model, params):
    sd = model.state_dict()
    new_sd = {k: torch.tensor(v) for k, v in zip(sd.keys(), params)}
    model.load_state_dict(new_sd, strict=True)


def local_train(params, loader, epochs, lr):
    model = get_model().to(DEVICE)
    set_params(model, params)
    model.train()
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    tot_loss, tot_correct, tot = 0.0, 0, 0
    for _ in range(epochs):
        for x, y in loader:
            opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * y.size(0)
            tot_correct += (out.argmax(1) == y).sum().item()
            tot += y.size(0)
    return get_params(model), tot_loss / max(1, tot), tot_correct / max(1, tot), tot


def evaluate(params, loader):
    model = get_model().to(DEVICE)
    set_params(model, params)
    model.eval()
    crit = nn.CrossEntropyLoss()
    tot_loss, tot_correct, tot = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            out = model(x)
            tot_loss += crit(out, y).item() * y.size(0)
            tot_correct += (out.argmax(1) == y).sum().item()
            tot += y.size(0)
    return tot_loss / tot, tot_correct / tot


def main():
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)
    metrics_path = os.path.join(RESULTS, "metrics.jsonl")
    open(metrics_path, "w").close()  # truncate

    print("Loading data / building non-IID partitions...")
    loaders, profiles, label_hists = {}, {}, {}
    for cid in range(NUM_CLIENTS):
        tr, _ = build_client_loaders(cid, NUM_CLIENTS, DATA_DIR, ALPHA, 32, SEED)
        loaders[cid] = tr
        profiles[cid] = profile_for_client(cid, NUM_CLIENTS, seed=SEED)
        sub = tr.dataset
        tgt = np.array(sub.dataset.targets)[np.array(sub.indices)]
        label_hists[cid] = np.bincount(tgt, minlength=10).tolist()
        print(f"  client {cid}: {len(sub)} train samples, profile "
              f"drop={profiles[cid].drop_prob} straggler={profiles[cid].straggler_prob}")

    test_loader = build_central_test_loader(DATA_DIR, batch_size=512)

    strategy = AvailabilityAwareFedAvg(
        num_clients=NUM_CLIENTS,
        checkpoint_dir=CKPT_DIR,
        metrics_path=metrics_path,
        beta=0.8, staleness_tau=5.0,
        lambda_div=1.0, tau_fresh=2.0, max_stale_rounds=3,
        universal_inclusion=True,
    )

    global_params = get_params(get_model())
    eval_history = []
    loss0, acc0 = evaluate(global_params, test_loader)
    eval_history.append([0, loss0, {"accuracy": acc0, "round": 0}])
    print(f"Round 0 (init): test_loss={loss0:.4f} acc={acc0:.4f}")

    for rnd in range(1, NUM_ROUNDS + 1):
        import time as _time
        round_t0 = _time.time()
        fresh = []
        dropped, stragglers = [], []
        round_delay = 0.0
        for cid in range(NUM_CLIENTS):
            outcome = profiles[cid].sample_round_outcome()
            if outcome["dropped"]:
                dropped.append(cid)
                continue
            if outcome["is_straggler"]:
                stragglers.append(cid)
            round_delay = max(round_delay, outcome["simulated_delay"])
            new_p, tl, ta, n = local_train(global_params, loaders[cid], LOCAL_EPOCHS, LR)
            fresh.append({
                "client_id": cid, "ndarrays": new_p, "num_samples": n,
                "simulated_delay": outcome["simulated_delay"],
                "is_straggler": outcome["is_straggler"],
                "train_loss": tl, "train_accuracy": ta,
                "label_hist": label_hists[cid],
            })

        # Round wall-clock = real compute time + the round's straggler-bound
        # simulated network delay (round is gated by the slowest responder).
        round_wall = (_time.time() - round_t0) + round_delay
        aggregated, record = strategy.aggregate_updates(rnd, fresh, round_wall_time=round_wall)
        if aggregated is not None:
            global_params = aggregated
            torch.save(global_params, os.path.join(CKPT_DIR, f"global_model_round_{rnd}.pt"))
            torch.save(global_params, os.path.join(CKPT_DIR, "global_model_latest.pt"))

        loss, acc = evaluate(global_params, test_loader)
        eval_history.append([rnd, loss, {"accuracy": acc, "round": rnd}])
        print(f"Round {rnd}: responders={sorted({u['client_id'] for u in fresh})} "
              f"dropped={dropped} stale_included={record['num_stale_included']} "
              f"inclusion={record['inclusion_rate']:.2f} | "
              f"test_loss={loss:.4f} acc={acc:.4f}")

    # final repeat marker (matches original eval_history convention)
    eval_history.append([0, eval_history[-1][1], {"accuracy": eval_history[-1][2]["accuracy"], "round": 0}])
    with open(os.path.join(RESULTS, "eval_history.json"), "w") as f:
        json.dump(eval_history, f, indent=2)

    final_acc = eval_history[-2][2]["accuracy"]
    init_acc = eval_history[0][2]["accuracy"]
    print(f"\nDONE. init_acc={init_acc*100:.2f}%  final_acc={final_acc*100:.2f}%")


if __name__ == "__main__":
    main()
