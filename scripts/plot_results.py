"""
Generate evaluation figures from results/metrics.jsonl, as required by the
project's "Evaluation" report section:

  1. global_accuracy.png      - global test accuracy vs. round (convergence)
  2. global_loss.png          - global test loss vs. round
  3. participation_rate.png   - fraction of clients responding per round
  4. reliability_scores.png   - per-client reliability score over time
  5. round_duration.png       - wall-clock duration per round
  6. client_partition.png     - per-client class distribution (non-IID)
  7. bytes_transferred.png    - cumulative simulated bytes transferred

Usage:
  python3 plot_results.py --metrics results/metrics.jsonl --out results/plots
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

sns.set_theme(style="whitegrid")


def load_metrics(path: str) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def plot_global_metrics(records, out_dir, eval_history=None):
    rounds = [r["round"] for r in records]

    # Participation rate
    participation = [r["participation_rate"] for r in records]
    plt.figure(figsize=(6, 4), dpi=150)
    plt.plot(rounds, participation, marker="o")
    plt.ylim(0, 1.05)
    plt.xlabel("Round")
    plt.ylabel("Participation rate")
    plt.title("Client participation rate per round")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "participation_rate.png"))
    plt.close()

    # Round duration
    durations = [r["duration_sec"] for r in records]
    plt.figure(figsize=(6, 4), dpi=150)
    plt.plot(rounds, durations, marker="o", color="darkorange")
    plt.xlabel("Round")
    plt.ylabel("Duration (s)")
    plt.title("Wall-clock round duration")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "round_duration.png"))
    plt.close()

    # Universal inclusion: participation rate vs. inclusion rate
    if records and "inclusion_rate" in records[0]:
        inclusion = [r.get("inclusion_rate", 1.0) for r in records]
        plt.figure(figsize=(6, 4), dpi=150)
        plt.plot(rounds, participation, marker="o", label="Participation rate")
        plt.plot(rounds, inclusion, marker="s", color="seagreen",
                 label="Inclusion rate (universal)")
        plt.ylim(0, 1.08)
        plt.xlabel("Round")
        plt.ylabel("Fraction of clients")
        plt.title("Participation vs. universal inclusion rate")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "inclusion_rate.png"))
        plt.close()

    # Average data-diversity bonus per round
    if records and "avg_diversity_bonus" in records[0]:
        div = [r.get("avg_diversity_bonus", 1.0) for r in records]
        plt.figure(figsize=(6, 4), dpi=150)
        plt.plot(rounds, div, marker="o", color="purple")
        plt.xlabel("Round")
        plt.ylabel("Avg. diversity bonus $V_i$")
        plt.title("Average data-diversity bonus per round")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "diversity_bonus.png"))
        plt.close()

    # Reliability scores over time
    client_ids = sorted({cid for r in records for cid in r["reliability"].keys()})
    plt.figure(figsize=(6, 4), dpi=150)
    for cid in client_ids:
        scores = [
            r["reliability"].get(cid, r["reliability"].get(str(cid))) for r in records
        ]
        plt.plot(rounds, scores, marker=".", label=f"client {cid}")
    plt.xlabel("Round")
    plt.ylabel("Reliability score (EWMA)")
    plt.title("Per-client reliability score over time")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "reliability_scores.png"))
    plt.close()

    # Cumulative simulated bytes transferred
    # Approximate model size: number of parameters * 4 bytes (float32),
    # transferred once per responding client per round.
    if records and "clients" in records[0]:
        model_param_bytes = estimate_model_bytes()
        cumulative_bytes = []
        running = 0
        for r in records:
            running += len(r["clients"]) * model_param_bytes * 2  # up + down
            cumulative_bytes.append(running / (1024 * 1024))  # MB
        plt.figure(figsize=(6, 4), dpi=150)
        plt.plot(rounds, cumulative_bytes, marker="o", color="seagreen")
        plt.xlabel("Round")
        plt.ylabel("Cumulative traffic (MB)")
        plt.title("Cumulative simulated communication traffic")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "bytes_transferred.png"))
        plt.close()

    if eval_history:
        eval_rounds = [e[0] for e in eval_history]
        losses = [e[1] for e in eval_history]
        accs = [e[2].get("accuracy") for e in eval_history]

        plt.figure(figsize=(6, 4), dpi=150)
        plt.plot(eval_rounds, accs, marker="o", color="crimson")
        plt.ylim(0, 1.0)
        plt.xlabel("Round")
        plt.ylabel("Global test accuracy")
        plt.title("Global model convergence (test accuracy)")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "global_accuracy.png"))
        plt.close()

        plt.figure(figsize=(6, 4), dpi=150)
        plt.plot(eval_rounds, losses, marker="o", color="navy")
        plt.xlabel("Round")
        plt.ylabel("Global test loss")
        plt.title("Global model convergence (test loss)")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "global_loss.png"))
        plt.close()


def estimate_model_bytes():
    try:
        import sys

        sys.path.insert(0, "/app/src")
        from common.models import get_model

        model = get_model()
        n_params = sum(p.numel() for p in model.parameters())
        return n_params * 4  # float32
    except Exception:
        return 2_000_000 * 4  # rough fallback estimate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", default="results/metrics.jsonl")
    parser.add_argument("--out", default="results/plots")
    parser.add_argument(
        "--eval-history",
        default="results/eval_history.json",
        help="optional eval_history.json from server",
    )
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    records = load_metrics(args.metrics)
    if not records:
        print(f"No records found in {args.metrics}")
        return

    eval_history = None
    if args.eval_history and os.path.exists(args.eval_history):
        with open(args.eval_history) as f:
            eval_history = json.load(f)

    plot_global_metrics(records, args.out, eval_history=eval_history)
    print(f"Plots written to {args.out}")


if __name__ == "__main__":
    main()
