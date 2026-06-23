"""
Visualize the non-IID Dirichlet partition assigned to each client.
Useful for the report's "Method - Distribution/Decentralization" section
to demonstrate the heterogeneity of client data (key to the "universal
inclusion" framing: different clients represent different communities
with different label distributions).

Usage:
  python3 visualize_partition.py --num-clients 5 --alpha 0.3 --out results/plots
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, "/app/src")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from common.data import partition_summary, NUM_CLASSES  # noqa: E402

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-clients", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--data-dir", default="/app/data")
    parser.add_argument("--out", default="results/plots")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    summary = partition_summary(
        num_clients=args.num_clients, alpha=args.alpha, data_dir=args.data_dir
    )

    matrix = np.array([summary[c] for c in range(args.num_clients)])

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    bottom = np.zeros(args.num_clients)
    x = np.arange(args.num_clients)
    for class_idx in range(NUM_CLASSES):
        ax.bar(x, matrix[:, class_idx], bottom=bottom, label=CLASS_NAMES[class_idx])
        bottom += matrix[:, class_idx]

    ax.set_xticks(x)
    ax.set_xticklabels([f"client {i}" for i in range(args.num_clients)])
    ax.set_ylabel("Number of samples")
    ax.set_title(f"Non-IID partition (Dirichlet alpha={args.alpha})")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "client_partition.png"))
    plt.close()
    print(f"Saved partition plot to {os.path.join(args.out, 'client_partition.png')}")


if __name__ == "__main__":
    main()
