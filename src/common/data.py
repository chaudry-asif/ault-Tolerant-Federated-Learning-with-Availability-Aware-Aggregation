"""
Data loading and non-IID partitioning utilities.

The "Universal Inclusion" framing of this project assumes that each
federated client represents a different community/device profile with
its own, skewed label distribution (non-IID data), mirroring real-world
deployments where data collected by different organizations or regions
is heterogeneous.

We use Fashion-MNIST (10 classes, 28x28 grayscale) and partition it
across clients using a Dirichlet distribution over class labels, which
is the de-facto standard way of generating non-IID splits in FL research.
"""

from __future__ import annotations

import numpy as np
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

NUM_CLASSES = 10

_TRANSFORM = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),  # Fashion-MNIST stats
    ]
)


def load_datasets(data_dir: str = "./data"):
    """Download (if needed) and return the train/test Fashion-MNIST datasets."""
    train_ds = datasets.FashionMNIST(
        root=data_dir, train=True, download=False, transform=_TRANSFORM
    )
    test_ds = datasets.FashionMNIST(
        root=data_dir, train=False, download=False, transform=_TRANSFORM
    )
    return train_ds, test_ds


def dirichlet_partition(
    dataset: Dataset,
    num_clients: int,
    alpha: float = 0.3,
    seed: int = 42,
) -> list[np.ndarray]:
    """
    Partition `dataset` indices across `num_clients` using a Dirichlet(alpha)
    distribution per class. Lower alpha -> more non-IID (label skew).

    Returns a list of index arrays, one per client.
    """
    rng = np.random.default_rng(seed)
    labels = np.array(dataset.targets)
    client_indices: list[list[int]] = [[] for _ in range(num_clients)]

    for c in range(NUM_CLASSES):
        idx_c = np.where(labels == c)[0]
        rng.shuffle(idx_c)

        proportions = rng.dirichlet(alpha=np.repeat(alpha, num_clients))
        # Convert proportions to split points
        split_points = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
        splits = np.split(idx_c, split_points)

        for client_id, split in enumerate(splits):
            client_indices[client_id].extend(split.tolist())

    for client_id in range(num_clients):
        rng.shuffle(client_indices[client_id])

    return [np.array(idx) for idx in client_indices]


def build_client_loaders(
    client_id: int,
    num_clients: int,
    data_dir: str = "./data",
    alpha: float = 0.3,
    batch_size: int = 32,
    seed: int = 42,
    val_split: float = 0.1,
) -> tuple[DataLoader, DataLoader]:
    """
    Build train/val DataLoaders for a single client given a fixed,
    deterministic non-IID partitioning seed shared by all clients.
    """
    train_ds, _ = load_datasets(data_dir)
    partitions = dirichlet_partition(train_ds, num_clients, alpha=alpha, seed=seed)
    indices = partitions[client_id]

    n_val = max(1, int(len(indices) * val_split))
    val_idx = indices[:n_val]
    train_idx = indices[n_val:]

    train_subset = Subset(train_ds, train_idx)
    val_subset = Subset(train_ds, val_idx)

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def build_central_test_loader(
    data_dir: str = "./data", batch_size: int = 256
) -> DataLoader:
    """Build the global test-set loader used by the server for evaluation."""
    _, test_ds = load_datasets(data_dir)
    return DataLoader(test_ds, batch_size=batch_size, shuffle=False)


def partition_summary(
    num_clients: int, alpha: float, seed: int = 42, data_dir="./data"
):
    """Return a dict mapping client_id -> per-class sample counts (for reports)."""
    train_ds, _ = load_datasets(data_dir)
    labels = np.array(train_ds.targets)
    partitions = dirichlet_partition(train_ds, num_clients, alpha=alpha, seed=seed)

    summary = {}
    for cid, idx in enumerate(partitions):
        counts = np.bincount(labels[idx], minlength=NUM_CLASSES)
        summary[cid] = counts.tolist()
    return summary
