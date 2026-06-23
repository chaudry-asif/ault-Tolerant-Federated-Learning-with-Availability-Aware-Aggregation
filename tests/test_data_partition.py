import numpy as np
import torch
from torch.utils.data import Dataset

from src.common.data import dirichlet_partition, NUM_CLASSES


class _FakeDataset(Dataset):
    """Tiny fake dataset with a `.targets` attribute, mimicking torchvision."""

    def __init__(self, n_per_class=100):
        self.targets = []
        for c in range(NUM_CLASSES):
            self.targets.extend([c] * n_per_class)
        self.targets = torch.tensor(self.targets)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return torch.zeros(1, 28, 28), self.targets[idx]


def test_partition_covers_all_samples_no_overlap():
    ds = _FakeDataset(n_per_class=50)
    num_clients = 4
    partitions = dirichlet_partition(ds, num_clients=num_clients, alpha=0.5, seed=1)

    all_indices = np.concatenate(partitions)
    assert len(all_indices) == len(ds)
    assert len(set(all_indices.tolist())) == len(ds)  # no duplicates


def test_partition_deterministic_with_seed():
    ds = _FakeDataset(n_per_class=50)
    p1 = dirichlet_partition(ds, num_clients=3, alpha=0.3, seed=123)
    p2 = dirichlet_partition(ds, num_clients=3, alpha=0.3, seed=123)
    for a, b in zip(p1, p2):
        assert np.array_equal(a, b)


def test_low_alpha_increases_skew():
    ds = _FakeDataset(n_per_class=100)
    num_clients = 5

    # Low alpha -> high skew -> higher variance in per-client class counts
    low_alpha_partitions = dirichlet_partition(ds, num_clients, alpha=0.05, seed=7)
    high_alpha_partitions = dirichlet_partition(ds, num_clients, alpha=10.0, seed=7)

    labels = np.array(ds.targets)

    def class_count_variance(partitions):
        variances = []
        for c in range(NUM_CLASSES):
            counts = []
            for idx in partitions:
                counts.append(int(np.sum(labels[idx] == c)))
            variances.append(np.var(counts))
        return np.mean(variances)

    low_var = class_count_variance(low_alpha_partitions)
    high_var = class_count_variance(high_alpha_partitions)

    assert low_var > high_var
