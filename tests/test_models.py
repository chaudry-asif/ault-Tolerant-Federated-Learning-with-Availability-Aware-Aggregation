import torch

from src.common.models import get_model


def test_model_output_shape():
    model = get_model(num_classes=10)
    x = torch.randn(4, 1, 28, 28)
    out = model(x)
    assert out.shape == (4, 10)


def test_model_param_count_reasonable():
    model = get_model()
    n_params = sum(p.numel() for p in model.parameters())
    # Should be a small model (<1M params) suitable for laptop FL simulation
    assert 0 < n_params < 1_000_000
