import pytest
import torch


@pytest.fixture
def device():
    return torch.device("cpu")


@pytest.fixture
def tiny_vit():
    """Tiny ViTSDenoiser for fast CPU tests."""
    from eqm_xpred.model import ViTSDenoiser
    return ViTSDenoiser(
        img_size=32, patch_size=4, in_chans=3,
        dim=64, depth=2, num_heads=4, mlp_ratio=2.0,
    )


@pytest.fixture
def tiny_batch(device):
    B, C, H, W = 2, 3, 32, 32
    x = torch.randn(B, C, H, W)
    eps = torch.randn(B, C, H, W)
    t = torch.rand(B)
    return x, eps, t
