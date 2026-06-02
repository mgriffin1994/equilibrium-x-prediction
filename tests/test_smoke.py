"""End-to-end smoke tests for the noise-unconditional ViT-S training loop."""
import torch

from eqm_xpred.losses import x_pred_mse_loss
from eqm_xpred.model import ViTSDenoiser
from eqm_xpred.schedule import expand_t_to_pixels, interpolate, sample_t


def make_tiny_model():
    return ViTSDenoiser(
        img_size=32, patch_size=4, in_chans=3,
        dim=64, depth=2, num_heads=4, mlp_ratio=2.0,
    )


def _step(model, optimizer, x, mode):
    eps = torch.randn_like(x)
    grid = model.grid_size if mode == "per_token" else 1
    t = sample_t(x.shape[0], mode=mode, grid_size=grid)
    z_t = interpolate(x, eps, expand_t_to_pixels(t, img_size=x.shape[-1]))
    optimizer.zero_grad()
    loss = x_pred_mse_loss(model, z_t, x)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss.item()


def test_three_steps_global_no_nan():
    torch.manual_seed(0)
    model = make_tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randn(4, 3, 32, 32)
    losses = [_step(model, optimizer, x, mode="global") for _ in range(3)]
    assert all(l >= 0 and l == l for l in losses), losses


def test_three_steps_per_token_no_nan():
    torch.manual_seed(0)
    model = make_tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randn(4, 3, 32, 32)
    losses = [_step(model, optimizer, x, mode="per_token") for _ in range(3)]
    assert all(l >= 0 and l == l for l in losses), losses


def test_model_forward_shape():
    model = make_tiny_model()
    z = torch.randn(3, 3, 32, 32)
    out = model(z)
    assert out.shape == (3, 3, 32, 32)
    assert out.isfinite().all()


def test_schedule_interpolate_endpoints():
    x = torch.randn(2, 3, 32, 32)
    eps = torch.randn_like(x)
    assert torch.allclose(interpolate(x, eps, torch.ones(2)), x, atol=1e-6)
    assert torch.allclose(interpolate(x, eps, torch.zeros(2)), eps, atol=1e-6)
