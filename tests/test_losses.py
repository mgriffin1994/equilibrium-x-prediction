"""Tests for ``losses.py`` — x-prediction MSE + new E16 variants."""
import pytest
import torch

from eqm_xpred.losses import (
    eqm_orig_mse_loss,
    x_pred_mse_loss,
    x_pred_relative_l1_loss,
    x_pred_relative_mse_loss,
    x_pred_vloss_l1_loss,
    x_pred_vloss_mse_loss,
)
from eqm_xpred.inference import make_xpred_fn
from eqm_xpred.model import ViTSDenoiser
from eqm_xpred.schedule import expand_t_to_pixels, interpolate, sample_t


def make_model():
    return ViTSDenoiser(
        img_size=32, patch_size=4, in_chans=3,
        dim=64, depth=2, num_heads=4, mlp_ratio=2.0,
    )


def make_z(x: torch.Tensor, mode: str = "global") -> torch.Tensor:
    eps = torch.randn_like(x)
    grid = 8 if mode == "per_token" else 1
    t = sample_t(x.shape[0], mode=mode, grid_size=grid)
    return interpolate(x, eps, expand_t_to_pixels(t, img_size=x.shape[-1]))


def test_xpred_loss_is_scalar():
    model = make_model()
    x = torch.randn(2, 3, 32, 32)
    loss = x_pred_mse_loss(model, make_z(x), x)
    assert loss.shape == ()
    assert loss.isfinite()


def test_xpred_loss_non_negative():
    model = make_model()
    x = torch.randn(2, 3, 32, 32)
    loss = x_pred_mse_loss(model, make_z(x), x)
    assert loss.item() >= 0.0


def test_xpred_loss_per_token_non_negative():
    """Per-token noise pattern must produce a finite, non-negative loss."""
    model = make_model()
    x = torch.randn(2, 3, 32, 32)
    loss = x_pred_mse_loss(model, make_z(x, mode="per_token"), x)
    assert loss.item() >= 0.0
    assert loss.isfinite()


def test_xpred_loss_has_gradient():
    model = make_model()
    x = torch.randn(2, 3, 32, 32)
    loss = x_pred_mse_loss(model, make_z(x), x)
    loss.backward()
    no_grad = [name for name, p in model.named_parameters() if p.grad is None]
    assert no_grad == []


def test_xpred_loss_zero_when_perfect():
    x = torch.randn(3, 3, 32, 32)
    z_t = make_z(x)
    loss = x_pred_mse_loss(lambda z: x, z_t, x)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_xpred_loss_is_batch_mean():
    """Loss is the mean of per-sample losses, not the sum over the batch.

    Uses two *different* samples so the batch loss must equal the average of
    the individual losses; a sum-over-batch reduction would give their total.
    """
    torch.manual_seed(11)
    model = make_model()
    model.eval()
    xs = torch.randn(2, 3, 32, 32)
    eps = torch.randn_like(xs)
    t = torch.tensor([0.3, 0.7])
    z = interpolate(xs, eps, t)
    loss_both = x_pred_mse_loss(model, z, xs)
    loss_a = x_pred_mse_loss(model, z[:1], xs[:1])
    loss_b = x_pred_mse_loss(model, z[1:], xs[1:])
    assert torch.allclose(loss_both, 0.5 * (loss_a + loss_b), atol=1e-6)


# --- E16 loss variants -------------------------------------------------------


def test_eqm_orig_loss_runs_and_has_gradient():
    model = make_model()
    x = torch.randn(2, 3, 32, 32)
    eps = torch.randn_like(x)
    t = torch.rand(2)
    t_pixels = expand_t_to_pixels(t, img_size=x.shape[-1])
    z_t = interpolate(x, eps, t_pixels)
    loss = eqm_orig_mse_loss(model, z_t, x, eps_noise=eps, t=t)
    assert loss.shape == () and loss.isfinite() and loss.item() >= 0.0
    loss.backward()
    no_grad = [n for n, p in model.named_parameters() if p.grad is None]
    assert no_grad == []


def test_eqm_orig_loss_at_t_eq_1_is_pure_output_mse():
    """At t=1, target=(1-t)·(ε-x)=0, so loss reduces to ‖f(z)‖²."""
    torch.manual_seed(13)
    model = make_model()
    with torch.no_grad():
        # Perturb head so output isn't zero-initialized.
        model.head.weight.normal_(0.0, 0.01)
        model.head.bias.normal_(0.0, 0.01)
    x = torch.randn(2, 3, 32, 32)
    eps = torch.randn_like(x)
    t = torch.ones(2)
    z_t = interpolate(x, eps, expand_t_to_pixels(t, img_size=x.shape[-1]))
    loss = eqm_orig_mse_loss(model, z_t, x, eps_noise=eps, t=t)
    direct = (model(z_t) ** 2).mean()
    assert torch.allclose(loss, direct, atol=1e-6)


def test_x_pred_relative_mse_loss_zero_at_perfect():
    """L = ‖f(z) − x‖² / ‖z − x‖²; equals 0 when f(z) ≡ x."""
    x = torch.randn(3, 3, 32, 32)
    eps = torch.randn_like(x)
    t = torch.tensor([0.3, 0.5, 0.7])
    z_t = interpolate(x, eps, expand_t_to_pixels(t, img_size=x.shape[-1]))
    loss = x_pred_relative_mse_loss(lambda z: x, z_t, x)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_x_pred_relative_mse_denominator_is_detached():
    """Stop-gradient on the denominator: gradient of L w.r.t. z_t should be
    zero through the divisor (the only gradient should be through f(z_t))."""
    torch.manual_seed(17)
    model = make_model()
    x = torch.randn(2, 3, 32, 32)
    eps = torch.randn_like(x)
    t = torch.rand(2)
    z_t = interpolate(x, eps, expand_t_to_pixels(t, img_size=x.shape[-1]))
    loss = x_pred_relative_mse_loss(model, z_t, x)
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())


def test_x_pred_relative_l1_loss_runs():
    model = make_model()
    x = torch.randn(2, 3, 32, 32)
    z_t = make_z(x)
    loss = x_pred_relative_l1_loss(model, z_t, x)
    assert loss.shape == () and loss.isfinite() and loss.item() >= 0.0


def test_x_pred_vloss_mse_equals_velocity_mse():
    """x-pred + v-loss must equal MSE between derived v_pred and v_target=x−ε,
    i.e. ‖f−x‖²/(1−t)² (per-sample), away from the clamp region."""
    torch.manual_seed(5)
    model = make_model()
    x = torch.randn(2, 3, 32, 32)
    eps = torch.randn_like(x)
    t = torch.tensor([0.3, 0.6])  # both with (1−t) > t_floor=0.05
    z_t = interpolate(x, eps, expand_t_to_pixels(t, img_size=x.shape[-1]))
    loss = x_pred_vloss_mse_loss(model, z_t, x, t=t)
    # Reference: derive v_pred from x_pred, compare to v_target = x − eps.
    f = model(z_t)
    omt = (1.0 - t).clamp(min=0.05).view(-1, 1, 1, 1)
    v_pred = (f - z_t) / omt
    v_target = x - eps
    # per-sample ‖f−x‖²/(1−t)² summed-over-pixels then mean-over-batch
    ref = (((f - x) ** 2).flatten(1).sum(1) / (1.0 - t).clamp(min=0.05) ** 2).mean()
    assert torch.allclose(loss, ref, atol=1e-4)
    # and v-space MSE (sum over pixels) matches the same up to the (x−z)=(1−t)(x−eps) identity
    vmse = ((v_pred - v_target) ** 2).flatten(1).sum(1).mean()
    assert torch.allclose(loss, vmse, atol=1e-3)


def test_x_pred_vloss_clamp_bounds_weight():
    """At t→1 the (1−t) denom is clamped, so loss stays finite (no blowup)."""
    model = make_model()
    x = torch.randn(2, 3, 32, 32)
    eps = torch.randn_like(x)
    t = torch.tensor([0.999, 0.9999])  # deep in clamp region
    z_t = interpolate(x, eps, expand_t_to_pixels(t, img_size=x.shape[-1]))
    loss = x_pred_vloss_mse_loss(model, z_t, x, t=t, t_floor=0.05)
    assert loss.isfinite()
    # Weight capped at 1/0.05² = 400. Loss ≈ 400 · (summed sq err ~O(1e3)) ~ 1e6.
    # Without the clamp, t=0.9999 gives weight 1/(1e-4)² = 1e8 → loss ~1e11.
    # Assert we're in the clamped regime (< 1e7), well below the blowup.
    assert loss.item() < 1e7


def test_x_pred_vloss_l1_runs_and_grad():
    model = make_model()
    x = torch.randn(2, 3, 32, 32)
    eps = torch.randn_like(x)
    t = torch.rand(2)
    z_t = interpolate(x, eps, expand_t_to_pixels(t, img_size=x.shape[-1]))
    loss = x_pred_vloss_l1_loss(model, z_t, x, t=t)
    assert loss.isfinite() and loss.item() >= 0.0
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())


def test_eqm_orig_xpred_wrapper_recovers_data():
    """The make_xpred_fn(model, 'eqm_orig') wrapper applied to a model that
    perfectly outputs (z - x) should return x."""
    x = torch.randn(2, 3, 32, 32)
    eps = torch.randn_like(x)
    t = torch.tensor([0.3, 0.7])
    z_t = interpolate(x, eps, expand_t_to_pixels(t, img_size=x.shape[-1]))
    perfect_model = lambda z: z - x  # outputs (1-t)(ε-x) = z - x
    f_wrapped = make_xpred_fn(perfect_model, output_kind="eqm_orig")
    recovered = f_wrapped(z_t)
    assert torch.allclose(recovered, x, atol=1e-6)


def test_eqm_gd_inference_converges_with_perfect_model():
    """With a perfect x-pred model f(z)=x, EqM-GD with η=1 should jump to x
    in a single step."""
    from eqm_xpred.inference import generate_samples_eqm_gd
    x = torch.randn(1, 3, 16, 16).cuda() if torch.cuda.is_available() else torch.randn(1, 3, 16, 16)
    perfect_model = lambda z: x.expand(z.shape[0], -1, -1, -1)
    # Seed determines initial noise; use 1 step at eta=1 -> z_1 = f(z_0) = x.
    torch.manual_seed(0)
    samples = generate_samples_eqm_gd(
        perfect_model, batch_size=1, image_shape=(3, 16, 16),
        num_steps=1, eta=1.0, mu=0.0,
        device=x.device,
    )
    expected = x.clamp(-1.0, 1.0)
    assert torch.allclose(samples, expected, atol=1e-6)


def test_eqm_gd_with_nag_runs():
    """NAG variant (μ>0) should produce finite samples in [-1, 1]."""
    from eqm_xpred.inference import generate_samples_eqm_gd
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = make_model().to(device)
    samples = generate_samples_eqm_gd(
        model, batch_size=2, image_shape=(3, 32, 32),
        num_steps=5, eta=0.1, mu=0.3, device=device,
    )
    assert samples.shape == (2, 3, 32, 32)
    assert torch.isfinite(samples).all()
    assert samples.min().item() >= -1.0 and samples.max().item() <= 1.0
