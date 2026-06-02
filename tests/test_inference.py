"""Tests for ``inference.py`` — global + per-token samplers."""
import torch

from eqm_xpred.inference import (
    _patch_residual_norm,
    generate_samples,
    generate_samples_per_token,
    ode_step,
)
from eqm_xpred.model import ViTSDenoiser


def make_model():
    return ViTSDenoiser(
        img_size=32, patch_size=4, in_chans=3,
        dim=64, depth=2, num_heads=4, mlp_ratio=2.0,
    )


class TestOdeStep:
    def test_shape(self):
        model = make_model()
        z = torch.randn(2, 3, 32, 32)
        assert ode_step(model, z, t=0.5, eta=0.1).shape == z.shape

    def test_finite(self):
        model = make_model()
        z = torch.randn(2, 3, 32, 32)
        assert ode_step(model, z, t=0.5, eta=0.1).isfinite().all()

    def test_zero_eta_is_identity(self):
        model = make_model()
        z = torch.randn(2, 3, 32, 32)
        assert torch.allclose(ode_step(model, z, t=0.3, eta=0.0), z, atol=1e-6)

    def test_t_clamp_avoids_division_by_zero(self):
        """t very close to 1 must not blow up: code clamps 1 - t."""
        model = make_model()
        z = torch.randn(2, 3, 32, 32)
        out = ode_step(model, z, t=0.999999999, eta=0.01)
        assert out.isfinite().all()


class TestGenerateSamples:
    def test_shape(self):
        model = make_model()
        samples = generate_samples(
            model, batch_size=2, image_shape=(3, 32, 32),
            num_steps=3, device=torch.device("cpu"),
        )
        assert samples.shape == (2, 3, 32, 32)

    def test_finite(self):
        model = make_model()
        samples = generate_samples(
            model, batch_size=2, image_shape=(3, 32, 32),
            num_steps=3, device=torch.device("cpu"),
        )
        assert samples.isfinite().all()

    def test_clamped_to_unit_range(self):
        model = make_model()
        samples = generate_samples(
            model, batch_size=2, image_shape=(3, 32, 32),
            num_steps=3, device=torch.device("cpu"),
        )
        assert samples.min().item() >= -1.0
        assert samples.max().item() <= 1.0

    def test_batch_size_one(self):
        model = make_model()
        samples = generate_samples(
            model, batch_size=1, image_shape=(3, 32, 32),
            num_steps=2, device=torch.device("cpu"),
        )
        assert samples.shape == (1, 3, 32, 32)

    def test_model_set_to_eval(self):
        model = make_model()
        model.train()
        generate_samples(
            model, batch_size=1, image_shape=(3, 32, 32),
            num_steps=2, device=torch.device("cpu"),
        )
        assert not model.training

    def test_schedule_increases_from_zero_to_one(self):
        num_steps = 5
        ts = torch.linspace(0.0, 1.0, num_steps + 1)
        assert abs(ts[0].item() - 0.0) < 1e-6
        assert abs(ts[-1].item() - 1.0) < 1e-6
        assert (ts[1:] - ts[:-1] > 0).all()


class TestPatchResidualNorm:
    def test_shape(self):
        z = torch.randn(2, 3, 8, 8)
        x_pred = torch.randn(2, 3, 8, 8)
        out = _patch_residual_norm(z, x_pred, patch_size=2)
        assert out.shape == (2, 4, 4)

    def test_zero_residual(self):
        z = torch.randn(2, 3, 8, 8)
        out = _patch_residual_norm(z, z, patch_size=2)
        assert torch.allclose(out, torch.zeros_like(out))

    def test_known_value(self):
        z = torch.zeros(1, 1, 4, 4)
        x_pred = torch.zeros(1, 1, 4, 4)
        x_pred[0, 0, :2, :2] = 1.0  # one 2x2 patch differs by 1 per pixel
        out = _patch_residual_norm(z, x_pred, patch_size=2)
        # Top-left token: ‖[1,1,1,1]‖₂ = 2.0; others = 0.
        assert out.shape == (1, 2, 2)
        assert abs(out[0, 0, 0].item() - 2.0) < 1e-5
        assert abs(out[0, 0, 1].item()) < 1e-5
        assert abs(out[0, 1, 0].item()) < 1e-5
        assert abs(out[0, 1, 1].item()) < 1e-5


class TestGenerateSamplesPerToken:
    def test_shape(self):
        model = make_model()
        samples, n_steps = generate_samples_per_token(
            model, batch_size=2, image_shape=(3, 32, 32),
            patch_size=4, num_steps=3, tau=0.5, device=torch.device("cpu"),
        )
        assert samples.shape == (2, 3, 32, 32)
        assert n_steps.shape == (2, 8, 8)

    def test_clamped(self):
        model = make_model()
        samples, _ = generate_samples_per_token(
            model, batch_size=2, image_shape=(3, 32, 32),
            patch_size=4, num_steps=3, tau=0.5, device=torch.device("cpu"),
        )
        assert samples.min().item() >= -1.0
        assert samples.max().item() <= 1.0

    def test_n_steps_bounded_by_num_steps(self):
        model = make_model()
        _, n_steps = generate_samples_per_token(
            model, batch_size=2, image_shape=(3, 32, 32),
            patch_size=4, num_steps=5, tau=0.5, device=torch.device("cpu"),
        )
        assert (n_steps <= 5).all()
        assert (n_steps >= 0).all()

    def test_high_tau_freezes_immediately(self):
        """τ above any plausible residual should freeze every token at step 0."""
        model = make_model()
        _, n_steps = generate_samples_per_token(
            model, batch_size=2, image_shape=(3, 32, 32),
            patch_size=4, num_steps=5, tau=1e6, device=torch.device("cpu"),
        )
        assert (n_steps == 0).all()
