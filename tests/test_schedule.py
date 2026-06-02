"""Tests for ``schedule.py`` — global vs per-token noise."""
import pytest
import torch

from eqm_xpred.schedule import expand_t_to_pixels, interpolate, sample_t


class TestSampleTGlobal:
    def test_shape(self):
        t = sample_t(8, mode="global")
        assert t.shape == (8,)

    def test_range(self):
        torch.manual_seed(0)
        t = sample_t(1000, mode="global")
        assert 0.0 <= t.min().item()
        assert t.max().item() < 1.0


class TestSampleTPerToken:
    def test_shape(self):
        t = sample_t(8, mode="per_token", grid_size=16)
        assert t.shape == (8, 16, 16)

    def test_independent_across_positions(self):
        """Two different positions must have different t values in expectation."""
        torch.manual_seed(0)
        t = sample_t(64, mode="per_token", grid_size=4)
        assert (t[:, 0, 0] - t[:, 0, 1]).abs().mean() > 0.1


class TestSampleTMix:
    def test_shape(self):
        t = sample_t(8, mode="mix", grid_size=4, p_uniform=0.5)
        assert t.shape == (8, 4, 4)

    def test_p_uniform_one_is_global_per_sample(self):
        """p_uniform=1 → every sample uses one t broadcast across its grid."""
        torch.manual_seed(0)
        t = sample_t(64, mode="mix", grid_size=4, p_uniform=1.0)
        for b in range(64):
            assert (t[b] == t[b, 0, 0]).all(), "p_uniform=1 should broadcast scalar t"

    def test_p_uniform_zero_is_per_token(self):
        """p_uniform=0 → independent per-token t (matches per_token mode)."""
        torch.manual_seed(0)
        t = sample_t(64, mode="mix", grid_size=4, p_uniform=0.0)
        diffs = (t[:, 0, 0] - t[:, 0, 1]).abs().mean()
        assert diffs > 0.1


class TestSampleTValidation:
    def test_unknown_mode_raises(self):
        with pytest.raises(ValueError):
            sample_t(2, mode="something_else")


class TestExpandTToPixels:
    def test_global_t_broadcasts_to_image(self):
        t = torch.tensor([0.3, 0.7])
        out = expand_t_to_pixels(t, img_size=4)
        assert out.shape == (2, 1, 4, 4)
        assert torch.allclose(out[0], torch.full((1, 4, 4), 0.3))
        assert torch.allclose(out[1], torch.full((1, 4, 4), 0.7))

    def test_per_token_t_repeats_inside_patch(self):
        t = torch.tensor([[[0.1, 0.2], [0.3, 0.4]]])  # (1, 2, 2)
        out = expand_t_to_pixels(t, img_size=4)
        assert out.shape == (1, 1, 4, 4)
        assert torch.allclose(out[0, 0, :2, :2], torch.full((2, 2), 0.1))
        assert torch.allclose(out[0, 0, :2, 2:], torch.full((2, 2), 0.2))
        assert torch.allclose(out[0, 0, 2:, :2], torch.full((2, 2), 0.3))
        assert torch.allclose(out[0, 0, 2:, 2:], torch.full((2, 2), 0.4))

    def test_grid_must_divide_img(self):
        t = torch.rand(1, 3, 3)
        with pytest.raises(AssertionError):
            expand_t_to_pixels(t, img_size=4)


class TestInterpolate:
    def test_global_t(self):
        x = torch.ones(2, 3, 4, 4)
        eps = torch.zeros_like(x)
        t = torch.tensor([0.25, 0.75])
        z = interpolate(x, eps, t)
        assert torch.allclose(z[0], torch.full_like(z[0], 0.25))
        assert torch.allclose(z[1], torch.full_like(z[1], 0.75))

    def test_pixelwise_t(self):
        x = torch.ones(1, 3, 4, 4)
        eps = torch.zeros_like(x)
        t_pix = torch.full((1, 1, 4, 4), 0.5)
        z = interpolate(x, eps, t_pix)
        assert torch.allclose(z, torch.full_like(z, 0.5))

    def test_t_zero_returns_eps(self):
        x = torch.ones(2, 3, 4, 4)
        eps = torch.full_like(x, -2.0)
        t = torch.zeros(2)
        z = interpolate(x, eps, t)
        assert torch.allclose(z, eps)

    def test_t_one_returns_x(self):
        x = torch.ones(2, 3, 4, 4)
        eps = torch.full_like(x, -2.0)
        t = torch.ones(2)
        z = interpolate(x, eps, t)
        assert torch.allclose(z, x)
