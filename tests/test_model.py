"""Tests for ``ViTSDenoiser`` — noise-unconditional x-predictor."""
import pytest
import torch

from eqm_xpred.model import ViTSDenoiser, PatchEmbed, Block


def make_tiny_vit():
    """Small ViT fast enough for CPU tests (4 blocks, 64-dim, patch=4)."""
    return ViTSDenoiser(
        img_size=32, patch_size=4, in_chans=3,
        dim=64, depth=4, num_heads=4, mlp_ratio=2.0,
    )


class TestPatchEmbed:
    def test_output_shape(self):
        emb = PatchEmbed(img_size=32, patch_size=2, in_chans=3, dim=384)
        x = torch.randn(2, 3, 32, 32)
        out = emb(x)
        assert out.shape == (2, 256, 384)

    def test_grid_size(self):
        emb = PatchEmbed(img_size=32, patch_size=4, in_chans=3, dim=64)
        assert emb.grid_size == 8
        assert emb.num_patches == 64

    def test_patch_size_must_divide_img(self):
        with pytest.raises(AssertionError):
            PatchEmbed(img_size=32, patch_size=5, in_chans=3, dim=64)


class TestBlock:
    def test_output_shape(self):
        blk = Block(dim=64, num_heads=4)
        x = torch.randn(2, 16, 64)
        assert blk(x).shape == x.shape

    def test_output_finite(self):
        blk = Block(dim=64, num_heads=4)
        out = blk(torch.randn(2, 16, 64))
        assert out.isfinite().all()


class TestViTSDenoiserForward:
    def test_output_shape(self):
        model = make_tiny_vit()
        z = torch.randn(2, 3, 32, 32)
        assert model(z).shape == (2, 3, 32, 32)

    def test_t_argument_is_ignored(self):
        """Passing t (any value) must produce the same output — model is
        noise-unconditional."""
        model = make_tiny_vit()
        model.eval()
        z = torch.randn(1, 3, 32, 32)
        out_no_t = model(z)
        out_t1 = model(z, t=torch.tensor([0.1]))
        out_t2 = model(z, t=torch.tensor([0.9]))
        assert torch.allclose(out_no_t, out_t1, atol=1e-6)
        assert torch.allclose(out_t1, out_t2, atol=1e-6)

    def test_output_finite(self):
        model = make_tiny_vit()
        z = torch.randn(2, 3, 32, 32)
        assert model(z).isfinite().all()

    def test_gradient_flows_to_all_parameters(self):
        model = make_tiny_vit()
        z = torch.randn(2, 3, 32, 32)
        loss = model(z).sum()
        loss.backward()
        no_grad = [name for name, p in model.named_parameters() if p.grad is None]
        assert no_grad == [], f"params without grad: {no_grad}"

    def test_deterministic_in_eval_mode(self):
        model = make_tiny_vit()
        model.eval()
        z = torch.randn(2, 3, 32, 32)
        out1 = model(z)
        out2 = model(z)
        assert torch.allclose(out1, out2, atol=1e-6)

    def test_input_not_mutated(self):
        model = make_tiny_vit()
        z = torch.randn(2, 3, 32, 32)
        z_orig = z.clone()
        model(z)
        assert torch.allclose(z, z_orig)

    def test_head_initialised_to_zero(self):
        """Initial output must be exactly zero (zero-init head). This makes
        the early training step well-behaved with the linear-interpolation
        schedule."""
        model = make_tiny_vit()
        z = torch.randn(2, 3, 32, 32)
        out = model(z)
        assert torch.allclose(out, torch.zeros_like(out), atol=1e-6)


class TestViTSDenoiserFullSize:
    def test_full_size_forward(self):
        model = ViTSDenoiser(
            img_size=32, patch_size=2, in_chans=3,
            dim=384, depth=12, num_heads=6, mlp_ratio=4.0,
        )
        z = torch.randn(1, 3, 32, 32)
        assert model(z).shape == (1, 3, 32, 32)

    def test_param_count_sane(self):
        """ViT-S/2 should be roughly 22M params."""
        model = ViTSDenoiser(
            img_size=32, patch_size=2, in_chans=3,
            dim=384, depth=12, num_heads=6, mlp_ratio=4.0,
        )
        n = sum(p.numel() for p in model.parameters())
        assert 1.5e7 < n < 4e7, f"unexpected param count {n}"
