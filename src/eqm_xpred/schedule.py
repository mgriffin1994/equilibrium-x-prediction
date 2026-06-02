"""Linear interpolation schedule ``z_t = t·x + (1−t)·ε``.

Three modes for sampling t at training time:
- ``global``    — one t per sample, broadcast to every position.
- ``per_token`` — independent t per (sample, token).
- ``mix``       — per-sample Bernoulli switch between the two (E8).

t is only used to construct z; it is never an input to the model.
"""
from typing import Literal

import torch
from torch import Tensor


NoiseMode = Literal["global", "per_token", "mix"]
TSampling = Literal["uniform", "logit_normal"]


def _draw(shape: tuple[int, ...], t_sampling: TSampling, ln_mu: float,
          ln_sigma: float, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Draw t with the given marginal distribution.

    - ``uniform``: t ~ U(0, 1).
    - ``logit_normal``: logit(t) = log(t/(1−t)) ~ N(ln_mu, ln_sigma²),
      i.e. t = sigmoid(N(ln_mu, ln_sigma²)). Concentrates t toward 0.5
      (with ln_mu=0) and suppresses the extremes t→0 / t→1 — the SD3 / JiT
      timestep distribution. For the no-cond v-loss this also rarefies the
      near-t=1 region where the 1/(1−t)² weight is clamped.
    """
    if t_sampling == "uniform":
        return torch.rand(*shape, device=device, dtype=dtype)
    if t_sampling == "logit_normal":
        n = torch.randn(*shape, device=device, dtype=dtype) * ln_sigma + ln_mu
        return torch.sigmoid(n)
    raise ValueError(f"Unknown t_sampling: {t_sampling!r}")


def sample_t(
    batch_size: int,
    *,
    mode: NoiseMode = "global",
    grid_size: int = 1,
    p_uniform: float = 0.5,
    t_sampling: TSampling = "uniform",
    ln_mu: float = 0.0,
    ln_sigma: float = 1.0,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Sample the corruption level t with marginal ``t_sampling``.

    Returns ``(B,)`` for global, ``(B, grid_size, grid_size)`` for per_token
    and mix. In mix mode each sample independently keeps a single t with
    probability ``p_uniform`` (broadcast across its grid) and otherwise gets
    independent per-token t. ``t_sampling`` selects the per-element marginal:
    ``uniform`` (default) or ``logit_normal`` (SD3/JiT, concentrates mid-range).
    """
    kw = dict(t_sampling=t_sampling, ln_mu=ln_mu, ln_sigma=ln_sigma,
              device=device, dtype=dtype)
    if mode == "global":
        return _draw((batch_size,), **kw)
    if mode == "per_token":
        return _draw((batch_size, grid_size, grid_size), **kw)
    if mode == "mix":
        per_tok = _draw((batch_size, grid_size, grid_size), **kw)
        glob = _draw((batch_size, 1, 1), **kw).expand(batch_size, grid_size, grid_size)
        use_uniform = torch.rand(batch_size, 1, 1, device=device, dtype=dtype) < p_uniform
        return torch.where(use_uniform, glob, per_tok)
    raise ValueError(f"Unknown noise mode: {mode!r}")


def expand_t_to_pixels(t: Tensor, img_size: int) -> Tensor:
    """Broadcast t to ``(B, 1, H, W)``: scalar t covers the whole image,
    grid t is upsampled by ``patch_size`` so every pixel inside a patch
    inherits its token's t.
    """
    if t.dim() == 1:
        return t.view(-1, 1, 1, 1).expand(-1, 1, img_size, img_size)
    if t.dim() == 3:
        B, gH, gW = t.shape
        assert img_size % gH == 0 and img_size % gW == 0, (
            f"img_size {img_size} not divisible by grid {gH}x{gW}"
        )
        p = img_size // gH
        return t.unsqueeze(1).repeat_interleave(p, dim=2).repeat_interleave(p, dim=3)
    raise ValueError(f"Unexpected t shape: {tuple(t.shape)}")


def interpolate(x: Tensor, eps: Tensor, t: Tensor) -> Tensor:
    """``z_t = t · x + (1 − t) · ε``. Accepts (B,) or (B, 1, H, W) for t."""
    if t.dim() == 1:
        t = t.view(-1, *([1] * (x.dim() - 1)))
    return t * x + (1.0 - t) * eps
