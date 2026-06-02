"""Sampling under the schedule ``z_t = t·x + (1 − t)·ε``.

The denoiser is time-invariant — ``f_theta(z) → x_pred`` — so the velocity
``v = (x_pred − z) / (1 − t)`` is recovered at integration time. Integration
runs from Gaussian noise (t=0) to data (t=1) with a 50-step Euler step.

``generate_samples_per_token`` runs each token at its own pace, freezing it
once ``‖z_token − f(z)_token‖₂ < τ``.
"""
from typing import Callable, Tuple

import torch
from torch import Tensor


def make_xpred_fn(model, output_kind: str = "x_pred") -> Callable:
    """Return a closure ``f(z) → x_pred`` regardless of the trained
    parameterization. Lets the existing samplers stay unchanged.

    output_kind:
      - "x_pred": model directly outputs x-prediction (E6, E16-rel, ...).
      - "eqm_orig": model outputs ``(1 − t)·(ε − x) ≈ z − x``; recover
        x_pred via ``z − model(z)`` (the linear-interp identity).
    """
    if output_kind == "x_pred":
        return model
    if output_kind == "eqm_orig":
        def _wrapped(z: Tensor) -> Tensor:
            return z - model(z)
        return _wrapped
    raise ValueError(f"Unknown output_kind: {output_kind!r}")


def ode_step(f_theta: Callable, z: Tensor, t: float, eta: float) -> Tensor:
    """One Euler step of the flow ODE with global t."""
    one_minus_t = max(1.0 - t, 1e-6)
    with torch.no_grad():
        x_pred = f_theta(z)
        v_pred = (x_pred - z) / one_minus_t
    return z + eta * v_pred


def generate_samples(
    f_theta: Callable,
    batch_size: int,
    image_shape: tuple,
    num_steps: int = 50,
    device: torch.device = torch.device("cpu"),
) -> Tensor:
    """Global-schedule integration: every position shares one t per step."""
    z = torch.randn(batch_size, *image_shape, device=device)
    ts = torch.linspace(0.0, 1.0, num_steps + 1, device=device).tolist()
    # f_theta may be a wrapper closure (e.g., make_xpred_fn output); only
    # call .eval() if the callable exposes it.
    if hasattr(f_theta, "eval"):
        f_theta.eval()
    for i in range(num_steps):
        eta = ts[i + 1] - ts[i]
        z = ode_step(f_theta, z, ts[i], eta)
    return z.clamp(-1.0, 1.0)


def generate_samples_eqm_gd(
    f_theta: Callable,
    batch_size: int,
    image_shape: tuple,
    num_steps: int = 50,
    eta: float = 0.1,
    mu: float = 0.0,
    device: torch.device = torch.device("cpu"),
) -> Tensor:
    """EqM-paper-style gradient-descent inference (Wang & Du, 2510.02300, Eq. 8/9).

    The model is time-unconditional and treated as an implicit energy
    gradient: ``∇E(z) ≡ z − f_θ(z)`` for x-pred parameterization (since
    EqM's target ``(1−γ)·(ε−x) = z − x``). Inference is plain gradient
    descent on the energy landscape:

        z_{k+1} ← z_k − η · ∇E(z_k)
                = (1 − η) · z_k + η · f_θ(z_k)

    With Nesterov acceleration (μ > 0):

        y_k     = z_k + μ · (z_k − z_{k−1})         # momentum lookahead
        z_{k+1} = (1 − η) · y_k + η · f_θ(y_k)

    Differs from the existing ``generate_samples`` (Euler ODE flow): no
    ``t`` schedule, no ``1/(1−t)`` scaling, constant step size η. Use 250+
    steps with η ≈ 0.02 for slow refinement, or 50 steps with η ≈ 0.1 for
    matched-NFE comparison vs flow integration.

    Args:
        f_theta: model producing x-prediction.
        num_steps: total GD iterations.
        eta: step size in (0, 1]. 1.0 = jump to x_pred each step.
        mu: NAG momentum in [0, 1). 0.0 = plain GD, 0.3 = paper default.
        device, batch_size, image_shape: standard.

    Returns:
        Final samples clamped to [-1, 1].
    """
    z = torch.randn(batch_size, *image_shape, device=device)
    z_prev = z.clone()
    if hasattr(f_theta, "eval"):
        f_theta.eval()
    for _ in range(num_steps):
        with torch.no_grad():
            y = z + mu * (z - z_prev) if mu > 0.0 else z
            x_pred = f_theta(y)
            grad_E = y - x_pred                # ∇E mapped from x-pred output
            z_new = y - eta * grad_E
        z_prev = z
        z = z_new
    return z.clamp(-1.0, 1.0)


def _patch_residual_norm(z: Tensor, x_pred: Tensor, patch_size: int) -> Tensor:
    """Per-patch residual ℓ2 norm.

    Args:
        z, x_pred: (B, C, H, W).
        patch_size: side of the square patch.
    Returns:
        (B, gH, gW) per-token residual norms.
    """
    B, C, H, W = z.shape
    p = patch_size
    diff = (z - x_pred).reshape(B, C, H // p, p, W // p, p)
    diff = diff.permute(0, 2, 4, 1, 3, 5).reshape(B, H // p, W // p, -1)
    return diff.norm(dim=-1)


def generate_samples_per_token(
    f_theta: Callable,
    batch_size: int,
    image_shape: tuple,
    patch_size: int,
    num_steps: int = 50,
    tau: float = 0.5,
    device: torch.device = torch.device("cpu"),
) -> Tuple[Tensor, Tensor]:
    """Per-token integration: each ``patch_size`` block freezes when its
    residual ``‖z_token − f(z)_token‖₂ < τ``.

    The model always sees a full image; only the t bookkeeping and update
    mask are per-token. Returns ``(samples, n_steps_per_token)`` — the second
    tensor records how many steps each token received before freezing.
    """
    C, H, W = image_shape
    p = patch_size
    gH, gW = H // p, W // p
    z = torch.randn(batch_size, *image_shape, device=device)
    t = torch.zeros(batch_size, gH, gW, device=device)
    n_steps = torch.zeros(batch_size, gH, gW, dtype=torch.long, device=device)
    eta_max = 1.0 / num_steps

    if hasattr(f_theta, "eval"):
        f_theta.eval()
    for _ in range(num_steps):
        with torch.no_grad():
            x_pred = f_theta(z)
            res = _patch_residual_norm(z, x_pred, p)             # (B, gH, gW)
        active = res >= tau                                       # tokens still advancing
        if not active.any():
            break
        # Per-token step size: clamp to remaining budget so t never exceeds 1.
        eta = torch.where(active, torch.minimum(
            torch.full_like(t, eta_max), 1.0 - t,
        ), torch.zeros_like(t))
        t = t + eta
        n_steps = n_steps + active.long()

        one_minus_t = (1.0 - t).clamp(min=1e-6)
        coef = eta / one_minus_t
        coef_pixels = coef.unsqueeze(1).repeat_interleave(p, 2).repeat_interleave(p, 3)
        z = z + coef_pixels * (x_pred - z)

    return z.clamp(-1.0, 1.0), n_steps
