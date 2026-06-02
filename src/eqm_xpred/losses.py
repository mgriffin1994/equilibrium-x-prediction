"""x-prediction MSE (EqM) and v-pred MSE (pure flow matching) losses."""
from typing import Callable

from torch import Tensor


def _require_batch_t(t: Tensor) -> Tensor:
    """Validate that ``t`` is a per-sample vector of shape ``(B,)``.

    Callers that work with per-token corruption levels must reduce them to a
    per-sample level (e.g. by averaging) before calling these losses; passing a
    multi-dim ``t`` is an error rather than something to silently average away.
    """
    if t.dim() != 1:
        raise ValueError(f"t must be per-sample with shape (B,), got {tuple(t.shape)}")
    return t


def x_pred_mse_loss(f_theta: Callable, z_t: Tensor, x: Tensor) -> Tensor:
    """``L = mean((f_theta(z_t) - x)²)``. No t argument — model is noise-unconditional."""
    return ((f_theta(z_t) - x) ** 2).mean()


def eqm_orig_mse_loss(
    f_theta: Callable,
    z_t: Tensor,
    x: Tensor,
    eps_noise: Tensor,
    t: Tensor,
) -> Tensor:
    """Original EqM (Wang & Du, 2510.02300): predict ``(1 − γ)·(ε − x)``.

    With the paper's convention γ = t ∈ [0, 1] (t=1 is data, t=0 is noise)
    and c(γ) = 1 − γ from the linear schedule, the model output target is
    ``(1 − t) * (eps_noise − x)``. The loss is plain MSE — no t-conditioning
    on the network input, matching the paper's "implicit γ" design.

    Note this is mathematically equivalent (up to linear reparameterization
    of the output head) to ``x_pred_mse_loss`` since
        target = (1 − t) * (eps − x) = z_t − x
    so ``model_out ≈ z_t − x`` and ``x_pred = z_t − model_out``. The
    empirical difference is what the final-layer output structure represents
    (noise-residual space vs data-manifold space).
    """
    t_scalar = _require_batch_t(t)
    target = (1.0 - t_scalar).view(-1, 1, 1, 1) * (eps_noise - x)
    return ((f_theta(z_t) - target) ** 2).mean()


def x_pred_relative_mse_loss(
    f_theta: Callable,
    z_t: Tensor,
    x: Tensor,
    eps: float = 1e-4,
) -> Tensor:
    """Per-sample relative-error weighting on x-prediction (empirical denominator).

        L = mean( ‖f(z_t) − x‖² / (sg(‖z_t − x‖²) + eps) )

    Stop-gradient on the denominator so the model can't game the divisor.
    The 1/‖z_t − x‖² weighting amplifies loss near the data manifold (small
    ‖z_t − x‖) and suppresses it at high noise. Contrast with the analytic
    ``(1−t)²`` denominator of ``x_pred_vloss_mse_loss``: here the divisor is the
    *measured* corruption ‖z_t − x‖ = (1−t)·‖ε − x‖, which still carries the
    per-sample noise magnitude ‖ε − x‖.
    """
    pred = f_theta(z_t)
    num = ((pred - x) ** 2).flatten(1).sum(dim=1)
    denom = ((z_t - x) ** 2).flatten(1).sum(dim=1).detach() + eps
    return (num / denom).mean()


def x_pred_relative_l1_loss(
    f_theta: Callable,
    z_t: Tensor,
    x: Tensor,
    eps: float = 1e-4,
) -> Tensor:
    """Softer relative weighting: sqrt of both numerator and denominator.

        L = mean( ‖f(z_t) − x‖ / (sg(‖z_t − x‖) + eps) )

    The sqrt (L1-on-relative-error) form gives a variance-robust unit-direction
    gradient and trains the high-noise regime less aggressively than the squared
    ``x_pred_relative_mse_loss`` — useful because high noise is where sampling
    starts. Empirical ``‖z_t − x‖`` denominator (see that function's note).
    """
    pred = f_theta(z_t)
    num = ((pred - x) ** 2).flatten(1).sum(dim=1).sqrt()
    denom = ((z_t - x) ** 2).flatten(1).sum(dim=1).sqrt().detach() + eps
    return (num / denom).mean()


def x_pred_vloss_mse_loss(
    f_theta: Callable,
    z_t: Tensor,
    x: Tensor,
    t: Tensor,
    t_floor: float = 0.05,
) -> Tensor:
    """x-prediction head trained with v-space MSE (JiT "x-pred + v-loss").

        v_pred = (f(z_t) − z_t)/(1−t),  v_target = x − ε = (x − z_t)/(1−t)
        L = mean‖v_pred − v_target‖² = mean( ‖f(z_t) − x‖² / (1−t)² )

    This is the **analytic-denominator** squared relative loss: the per-sample
    ``‖ε−x‖`` noise present in ``x_pred_relative_mse_loss``'s empirical
    ``‖z−x‖²`` denominator is removed, leaving the clean ``1/(1−t)²`` SNR-style
    weight. The model still outputs x-prediction (low-dim manifold target,
    no t-conditioning); only the loss moves to velocity space.

    ``(1−t)`` is clamped to ``t_floor`` because the ``1/(1−t)²`` weight (and its
    expectation under uniform t) diverges as t→1. ``t_floor`` is the key
    hyperparameter — it bounds the max near-manifold weight at ``1/t_floor²``.
    """
    pred = f_theta(z_t)
    t_s = _require_batch_t(t)
    omt = (1.0 - t_s).clamp(min=t_floor)                 # (B,)
    num = ((pred - x) ** 2).flatten(1).sum(dim=1)        # ‖f − x‖²  (B,)
    return (num / (omt ** 2)).mean()


def x_pred_vloss_l1_loss(
    f_theta: Callable,
    z_t: Tensor,
    x: Tensor,
    t: Tensor,
    t_floor: float = 0.05,
) -> Tensor:
    """Sqrt (L1-on-relative-error) version of the analytic v-loss.

        L = mean( ‖f(z_t) − x‖ / (1−t) )

    Analytic-denominator counterpart of ``x_pred_relative_l1_loss`` (which uses
    the empirical ``‖z−x‖``). Combines the variance-robust unit-direction
    gradient of the sqrt form with the noise-free ``(1−t)`` denominator. ``(1−t)``
    clamped to ``t_floor``.
    """
    pred = f_theta(z_t)
    t_s = _require_batch_t(t)
    omt = (1.0 - t_s).clamp(min=t_floor)
    norm = ((pred - x) ** 2).flatten(1).sum(dim=1).sqrt()   # ‖f − x‖  (B,)
    return (norm / omt).mean()


def v_pred_mse_loss(
    f_theta: Callable,
    z_t: Tensor,
    x: Tensor,
    eps_noise: Tensor,
    t: Tensor = None,
) -> Tensor:
    """Standard flow-matching v-prediction: ``L = mean((f_theta(z_t, t) - (x - eps))²)``.

    ``t`` is passed through to ``f_theta`` for the t-conditioned pure-FM
    baseline (E12). The velocity target is the constant displacement
    ``x - eps`` (rectified-flow / linear-interp FM).
    """
    v_target = x - eps_noise
    pred = f_theta(z_t, t) if t is not None else f_theta(z_t)
    return ((pred - v_target) ** 2).mean()
