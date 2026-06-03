# Related work

How this project relates to the papers it builds on. The four ingredients
(x-prediction, v-loss, mixed-token corruption, logit-normal `t`) and their
derivations are in [`derivation.md`](derivation.md).

## Direct predecessors

**Equilibrium Matching — Wang & Du, arXiv:2510.02300.** Trains a single
time-free denoiser whose residual `z − f_θ(z)` defines an energy
`E_θ(z) = ½‖z − f_θ(z)‖²`, and samples by gradient descent on that energy. We
use EqM's target with the linear coefficient `c(t) = 1 − t`, which (Section 2 of
`derivation.md`) is exactly the displacement `z_t − x`; this is the starting
point we reparameterize into x-prediction. We also keep EqM's energy-descent
sampler as a baseline, and find it underperforms Euler integration of the flow
ODE at a fixed step budget (`experiments.md`).

**Back to Basics: Let Denoising Generative Models Denoise (JiT) — Li & He,
arXiv:2511.13720.** Argues that a model should predict the clean image (which
lives on a low-dimensional manifold) and be trained with a velocity-space loss,
`‖f − x‖²/(1 − t)²`, with the `(1 − t)` denominator clamped near `t = 1`. This is
the v-loss we adopt, and the source of the "denoising is all you need" thesis.
JiT conditions the network on `t`; our contribution is showing the same objective
works without time conditioning when combined with mixed-token corruption and
logit-normal sampling.

## Why dropping time conditioning is reasonable

**Is Noise Conditioning Necessary for Denoising Generative Models? — Sun et al.,
arXiv:2502.13129 (ICML 2025).** Empirically, removing noise conditioning degrades
denoising models gracefully — sometimes improves them. Establishes that the
no-conditioning regime is viable at all.

**The Geometry of Noise — Sahraee-Ardakan, Delbracio, Milanfar,
arXiv:2602.18428.** Derives v-prediction as the stable parameterization for an
autonomous (time-free) flow and identifies a "Jensen gap" that destabilizes
ε-prediction. Supports both the no-conditioning premise and the choice to learn
in velocity space rather than ε-space.

**Blind Denoising Diffusion Models and the Blessings of Dimensionality —
arXiv:2602.09639.** Shows that for low-intrinsic-dimension data a blind denoiser
implicitly tracks the correct noise level, which is why a network that never sees
`t` can still denoise across the schedule.

These three analyze only spatially-uniform (per-sample) noise. The mixed-token
corruption studied here is the heterogeneous-noise axis none of them cover.

**Diffusion Forcing: Next-Token Prediction Meets Full-Sequence Diffusion — Chen
et al., arXiv:2407.01392.** Trains a sequence model in which every token carries
its **own independent noise level**, rather than one shared level per sample.
Diffusion Forcing applies this along the *time* axis of a sequence (e.g. one
noise level per video frame); the mixed-token corruption here applies the same
independent-per-element noise-level idea along the *spatial* (token) axis of a
single image. Both give the same benefit — the model learns to handle inputs
whose elements have been denoised to different degrees — which is exactly the
heterogeneity the per-token integrator produces at inference. This is where the
per-token noise-sampling idea originates.

## Schedule and weighting

**Flow Matching / Rectified Flow — Lipman et al., arXiv:2210.02747; Liu et al.,
arXiv:2209.03003.** The linear-interpolation path `z_t = t·x + (1 − t)·ε` with
constant velocity `x − ε`. Our x-prediction-plus-v-loss is this velocity loss
re-expressed through a clean-image head; the FM baselines (E12/E15/E18) are
standard time-conditioned v-prediction on the same path.

**Scaling Rectified Flow Transformers (SD3) — Esser et al., arXiv:2403.03206.**
Source of the logit-normal timestep distribution `t = sigmoid(N(μ, σ²))` we use
to concentrate training mass mid-trajectory.

## Context for the absolute-FID gap

**EDM — Karras et al., arXiv:2206.00364.** The standard preconditioning and
training recipe for diffusion models. We deliberately omit it (and horizontal
flips, long schedules, large batches) to keep the comparison cheap and
controlled, which is why absolute FID here is far from EDM-class numbers; the
relative findings hold those confounds fixed.
