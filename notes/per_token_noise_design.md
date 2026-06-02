# Why mixed-token corruption

A note on the third ingredient — training on spatially heterogeneous noise — and
why it helps a noise-unconditional denoiser. Results are in
[`experiments.md`](experiments.md).

## The three corruption modes

At training time the corruption level `t` is drawn in one of three ways
(`schedule.py`):

- **global** — one `t` per image, broadcast to every token:
  `z = t·x + (1 − t)·ε`.
- **per-token** — an independent `t` per spatial token, upsampled to the pixels
  inside that token's patch.
- **mixed** — a per-sample Bernoulli switch: with probability `p_uniform` an
  image uses one global `t`, otherwise independent per-token `t`.

The network never receives `t`; it always just maps a corrupted image to a clean
one.

## Why heterogeneous corruption matters

Under pure global-`t` training, every patch of an image always shares one noise
level. That is **not** the input distribution the sampler produces. During Euler
integration each token's residual collapses at its own pace — the E6 residual
scan shows per-token residuals spanning a wide band at every step — so
mid-trajectory an image is genuinely heterogeneous: some patches near-clean,
others still noisy. A globally-trained model has never seen "patch A at `t ≈ 0.9`,
patch B at `t ≈ 0.3` in the same image," yet that is exactly what the integrator
feeds it, and what any partially-noised or inpainting-style input looks like.

Mixed-token training exposes the model to spatially varying noise so it is robust
when different regions denoise at different rates, while still seeing the global
regime that matches single-step inference.

## What the experiments show

- **Mixed beats global by 33%** at identical compute for plain x-prediction MSE
  (E8 44.0 vs E6 65.5 at NFE=50), and the mixed model also handles per-token
  inference far better than the global model does.
- **Pure per-token training is unstable** (E7: 156–220 FID). Independent-uniform
  per-token `t` is a different distribution from the rate-based heterogeneity the
  integrator generates, so a model trained only on it fails to generate from an
  all-noise start. Mixed corruption — keeping the global regime in the mix — is
  what makes heterogeneity useful rather than harmful.
- Mixed corruption stacks with the v-loss and logit-normal `t` in the final model
  (E25), and also stabilizes flow-matching training (pure-global FM diverges late
  in training; mixed-noise FM does not).

This is the spatial analog of temporal noise heterogeneity in Diffusion Forcing
(Chen et al., NeurIPS 2024); the contribution here is testing whether the
no-conditioning regime survives it — it does, as regularization, but not as the
sole training corruption.
