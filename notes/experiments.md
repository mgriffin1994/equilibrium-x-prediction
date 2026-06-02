# Experiments

Full results and reproduction details for the noise-unconditional x-prediction
study. The narrative and math are in the top-level README; the loss derivations
are in [`derivation.md`](derivation.md). All numbers are CIFAR-10, single run.

## Setup (shared across all cells)

| | |
|---|---|
| Architecture | ViT-S/2 with a single-conv tokeniser (`Conv2d(3, 384, k=2, s=2)`), ≈21–22M params |
| Hidden dim / depth / heads | 384 / 12 / 6 |
| Patch size | 2 → 16×16 = 256 tokens on 32×32 CIFAR-10 |
| Time conditioning | none, except for the explicit FM/JiT baselines (slim FiLM, `t_embed_dim=32`) |
| Forward noising | `z_t = t·x + (1 − t)·ε` |
| Optimiser | AdamW, lr 1e-4, weight decay 0.05, grad-clip 1.0, bf16-mixed |
| Schedule | 100 epochs, batch size 64, seed 42 |
| Inference (default) | 50-step Euler integration of the flow ODE |
| Metric | clean-fid, 50K generated vs the 50K CIFAR-10 train images |

The model has no `t` input; `t` enters only through the training loss weight and
the integrator's velocity recovery `v = (x_pred − z)/(1 − t)`.

## Reproduction (cell → make target)

| Cell | Recipe | Target |
|------|--------|--------|
| E6 / E7 / E8 | plain x-pred MSE, global / per-token / mix noise | `train-e6` / `train-e7` / `train-e8` |
| E12 / E15 / E18 | flow-matching baselines (full FiLM mix / slim mix / slim global) | `train-e12` / `train-e15` / `train-e18` |
| E16-orig | original EqM target `(1−t)(ε−x)` | `train-e16-orig` |
| E16-rel(-soft)(-mix) | x-pred + empirical relative weighting | `train-e16-rel*` |
| E19 / E20 | x-pred + v-loss, analytic denominator (squared / sqrt) | `train-e19` / `train-e20` |
| E21 / E22 | v-loss + mix / + logit-normal | `train-e21` / `train-e22` |
| E23 / E24 | FM slim + logit-normal / JiT (x-pred+v-loss+t-cond) | `train-e23` / `train-e24` |
| E25 / E26 | final: v-loss / sqrt-empirical, both + mix + logit-normal | `train-e25` / `train-e26` |

The headline cells have dedicated eval targets (`eval-e25`, `eval-e23`,
`eval-e24`, `eval-e16-*`). The remaining no-conditioning leaderboard cells
(E19/E20/E21/E22/E26) reproduce through the generic `make eval CKPT=… OUT=…
CFG=…`, the FM baselines (E12/E15/E18) through `make eval-fm CKPT=… OUT=… CFG=…`,
and any cell's FID-vs-NFE curve through `make eval-nfe-sweep CKPT=… OUT=…
KIND={x_pred,eqm_orig}`.

## Four-ingredient ablation (no conditioning, NFE=50)

| Cell | x-pred + v-loss | + mix | + logit-normal | FID |
|------|:---------------:|:-----:|:--------------:|----:|
| E19 | ✓ | – | – | 45.3 |
| E21 | ✓ | ✓ | – | 44.5 |
| E22 | ✓ | – | ✓ | 44.4 |
| **E25** | ✓ | ✓ | ✓ | **41.3** |

Mix and logit-normal are nearly inert alone (−0.8, −0.9) but compound to −4.0
together: mix widens the corruption support, logit-normal concentrates capacity
where that support is most learnable.

## Leaderboard (NFE=50, matched compute)

| Cell | Conditioning | Recipe | FID |
|------|:------------:|--------|----:|
| E12 | t-cond | FM, full FiLM (+35% params) | 37.7 |
| E23 | t-cond | FM slim + logit-normal | 38.2 |
| E15 | t-cond | FM slim + mix | 40.5 |
| **E25** | **none** | **x-pred + v-loss + mix + logit-normal** | **41.3** |
| E8  | none | plain x-pred MSE, mix | 44.0 |
| E16-rel-soft-mix | none | sqrt-empirical relative + mix | 43.0 |
| E18 | t-cond | FM slim, global | 43.4 |
| E24 | t-cond | JiT: x-pred + v-loss + t-cond | 43.5 |
| E26 | none | sqrt-empirical + mix + logit-normal | 43.7 |
| E22 | none | v-loss + logit-normal | 44.4 |
| E21 | none | v-loss + mix | 44.5 |
| E19 | none | v-loss (JiT objective) | 45.3 |
| E16-rel-soft | none | sqrt-empirical relative, global | 52.1 |
| E20 | none | v-loss, sqrt analytic (NaN-fragile) | 57.1 |
| E6  | none | plain x-pred MSE, global | 65.5 |
| E16-rel | none | squared empirical relative, global | 71.1 |
| E16-orig | none | original EqM target `(1−t)(ε−x)`, global | 83.4 |

The final no-conditioning model (E25) beats both matched-compute time-conditioned
baselines (E18, E24) and trails the best time-conditioned model (E23) by 3.1 FID.
Isolating time-conditioning alone — E24 (t-cond) vs E19 (no-cond, same loss,
noise and `t` distribution) — costs only **1.85 FID**.

## Spatial-heterogeneity study (plain x-pred MSE, NFE=50)

| Train ↓ / Infer → | global | per-token |
|---|---|---|
| global (E6) | 65.5 | 96.4 |
| mix (E8)    | **44.0** | 69.3 |
| per-token (E7) | 156.4 | 219.8 |

Mixed-token training wins by 33% over pure-global at identical compute and also
handles per-token inference far better. Pure per-token training is unstable at
every inference mode: it overfits to independent-uniform per-token `t`, a
different distribution than the rate-based heterogeneity the integrator produces.
The per-token threshold τ = 0.13 is picked from the E6 residual scan
(`make scan-e6`); per-token residuals span a wide p10–p90 band at every step,
which is the heterogeneity mixed-token training targets.

## Energy-descent vs Euler sampling (E6, NFE=50)

EqM's energy-gradient-descent sampler `z ← (1−η)z + η·f(z)` underperforms plain
Euler integration at a fixed step budget:

| Sampler | setting | FID |
|---------|---------|----:|
| Euler ODE | — | 65.2 |
| energy-GD | η=0.10, μ=0.0 | 74.8 |
| energy-GD | η=0.10, μ=0.3 (NAG) | 76.2 |
| energy-GD | η=0.20 | 103.1 |
| energy-GD | η=0.05 | 147.3 |
| energy-GD | η=0.50 | 318.0 |

The `1/(1−t)` Euler velocity is the correct rectified-flow field for the
linear-interpolation schedule; a constant-`η` energy step leaves the trajectory
off-distribution and either under-converges (small η) or over-shoots (large η).
NAG momentum does not help (see `derivation.md` §8).

## FID vs NFE

The four headline models converge by ~25–50 steps; see the FID-vs-NFE curve and
per-NFE sample grids in `docs/figures/` (referenced from the README). Those
curves use 5K-sample FID for speed; the tables above use the full 50K.

## Caveats

- Single run per cell; FID differences within ~1 point are not resolved.
- Absolute FID (38+) is far from large-scale CIFAR-10 results — the gap is
  compute (no EDM preconditioning, no horizontal flip, 100 epochs, batch 64), not
  method. Every comparison here holds those confounds constant, so the relative
  findings (ingredient ablations, the no-conditioning-vs-conditioned gap) are the
  robust contribution.
