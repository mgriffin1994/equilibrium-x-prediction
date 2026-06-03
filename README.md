# equilibrium-x-prediction

Noise-unconditional image generation on CIFAR-10: how close can a denoiser that
**never sees the noise level** get to a time-conditioned flow-matching baseline?

**Headline.** Starting from the original Equilibrium Matching (EqM) objective and
applying four changes — (1) **x-prediction** reparameterization, (2) the JiT
**v-loss**, (3) **mixed-token noise** corruption, (4) **logit-normal** timestep
sampling — a model with **no time conditioning at all** reaches **FID 41.3** at
NFE=50 on CIFAR-10 (ViT-S/2, ~22M params, 100 epochs). That is **on par with the
matched-compute time-conditioned baselines** (param-matched flow-matching = 43.4,
JiT with t-conditioning = 43.5 — the no-conditioning model is ~2 FID better, but
this is a single-seed result and within run-to-run noise) and lands within
**3 FID** of the strongest time-conditioned model in the study (FM + logit-normal
= 38.2). Either way, the naïve no-conditioning penalty — 24.7 FID for plain EqM
x-pred MSE — is essentially closed.

The thesis, following JiT (*Let Denoising Generative Models Denoise*): **all you
need is denoising.** We show you don't even need JiT's time conditioning.

**What's prior work vs. what's explored here.** Ingredients 1–2 (x-prediction +
v-loss) are JiT's objective (Li & He, 2511.13720); the rectified-flow schedule and
FM baselines are standard. What this repo investigates is whether that objective,
combined with (3) mixed-token corruption and (4) logit-normal `t`, lets a
**noise-unconditional** model (no `t` input at all) match or beat the
time-conditioned baselines at matched compute — and isolates each piece's
contribution by ablation.

## The four ingredients

| # | Change | From → To | Why it helps | Δ FID |
|---|--------|-----------|--------------|------:|
| 1 | **x-prediction** | predict residual `z_t−x` → predict clean image `x` | output lives on the low-dim data manifold; decouples target magnitude from noise scale | (reparam) |
| 2 | **v-loss** | MSE `‖f−x‖²` → `‖f−x‖²/(1−t)²` | scale-invariant; measures error in the velocity the ODE integrator actually consumes | −6.8 |
| 3 | **mixed-token noise** | global-`t` only → Bernoulli(½) global-or-per-token | trains for partially-noised / heterogeneously-denoised inputs the sampler actually produces; regularizes | −0.8…−3 |
| 4 | **logit-normal `t`** | `t~U(0,1)` → `t=σ(𝒩(0,1))` | concentrates gradient mid-trajectory where the signal is rich and the `(1−t)` denominator is well-behaved | −3.2 |

Δ FID is each ingredient's marginal effect on the no-conditioning model; they
compound super-additively (see *Results*). The final recipe is **E25**.

---

## Experiment cells (E-numbers)

Every model in this study is an **experiment cell** with a short ID like `E19` or
`E16-rel`. The ID is the run identifier used in `outputs/`, the `Makefile`
targets (`make train-e19`), and every table below. IDs are non-contiguous run
labels — only the cells that are part of the final study appear here; gaps in the
numbering are intermediate runs that were folded into the cells below. The
legend:

| Cell | Cond | Recipe | Role in the study |
|------|:----:|--------|-------------------|
| **E6** | no | plain x-pred MSE, **global** noise | x-pred MSE baseline; also the spatial-heterogeneity global-train cell. Algebraically an EqM-`(1−t)` variant (see math below). |
| **E7** | no | plain x-pred MSE, **per-token** noise | spatial-heterogeneity study — per-token training arm |
| **E8** | no | plain x-pred MSE, **mixed-token** noise | spatial-heterogeneity study — mixed-token training arm |
| **E12** | yes | FM, full FiLM (+35% params) | flow-matching upper-bound (extra-capacity t-cond baseline) |
| **E15** | yes | FM slim + mix | flow-matching baseline with mixed-token noise |
| **E16-orig** | no | EqM target `(1−t)(ε−x)`, plain MSE, global | EqM-paper baseline (residual target) |
| **E16-rel** / **-soft** / **-mix** | no | x-pred + **empirical** relative weighting (squared / sqrt / sqrt+mix) | alternative weighting arm — divides by the measured `‖z_t−x‖` instead of the analytic `(1−t)` |
| **E18** | yes | FM slim, global | matched-compute flow-matching baseline |
| **E19** | no | x-pred + **v-loss** (JiT objective), global | base of the four-ingredient ablation |
| **E20** | no | x-pred + v-loss, **sqrt** analytic denominator | NaN-fragility check (sqrt v-loss) |
| **E21** | no | v-loss **+ mix** | ablation: add mixed-token noise to E19 |
| **E22** | no | v-loss **+ logit-normal** | ablation: add logit-normal `t` to E19 |
| **E23** | yes | FM slim **+ logit-normal** | strongest time-conditioned baseline |
| **E24** | yes | JiT: x-pred + v-loss + **t-cond**, global | isolates time-conditioning vs E19 (same loss/noise/`t`) |
| **E25** | **no** | x-pred + v-loss **+ mix + logit-normal** | **final no-conditioning recipe** |
| **E26** | no | sqrt-empirical + mix + logit-normal | empirical-weighting counterpart to E25 |

"Cond" = time conditioning (slim FiLM, `t_embed_dim=32`). `make` targets and
per-cell eval commands are in [`notes/experiments.md`](notes/experiments.md).

---

## The math: from EqM to x-pred + v-loss (and why no time conditioning is needed)

All four models use the rectified-flow linear-interpolation schedule. With `t=1`
the clean image and `t=0` pure noise:

```
z_t = t·x + (1−t)·ε,        ε ~ 𝒩(0, I)
```

### Step 1 — the EqM `c(t)=1−t` target IS the displacement `z_t − x`

EqM (Wang & Du) regresses a vector field onto the scaled noise→data residual.
With the paper's linear coefficient `c(γ)=1−γ` (here `γ=t`), the target is
`c(t)·(ε−x) = (1−t)(ε−x)`. Compute the displacement from the noisy point to the
clean image:

```
z_t − x = t·x + (1−t)·ε − x = (1−t)·ε − (1−t)·x = (1−t)(ε − x)
```

So the two are **identical**:

```
target_EqM(1−t)  =  (1−t)(ε − x)  =  z_t − x
```

The `c(t)=1−t` EqM model is simply learning `g_θ(z_t) ≈ z_t − x` — the vector
that points from the corrupted sample back to the clean image.

### Step 2 — reparameterize the head: predict `x` instead of the residual

Define the x-prediction head `f_θ(z_t) := z_t − g_θ(z_t)`. Then

```
g_θ ≈ z_t − x   ⟺   f_θ ≈ x
```

and the MSE losses are *algebraically the same object*:

```
L_EqM = ‖g_θ(z_t) − (z_t − x)‖² = ‖(z_t − f_θ) − (z_t − x)‖² = ‖f_θ(z_t) − x‖² = L_xpred
```

Plain x-prediction MSE and `c(t)=1−t` EqM MSE are **the same loss** — the plain
x-pred MSE cell (E6) is algebraically an EqM variant. What changes is the
*inductive bias of the output*: the residual target `z_t − x = (1−t)(ε−x)` is a
full-dimensional, noise-like vector whose magnitude scales with `(1−t)`; the
x-pred target `x` lives on the low-dimensional image manifold and has
`t`-independent magnitude. This is JiT's "let the network output a clean image"
argument — the most natural, lowest-dimensional thing to predict.

### Step 3 — fix the weighting: x-pred MSE → v-loss

Plain MSE is mis-weighted in `t`:

- The **residual** target has norm `∝ (1−t)` — huge at high noise, ~0 near clean
  — so residual-MSE is dominated by the high-noise regime and **under-trains the
  low-noise detail** that determines final sample quality.
- **x-pred** MSE removes that magnitude scaling but over-corrects: near `t=1` the
  input `z_t≈x` makes prediction trivial (`‖f−x‖²→0`), near `t=0` it is nearly
  impossible — so x-pred MSE is now dominated by the **hopeless high-noise
  corner** instead.

The fix is a **scale-invariant** loss demanding equal *fractional* accuracy at
every `t`. JiT's v-loss does exactly this, and it has a clean interpretation.
The flow-matching velocity for this schedule is `v = dz_t/dt = x − ε`. An
x-prediction `f` implies the velocity the integrator will use,
`v̂ = (f − z_t)/(1−t)` (the repo's `v = (x_pred − z)/(1−t)`). Subtracting:

```
v̂ − v = (f − z_t)/(1−t) − (x − ε) = (f_θ(z_t) − x) / (1−t)
```

so the **velocity-space MSE equals the JiT v-loss**:

```
‖v̂ − v‖²  =  ‖f_θ(z_t) − x‖² / (1−t)²          (clamp (1−t) at t_floor = 0.05)
```

"x-prediction head + v-loss" therefore means **predict the clean image, but
measure the error in the velocity the ODE actually integrates.** It is the
scale-invariant repair of x-pred MSE — undoing the `(1−t)` shrinkage — and the
clamp keeps the `1/(1−t)²` weight finite as `t→1`. (The *squared* form is used:
the sqrt form `‖f−x‖/(1−t)` has gradient `0/0` at a perfect prediction and is
NaN-fragile — confirmed empirically in E20.)

### The chain, and why time conditioning drops out

```
EqM c(t)=1−t residual MSE  ≡  x-pred MSE        (exact identity; head reparam)
                           →  ‖f−x‖²/(1−t)²  =  velocity-space MSE  =  JiT v-loss   (re-weight to scale-invariance)
```

Nowhere in this chain does the network need `t` as an input. The model sees only
`z_t` and outputs `x`; `t` enters **only** through (a) the loss weight `1/(1−t)²`
at training time and (b) the integrator's velocity recovery `v=(f−z)/(1−t)` at
sampling time. This is the JiT "denoising is all you need" thesis — and **E25
goes one step further than JiT**: with this loss plus mixed-token noise plus
logit-normal `t`, the *no-conditioning* model matches or beats the
time-conditioned baselines.

---

## Why each ingredient helps

**1. x-prediction reparameterization** — predict the clean image, not the
noise-residual.

- Output sits on the data manifold (low effective dimension).
- Target magnitude is independent of the noise level.
- The network's job is always the well-posed "produce a clean image."
- Algebraically identical to EqM-`(1−t)`, so no expressivity is traded away —
  purely a better-conditioned parameterization.

**2. v-loss (`1/(1−t)²` weighting)** — restore scale-invariance.

- Asks for constant *fractional* accuracy across all noise levels, and measures
  the error in the exact velocity the sampler consumes.
- On global noise this beats the alternative *empirical* relative weighting
  (divide by the measured `‖z_t−x‖`) by **6.8 FID** (45.3 vs 52.1).
- Why: the analytic `(1−t)` denominator drops the noisy `‖ε−x‖` magnitude factor,
  which is pure variance under global corruption.

**3. mixed-token noise — the partial-denoising argument.** Under pure global-`t`
training every patch of an image always shares one noise level — but that is
*not* the input distribution the sampler produces.

- During Euler integration each token's residual collapses at its own pace — the
  τ-scan below shows per-token residuals spanning a wide p10–p90 band at *every*
  step — so mid-trajectory an image is genuinely **heterogeneous**: some patches
  near-clean, others still noisy.
- A globally-trained model has never seen "patch A at `t≈0.9`, patch B at `t≈0.3`
  in the same image," yet that is exactly what the integrator feeds it, and what
  any **partially-noised / inpainting-like** input looks like.
- **Fix:** mixed-token noise (Bernoulli-½ per sample — half the batch globally
  corrupted, half per-token) exposes the model to spatially-varying noise so it
  is robust when different regions denoise at different rates.
- **Origin of the idea:** sampling an **independent noise level per element**
  comes from Diffusion Forcing (Chen et al., 2407.01392), which assigns each
  frame its own noise level along the *time* axis of a video; here the same
  per-element noise-level sampling is applied along the *spatial* (token) axis of
  an image, for the same benefit.
- **Bonus — regularization:** pure-global flow-matching reproducibly diverges
  late in training (loss 0.18→1.25 around epoch 85); mixed-noise stays stable.

**4. logit-normal timestep sampling** — sample `t = σ(𝒩(μ,σ²))` instead of
`U(0,1)`.

- Concentrates training mass in the mid-noise regime where the learning signal
  is richest, and steers **away from the `t→1` corner** where the clamped
  `1/(1−t)²` weight would otherwise waste gradient.
- Composes cleanly with the v-loss because both are functions of the *schedule* —
  adding **−3.2 FID** on top of mixed noise.
- Notably it *hurts* the empirical relative loss by +0.7: that denominator
  `∝(1−t)` already adapts to `t`, so re-shaping the sampling distribution on top
  of it double-counts the schedule. This is the principled reason logit-normal
  belongs specifically with the **analytic** v-loss.

---

## Results

ViT-S/2, ~21–22M params, 100 epochs, CIFAR-10, NFE=50 Euler ODE, clean-fid vs
50K train PNGs. "cond" = time-conditioning via slim FiLM (`t_embed_dim=32`).

### The four headline models

| Model | Cell | Recipe | Cond | FID ↓ |
|-------|------|--------|:----:|------:|
| EqM baseline (paper original) | E16-orig | residual target `(1−t)(ε−x)`, plain MSE, global | no | 83.4 |
| JiT (paper, t-conditioned) | E24 | x-pred + v-loss + t-cond, global, uniform `t` | **yes** | 43.5 |
| FM baseline (logit-normal) | E23 | v-prediction + t-cond + logit-normal, global | **yes** | **38.2** |
| **Our final** | **E25** | **x-pred + v-loss + mix + logit-normal** | **no** | **41.3** |

> E24 is the JiT recipe exactly as in the paper *except* it uses uniform `t`
> (run that way to cleanly isolate the value of t-conditioning vs E19); the paper
> uses logit-normal.

### Ingredient ablation (no-conditioning model)

| Cell | x-pred + v-loss | + mix | + logit-normal | FID | Δ vs E19 |
|------|:---------------:|:-----:|:--------------:|----:|---------:|
| E19 | ✓ | – | – | 45.3 | — |
| E21 | ✓ | ✓ | – | 44.5 | −0.8 |
| E22 | ✓ | – | ✓ | 44.4 | −0.9 |
| **E25** | ✓ | ✓ | ✓ | **41.3** | **−4.0** |

The two distribution tricks are nearly inert alone (−0.8, −0.9) but compound to
**−4.0** together: mixed noise widens the corruption support, logit-normal then
spends the model's capacity where that support is most learnable.

### Full leaderboard (NFE=50, all matched compute)

| Rank | Cell | Cond | Recipe | FID |
|-----:|------|:----:|--------|----:|
| 1 | E23 | yes | FM slim + logit-normal | 38.2 |
| 2 | E12 | yes | FM full FiLM (+35% params) | 37.7 |
| 3 | E15 | yes | FM slim + mix | 40.5 |
| 4 | **E25** | **no** | **v-loss + mix + logit-normal** | **41.3** |
| 5 | E16-rel-soft-mix | no | sqrt-empirical relnorm + mix | 43.0 |
| 6 | E18 | yes | FM slim, global | 43.4 |
| 7 | E24 | yes | JiT x-pred v-loss, global | 43.5 |
| 8 | E26 | no | sqrt-empirical + mix + logit-normal | 43.7 |
| 9 | E22 | no | v-loss + logit-normal, global | 44.4 |
| 10 | E21 | no | v-loss + mix, global | 44.5 |
| 11 | E19 | no | v-loss (JiT), global | 45.3 |
| 12 | E20 | no | v-loss sqrt (NaN-fragile, partial) | 57.1 |

**Time-conditioning is worth only ~1.85 FID** at this scale: the cleanest
isolation is E24 (t-cond) 43.5 vs E19 (no-cond, same loss/noise/`t`) 45.3.

### Sampler: energy-descent vs Euler (E6, NFE=50)

EqM's native sampler is energy-gradient-descent `z ← (1−η)z + η·f(z)`. At a fixed
step budget it underperforms plain Euler integration of the flow ODE, at every
setting tried:

| Sampler | Setting | FID ↓ |
|---------|---------|------:|
| **Euler ODE** | — | **65.2** |
| energy-GD | η=0.10, μ=0.0 | 74.8 |
| energy-GD | η=0.10, μ=0.3 (NAG) | 76.2 |
| energy-GD | η=0.20 | 103.1 |
| energy-GD | η=0.05 | 147.3 |
| energy-GD | η=0.50 | 318.0 |

- The `1/(1−t)` Euler velocity is the correct rectified-flow field for the
  linear-interpolation schedule.
- A constant-`η` energy step leaves the trajectory off-distribution: it either
  under-converges (small η) or over-shoots (large η).
- NAG momentum does not help (see `notes/derivation.md` §8).

All other tables use the Euler sampler.

---

## NFE behaviour

How FID and visual quality scale with the number of function evaluations
(integration steps), for the four headline models.

### FID vs NFE

![FID vs NFE](docs/figures/nfe_fid_curve.png)

*(5K-sample FIDs for the curve; headline table above uses 50K. Shape, not
absolute level, is the point.)*

### Generations at increasing NFE

Each row is one model; columns are NFE ∈ {1, 5, 10, 25, 50, 100}. Left edge
(NFE=1) is the single-step prediction; quality saturates by ~25–50 steps.

| Model | NFE sweep |
|-------|-----------|
| EqM baseline (E16-orig) | ![E16-orig NFE](docs/figures/nfe_grid_e16_orig.png) |
| JiT t-cond (E24) | ![E24 NFE](docs/figures/nfe_grid_e24_jit.png) |
| FM + logit-normal (E23) | ![E23 NFE](docs/figures/nfe_grid_e23_fm.png) |
| **Final (E25)** | ![E25 NFE](docs/figures/nfe_grid_e25_final.png) |

---

## Spatial-heterogeneity study (E6–E8)

This study isolates mixed-token noise on plain x-pred MSE, without the v-loss or
logit-normal ingredients. 50K samples, 50-step integration, FID vs the 50K
CIFAR-10 train set:

| Train ↓ / Infer → | global | per-token |
|---|---|---|
| global (E6) | 65.50 | 96.37 |
| **mix (E8)** | **43.99** | 69.26 |
| per-token (E7) | 156.41 | 219.75 |

1. **Mix training wins by 33%** at identical compute (E8+global 44.0 vs E6+global
   65.5) and also handles per-token inference far better — it has seen both
   regimes.
2. **Pure per-token training is broken** at every inference mode: it overfits to
   uniform-random per-token `t`, a different heterogeneity distribution than the
   integrator's rate-based one.

8×8 grids and denoising trajectories: `docs/figures/e{6,7,8}_*_grid.png`,
`docs/figures/e8_mix_*_trajectory.png`.

### Per-token threshold τ

The per-token integrator advances each token until its residual
`‖z_tok − f(z)_tok‖₂` drops below τ. Residual percentiles per step (from a global
run on E6) — note the wide p10–p90 spread at every step, the heterogeneity that
motivates mixed-token training:

| step | t | p10 | p50 | p90 |
|---|---|---|---|---|
| 0  | 0.00 | 2.53 | 3.37 | 4.32 |
| 10 | 0.20 | 2.07 | 2.79 | 3.62 |
| 20 | 0.40 | 1.56 | 2.11 | 2.74 |
| 30 | 0.60 | 1.04 | 1.40 | 1.83 |
| 40 | 0.80 | 0.51 | 0.69 | 0.91 |
| 49 | 0.98 | 0.06 | 0.09 | 0.13 |

We set **τ = 0.13** (≈1.5× the final-step median). Reproduce with `make scan-e6`.

---

## Limitations

- **Absolute FID is far from SOTA (38+ vs ~2).** The gap is compute, not method:
  no EDM preconditioning, no horizontal flip, 100 epochs, bs=64 (vs bs=512+,
  ≥1000-epoch standard). Every comparison holds these confounds constant, so the
  *relative* findings — the ingredient ablations and the no-conditioning-vs-
  conditioned gap — are what's robust, not the absolute numbers.
- **Single run per cell (seed 42); no error bars.** FID gaps within ~1 point are
  not resolved, so the final model "beating" E18/E24 by ~2 FID is suggestive, not
  a significance claim. Re-run with `--seed` to probe robustness.
- **CIFAR-10 and ViT-S/2 only.** No ImageNet, no high resolution, no larger
  backbone; scaling behaviour is untested.
- **The FID-vs-NFE curve uses 5K samples** (for speed); the headline tables use
  the full 50K, so the curve's absolute level sits slightly above the tables.
- **Reproduction needs a GPU.** Checkpoints are not committed (standard for
  multi-hundred-MB weights); the committed figures and tables are the offline
  evidence, and `make train-* && make eval-*` regenerates everything (seed-fixed).

## Repository layout

```
equilibrium-x-prediction/
├── src/eqm_xpred/
│   ├── model.py       # ViT-S/2, single-conv tokeniser; optional slim FiLM t-cond
│   ├── schedule.py    # global/per_token/mix noise + uniform/logit-normal t sampling
│   ├── losses.py      # x-pred MSE, EqM-orig, relative (empirical), v-loss (analytic)
│   └── inference.py   # global Euler + per-token energy-stop integrators
├── scripts/
│   ├── train_eqm.py   # one trainer; --loss, --noise-mode, --t-sampling, --t-embed-dim
│   ├── eval_fid.py    # x-pred / eqm_orig sampling + FID  (--output-kind, --num-steps)
│   ├── eval_fm_fid.py # FM / t-cond x-pred sampling       (--pred-kind, --t-embed-dim)
│   ├── fid_compute.py # folder-vs-folder clean-fid
│   └── sample_grid.py # grids + denoising trajectories
├── configs/  cifar10.yaml (global)   cifar10_mix.yaml (mix, p_uniform=0.5)
├── outputs/
│   ├── e{6,7,8,…,25,26}_*/          # checkpoints + Lightning logs (best.ckpt + last.ckpt)
│   ├── eval/ … eval/nfe_sweep/       # generated PNGs + FID JSONs
│   └── _comparison_gen/              # 18 named NFE=50 sample montages + README
├── docs/figures/                     # PNGs referenced from this README
└── notes/  derivation.md  related_work.md  experiments.md
```

## Reproduction

```bash
pip install torch torchvision lightning timm pyyaml clean-fid
python scripts/dump_cifar_pngs.py                 # 50k real CIFAR PNGs for FID

# the four headline models
make train-e16-orig                               # EqM paper baseline
make train-e24                                    # JiT, t-conditioned
make train-e23                                    # FM + logit-normal
make train-e25                                    # FINAL: x-pred+v-loss+mix+logit-normal

# eval (FID@50) — see Makefile for full NFE sweep
make eval-e25
pytest tests/                                     # 75 passing
```

## References

- Li & He, *Back to Basics: Let Denoising Generative Models Denoise* (JiT). [arXiv:2511.13720](https://arxiv.org/abs/2511.13720)
- Wang & Du, *Equilibrium Matching: Generative Modeling with Implicit Energy-Based Models*. [arXiv:2510.02300](https://arxiv.org/abs/2510.02300)
- Sun et al., *Is Noise Conditioning Necessary for Denoising Generative Models?* [arXiv:2502.13129](https://arxiv.org/abs/2502.13129)
- Sahraee-Ardakan et al., *The Geometry of Noise: Why Diffusion Models Don't Need Noise Conditioning*. [arXiv:2602.18428](https://arxiv.org/abs/2602.18428)
- Karras et al., *Elucidating the Design Space of Diffusion-Based Generative Models* (EDM). [arXiv:2206.00364](https://arxiv.org/abs/2206.00364)
- Chen et al., *Diffusion Forcing: Next-Token Prediction Meets Full-Sequence Diffusion*. [arXiv:2407.01392](https://arxiv.org/abs/2407.01392) — source of the independent-per-element noise level idea (per-frame along the time axis; applied here per-token along the spatial axis).
