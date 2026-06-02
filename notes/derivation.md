# Derivation: from the EqM target to x-prediction + v-loss

This note derives, from first principles, why a noise-unconditional denoiser can
be trained with the four ingredients in the README — x-prediction, the v-loss,
mixed-token corruption, and logit-normal timestep sampling — and why none of them
requires conditioning the network on the noise level. The empirical results are
in [`experiments.md`](experiments.md); the prior-work context is in
[`related_work.md`](related_work.md).

## 1. Schedule

We use the rectified-flow / linear-interpolation schedule between a clean image
`x` and Gaussian noise `ε ~ N(0, I)`, with `t = 1` the data end and `t = 0` the
noise end:

```
z_t = t·x + (1 − t)·ε.
```

The instantaneous velocity of this path is constant in `t`:

```
v := dz_t/dt = x − ε.
```

A flow model that learns `v` generates by integrating `dz/dt = v(z)` from `t = 0`
to `t = 1`. Everything below concerns how to parameterize and weight that
learning target, and how the target relates to the original Equilibrium Matching
(EqM) objective.

## 2. The EqM target with `c(t) = 1 − t` is exactly the displacement `z_t − x`

EqM (Wang & Du, arXiv:2510.02300) regresses a vector field onto a scaled
noise→data residual `c(t)·(ε − x)`. With the linear coefficient `c(t) = 1 − t`,
compute the displacement from the corrupted point back to the clean image:

```
z_t − x = t·x + (1 − t)·ε − x = (1 − t)·ε − (1 − t)·x = (1 − t)·(ε − x).
```

So the two are identical:

```
target_EqM(c = 1−t)  =  (1 − t)·(ε − x)  =  z_t − x.
```

A model `g_θ` trained with this target is learning `g_θ(z_t) ≈ z_t − x`: the
vector pointing from the noisy sample back to the clean image.

## 3. Reparameterize the head: predict `x` instead of the residual

Define the x-prediction head `f_θ(z_t) := z_t − g_θ(z_t)`. Then

```
g_θ ≈ z_t − x   ⟺   f_θ ≈ x,
```

and the two MSE losses are the same object up to this affine change of the output
variable:

```
L_EqM = ‖g_θ(z_t) − (z_t − x)‖²
      = ‖(z_t − f_θ(z_t)) − (z_t − x)‖²
      = ‖f_θ(z_t) − x‖²
      = L_xpred.
```

Plain x-prediction MSE and the `c(t) = 1 − t` EqM MSE are therefore identical
losses. What changes is the structure of what the final layer outputs: the
residual target `(1 − t)(ε − x)` is a full-dimensional, noise-like vector whose
norm scales with `(1 − t)`, whereas the x-prediction target `x` lies on the
low-dimensional image manifold with `t`-independent magnitude. Predicting the
clean image directly is the better-conditioned parameterization (the JiT "let the
network output a clean image" argument), and it is what every model in this repo
that is not an explicit baseline uses.

## 4. Plain MSE is mis-weighted across noise levels

Neither MSE form puts the right relative emphasis across `t`:

- The **residual** target `(1 − t)(ε − x)` has norm `∝ (1 − t)` — large at high
  noise (`t → 0`), vanishing near clean (`t → 1`). A residual-space MSE is
  dominated by the high-noise regime and under-trains the low-noise detail that
  determines final sample quality.
- **x-prediction** MSE removes that magnitude scaling, but over-corrects: near
  `t = 1` the input `z_t ≈ x` makes prediction trivial (`‖f − x‖² → 0`), while
  near `t = 0` the input is essentially pure noise and the error is large but the
  task is nearly hopeless. So x-pred MSE is now dominated by the high-noise
  corner.

The fix is a **scale-invariant** loss that asks for the same *fractional*
accuracy at every `t`.

## 5. The v-loss is x-prediction error measured in velocity space

Given an x-prediction `f`, the velocity the ODE integrator will actually use is
recovered as

```
v̂ = (f − z_t) / (1 − t)
```

(this is exactly the `v = (x_pred − z)/(1 − t)` used by the sampler in
`inference.py`). Subtract the true velocity `v = x − ε`:

```
v̂ − v = (f − z_t)/(1 − t) − (x − ε).
```

Substituting `z_t = t·x + (1 − t)·ε` and simplifying the numerator,
`f − z_t − (1 − t)(x − ε) = f − t·x − (1 − t)·x = f − x`, so

```
v̂ − v = (f_θ(z_t) − x) / (1 − t),
```

and the velocity-space MSE is

```
‖v̂ − v‖²  =  ‖f_θ(z_t) − x‖² / (1 − t)².
```

This is the JiT v-loss (Li & He, arXiv:2511.13720): **predict the clean image,
but measure the error in the velocity the ODE integrates.** It is the
scale-invariant repair of x-pred MSE — the `1/(1 − t)²` weight cancels the
`(1 − t)` shrinkage of the residual target and demands constant fractional
accuracy across noise levels.

Because the weight diverges as `t → 1`, `(1 − t)` is clamped at a floor
`t_floor = 0.05`, bounding the maximum near-manifold weight at `1/t_floor²`. The
**squared** form is used; the sqrt form `‖f − x‖/(1 − t)` has gradient
`(f − x)/‖f − x‖`, which is `0/0` at a perfect prediction and is numerically
fragile (see `x_pred_vloss_l1_loss` and the E20 result in `experiments.md`).

## 6. Analytic vs empirical denominator

There are two natural scale-invariant denominators:

- **Analytic** (the v-loss above): divide by the schedule factor `(1 − t)` only.
- **Empirical** (`x_pred_relative_*` in `losses.py`): divide by the *measured*
  corruption `‖z_t − x‖ = (1 − t)·‖ε − x‖`, with a stop-gradient.

The two differ by exactly the per-sample noise magnitude `‖ε − x‖`:

```
empirical denominator  =  analytic denominator × ‖ε − x‖.
```

Under global (spatially uniform) noise that extra factor is pure per-sample
variance, and dropping it — the analytic v-loss — helps. Under mixed-token
corruption the per-sample magnitude carries real signal and the empirical
denominator becomes competitive. The experiments quantify this cross-over.

## 7. Mixed-token corruption and logit-normal `t`

Two training-distribution choices stack on top of the loss:

- **Mixed-token noise** (`schedule.py`, `mix` mode): each sample independently
  either takes one global `t` or independent per-token `t`. This exposes the
  model to spatially heterogeneous corruption — images where different regions
  sit at different effective noise levels — which is exactly the input the
  sampler produces mid-trajectory (tokens converge at different rates) and what
  any partially-noised input looks like. The rationale is developed in
  [`per_token_noise_design.md`](per_token_noise_design.md).
- **Logit-normal `t`** (`t = sigmoid(N(μ, σ²))`): concentrates training mass in
  the mid-noise regime and away from the `t → 1` corner where the `1/(1 − t)²`
  weight is clamped. It composes cleanly with the analytic v-loss (both are
  functions of the schedule); on the empirical denominator, which already depends
  on `t`, re-shaping the sampling distribution double-counts the schedule and
  helps less.

None of this conditions the network on `t`: the model sees only `z_t` and outputs
`x`. `t` enters only through the loss weight at training time and the velocity
recovery at sampling time.

## 8. Sampling: Euler integration vs energy descent

EqM also admits an energy-based reading: with `E_θ(z) = ½‖z − f_θ(z)‖²`, the data
points are the zero-energy fixed points of the denoiser, and one can sample by
descending `E_θ` with the step `z ← (1 − η)·z + η·f_θ(z)`
(`generate_samples_eqm_gd` in `inference.py`). We keep this sampler for
comparison, but it under-performs plain Euler integration of the flow ODE at a
fixed step budget (see the GD-vs-Euler table in `experiments.md`). The reason is
that the `1/(1 − t)` velocity scaling of Euler integration is the geometrically
correct rectified-flow field for the linear-interpolation schedule the model was
trained on, keeping each step's `z` at a noise level the model has seen; a
constant-`η` energy step does not, so it either under-converges or over-shoots.

## 9. Summary

```
EqM target (c = 1−t)  =  z_t − x                          (Section 2)
x-pred reparam:        f_θ := z_t − g_θ,  L_EqM ≡ L_xpred  (Section 3)
v-loss:                ‖f_θ − x‖² / (1 − t)²
                        = ‖v̂ − v‖²,  v̂ = (f_θ − z_t)/(1 − t)   (Section 5)
```

The model never takes `t` as input. With the v-loss plus mixed-token corruption
and logit-normal `t`, the no-conditioning model matches or beats the
time-conditioned baselines at matched compute (`experiments.md`) — extending the
JiT "denoising is all you need" thesis to the case where the network is not even
told the noise level.
