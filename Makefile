ENV  := equilibrium-x-prediction
PYTHON := conda run --no-capture-output -n $(ENV) python
GPU_QUEUE := $(HOME)/gpu-queue.sh
CONFIG := configs/cifar10.yaml
MIX := configs/cifar10_mix.yaml

.PHONY: env install test \
        train-e6 train-e7 train-e8 train-all \
        train-e12 train-e15 train-e18 \
        train-e16-orig train-e16-rel train-e16-rel-soft \
        train-e16-rel-mix train-e16-rel-soft-mix \
        train-e19 train-e20 train-e21 train-e22 train-e23 train-e24 \
        train-e25 train-e26 \
        scan-e6 \
        eval-e6 eval-e7 eval-e8 eval-e6-pt eval-e7-pt eval-e8-pt eval-all \
        eval-e16-orig eval-e16-rel eval-e16-rel-soft eval-nfe-sweep \
        eval eval-fm eval-e23 eval-e24 eval-e25 \
        sample-e6 sample-e7 sample-e8 sample-all \
        sample-traj-e6 sample-traj-e16-orig sample-traj-e16-rel clean

env:
	conda create -n $(ENV) python=3.11 -y

install:
	conda run --no-capture-output -n $(ENV) pip install torch==2.4.0 torchvision --index-url https://download.pytorch.org/whl/cu124
	conda run --no-capture-output -n $(ENV) pip install lightning pytest pyyaml Pillow cleanfid
	conda run --no-capture-output -n $(ENV) pip install -e ".[dev]"

test:
	conda run --no-capture-output -n $(ENV) pytest tests/ -v --tb=short

# ---------------------------------------------------------------------------
# Spatial-heterogeneity study: noise-unconditional x-prediction MSE under three
# corruption patterns (same architecture and loss, only the noise mode differs).
#   e6  global    — one t per sample
#   e7  per-token — independent t per (sample, token)
#   e8  mix       — Bernoulli switch between global and per-token
# ---------------------------------------------------------------------------

train-e6:
	$(GPU_QUEUE) $(PYTHON) scripts/train_eqm.py --config $(CONFIG) \
	    --noise-mode global --output-dir outputs/e6_global

train-e7:
	$(GPU_QUEUE) $(PYTHON) scripts/train_eqm.py --config $(CONFIG) \
	    --noise-mode per_token --output-dir outputs/e7_per_token

train-e8:
	$(GPU_QUEUE) $(PYTHON) scripts/train_eqm.py --config $(MIX) \
	    --noise-mode mix --output-dir outputs/e8_mix

train-all: train-e6 train-e7 train-e8

# ---------------------------------------------------------------------------
# Time-conditioned flow-matching baselines (v-prediction + FiLM).
#   e12  full FiLM (t_embed_dim = dim), mix corruption
#   e15  param-matched slim FiLM (t_embed_dim = 32), mix corruption
#   e18  param-matched slim FiLM, global corruption
# ---------------------------------------------------------------------------

train-e12:
	$(GPU_QUEUE) $(PYTHON) scripts/train_eqm.py --config $(MIX) \
	    --loss fm --noise-mode mix --output-dir outputs/e12_fm_baseline

train-e15:
	$(GPU_QUEUE) $(PYTHON) scripts/train_eqm.py --config $(MIX) \
	    --loss fm --noise-mode mix --t-embed-dim 32 \
	    --output-dir outputs/e15_fm_slim_mix

train-e18:
	$(GPU_QUEUE) $(PYTHON) scripts/train_eqm.py --config $(CONFIG) \
	    --loss fm --noise-mode global --t-embed-dim 32 \
	    --output-dir outputs/e18_fm_slim_global

# ---------------------------------------------------------------------------
# Parameterization / loss ablations (all noise-unconditional unless noted).
#   e16-orig       original EqM target (1-t)(eps-x)
#   e16-rel(-soft) x-pred + relative weighting, empirical ||z-x|| denominator
#   e19 / e20      x-pred + v-loss, analytic (1-t) denominator (squared / sqrt)
#   e21            v-loss + mix corruption
#   e22            v-loss + logit-normal t
#   e23            FM slim (t-cond) + logit-normal t
#   e24            JiT: x-pred + v-loss + t-conditioning
# ---------------------------------------------------------------------------

train-e16-orig:
	$(GPU_QUEUE) $(PYTHON) scripts/train_eqm.py --config $(CONFIG) \
	    --loss eqm_orig --noise-mode global --output-dir outputs/e16_orig_global

train-e16-rel:
	$(GPU_QUEUE) $(PYTHON) scripts/train_eqm.py --config $(CONFIG) \
	    --loss eqm_xpred_rel --noise-mode global --output-dir outputs/e16_rel_global

train-e16-rel-soft:
	$(GPU_QUEUE) $(PYTHON) scripts/train_eqm.py --config $(CONFIG) \
	    --loss eqm_xpred_rel_soft --noise-mode global --output-dir outputs/e16_rel_soft_global

train-e16-rel-mix:
	$(GPU_QUEUE) $(PYTHON) scripts/train_eqm.py --config $(MIX) \
	    --loss eqm_xpred_rel --noise-mode mix --output-dir outputs/e16_rel_mix

train-e16-rel-soft-mix:
	$(GPU_QUEUE) $(PYTHON) scripts/train_eqm.py --config $(MIX) \
	    --loss eqm_xpred_rel_soft --noise-mode mix --output-dir outputs/e16_rel_soft_mix

train-e19:
	$(GPU_QUEUE) $(PYTHON) scripts/train_eqm.py --config $(CONFIG) \
	    --loss eqm_xpred_vloss --noise-mode global --output-dir outputs/e19_vloss_global

train-e20:
	$(GPU_QUEUE) $(PYTHON) scripts/train_eqm.py --config $(CONFIG) \
	    --loss eqm_xpred_vloss_soft --noise-mode global --output-dir outputs/e20_vloss_soft_global

train-e21:
	$(GPU_QUEUE) $(PYTHON) scripts/train_eqm.py --config $(MIX) \
	    --loss eqm_xpred_vloss --noise-mode mix --output-dir outputs/e21_vloss_mix

train-e22:
	$(GPU_QUEUE) $(PYTHON) scripts/train_eqm.py --config $(CONFIG) \
	    --loss eqm_xpred_vloss --noise-mode global --t-sampling logit_normal \
	    --output-dir outputs/e22_vloss_lognorm_global

train-e23:
	$(GPU_QUEUE) $(PYTHON) scripts/train_eqm.py --config $(CONFIG) \
	    --loss fm --noise-mode global --t-embed-dim 32 --t-sampling logit_normal \
	    --output-dir outputs/e23_fm_lognorm_global

train-e24:
	$(GPU_QUEUE) $(PYTHON) scripts/train_eqm.py --config $(CONFIG) \
	    --loss jit --noise-mode global --t-embed-dim 32 \
	    --output-dir outputs/e24_jit_global

# ---------------------------------------------------------------------------
# Final models: all four ingredients (x-pred + v-loss + mix + logit-normal),
# noise-unconditional. e25 uses the analytic v-loss denominator (headline);
# e26 uses the empirical relative denominator (alternate).
# ---------------------------------------------------------------------------

train-e25:
	$(GPU_QUEUE) $(PYTHON) scripts/train_eqm.py --config $(MIX) \
	    --loss eqm_xpred_vloss --noise-mode mix --t-sampling logit_normal \
	    --output-dir outputs/e25_final_vloss_mix_lognorm

train-e26:
	$(GPU_QUEUE) $(PYTHON) scripts/train_eqm.py --config $(MIX) \
	    --loss eqm_xpred_rel_soft --noise-mode mix --t-sampling logit_normal \
	    --output-dir outputs/e26_final_relsoft_mix_lognorm

# ---------------------------------------------------------------------------
# Diagnostics: per-token residual scan to pick the per-token stop threshold tau.
# ---------------------------------------------------------------------------

scan-e6:
	$(GPU_QUEUE) $(PYTHON) scripts/residual_scan.py --config $(CONFIG) \
	    --ckpt outputs/e6_global/last.ckpt --out-json outputs/eval/scan_e6.json

# ---------------------------------------------------------------------------
# Eval (50k-sample FID via clean-fid).
# ---------------------------------------------------------------------------

E6_CKPT ?= outputs/e6_global/last.ckpt
E7_CKPT ?= outputs/e7_per_token/last.ckpt
E8_CKPT ?= outputs/e8_mix/last.ckpt
TAU ?= 0.5

eval-e6:
	$(PYTHON) scripts/eval_fid.py --config $(CONFIG) --ckpt $(E6_CKPT) \
	    --out-dir outputs/eval/e6 --batch-size 64 --inference-mode global

eval-e7:
	$(PYTHON) scripts/eval_fid.py --config $(CONFIG) --ckpt $(E7_CKPT) \
	    --out-dir outputs/eval/e7 --batch-size 64 --inference-mode global

eval-e8:
	$(PYTHON) scripts/eval_fid.py --config $(CONFIG) --ckpt $(E8_CKPT) \
	    --out-dir outputs/eval/e8 --batch-size 64 --inference-mode global

eval-e6-pt:
	$(PYTHON) scripts/eval_fid.py --config $(CONFIG) --ckpt $(E6_CKPT) \
	    --out-dir outputs/eval/e6_pt --batch-size 64 --inference-mode per_token --tau $(TAU)

eval-e7-pt:
	$(PYTHON) scripts/eval_fid.py --config $(CONFIG) --ckpt $(E7_CKPT) \
	    --out-dir outputs/eval/e7_pt --batch-size 64 --inference-mode per_token --tau $(TAU)

eval-e8-pt:
	$(PYTHON) scripts/eval_fid.py --config $(CONFIG) --ckpt $(E8_CKPT) \
	    --out-dir outputs/eval/e8_pt --batch-size 64 --inference-mode per_token --tau $(TAU)

eval-all: eval-e6 eval-e7 eval-e8 eval-e6-pt eval-e7-pt eval-e8-pt

E16_ORIG_CKPT ?= outputs/e16_orig_global/last.ckpt
E16_REL_CKPT  ?= outputs/e16_rel_global/last.ckpt
E16_REL_SOFT_CKPT ?= outputs/e16_rel_soft_global/last.ckpt

eval-e16-orig:
	$(PYTHON) scripts/eval_fid.py --config $(CONFIG) --ckpt $(E16_ORIG_CKPT) \
	    --out-dir outputs/eval/e16_orig --batch-size 64 --inference-mode global \
	    --output-kind eqm_orig

eval-e16-rel:
	$(PYTHON) scripts/eval_fid.py --config $(CONFIG) --ckpt $(E16_REL_CKPT) \
	    --out-dir outputs/eval/e16_rel --batch-size 64 --inference-mode global

eval-e16-rel-soft:
	$(PYTHON) scripts/eval_fid.py --config $(CONFIG) --ckpt $(E16_REL_SOFT_CKPT) \
	    --out-dir outputs/eval/e16_rel_soft --batch-size 64 --inference-mode global

# Generic single-NFE FID for any no-conditioning cell (the ablation/baseline
# rows in the leaderboard that have no dedicated target, e.g. e19/e20/e21/e22/e26).
# Usage: make eval CKPT=outputs/e21_vloss_mix/best.ckpt OUT=outputs/eval/e21 CFG=configs/cifar10_mix.yaml
CFG ?= $(CONFIG)
KIND ?= x_pred
eval:
	$(PYTHON) scripts/eval_fid.py --config $(CFG) --ckpt $(CKPT) \
	    --out-dir $(OUT) --batch-size 64 --inference-mode global --output-kind $(KIND)

# FM baselines (e12/e15 use mix config, e18 global); all v-prediction.
# Usage: make eval-fm CKPT=outputs/e15_fm_slim_mix/best.ckpt OUT=outputs/eval/e15 CFG=configs/cifar10_mix.yaml TDIM=32
TDIM ?= 32
eval-fm:
	$(PYTHON) scripts/eval_fm_fid.py --config $(CFG) --ckpt $(CKPT) \
	    --t-embed-dim $(TDIM) --pred-kind v --out-dir $(OUT)

# Time-conditioned models sample through eval_fm_fid.py (FM v-pred for e23,
# t-conditioned x-pred for e24).
eval-e23:
	$(PYTHON) scripts/eval_fm_fid.py --config $(CONFIG) \
	    --ckpt outputs/e23_fm_lognorm_global/best.ckpt --t-embed-dim 32 --pred-kind v \
	    --out-dir outputs/eval/e23_fm_lognorm_global

eval-e24:
	$(PYTHON) scripts/eval_fm_fid.py --config $(CONFIG) \
	    --ckpt outputs/e24_jit_global/best.ckpt --t-embed-dim 32 --pred-kind x \
	    --out-dir outputs/eval/e24_jit_global

eval-e25:
	$(PYTHON) scripts/eval_fid.py --config $(MIX) \
	    --ckpt outputs/e25_final_vloss_mix_lognorm/best.ckpt --batch-size 64 \
	    --inference-mode global --output-kind x_pred \
	    --out-dir outputs/eval/e25_final_vloss_mix_lognorm

# NFE sweep — FID at several step budgets for one checkpoint.
# Usage: make eval-nfe-sweep CKPT=outputs/e6_global/last.ckpt OUT=outputs/eval/nfe_e6 KIND=x_pred
NFE_LIST ?= 1 5 10 25 50 100
eval-nfe-sweep:
	@for n in $(NFE_LIST); do \
	  echo ">>> NFE=$$n  ckpt=$(CKPT)  kind=$(KIND)"; \
	  $(PYTHON) scripts/eval_fid.py --config $(CONFIG) --ckpt $(CKPT) \
	    --out-dir $(OUT)/nfe$$n --batch-size 64 --inference-mode global \
	    --output-kind $(KIND) --num-steps $$n; \
	done

# ---------------------------------------------------------------------------
# Sample grids + denoising trajectories.
# ---------------------------------------------------------------------------

sample-e6:
	$(PYTHON) scripts/sample_grid.py --config $(CONFIG) --ckpt $(E6_CKPT) \
	    --inference-mode global --out-dir outputs/eval/e6_grid

sample-e7:
	$(PYTHON) scripts/sample_grid.py --config $(CONFIG) --ckpt $(E7_CKPT) \
	    --inference-mode global --out-dir outputs/eval/e7_grid

sample-e8:
	$(PYTHON) scripts/sample_grid.py --config $(CONFIG) --ckpt $(E8_CKPT) \
	    --inference-mode global --out-dir outputs/eval/e8_grid

sample-all: sample-e6 sample-e7 sample-e8

sample-traj-e6:
	$(PYTHON) scripts/sample_grid.py --config $(CONFIG) --ckpt $(E6_CKPT) \
	    --inference-mode global --output-kind x_pred \
	    --out-dir outputs/eval/traj_e6 --n-trajectory-frames 12 --num-steps 50

sample-traj-e16-orig:
	$(PYTHON) scripts/sample_grid.py --config $(CONFIG) --ckpt $(E16_ORIG_CKPT) \
	    --inference-mode global --output-kind eqm_orig \
	    --out-dir outputs/eval/traj_e16_orig --n-trajectory-frames 12 --num-steps 50

sample-traj-e16-rel:
	$(PYTHON) scripts/sample_grid.py --config $(CONFIG) --ckpt $(E16_REL_CKPT) \
	    --inference-mode global --output-kind x_pred \
	    --out-dir outputs/eval/traj_e16_rel --n-trajectory-frames 12 --num-steps 50

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -name "*.pyc" -delete
