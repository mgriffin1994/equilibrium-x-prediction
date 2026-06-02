"""Train the noise-unconditional ViT-S denoiser. ``--noise-mode`` picks
which cell — global (E6), per_token (E7), or mix (E8) — without changing
architecture or loss.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

import lightning as L
import torch
import yaml
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from eqm_xpred.losses import (
    eqm_orig_mse_loss,
    v_pred_mse_loss,
    x_pred_mse_loss,
    x_pred_relative_l1_loss,
    x_pred_relative_mse_loss,
    x_pred_vloss_l1_loss,
    x_pred_vloss_mse_loss,
)
from eqm_xpred.model import ViTSDenoiser
from eqm_xpred.schedule import expand_t_to_pixels, interpolate, sample_t

from _cifar10_data import CIFAR10DataModule


class EqMModule(L.LightningModule):
    def __init__(
        self,
        cfg: dict,
        noise_mode: str,
        p_uniform: float = 0.5,
        loss_kind: str = "eqm",
    ) -> None:
        super().__init__()
        self.save_hyperparameters({
            "noise_mode": noise_mode,
            "p_uniform": p_uniform,
            "loss_kind": loss_kind,
            **cfg,
        })
        self.cfg = cfg
        self.noise_mode = noise_mode
        self.p_uniform = float(p_uniform)
        self.loss_kind = loss_kind
        self.t_sampling = str(cfg.get("t_sampling", "uniform"))
        self.ln_mu = float(cfg.get("ln_mu", 0.0))
        self.ln_sigma = float(cfg.get("ln_sigma", 1.0))
        self.img_size = int(cfg.get("img_size", 32))
        backbone_kwargs = dict(
            img_size=self.img_size,
            patch_size=int(cfg.get("patch_size", 2)),
            in_chans=int(cfg.get("in_chans", 3)),
            dim=int(cfg.get("dim", 384)),
            depth=int(cfg.get("depth", 12)),
            num_heads=int(cfg.get("num_heads", 6)),
            mlp_ratio=float(cfg.get("mlp_ratio", 4.0)),
        )
        if loss_kind in ("fm", "jit"):
            # Both are t-conditioned. 'fm' = v-parameterization (output is v);
            # 'jit' = x-prediction head + v-loss (output is x_pred, loss in
            # v-space) — JiT exactly. Same backbone, differ only in loss.
            t_embed_dim = cfg.get("t_embed_dim", None)
            t_embed_dim = int(t_embed_dim) if t_embed_dim is not None else None
            self.model = ViTSDenoiser(**backbone_kwargs, enable_t_cond=True, t_embed_dim=t_embed_dim)
        else:
            # eqm / eqm_orig / eqm_xpred_rel / eqm_xpred_rel_soft all share
            # the plain noise-unconditional ViT-S backbone.
            self.model = ViTSDenoiser(**backbone_kwargs)
        self._lr = float(cfg.get("lr", 1.0e-4))
        self.grid_size = (
            self.model.grid_size if hasattr(self.model, "grid_size")
            else self.model.backbone.grid_size
        )

    def training_step(self, batch, batch_idx: int):
        x, _ = batch
        eps = torch.randn_like(x)
        t = sample_t(
            x.shape[0],
            mode=self.noise_mode,
            grid_size=self.grid_size,
            p_uniform=self.p_uniform,
            t_sampling=self.t_sampling,
            ln_mu=self.ln_mu,
            ln_sigma=self.ln_sigma,
            device=x.device,
            dtype=x.dtype,
        )
        t_pixels = expand_t_to_pixels(t, self.img_size)
        z_t = interpolate(x, eps, t_pixels)
        if self.loss_kind == "eqm":
            loss = x_pred_mse_loss(self.model, z_t, x)
        elif self.loss_kind == "eqm_orig":
            # Original EqM paper parameterization: predict (1−t)·(ε−x).
            t_scalar = t if t.dim() == 1 else t.flatten(1).mean(dim=1)
            loss = eqm_orig_mse_loss(self.model, z_t, x, eps_noise=eps, t=t_scalar)
        elif self.loss_kind == "eqm_xpred_rel":
            loss = x_pred_relative_mse_loss(self.model, z_t, x)
        elif self.loss_kind == "eqm_xpred_rel_soft":
            loss = x_pred_relative_l1_loss(self.model, z_t, x)
        elif self.loss_kind == "eqm_xpred_vloss":
            t_scalar = t if t.dim() == 1 else t.flatten(1).mean(dim=1)
            loss = x_pred_vloss_mse_loss(self.model, z_t, x, t=t_scalar)
        elif self.loss_kind == "jit":
            # t-conditioned x-pred + v-loss (JiT). Inject t into the model via a
            # closure so the shared x_pred_vloss_mse_loss (which calls f(z_t))
            # passes t-conditioning through.
            t_scalar = t if t.dim() == 1 else t.flatten(1).mean(dim=1)
            f_t = lambda z: self.model(z, t_scalar)
            loss = x_pred_vloss_mse_loss(f_t, z_t, x, t=t_scalar)
        elif self.loss_kind == "eqm_xpred_vloss_soft":
            t_scalar = t if t.dim() == 1 else t.flatten(1).mean(dim=1)
            loss = x_pred_vloss_l1_loss(self.model, z_t, x, t=t_scalar)
        elif self.loss_kind == "fm":
            # Pure flow matching: t-conditioned v-pred. t scalar (B,).
            t_scalar = t if t.dim() == 1 else t.flatten(1).mean(dim=1)
            loss = v_pred_mse_loss(self.model, z_t, x, eps_noise=eps, t=t_scalar)
        else:
            raise ValueError(f"Unknown loss_kind: {self.loss_kind!r}")
        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(),
            lr=self._lr,
            weight_decay=float(self.cfg.get("weight_decay", 0.0)),
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EqM ViT-S training")
    p.add_argument("--config", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--noise-mode", choices=["global", "per_token", "mix"], required=True)
    p.add_argument(
        "--loss",
        choices=["eqm", "eqm_orig", "eqm_xpred_rel", "eqm_xpred_rel_soft",
                 "eqm_xpred_vloss", "eqm_xpred_vloss_soft", "jit", "fm"],
        default="eqm",
        help="Training objective. 'eqm' = plain x-prediction MSE (global/per-token/"
             "mix noise); 'eqm_orig' = original EqM parameterization, predicts "
             "(1−t)·(ε−x); 'eqm_xpred_rel' = x-pred with squared relative "
             "weighting (empirical ‖z−x‖ denominator); 'eqm_xpred_rel_soft' = "
             "x-pred with sqrt-both relative weighting (empirical denominator); "
             "'eqm_xpred_vloss' = x-pred + v-loss ‖f−x‖²/(1−t)² (analytic "
             "denominator, JiT objective); 'eqm_xpred_vloss_soft' = sqrt analytic "
             "‖f−x‖/(1−t); 'jit' = t-conditioned x-pred + v-loss; 'fm' = "
             "t-conditioned v-prediction flow matching.",
    )
    p.add_argument("--p-uniform", type=float, default=0.5,
                   help="Bernoulli prob a 'mix'-mode sample uses one global t. Ignored otherwise.")
    p.add_argument("--resume", default=None,
                   help="'last' resolves to {output-dir}/last.ckpt; otherwise an explicit path.")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--t-embed-dim", type=int, default=None,
                   help="t-conditioning embedding bottleneck dim (fm/jit only). "
                        "None=dim (full FiLM, ~+7.4M params); 32 ≈ +620K "
                        "(param-matched to the no-conditioning backbone).")
    p.add_argument("--t-sampling", choices=["uniform", "logit_normal"], default=None,
                   help="Marginal for the corruption level t. 'uniform' (default); "
                        "'logit_normal' = sigmoid(N(ln_mu, ln_sigma²)), SD3/JiT "
                        "mid-range concentration. Overrides config.")
    p.add_argument("--ln-mu", type=float, default=None, help="logit-normal mean (default 0.0).")
    p.add_argument("--ln-sigma", type=float, default=None, help="logit-normal std (default 1.0).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.t_embed_dim is not None:
        cfg["t_embed_dim"] = args.t_embed_dim
    if args.t_sampling is not None:
        cfg["t_sampling"] = args.t_sampling
    if args.ln_mu is not None:
        cfg["ln_mu"] = args.ln_mu
    if args.ln_sigma is not None:
        cfg["ln_sigma"] = args.ln_sigma

    torch.set_float32_matmul_precision("high")
    L.seed_everything(cfg.get("seed", 42))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    p_uniform = float(cfg.get("p_uniform", args.p_uniform))
    module = EqMModule(
        cfg,
        noise_mode=args.noise_mode,
        p_uniform=p_uniform,
        loss_kind=args.loss,
    )
    datamodule = CIFAR10DataModule(batch_size=int(cfg.get("batch_size", 128)))

    # Keep both the final ckpt (last.ckpt) and the lowest-train-loss ckpt
    # (best.ckpt) so a late divergence spike doesn't destroy a usable model.
    checkpoint_cb = ModelCheckpoint(
        dirpath=str(out_dir),
        filename="best",
        monitor="train/loss_epoch",
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    logger = CSVLogger(save_dir=str(out_dir), name="logs")

    trainer = L.Trainer(
        max_epochs=int(cfg.get("epochs", 100)),
        accelerator="auto",
        devices=1,
        precision=cfg.get("precision", "bf16-mixed"),
        gradient_clip_val=float(cfg.get("grad_clip", 1.0)),
        callbacks=[checkpoint_cb],
        logger=logger,
        log_every_n_steps=50,
        default_root_dir=str(out_dir),
    )

    ckpt_path = args.resume
    if ckpt_path == "last":
        candidate = out_dir / "last.ckpt"
        ckpt_path = str(candidate) if candidate.exists() else None
    if ckpt_path:
        print(f"Resuming from checkpoint: {ckpt_path}")

    trainer.fit(module, datamodule, ckpt_path=ckpt_path)
    print(f"Training complete: {out_dir}")


if __name__ == "__main__":
    main()
