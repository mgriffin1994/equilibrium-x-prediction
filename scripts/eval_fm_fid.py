"""FID eval for E12 pure flow-matching baseline (t-conditioned v-pred).

Mirrors `eval_fid.py` but instantiates `ViTSDenoiser(enable_t_cond=True)`
and integrates with explicit per-step t passed to the model.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
import yaml
from PIL import Image

from eqm_xpred.model import ViTSDenoiser


def save_samples_as_png(samples: torch.Tensor, out_dir: str, start_idx: int = 0) -> None:
    os.makedirs(out_dir, exist_ok=True)
    samples_uint8 = ((samples + 1.0) * 127.5).clamp(0, 255).byte().cpu()
    for i, img in enumerate(samples_uint8):
        Image.fromarray(img.permute(1, 2, 0).numpy()).save(
            os.path.join(out_dir, f"{start_idx + i:05d}.png")
        )


@torch.no_grad()
def fm_sample(model: ViTSDenoiser, batch_size: int, image_shape: tuple, num_steps: int,
              device, pred_kind: str = "v") -> torch.Tensor:
    """Euler ODE sampling for a t-conditioned model.

    pred_kind='v'  : model output IS the velocity (FM v-parameterization, E18/E23).
    pred_kind='x'  : model outputs x-prediction; derive v=(x_pred−z)/(1−t)
                     (JiT x-pred + v-loss, t-conditioned, E24).
    """
    z = torch.randn(batch_size, *image_shape, device=device)
    ts = torch.linspace(0.0, 1.0, num_steps + 1, device=device)
    for i in range(num_steps):
        t = ts[i].expand(batch_size)
        out = model(z, t)
        if pred_kind == "x":
            one_minus_t = max(1.0 - ts[i].item(), 1e-6)
            v = (out - z) / one_minus_t
        else:
            v = out
        dt = (ts[i + 1] - ts[i]).item()
        z = z + dt * v
    return z.clamp(-1.0, 1.0)


def main() -> int:
    p = argparse.ArgumentParser(description="FM (t-cond) FID eval")
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n-samples", type=int, default=50_000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-steps", type=int, default=None)
    p.add_argument("--out-dir", default="eval_samples")
    p.add_argument("--t-embed-dim", type=int, default=None,
                   help="t-embedding bottleneck (must match training config).")
    p.add_argument("--pred-kind", choices=["v", "x"], default="v",
                   help="'v' = model outputs velocity (FM, E18/E23); "
                        "'x' = model outputs x-prediction, derive v=(x_pred−z)/(1−t) "
                        "(JiT t-cond x-pred + v-loss, E24).")
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_steps = args.num_steps or int(cfg.get("num_ode_steps", 50))

    model = ViTSDenoiser(
        img_size=int(cfg.get("img_size", 32)),
        patch_size=int(cfg.get("patch_size", 2)),
        in_chans=int(cfg.get("in_chans", 3)),
        dim=int(cfg.get("dim", 384)),
        depth=int(cfg.get("depth", 12)),
        num_heads=int(cfg.get("num_heads", 6)),
        mlp_ratio=float(cfg.get("mlp_ratio", 4.0)),
        enable_t_cond=True,
        t_embed_dim=(args.t_embed_dim if args.t_embed_dim is not None
                     else (int(cfg["t_embed_dim"]) if "t_embed_dim" in cfg else None)),
    ).to(device)

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    state_dict = ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt))
    state_dict = {k.removeprefix("model."): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Loaded {args.ckpt}  steps={num_steps}  samples={args.n_samples}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_size = int(cfg.get("img_size", 32))
    image_shape = (3, img_size, img_size)

    generated = 0
    while generated < args.n_samples:
        batch = min(args.batch_size, args.n_samples - generated)
        samples = fm_sample(model, batch, image_shape, num_steps, device, pred_kind=args.pred_kind)
        save_samples_as_png(samples, str(out_dir), start_idx=generated)
        generated += batch
        if generated % (args.batch_size * 10) == 0 or generated == args.n_samples:
            print(f"  generated {generated}/{args.n_samples}")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
