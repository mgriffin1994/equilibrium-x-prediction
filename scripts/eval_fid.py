"""Generate 50K samples from a checkpoint, save as PNGs. FID is scored
separately by ``fid_compute.py``.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
import yaml
from PIL import Image

from eqm_xpred.inference import (
    generate_samples,
    generate_samples_eqm_gd,
    generate_samples_per_token,
    make_xpred_fn,
)
from eqm_xpred.model import ViTSDenoiser


def main() -> None:
    p = argparse.ArgumentParser(description="FID eval for noise-unconditional ViT-S")
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n-samples", type=int, default=50_000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-steps", type=int, default=None)
    p.add_argument("--inference-mode", choices=["global", "per_token", "eqm_gd"], default="global",
                   help="'global' = Euler ODE flow integration (default for FM comparison); "
                        "'per_token' = per-token Euler with residual-threshold freeze; "
                        "'eqm_gd' = EqM-paper gradient descent on implicit energy "
                        "(Wang & Du 2510.02300 Eq. 8 / Eq. 9 with --eqm-mu>0 for NAG).")
    p.add_argument("--tau", type=float, default=0.5,
                   help="Per-token convergence threshold (per_token mode only).")
    p.add_argument("--eqm-eta", type=float, default=0.1,
                   help="EqM-GD step size η (Eq. 8). Paper uses 1.0 for CIFAR / "
                        "0.0017 for ImageNet XL/2. With NFE=50, η≈0.1 is a sensible default.")
    p.add_argument("--eqm-mu", type=float, default=0.0,
                   help="EqM-GD NAG momentum μ (Eq. 9). 0.0 = plain GD; paper uses 0.3 for NAG.")
    p.add_argument("--out-dir", default="eval_samples")
    p.add_argument("--output-kind", choices=["x_pred", "eqm_orig"], default="x_pred",
                   help="Model output parameterization. 'x_pred' (default) = "
                        "model directly outputs the x-prediction; 'eqm_orig' = "
                        "model outputs (1−t)·(ε−x), x-pred derived as z − model(z).")
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_steps = args.num_steps or int(cfg.get("num_ode_steps", 50))
    print(f"Device {device}  steps {num_steps}  samples {args.n_samples}")

    model = ViTSDenoiser(
        img_size=int(cfg.get("img_size", 32)),
        patch_size=int(cfg.get("patch_size", 2)),
        in_chans=int(cfg.get("in_chans", 3)),
        dim=int(cfg.get("dim", 384)),
        depth=int(cfg.get("depth", 12)),
        num_heads=int(cfg.get("num_heads", 6)),
        mlp_ratio=float(cfg.get("mlp_ratio", 4.0)),
    ).to(device)

    ckpt = torch.load(args.ckpt, map_location=device)
    state_dict = ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt))
    state_dict = {k.removeprefix("model."): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.eval()
    f_theta = make_xpred_fn(model, output_kind=args.output_kind)
    print(f"Loaded {args.ckpt}  (output_kind={args.output_kind})")

    out_dir = Path(args.out_dir) / Path(args.ckpt).parent.name
    out_dir.mkdir(parents=True, exist_ok=True)

    img_size = int(cfg.get("img_size", 32))
    image_shape = (3, img_size, img_size)
    patch_size = int(cfg.get("patch_size", 2))

    generated = 0
    while generated < args.n_samples:
        batch = min(args.batch_size, args.n_samples - generated)
        if args.inference_mode == "global":
            samples = generate_samples(
                f_theta, batch_size=batch, image_shape=image_shape,
                num_steps=num_steps, device=device,
            )
        elif args.inference_mode == "eqm_gd":
            samples = generate_samples_eqm_gd(
                f_theta, batch_size=batch, image_shape=image_shape,
                num_steps=num_steps, eta=args.eqm_eta, mu=args.eqm_mu, device=device,
            )
        else:
            samples, _ = generate_samples_per_token(
                f_theta, batch_size=batch, image_shape=image_shape,
                patch_size=patch_size, num_steps=num_steps, tau=args.tau, device=device,
            )
        for i, img in enumerate(samples.cpu()):
            arr = ((img + 1.0) * 127.5).clamp(0, 255).byte().permute(1, 2, 0).numpy()
            Image.fromarray(arr).save(out_dir / f"{generated + i:05d}.png")
        generated += batch
        print(f"  {generated}/{args.n_samples}", end="\r")
    print()

    print(f"Samples written to {out_dir}/. Run fid_compute.py to score against "
          f"data/cifar10_train_pngs.")


if __name__ == "__main__":
    main()
