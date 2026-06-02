"""Record per-token residual ‖z − f(z)‖ across global integration to pick τ
for the per-token integrator. The final-step value is the model's noise
floor; τ should be set just above it.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
import yaml

from eqm_xpred.inference import _patch_residual_norm
from eqm_xpred.model import ViTSDenoiser


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Per-token residual scan over the global trajectory")
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-steps", type=int, default=50)
    p.add_argument("--out-json", required=True)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    img_size = int(cfg.get("img_size", 32))
    patch_size = int(cfg.get("patch_size", 2))

    model = ViTSDenoiser(
        img_size=img_size, patch_size=patch_size,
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

    torch.manual_seed(args.seed)
    z = torch.randn(args.batch_size, 3, img_size, img_size, device=device)
    ts = torch.linspace(0.0, 1.0, args.num_steps + 1, device=device).tolist()

    summary = []
    with torch.no_grad():
        for i in range(args.num_steps):
            x_pred = model(z)
            res = _patch_residual_norm(z, x_pred, patch_size)  # (B, gH, gW)
            r = res.flatten().cpu()
            summary.append({
                "step": i,
                "t": ts[i],
                "p10": float(r.quantile(0.10)),
                "p50": float(r.quantile(0.50)),
                "p90": float(r.quantile(0.90)),
                "p99": float(r.quantile(0.99)),
                "mean": float(r.mean()),
                "min": float(r.min()),
                "max": float(r.max()),
            })
            one_minus_t = max(1.0 - ts[i], 1e-6)
            v_pred = (x_pred - z) / one_minus_t
            z = z + (ts[i + 1] - ts[i]) * v_pred

    out = {"per_step": summary}
    # Suggest τ as the median residual at the final step + a small margin.
    last = summary[-1]
    out["recommended_tau"] = round(last["p50"] * 1.5, 4)
    out["last_step_summary"] = last
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {args.out_json}")
    print(f"recommended τ ≈ {out['recommended_tau']}  (last step p50={last['p50']:.3f}, p90={last['p90']:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
