"""8×8 sample grid + 8-frame denoising trajectory for a checkpoint."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import torch
import yaml
from PIL import Image

from eqm_xpred.inference import (
    generate_samples,
    generate_samples_eqm_gd,
    generate_samples_per_token,
    make_xpred_fn,
    ode_step,
)
from eqm_xpred.model import ViTSDenoiser


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sample grid + denoising trajectory")
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n-grid", type=int, default=64,
                   help="Total samples in the grid (rendered as sqrt(n) x sqrt(n)).")
    p.add_argument("--num-steps", type=int, default=None)
    p.add_argument("--n-trajectory-frames", type=int, default=8)
    p.add_argument("--inference-mode", choices=["global", "per_token", "eqm_gd"], default="global")
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--eqm-eta", type=float, default=0.1)
    p.add_argument("--eqm-mu", type=float, default=0.0)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-kind", choices=["x_pred", "eqm_orig"], default="x_pred",
                   help="Model output parameterization (see eval_fid.py).")
    return p.parse_args()


def _to_uint8(samples: torch.Tensor) -> np.ndarray:
    samples = samples.detach().clamp(-1.0, 1.0)
    samples = ((samples + 1.0) * 127.5).byte().cpu()
    return samples.permute(0, 2, 3, 1).numpy()


def _make_grid(samples: torch.Tensor, rows: int, cols: int) -> Image.Image:
    arr = _to_uint8(samples)
    n, h, w, _ = arr.shape
    assert n == rows * cols
    grid = arr.reshape(rows, cols, h, w, 3).swapaxes(1, 2).reshape(rows * h, cols * w, 3)
    return Image.fromarray(grid)


def _denoising_trajectory(
    f_theta,
    image_shape: tuple,
    num_steps: int,
    device: torch.device,
    n_frames: int,
    seed: int,
    mode: str = "global",
    eqm_eta: float = 0.1,
    eqm_mu: float = 0.0,
) -> torch.Tensor:
    torch.manual_seed(seed)
    z = torch.randn(1, *image_shape, device=device)
    z_prev = z.clone()
    ts = torch.linspace(0.0, 1.0, num_steps + 1, device=device).tolist()
    snapshot_idx = {int(round(i * num_steps / (n_frames - 1))) for i in range(n_frames)}
    snapshots = []

    # f_theta may be a wrapper closure (make_xpred_fn output) without .eval().
    if hasattr(f_theta, "eval"):
        f_theta.eval()
    for step in range(num_steps + 1):
        if step in snapshot_idx:
            snapshots.append(z.detach().cpu())
        if step == num_steps:
            break
        if mode == "eqm_gd":
            with torch.no_grad():
                y = z + eqm_mu * (z - z_prev) if eqm_mu > 0.0 else z
                x_pred = f_theta(y)
                z_new = y - eqm_eta * (y - x_pred)
            z_prev = z
            z = z_new
        else:
            eta = ts[step + 1] - ts[step]
            z = ode_step(f_theta, z, ts[step], eta)

    return torch.cat(snapshots, dim=0)


def main() -> int:
    args = parse_args()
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
    ).to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    state_dict = ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt))
    state_dict = {k.removeprefix("model."): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.eval()
    f_theta = make_xpred_fn(model, output_kind=args.output_kind)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = int(np.sqrt(args.n_grid))
    cols = args.n_grid // rows
    if rows * cols != args.n_grid:
        raise SystemExit(f"--n-grid={args.n_grid} must be a perfect square")

    torch.manual_seed(args.seed)
    img_size = int(cfg.get("img_size", 32))
    patch_size = int(cfg.get("patch_size", 2))
    if args.inference_mode == "global":
        samples = generate_samples(
            f_theta, batch_size=args.n_grid, image_shape=(3, img_size, img_size),
            num_steps=num_steps, device=device,
        )
    elif args.inference_mode == "eqm_gd":
        samples = generate_samples_eqm_gd(
            f_theta, batch_size=args.n_grid, image_shape=(3, img_size, img_size),
            num_steps=num_steps, eta=args.eqm_eta, mu=args.eqm_mu, device=device,
        )
    else:
        samples, _ = generate_samples_per_token(
            f_theta, batch_size=args.n_grid, image_shape=(3, img_size, img_size),
            patch_size=patch_size, num_steps=num_steps, tau=args.tau, device=device,
        )
    grid_path = out_dir / "grid.png"
    _make_grid(samples, rows, cols).save(grid_path)
    print(f"wrote {grid_path}  ({rows}x{cols}, {num_steps} steps, mode={args.inference_mode})")

    traj = _denoising_trajectory(
        f_theta, image_shape=(3, img_size, img_size),
        num_steps=num_steps, device=device,
        n_frames=args.n_trajectory_frames, seed=args.seed,
        mode=args.inference_mode, eqm_eta=args.eqm_eta, eqm_mu=args.eqm_mu,
    )
    traj_path = out_dir / "trajectory.png"
    _make_grid(traj, rows=1, cols=args.n_trajectory_frames).save(traj_path)
    print(f"wrote {traj_path}  ({args.n_trajectory_frames} frames, t=0→1)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
