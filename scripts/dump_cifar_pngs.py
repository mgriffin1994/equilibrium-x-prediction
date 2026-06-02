"""Dump CIFAR-10 train images as PNGs once; used as the reference folder
for folder-vs-folder FID (clean-fid's hosted CIFAR stats URL 404s).
"""
import argparse
from pathlib import Path

import torchvision
from PIL import Image


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--out-dir", default="./data/cifar10_train_pngs")
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ds = torchvision.datasets.CIFAR10(
        root=args.data_dir, train=True, download=True, transform=None,
    )
    for i, (img, _) in enumerate(ds):
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        img.save(out / f"{i:05d}.png")
        if i % 10000 == 0:
            print(f"  {i}/{len(ds)}")
    print(f"wrote {len(ds)} images → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
