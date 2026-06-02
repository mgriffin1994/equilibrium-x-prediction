"""Folder-vs-folder FID via clean-fid. Avoids the hosted CIFAR-10 stats
(URL 404s as of May 2026); we compute fresh inception statistics on both
folders instead.
"""
import argparse
import json

from cleanfid import fid


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--real-dir", required=True)
    p.add_argument("--gen-dir", required=True)
    p.add_argument("--out-json", default=None)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    score = fid.compute_fid(args.real_dir, args.gen_dir, device=args.device)
    print(f"FID: {score:.4f}")
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump({"fid": float(score),
                       "real_dir": args.real_dir,
                       "gen_dir": args.gen_dir}, f, indent=2)
        print(f"wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
