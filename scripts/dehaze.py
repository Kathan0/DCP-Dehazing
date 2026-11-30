"""Dehaze one image and save every intermediate output.

    python scripts/dehaze.py input.png --out results/demo [--config my.yaml] [--refine guided]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dcp.io import load_config, read_image, write_image  # noqa: E402
from dcp.pipeline import dehaze  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--out", default="results/demo")
    ap.add_argument("--config")
    ap.add_argument("--refine", choices=["none", "soft_matting", "guided", "fast_guided"])
    args = ap.parse_args()

    cfg = load_config(args.config, {"refine": args.refine} if args.refine else None)
    out = dehaze(read_image(args.image), cfg)

    stem, out_dir = Path(args.image).stem, Path(args.out)
    write_image(out_dir / f"{stem}_J.png", out["J"])
    write_image(out_dir / f"{stem}_dark.png", out["dark"])
    write_image(out_dir / f"{stem}_t_raw.png", out["t_raw"])
    write_image(out_dir / f"{stem}_t_refined.png", out["t_refined"])
    write_image(out_dir / f"{stem}_depth.png", out["depth"] / max(out["depth"].max(), 1e-6))
    print(f"A = {np.round(out['A'], 4)}  ->  wrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
