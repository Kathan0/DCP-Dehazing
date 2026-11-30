"""Clean runtime measurement of the dehazing pipeline per refinement method and device.

Quality runs interleave CPU-side metric computation between images, which lets
the GPU idle and inflates per-image times. Here images are pre-loaded, the
device is warmed up, and each image is dehazed back to back with explicit
synchronization; the median per-image time is reported.

Run this on AC power: on battery the laptop CPU is throttled to roughly half
speed and the numbers change from run to run.

    python -m eval.timing --root data/SOTS --stride 25 --out results/phase2/timing.csv
"""
import argparse
import csv
import statistics
import time
from pathlib import Path

import torch

from dcp.backend import get_device, to_tensor
from dcp.io import load_config
from dcp.pipeline import dehaze_tensors
from eval.datasets import load_pair
from eval.bench_sots import select_pairs

METHODS = ["none", "soft_matting", "guided", "fast_guided"]


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def time_method(images, cfg, device, repeats):
    """Median seconds per image (pipeline only, data already on the device)."""
    with torch.no_grad():
        dehaze_tensors(images[0], cfg)  # warm-up
        _sync(device)
        times = []
        for I in images:
            for _ in range(repeats):
                start = time.perf_counter()
                dehaze_tensors(I, cfg)
                _sync(device)
                times.append(time.perf_counter() - start)
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--subsets", nargs="+", default=["indoor", "outdoor"])
    ap.add_argument("--stride", type=int, default=25, help="use every N-th image per subset")
    ap.add_argument("--devices", nargs="+", default=["cuda", "cpu"])
    ap.add_argument("--repeats", type=int, default=3, help="timed runs per image (1 for soft matting)")
    ap.add_argument("--out", default="results/phase2/timing.csv")
    args = ap.parse_args()

    rows = []
    for subset in args.subsets:
        hazy = [load_pair(h, g)[0] for h, g in select_pairs(args.root, subset, args.stride)]
        for dev_name in args.devices:
            device = get_device(dev_name)
            images = [to_tensor(I, device) for I in hazy]
            for method in METHODS:
                cfg = load_config(overrides={"refine": method, "device": dev_name})
                repeats = 1 if method == "soft_matting" else args.repeats
                seconds = time_method(images, cfg, device, repeats)
                rows.append({"subset": subset, "device": dev_name, "refine": method,
                             "images": len(images), "median_seconds": seconds})
                print(f"[{subset}] {dev_name:4s} {method:13s} {seconds * 1000:9.1f} ms", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
