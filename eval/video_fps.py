"""Throughput (frames per second) of the temporal variants, measured cleanly.

The FPS column of bench_revide is measured while metrics are computed between
frames; here frames are pre-loaded, each variant is warmed up, and only the
dehazing itself is timed. Run on AC power (see eval/timing.py).

    python -m eval.video_fps --root data/REVIDE --out results/phase3/video_fps.csv
"""
import argparse
import csv
import time
from pathlib import Path

from dcp.io import load_config
from dcpvid.temporal import VARIANTS, TemporalDehazer
from eval.bench_revide import DEFAULT_CONFIG, as_float
from eval.datasets import load_frames, revide_sequences


def measure_fps(frames, cfg, variant, smoothing=0.9, warmup=3):
    """Frames per second for one variant over `frames` (after `warmup` frames)."""
    dehazer = TemporalDehazer(cfg, variant, alpha=smoothing, beta=smoothing)
    for frame in frames[:warmup]:
        dehazer.process(frame)
    start = time.perf_counter()
    for frame in frames[warmup:]:
        dehazer.process(frame)  # returns NumPy arrays, so the GPU work has finished
    return (len(frames) - warmup) / (time.perf_counter() - start)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--sequence", default="E006", help="REVIDE test sequence to time on")
    ap.add_argument("--devices", nargs="+", default=["cuda", "cpu"])
    ap.add_argument("--out", default="results/phase3/video_fps.csv")
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = {name: hazy for name, hazy, _ in revide_sequences(args.root, cfg["video"]["split"])}
    frames = as_float(load_frames(paths[args.sequence], cfg["video"]["max_width"]))

    rows = []
    for device in args.devices:
        device_cfg = {**cfg, "device": device}
        for variant in VARIANTS:
            fps = measure_fps(frames, device_cfg, variant)
            rows.append({"sequence": args.sequence, "frame_size": "x".join(map(str, frames[0].shape[1::-1])),
                         "device": device, "variant": variant, "fps": fps})
            print(f"{device:4s} {variant}: {fps:6.1f} FPS", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
