"""Video benchmark on REVIDE: temporal variants V0-V3 across a smoothing sweep.

    python -m eval.bench_revide --root data/REVIDE --out results/phase3

For every sequence this evaluates the untouched hazy input (as a reference),
V0 once, and V1-V3 for each alpha = beta in video.smoothing, recording mean
per-frame PSNR/SSIM, the normalized flicker index, the ROI standard deviation
(with the ground-truth value as reference) and the dehazing throughput (FPS).
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

from dcp.io import load_config
from dcpvid.temporal import TemporalDehazer
from eval.datasets import load_frames, revide_sequences
from eval.metrics import psnr, ssim
from eval.temporal_metrics import flicker, ground_truth_motion, most_static_roi, roi_std

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "video.yaml"
METRICS = ["psnr", "ssim", "flicker_index", "roi_std", "roi_std_gt", "fps"]


def as_float(frames):
    return [f.astype(np.float32) / 255.0 for f in frames]


def runs(smoothing_values):
    """(variant, smoothing) pairs to evaluate; V0 has no smoothing coefficient."""
    return [("V0", None)] + [(v, s) for v in ("V1", "V2", "V3") for s in smoothing_values]


def dehaze_sequence(hazy, cfg, variant, smoothing):
    """Run one temporal variant over a sequence; returns (dehazed frames, FPS)."""
    dehazer = TemporalDehazer(cfg, variant, alpha=smoothing or 0.0, beta=smoothing or 0.0)
    frames, seconds = [], 0.0
    for frame in hazy:
        start = time.perf_counter()
        frames.append(dehazer.process(frame)["J"])
        seconds += time.perf_counter() - start
    return frames, len(frames) / seconds


class SequenceScorer:
    """Scores any frame sequence against one ground-truth sequence.

    Motion, the reference flicker and the ROI are computed once from the
    ground truth and shared by every run, so all runs are judged identically.
    """

    def __init__(self, gt, video_cfg):
        self.gt = gt
        self.motion = ground_truth_motion(gt, video_cfg["flow"], video_cfg["occlusion_threshold"])
        self.gt_flicker = flicker(gt, self.motion)
        self.roi = most_static_roi(gt, video_cfg["roi_grid"])

    def score(self, frames):
        return {
            "psnr": float(np.mean([psnr(f, g) for f, g in zip(frames, self.gt)])),
            "ssim": float(np.mean([ssim(f, g) for f, g in zip(frames, self.gt)])),
            "flicker_index": flicker(frames, self.motion) / self.gt_flicker,
            "roi_std": roi_std(frames, self.roi),
            "roi_std_gt": roi_std(self.gt, self.roi),
        }


def evaluate_sequence(name, hazy, gt, cfg):
    """One row per run (hazy input, V0, V1-V3 x smoothing) for one sequence."""
    scorer = SequenceScorer(gt, cfg["video"])
    rows = [{"sequence": name, "variant": "input", "smoothing": "", "frames": len(hazy),
             **scorer.score(hazy), "fps": float("nan")}]
    for variant, smoothing in runs(cfg["video"]["smoothing"]):
        frames, fps = dehaze_sequence(hazy, cfg, variant, smoothing)
        rows.append({"sequence": name, "variant": variant,
                     "smoothing": "" if smoothing is None else smoothing,
                     "frames": len(frames), **scorer.score(frames), "fps": fps})
    for r in rows:
        print(f"{name} {r['variant']} {r['smoothing'] or '-'}: " +
              " ".join(f"{k}={r[k]:.4f}" for k in METRICS), flush=True)
    return rows


def summarize(rows):
    """Mean of every metric over sequences, per (variant, smoothing)."""
    groups = {}
    for r in rows:
        groups.setdefault((r["variant"], r["smoothing"]), []).append(r)
    return [{"variant": v, "smoothing": s, "sequences": len(g),
             **{k: float(np.mean([r[k] for r in g])) for k in METRICS}}
            for (v, s), g in groups.items()]


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="REVIDE root containing Train/ and Test/")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--out", default="results/phase3")
    ap.add_argument("--sequences", nargs="+", help="evaluate only these sequence names")
    ap.add_argument("--max-frames", type=int, help="use at most N frames per sequence")
    args = ap.parse_args()

    cfg = load_config(args.config)
    video = cfg["video"]
    rows = []
    for name, hazy_paths, gt_paths in revide_sequences(args.root, video["split"]):
        if args.sequences and name not in args.sequences:
            continue
        hazy = as_float(load_frames(hazy_paths[:args.max_frames], video["max_width"]))
        gt = as_float(load_frames(gt_paths[:args.max_frames], video["max_width"]))
        rows += evaluate_sequence(name, hazy, gt, cfg)

    out = Path(args.out)
    write_csv(out / "revide_sequences.csv", rows)
    write_csv(out / "revide_summary.csv", summarize(rows))
    print(f"wrote {out / 'revide_sequences.csv'} and {out / 'revide_summary.csv'}")


if __name__ == "__main__":
    main()
