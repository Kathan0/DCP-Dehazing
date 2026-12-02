"""Which source of temporal flicker dominates frame-by-frame DCP? (Objective 4)

    python -m dcpvid.diagnose --root data/REVIDE --out results/phase3

The three candidate sources are
    (1) atmospheric-light jitter  - A^_k comes from a few extreme pixels;
    (2) transmission jitter       - t~ comes from a local minimum filter;
    (3) clipping jitter           - pixels flip between clipped and unclipped
                                    (t below t0, or J outside [0, 1]).

Each sequence is dehazed three times, removing one more source each time:
    baseline         V0                                   (1) + (2) + (3)
    fixed_A          V0 with A frozen at the sequence median of A^_k
    fixed_A_stable_T V3 (flow-warped EMA on T) with A frozen

Flicker is the normalized flicker index (1.0 = as stable as the clean video),
so flicker - 1 is the excess flicker added by dehazing. The share of the
baseline's excess removed by freezing A is attributed to (1), the further share
removed by stabilizing T to (2), and what is left is the residual. As direct
evidence for (3), the residual run also reports which fraction of its remaining
flicker comes from pixels whose clip state flips between frames.

Two further checks explain what stabilizing T cannot remove:

    gt_flow    the fixed_A_stable_T run repeated with motion estimated on the
               clean video, so poor flow on hazy frames cannot be the reason
               V3 fails to help.
    by haze    the fixed_A run's flicker split into transmission quartiles.
               With A frozen, Eq. 4 gives J_k - J_{k-1} ~ (I_k - I_{k-1}) / t,
               so changes already present in the input are amplified by 1/t.
               Each quartile reports the measured flicker and the flicker that
               this amplification alone predicts, both relative to the clean
               video (written to flicker_by_transmission.csv).
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from dcp.io import load_config
from eval.bench_revide import as_float
from eval.datasets import load_frames, revide_sequences
from eval.temporal_metrics import flicker, ground_truth_motion

from .flow import warp
from .temporal import TemporalDehazer

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "video.yaml"


def dehaze_all(hazy, cfg, variant, beta=0.0, fixed_A=None, motion=None):
    """Dehaze every frame. motion (one (flow, mask) per frame after the first)
    replaces V3's flow estimated on the hazy frames."""
    dehazer = TemporalDehazer(cfg, variant, alpha=0.0, beta=beta, fixed_A=fixed_A)
    return [dehazer.process(frame, None if motion is None or k == 0 else motion[k - 1])
            for k, frame in enumerate(hazy)]


def clip_state(frame, A, T, t0):
    """1.0 where recovery hits a limit: t below t0, or some channel of J outside [0, 1]."""
    J = (frame - A) / np.maximum(T, t0)[..., None] + A
    return ((T < t0) | (J < 0).any(axis=2) | (J > 1).any(axis=2)).astype(np.float32)


def clip_flip_share(hazy, outputs, motion, t0):
    """(fraction of reliable pixels whose clip state flips between frames,
        fraction of the remaining flicker that sits on those pixels)."""
    states = [clip_state(f, o["A"], o["T"], t0) for f, o in zip(hazy, outputs)]
    flipped_px = reliable_px = flicker_on_flips = flicker_total = 0.0
    for k in range(1, len(outputs)):
        flow, mask = motion[k - 1]
        flips = (np.abs(states[k] - warp(states[k - 1], flow)) > 0.5) * mask
        diff = np.abs(outputs[k]["J"] - warp(outputs[k - 1]["J"], flow)).mean(axis=2) * mask
        flipped_px += flips.sum()
        reliable_px += mask.sum()
        flicker_on_flips += (diff * flips).sum()
        flicker_total += diff.sum()
    return (float(flipped_px / max(reliable_px, 1.0)),
            float(flicker_on_flips / max(flicker_total, 1e-12)))


def frame_change(frames, k, flow):
    """Per-pixel |frame_k - W(frame_{k-1})|, averaged over colour channels."""
    return np.abs(frames[k] - warp(frames[k - 1], flow)).mean(axis=2)


def flicker_by_transmission(hazy, gt, outputs, motion, t0, bins=4, stride=4):
    """Flicker of `outputs` split into transmission quantile bins.

    Over every reliable pixel of every frame pair (every `stride`-th one, to
    save memory) it pools the transmission T_k and three frame-to-frame changes:
    of the dehazed video, of the clean video, and the change of the hazy input
    divided by max(T_k, t0), which is what 1/t amplification alone predicts.
    Returns one row per bin with the mean t and each change relative to the
    clean video's change in the same pixels.
    """
    t, dehazed, clean, hazy_change, predicted = [], [], [], [], []
    J = [o["J"] for o in outputs]
    for k in range(1, len(outputs)):
        flow, mask = motion[k - 1]
        keep = mask.ravel() > 0.5
        T = outputs[k]["T"].ravel()[keep][::stride]
        d_hazy = frame_change(hazy, k, flow).ravel()[keep][::stride]
        t.append(T)
        dehazed.append(frame_change(J, k, flow).ravel()[keep][::stride])
        clean.append(frame_change(gt, k, flow).ravel()[keep][::stride])
        hazy_change.append(d_hazy)
        predicted.append(d_hazy / np.maximum(T, t0))
    t, dehazed, clean, hazy_change, predicted = map(np.concatenate,
                                                    (t, dehazed, clean, hazy_change, predicted))

    edges = np.quantile(t, np.linspace(0.0, 1.0, bins + 1))
    which = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        sel = which == b
        reference = max(float(clean[sel].mean()), 1e-12)
        rows.append({"bin": b + 1, "t_low": float(edges[b]), "t_high": float(edges[b + 1]),
                     "mean_t": float(t[sel].mean()),
                     "input_vs_clean": float(hazy_change[sel].mean()) / reference,
                     "predicted_vs_clean": float(predicted[sel].mean()) / reference,
                     "dehazed_vs_clean": float(dehazed[sel].mean()) / reference})
    return rows


def diagnose_sequence(name, hazy, gt, cfg):
    """(diagnosis row, flicker-by-transmission rows) for one sequence."""
    video = cfg["video"]
    motion = ground_truth_motion(gt, video["flow"], video["occlusion_threshold"])
    gt_flicker = flicker(gt, motion)

    def normalized_flicker(outputs):
        return flicker([o["J"] for o in outputs], motion) / gt_flicker

    baseline = dehaze_all(hazy, cfg, "V0")
    A_hats = np.array([o["A_hat"] for o in baseline])
    A_median = np.median(A_hats, axis=0)
    fixed_A = dehaze_all(hazy, cfg, "V0", fixed_A=A_median)
    stable = dehaze_all(hazy, cfg, "V3", beta=video["diagnosis_smoothing"], fixed_A=A_median)
    stable_gt_flow = dehaze_all(hazy, cfg, "V3", beta=video["diagnosis_smoothing"],
                                fixed_A=A_median, motion=motion)

    f_base, f_fixed, f_stable, f_gt_flow = (normalized_flicker(r)
                                            for r in (baseline, fixed_A, stable, stable_gt_flow))
    excess = max(f_base - 1.0, 1e-12)
    flip_fraction, flicker_on_flips = clip_flip_share(hazy, stable, motion, cfg["t0"])
    row = {
        "sequence": name,
        "A_jitter": float(np.abs(np.diff(A_hats, axis=0)).mean()),
        "flicker_baseline": f_base,
        "flicker_fixed_A": f_fixed,
        "flicker_fixed_A_stable_T": f_stable,
        "flicker_fixed_A_stable_T_gt_flow": f_gt_flow,
        "share_A": (f_base - f_fixed) / excess,
        "share_T": (f_fixed - f_stable) / excess,
        "share_T_gt_flow": (f_fixed - f_gt_flow) / excess,
        "share_residual": (f_stable - 1.0) / excess,
        "clip_flip_fraction": flip_fraction,
        "residual_flicker_on_clip_flips": flicker_on_flips,
    }
    by_haze = [{"sequence": name, **r}
               for r in flicker_by_transmission(hazy, gt, fixed_A, motion, cfg["t0"])]
    return row, by_haze


def mean_rows(rows, key=None):
    """Mean of every numeric column, over all rows or per value of `key`."""
    groups = {None: rows} if key is None else {}
    if key is not None:
        for r in rows:
            groups.setdefault(r[key], []).append(r)
    return [{"sequence": "mean", **({key: k} if key else {}),
             **{c: float(np.mean([r[c] for r in group]))
                for c in group[0] if c not in ("sequence", key)}}
            for k, group in groups.items()]


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="REVIDE root containing Train/ and Test/")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--out", default="results/phase3")
    ap.add_argument("--max-frames", type=int, help="use at most N frames per sequence")
    args = ap.parse_args()

    cfg = load_config(args.config)
    video = cfg["video"]
    rows, by_haze = [], []
    for name, hazy_paths, gt_paths in revide_sequences(args.root, video["split"]):
        hazy = as_float(load_frames(hazy_paths[:args.max_frames], video["max_width"]))
        gt = as_float(load_frames(gt_paths[:args.max_frames], video["max_width"]))
        row, haze_rows = diagnose_sequence(name, hazy, gt, cfg)
        rows.append(row)
        by_haze += haze_rows
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else str(v)
                       for k, v in row.items()), flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "flicker_diagnosis.csv", rows + mean_rows(rows))
    write_csv(out / "flicker_by_transmission.csv", by_haze + mean_rows(by_haze, key="bin"))


if __name__ == "__main__":
    main()
