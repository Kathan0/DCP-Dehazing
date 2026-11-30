"""Failure-case analysis: bright, colourless regions (sky, white walls) and one mitigation.

    python -m eval.sky_analysis --sots data/SOTS --revide data/REVIDE --out results/phase4

For every SOTS image and every REVIDE test frame this measures how much of the
image is bright and colourless (dcp/sky.py) and the PSNR of:

    baseline   default DCP (t0 = 0.1 everywhere)
    targeted   the mitigation: floor raised to F only inside the detected regions
    global     control: floor raised to F everywhere

for each floor F in --floors. PSNR is also split into pixels inside and outside
the detected regions, to show where any gain comes from. Comparing targeted with
global at the same F separates "fixing the failure regions" from "dehazing less
everywhere", which on its own already raises PSNR when DCP over-dehazes.
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import torch  # noqa: E402

from dcp.backend import get_device, to_numpy, to_tensor  # noqa: E402
from dcp.io import load_config  # noqa: E402
from dcp.pipeline import dehaze, dehaze_tensors  # noqa: E402
from dcp.recover import recover  # noqa: E402
from dcp.sky import bright_colourless_mask, transmission_floor  # noqa: E402
from eval.bench_revide import as_float  # noqa: E402
from eval.datasets import load_frames, load_pair, revide_sequences, sots_pairs  # noqa: E402
from eval.metrics import psnr  # noqa: E402


def masked_psnr(pred, gt, mask):
    """PSNR over the pixels where mask is True (NaN if there are none)."""
    if not mask.any():
        return float("nan")
    mse = float(np.mean((pred[mask] - gt[mask]) ** 2))
    return float(10 * np.log10(1.0 / max(mse, 1e-12)))


def floors(cfg, I, A, floor_values):
    """(setting, floor value, per-pixel floor map) for the baseline and both strategies.
    Only the transmission floor of Eq. 4 differs between settings."""
    out = [("baseline", cfg["t0"], cfg["t0"])]
    for value in floor_values:
        targeted = {**cfg, "sky_mitigation": {**cfg["sky_mitigation"], "enabled": True, "t0": value}}
        out.append(("targeted", value, transmission_floor(I, A, targeted)))
        out.append(("global", value, value))
    return out


def analyse(dataset, name, hazy, gt, cfg, floor_values):
    """Rows for one image, one per setting.

    Dark channel, A and the refined t are computed once; each setting only
    re-runs the recovery step with its own floor.
    """
    I = to_tensor(hazy, get_device(cfg["device"]))
    with torch.no_grad():
        stages = dehaze_tensors(I, cfg)
        A, t = stages["A"], stages["t_refined"]
        mask = to_numpy(bright_colourless_mask(I, A, cfg["sky_mitigation"]["threshold"])).astype(bool)
        rows = []
        for setting, value, floor in floors(cfg, I, A, floor_values):
            J = to_numpy(recover(I, A, t, floor))
            rows.append({"dataset": dataset, "image": name, "setting": setting, "floor": value,
                         "sky_fraction": float(mask.mean()), "psnr": float(psnr(J, gt)),
                         "psnr_sky": masked_psnr(J, gt, mask), "psnr_rest": masked_psnr(J, gt, ~mask)})
    return rows


def iterate_images(sots_root, revide_root, max_width):
    """Yield (dataset, name, hazy, gt) for SOTS indoor/outdoor and REVIDE test frames."""
    for subset in ("outdoor", "indoor"):
        for hazy_path, gt_path in sots_pairs(sots_root, subset):
            yield (f"SOTS {subset}", hazy_path.name, *load_pair(hazy_path, gt_path))
    for seq, hazy_paths, gt_paths in revide_sequences(revide_root, "Test"):
        hazy, gt = as_float(load_frames(hazy_paths, max_width)), as_float(load_frames(gt_paths, max_width))
        for path, h, g in zip(hazy_paths, hazy, gt):
            yield "REVIDE", f"{seq}/{path.name}", h, g


def load_image(dataset, name, sots_root, revide_root, max_width):
    """(hazy, gt) for one image named as in the CSV, e.g. ("REVIDE", "E006/00010.JPG")."""
    if dataset == "REVIDE":
        seq, frame = name.split("/")
        hazy_paths, gt_paths = next((h, g) for s, h, g in revide_sequences(revide_root, "Test") if s == seq)
        index = [p.name for p in hazy_paths].index(frame)
        hazy, gt = load_frames([hazy_paths[index], gt_paths[index]], max_width)
        return as_float([hazy])[0], as_float([gt])[0]
    subset = dataset.split()[1]
    hazy_path, gt_path = next((h, g) for h, g in sots_pairs(sots_root, subset) if h.name == name)
    return load_pair(hazy_path, gt_path)


def worst_cases(rows, per_dataset, min_fraction=0.3):
    """(dataset, name) of the lowest baseline PSNRs among images that are at least
    `min_fraction` bright and colourless, one per scene (SOTS id or REVIDE sequence)."""
    picks = []
    for dataset in ("SOTS outdoor", "SOTS indoor", "REVIDE"):
        candidates = sorted((r for r in rows if r["dataset"] == dataset and r["setting"] == "baseline"
                             and float(r["sky_fraction"]) >= min_fraction), key=lambda r: float(r["psnr"]))
        scenes = set()
        for r in candidates:
            scene = r["image"].split("/")[0].split("_")[0]
            if scene not in scenes:
                scenes.add(scene)
                picks.append((dataset, r["image"]))
            if len(scenes) == per_dataset:
                break
    return picks


def failure_examples(images, cfg, path):
    """One row per image: hazy | detected region | DCP | DCP + mitigation | ground truth."""
    floor = cfg["sky_mitigation"]["t0"]
    mitigated_cfg = {**cfg, "sky_mitigation": {**cfg["sky_mitigation"], "enabled": True}}
    titles = ["hazy input", "bright & colourless", "DCP", f"DCP + mitigation (t0={floor:g})", "ground truth"]
    fig, axes = plt.subplots(len(images), 5, figsize=(16, 2.9 * len(images)))
    for row, (label, hazy, gt) in zip(np.atleast_2d(axes), images):
        base = dehaze(hazy, cfg)
        device = get_device(cfg["device"])
        mask = to_numpy(bright_colourless_mask(to_tensor(hazy, device), to_tensor(base["A"], device),
                                               cfg["sky_mitigation"]["threshold"]))
        J_mit = dehaze(hazy, mitigated_cfg)["J"]
        panels = [hazy, mask, base["J"], J_mit, gt]
        notes = ["", f"{mask.mean():.0%} of image", f"{psnr(base['J'], gt):.1f} dB",
                 f"{psnr(J_mit, gt):.1f} dB", label]
        for ax, img, title, note in zip(row, panels, titles, notes):
            ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=1)
            ax.set_title(f"{title}\n{note}", fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sots", required=True)
    ap.add_argument("--revide", required=True)
    ap.add_argument("--out", default="results/phase4")
    ap.add_argument("--floors", nargs="+", type=float, default=[0.25, 0.4, 0.55, 0.7])
    ap.add_argument("--max-width", type=int, default=960, help="REVIDE frame width")
    ap.add_argument("--examples", type=int, default=2, help="worst cases shown per dataset")
    ap.add_argument("--examples-only", action="store_true",
                    help="only redraw the example panel from an existing sky_analysis.csv")
    args = ap.parse_args()

    cfg = load_config()
    out = Path(args.out)
    table = out / "sky_analysis.csv"
    if not args.examples_only:
        rows = []
        for dataset, name, hazy, gt in iterate_images(args.sots, args.revide, args.max_width):
            rows += analyse(dataset, name, hazy, gt, cfg, args.floors)
        out.mkdir(parents=True, exist_ok=True)
        with open(table, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {table} ({len(rows)} rows)")

    with open(table) as f:
        picks = worst_cases(list(csv.DictReader(f)), args.examples)
    images = [(f"{dataset}: {name}", *load_image(dataset, name, args.sots, args.revide, args.max_width))
              for dataset, name in picks]
    failure_examples(images, cfg, out / "figures" / "failure_examples.png")
    print(f"wrote {out / 'figures' / 'failure_examples.png'}")


if __name__ == "__main__":
    main()
