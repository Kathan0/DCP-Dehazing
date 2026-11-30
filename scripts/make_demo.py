"""Demonstration material for the presentation (Deliverable 6).

    python scripts/make_demo.py --revide data/REVIDE --sots data/SOTS --out results/phase4/demo

Writes
    <sequence>_comparison.mp4    2 x 2 grid: hazy | V0, V1 | V3 (alpha = beta = 0.9)
    <sequence>_transmission.mp4  transmission maps of V0 | V3 (white = clear, black = dense haze)
    refinement_maps.png          one SOTS image: raw t and the three refined t, plus the result
"""
import argparse
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dcp.io import load_config, read_image  # noqa: E402
from dcp.pipeline import dehaze  # noqa: E402
from dcpvid.temporal import TemporalDehazer  # noqa: E402
from eval.bench_revide import as_float  # noqa: E402
from eval.datasets import load_frames, revide_sequences, sots_pairs  # noqa: E402

VIDEO_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "video.yaml"


def to_bgr_u8(image):
    """Float RGB or grayscale image in [0, 1] -> uint8 BGR, for OpenCV."""
    image = (np.clip(image, 0, 1) * 255 + 0.5).astype(np.uint8)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def labelled(tile, text, width):
    """Resize a BGR tile to `width` and write `text` on a dark band at the top.
    The height is rounded to an even number, which H.264 video requires."""
    height = 2 * round(tile.shape[0] * width / tile.shape[1] / 2)
    tile = cv2.resize(tile, (width, height), interpolation=cv2.INTER_AREA)
    cv2.rectangle(tile, (0, 0), (width, 30), (20, 20, 20), thickness=-1)
    cv2.putText(tile, text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def open_writer(path, size, fps):
    """H.264 if this OpenCV build supports it (plays everywhere), else MPEG-4."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)  # codec probing is noisy
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
    raise RuntimeError(f"could not open a video writer for {path}")


def sequence_videos(revide_root, sequence, out_dir, tile_width, fps):
    cfg = load_config(VIDEO_CONFIG)
    paths = {name: hazy for name, hazy, _ in revide_sequences(revide_root, cfg["video"]["split"])}
    frames = as_float(load_frames(paths[sequence], cfg["video"]["max_width"]))
    dehazers = {"V0": TemporalDehazer(cfg, "V0"),
                "V1": TemporalDehazer(cfg, "V1", alpha=0.9, beta=0.9),
                "V3": TemporalDehazer(cfg, "V3", alpha=0.9, beta=0.9)}

    comparison = transmission = None
    for frame in frames:
        out = {name: d.process(frame) for name, d in dehazers.items()}
        grid = np.vstack([
            np.hstack([labelled(to_bgr_u8(frame), "hazy input", tile_width),
                       labelled(to_bgr_u8(out["V0"]["J"]), "V0: per-frame DCP", tile_width)]),
            np.hstack([labelled(to_bgr_u8(out["V1"]["J"]), "V1: smoothed A", tile_width),
                       labelled(to_bgr_u8(out["V3"]["J"]), "V3: smoothed A + warped t", tile_width)]),
        ])
        t_maps = np.hstack([labelled(to_bgr_u8(out["V0"]["T"]), "transmission, V0", tile_width),
                            labelled(to_bgr_u8(out["V3"]["T"]), "transmission, V3", tile_width)])
        if comparison is None:
            comparison = open_writer(out_dir / f"{sequence}_comparison.mp4", grid.shape[1::-1], fps)
            transmission = open_writer(out_dir / f"{sequence}_transmission.mp4", t_maps.shape[1::-1], fps)
        comparison.write(grid)
        transmission.write(t_maps)
    comparison.release()
    transmission.release()


def refinement_maps(sots_root, image_name, out_path):
    """Raw and refined transmission maps for one SOTS outdoor image."""
    hazy_path = next(h for h, _ in sots_pairs(sots_root, "outdoor") if h.name == image_name)
    I = read_image(hazy_path)
    results = {m: dehaze(I, load_config(overrides={"refine": m}))
               for m in ("none", "soft_matting", "guided", "fast_guided")}
    panels = [("hazy input", I), ("raw t~ (no refinement)", results["none"]["t_raw"]),
              ("soft matting", results["soft_matting"]["t_refined"]),
              ("guided filter", results["guided"]["t_refined"]),
              ("fast guided filter", results["fast_guided"]["t_refined"]),
              ("dehazed (guided filter)", results["guided"]["J"])]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    for ax, (title, img) in zip(axes.ravel(), panels):
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=1)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle(f"Transmission maps (white = clear, black = dense haze): {image_name}", fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--revide", required=True)
    ap.add_argument("--sots", required=True)
    ap.add_argument("--out", default="results/phase4/demo")
    ap.add_argument("--sequence", default="E006", help="REVIDE test sequence for the videos")
    ap.add_argument("--sots-image", default="0002_0.8_0.08.jpg", help="SOTS outdoor image for the maps")
    ap.add_argument("--tile-width", type=int, default=640)
    ap.add_argument("--fps", type=float, default=8.0)
    args = ap.parse_args()

    out = Path(args.out)
    sequence_videos(args.revide, args.sequence, out, args.tile_width, args.fps)
    refinement_maps(args.sots, args.sots_image, out / "refinement_maps.png")
    print(f"wrote demo material to {out}")


if __name__ == "__main__":
    main()
