"""Dataset loaders.

RESIDE SOTS is expected as
    <root>/{indoor,outdoor}/hazy/<id>_<...>.{png,jpg}
    <root>/{indoor,outdoor}/gt/<id>.{png,jpg}
where each hazy file is paired with the ground truth sharing its <id> prefix.

REVIDE is expected as
    <root>/{Train,Test}/{hazy,gt}/<sequence>/<frame>.JPG
with identically named hazy and ground-truth frames.
"""
from pathlib import Path

import cv2

from dcp.io import read_image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def _images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXTS)


def sots_pairs(root, subset):
    """List (hazy_path, gt_path) pairs for SOTS `subset` ('indoor' or 'outdoor')."""
    base = Path(root) / subset
    gts = {p.stem: p for p in _images(base / "gt")}
    pairs = []
    for hazy in _images(base / "hazy"):
        gt = gts.get(hazy.stem.split("_")[0])
        if gt is None:
            raise FileNotFoundError(f"no ground truth for {hazy}")
        pairs.append((hazy, gt))
    return pairs


def load_pair(hazy_path, gt_path):
    """Read a hazy/GT pair; if the GT is larger, center-crop it to the hazy size."""
    hazy, gt = read_image(hazy_path), read_image(gt_path)
    dh, dw = gt.shape[0] - hazy.shape[0], gt.shape[1] - hazy.shape[1]
    if dh or dw:
        if dh < 0 or dw < 0:
            raise ValueError(f"GT smaller than hazy image: {gt_path}")
        gt = gt[dh // 2:dh // 2 + hazy.shape[0], dw // 2:dw // 2 + hazy.shape[1]]
    return hazy, gt


def revide_sequences(root, split="Test"):
    """List (name, hazy_paths, gt_paths) for every REVIDE sequence in `split`."""
    base = Path(root) / split
    sequences = []
    for folder in sorted((base / "hazy").iterdir()):
        hazy = _images(folder)
        gt = [base / "gt" / folder.name / p.name for p in hazy]
        missing = [p for p in gt if not p.exists()]
        if missing:
            raise FileNotFoundError(f"no ground truth for {missing[0]}")
        sequences.append((folder.name, hazy, gt))
    return sequences


def load_frames(paths, max_width=None):
    """Read frames as uint8 RGB arrays, downscaled to at most `max_width` pixels wide.

    Frames are kept as uint8 so whole sequences fit in memory; convert a frame
    with `frame / 255.0` (float32) before dehazing it.
    """
    frames = []
    for path in paths:
        frame = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]
        if max_width and w > max_width:
            size = (max_width, round(h * max_width / w))
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        frames.append(frame)
    return frames
