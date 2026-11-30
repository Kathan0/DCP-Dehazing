"""Temporal-consistency metrics for dehazed video.

Motion between consecutive frames is always estimated on the clean ground-truth
frames, so every method is judged against the same alignment.

Flicker index
    flicker(V) = mean over k of  mean_{x : M_k(x) = 1} |V_k(x) - W(V_{k-1})(x)|
    i.e. how much a video changes between frames after compensating for motion.
    The normalized flicker index divides by flicker(ground truth): 1.0 means
    as stable as the clean video, larger means extra flicker.

ROI variance (reported as a standard deviation, in 8-bit grey levels)
    How much the mean intensity inside a fixed region of interest changes over
    the sequence. The ROI is the cell of a grid whose ground-truth mean intensity
    changes least (the most static region); the ground-truth value is reported
    next to it as the reference, since it is close to zero by construction.
"""
import numpy as np

from dcpvid.flow import motion_to_previous, to_gray_u8, warp


def ground_truth_motion(gt_frames, method="dis", threshold=1.0):
    """(flow, mask) aligning frame k-1 to frame k, for k = 1..n-1."""
    grays = [to_gray_u8(f) for f in gt_frames]
    return [motion_to_previous(grays[k - 1], grays[k], method, threshold)
            for k in range(1, len(grays))]


def warped_difference(cur, prev, flow, mask):
    """Mean |cur - W(prev)| over pixels where mask is 1 (all colour channels)."""
    diff = np.abs(cur - warp(prev, flow))
    if diff.ndim == 3:
        diff = diff.mean(axis=2)
    return float((diff * mask).sum() / max(mask.sum(), 1.0))


def flicker(frames, motion):
    """Flicker of a sequence of float frames, using ground_truth_motion() output."""
    return float(np.mean([warped_difference(frames[k], frames[k - 1], *motion[k - 1])
                          for k in range(1, len(frames))]))


def most_static_roi(gt_frames, grid=8):
    """(row slice, col slice) of the grid cell whose mean intensity varies least."""
    h, w = gt_frames[0].shape[:2]
    rows = np.linspace(0, h, grid + 1).astype(int)
    cols = np.linspace(0, w, grid + 1).astype(int)
    cells = [(slice(rows[i], rows[i + 1]), slice(cols[j], cols[j + 1]))
             for i in range(grid) for j in range(grid)]
    return min(cells, key=lambda cell: roi_std(gt_frames, cell))


def roi_std(frames, roi):
    """Temporal std of the mean intensity inside roi = (row slice, col slice), in
    8-bit grey levels (frames are floats in [0, 1])."""
    return float(np.std([np.mean(f[roi]) for f in frames]) * 255.0)
