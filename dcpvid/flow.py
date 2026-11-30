"""Optical flow, warping and the forward-backward occlusion mask (OpenCV, CPU).

Flow convention: flow = compute_flow(src, dst) means src(x) ~ dst(x + flow(x)),
i.e. flow[y, x] = (dx, dy) points from a pixel of `src` to where it is in `dst`.
"""
import cv2
import numpy as np

_DIS = None


def to_gray_u8(frame):
    """uint8 grayscale copy of an RGB frame (uint8, or float in [0, 1])."""
    if frame.dtype != np.uint8:
        frame = (np.clip(frame, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)


def compute_flow(src_gray, dst_gray, method="dis"):
    """Dense flow from `src_gray` to `dst_gray` (H x W x 2, float32)."""
    if method == "dis":
        global _DIS
        if _DIS is None:
            _DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        return _DIS.calc(src_gray, dst_gray, None)
    if method == "farneback":
        return cv2.calcOpticalFlowFarneback(src_gray, dst_gray, None, pyr_scale=0.5, levels=4,
                                            winsize=21, iterations=3, poly_n=5, poly_sigma=1.1,
                                            flags=0)
    raise ValueError(f"unknown flow method: {method}")


def warp(image, flow):
    """Sample `image` at x + flow(x) (bilinear), i.e. bring it into flow's source frame."""
    h, w = flow.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(image, grid_x + flow[..., 0], grid_y + flow[..., 1],
                     interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def motion_to_previous(prev_gray, cur_gray, method="dis", threshold=1.0):
    """Flow from the current frame to the previous one, plus a reliability mask.

    Returns (flow, mask): warp(prev_image, flow) aligns the previous frame with the
    current one, and mask is 1.0 where that alignment is trusted. A pixel is
    trusted when following the flow to the previous frame and the reverse flow
    back lands within `threshold` pixels of where it started (forward-backward
    consistency); occluded or badly tracked pixels fail this check.
    """
    to_prev = compute_flow(cur_gray, prev_gray, method)
    to_cur = compute_flow(prev_gray, cur_gray, method)
    round_trip = to_prev + warp(to_cur, to_prev)
    mask = (np.linalg.norm(round_trip, axis=2) < threshold).astype(np.float32)
    return to_prev, mask
