"""Single-image DCP pipeline exposing every intermediate output."""
import torch

from .atmosphere import estimate_A
from .backend import get_device, to_numpy, to_tensor
from .dark_channel import dark_channel
from .guided_filter import fast_guided_filter, guided_filter
from .recover import recover
from .sky import transmission_floor
from .soft_matting import soft_matting
from .transmission import raw_transmission

GRAY_WEIGHTS = (0.299, 0.587, 0.114)


def to_gray(I):
    return I @ torch.tensor(GRAY_WEIGHTS, dtype=I.dtype, device=I.device)


def refine_transmission(I, t_raw, cfg):
    method = cfg["refine"]
    if method == "none":
        return t_raw
    if method == "soft_matting":
        return soft_matting(I, t_raw, **cfg["soft_matting"])
    if method == "guided":
        return guided_filter(to_gray(I), t_raw, **cfg["guided"])
    if method == "fast_guided":
        return fast_guided_filter(to_gray(I), t_raw, **cfg["fast_guided"])
    raise ValueError(f"unknown refinement method: {method}")


def dehaze_tensors(I, cfg):
    """Pipeline on an H x W x 3 tensor; returns a dict of tensors on I's device."""
    dark = dark_channel(I, cfg["patch"])
    A = estimate_A(I, dark, cfg["top_fraction"], cfg["A_method"])
    t_raw = raw_transmission(I, A, cfg["omega"], cfg["patch"])
    t_refined = refine_transmission(I, t_raw, cfg).clamp(0.0, 1.0)
    J = recover(I, A, t_refined, transmission_floor(I, A, cfg))
    depth = -torch.log(t_refined.clamp_min(1e-3))
    return {"dark": dark, "A": A, "t_raw": t_raw, "t_refined": t_refined,
            "J": J, "depth": depth}


def dehaze(I, cfg):
    """Dehaze an H x W x 3 float RGB image in [0, 1] on cfg["device"].

    Returns a dict of NumPy arrays with keys dark, A, t_raw, t_refined, J, depth,
    where depth is the relative depth -ln t.
    """
    I = to_tensor(I, get_device(cfg.get("device", "auto")))
    with torch.no_grad():
        out = dehaze_tensors(I, cfg)
    return {k: to_numpy(v) for k, v in out.items()}
