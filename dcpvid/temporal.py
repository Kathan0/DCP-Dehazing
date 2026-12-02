"""Frame-by-frame DCP with temporal regularization (variants V0-V3).

    V0  per-frame DCP, no temporal handling
    V1  EMA on the atmospheric light A                      (Eq. 5)
    V2  V1 + EMA on the transmission T, no warping           (Eq. 6, W = identity, M = 1)
    V3  V1 + flow-warped EMA on T with an occlusion mask     (Eq. 6)

    A_k = alpha A_{k-1} + (1 - alpha) A^_k                                     (5)
    T_k = M_k * (beta W(T_{k-1}) + (1 - beta) T^_k) + (1 - M_k) * T^_k         (6)

A^_k and T^_k are the per-frame estimates; T^_k is computed with the smoothed
A_k, then refined with the method named in cfg["refine"].
"""
import torch

from dcp.atmosphere import estimate_A
from dcp.backend import get_device, to_numpy, to_tensor
from dcp.dark_channel import dark_channel
from dcp.pipeline import refine_transmission
from dcp.recover import recover
from dcp.sky import transmission_floor
from dcp.transmission import raw_transmission

from .flow import motion_to_previous, to_gray_u8, warp

VARIANTS = ("V0", "V1", "V2", "V3")


class TemporalDehazer:
    """Dehazes a video one frame at a time, carrying A and T between frames.

    cfg is a full config (configs/default.yaml merged with configs/video.yaml).
    fixed_A, if given, replaces every A estimate (used by the flicker diagnosis).
    """

    def __init__(self, cfg, variant="V0", alpha=0.9, beta=0.9, fixed_A=None):
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant: {variant}")
        self.cfg = cfg
        self.variant = variant
        self.alpha = alpha
        self.beta = beta
        self.device = get_device(cfg.get("device", "auto"))
        self.fixed_A = None if fixed_A is None else to_tensor(fixed_A, self.device)

        self.prev_A = None
        self.prev_T = None
        self.prev_gray = None

    def smooth_A(self, A_hat):
        """Eq. 5 for V1-V3; V0 uses the per-frame estimate as is."""
        if self.variant == "V0" or self.prev_A is None:
            return A_hat
        return self.alpha * self.prev_A + (1 - self.alpha) * A_hat

    def smooth_T(self, T_hat, gray, motion=None):
        """Eq. 6: V2 blends with the previous T; V3 warps it first and keeps the
        blend only where the motion is reliable. Returns (T, mask or None).

        motion, if given, is the (flow, mask) to use for V3 instead of estimating
        it from the hazy frames (the diagnosis passes motion from the clean video)."""
        if self.variant in ("V0", "V1") or self.prev_T is None:
            return T_hat, None

        if self.variant == "V2":
            return self.beta * self.prev_T + (1 - self.beta) * T_hat, None

        if motion is None:
            video = self.cfg["video"]
            motion = motion_to_previous(self.prev_gray, gray, video["flow"],
                                        video["occlusion_threshold"])
        flow, mask = motion
        prev_T = to_tensor(warp(to_numpy(self.prev_T), flow), self.device)
        mask = to_tensor(mask, self.device)
        blended = self.beta * prev_T + (1 - self.beta) * T_hat
        return mask * blended + (1 - mask) * T_hat, mask

    def process(self, frame, motion=None):
        """Dehaze one float RGB frame in [0, 1].

        motion: optional (flow, mask) from this frame to the previous one, used by
        V3 instead of flow estimated on the hazy frames.

        Returns a dict of NumPy arrays: J (dehazed frame), A_hat (per-frame
        estimate), A (value used), T (transmission used) and mask (V3 only).
        """
        cfg = self.cfg
        I = to_tensor(frame, self.device)
        gray = to_gray_u8(frame) if self.variant == "V3" and motion is None else None

        with torch.no_grad():
            A_hat = estimate_A(I, dark_channel(I, cfg["patch"]), cfg["top_fraction"], cfg["A_method"])
            A = self.fixed_A if self.fixed_A is not None else self.smooth_A(A_hat)
            t_raw = raw_transmission(I, A, cfg["omega"], cfg["patch"])
            T_hat = refine_transmission(I, t_raw, cfg).clamp(0.0, 1.0)
            T, mask = self.smooth_T(T_hat, gray, motion)
            J = recover(I, A, T, transmission_floor(I, A, cfg))

        self.prev_A, self.prev_T, self.prev_gray = A, T, gray
        out = {"J": J, "A_hat": A_hat, "A": A, "T": T}
        if mask is not None:
            out["mask"] = mask
        return {k: to_numpy(v) for k, v in out.items()}
