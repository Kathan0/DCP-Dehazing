"""Scene radiance recovery (Eq. 4)."""
import torch


def recover(I, A, t, t0=0.1):
    """J(x) = (I(x) - A) / max(t(x), t0) + A, clipped to [0, 1].

    t0 is a number, or a per-pixel H x W floor map (see dcp/sky.py).
    """
    floor = torch.as_tensor(t0, dtype=t.dtype, device=t.device)
    return ((I - A) / torch.maximum(t, floor)[..., None] + A).clamp(0.0, 1.0)
