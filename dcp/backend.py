"""Device handling. All pipeline stages operate on torch tensors (used purely as a
GPU/CPU array library); NumPy arrays are used only at the I/O boundary.
"""
import numpy as np
import torch


def get_device(name="auto"):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def to_tensor(x, device, dtype=torch.float32):
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(np.ascontiguousarray(x), dtype=dtype, device=device)


def to_numpy(t):
    return t.detach().cpu().numpy()


def resize(x, size, mode):
    """Resize an H x W or H x W x C tensor to size=(h, w) ('area' or 'bilinear')."""
    chw = x.movedim(-1, 0) if x.dim() == 3 else x[None]
    kwargs = {"align_corners": False} if mode == "bilinear" else {}
    out = torch.nn.functional.interpolate(chw[None], size=size, mode=mode, **kwargs)[0]
    return out.movedim(0, -1) if x.dim() == 3 else out[0]
