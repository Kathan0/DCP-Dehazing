"""Box (mean) filter via integral images."""
import torch


def _bounds(n, r, device):
    i = torch.arange(n, device=device)
    return (i - r).clamp(0, n), (i + r + 1).clamp(0, n)


def box_filter(x, r):
    """Mean of x over a (2r+1) x (2r+1) window, normalized by the number of
    in-image pixels so borders are not darkened. Works on H x W (x C) tensors.
    """
    H, W = x.shape[:2]
    c = torch.zeros((H + 1, W + 1) + tuple(x.shape[2:]), dtype=torch.float64, device=x.device)
    c[1:, 1:] = x.double().cumsum(dim=0).cumsum(dim=1)

    y0, y1 = _bounds(H, r, x.device)
    x0, x1 = _bounds(W, r, x.device)
    s = c[y1][:, x1] - c[y0][:, x1] - c[y1][:, x0] + c[y0][:, x0]

    count = (y1 - y0)[:, None] * (x1 - x0)[None, :]
    count = count.reshape(tuple(count.shape) + (1,) * (x.dim() - 2))
    return (s / count).to(x.dtype)
