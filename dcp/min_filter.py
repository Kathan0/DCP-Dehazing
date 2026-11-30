"""O(N) sliding-window minimum (van Herk / Gil-Werman), i.e. grayscale erosion."""
import torch
import torch.nn.functional as F


def _sliding_min_1d(a, k, dim):
    """Minimum over a centered window of odd width k along `dim`.

    The padded signal is split into blocks of length k. Inside each block a
    prefix-min g and a suffix-min h are computed; any window of length k spans
    at most two blocks, so min over [x, x+k-1] = min(h[x], g[x+k-1]).
    Out-of-image samples are +inf, so they never win the minimum.
    """
    r = k // 2
    a = a.movedim(dim, -1)
    n = a.shape[-1]
    extra = (-(n + 2 * r)) % k
    p = F.pad(a, (r, r + extra), value=float("inf"))

    blocks = p.reshape(*p.shape[:-1], -1, k)
    g = blocks.cummin(dim=-1).values.reshape(p.shape)
    h = blocks.flip(-1).cummin(dim=-1).values.flip(-1).reshape(p.shape)

    out = torch.minimum(h[..., :n], g[..., k - 1:k - 1 + n])
    return out.movedim(-1, dim)


def min_filter(img, size):
    """Minimum over a size x size window centered at each pixel of a 2-D tensor.

    A square-window minimum is separable, so it is applied along rows and then
    along columns.
    """
    if size % 2 != 1:
        raise ValueError("size must be odd")
    return _sliding_min_1d(_sliding_min_1d(img, size, dim=0), size, dim=1)
