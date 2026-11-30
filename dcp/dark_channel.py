"""Dark channel (Eq. 2)."""
from .min_filter import min_filter


def dark_channel(I, patch=15):
    """I_dark(x) = min_{y in Omega(x)} min_c I^c(y) for an H x W x 3 image."""
    return min_filter(I.amin(dim=2), patch)
