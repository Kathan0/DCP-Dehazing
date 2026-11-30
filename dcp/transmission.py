"""Raw transmission estimate (Eq. 3)."""
from .dark_channel import dark_channel


def raw_transmission(I, A, omega=0.95, patch=15):
    """t~(x) = 1 - omega * min_{y in Omega(x)} min_c I^c(y) / A^c."""
    return 1.0 - omega * dark_channel(I / A.clamp_min(1e-6), patch)
