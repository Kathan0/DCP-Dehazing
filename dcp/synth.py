"""Synthetic haze generator (Eq. 1), used for the round-trip correctness test."""


def add_haze(J, t, A):
    """I(x) = J(x) t(x) + A (1 - t(x))."""
    t = t[..., None]
    return J * t + A * (1.0 - t)
