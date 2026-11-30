"""Bright, colourless regions (sky, white walls): DCP's known failure mode, and one mitigation.

DCP assumes that every patch of a haze-free image has a pixel that is dark in
some colour channel. Sky and white surfaces break this: all three channels are
bright, so the dark channel is high, DCP reads it as dense haze, sets t near
1 - omega, and the recovery (I - A) / max(t, t0) + A then amplifies noise and
darkens or discolours the region.

Detection. A pixel is "bright and colourless" when even its darkest channel,
relative to the airlight, is close to 1:

    min_c I^c(x) / A^c >= threshold

(high in every channel means both bright and unsaturated). The binary mask is
smoothed with a guided filter so the mitigation has no visible seams.

Mitigation. Inside the mask the transmission lower bound t0 of Eq. 4 is raised
to sky_t0, which limits how strongly those pixels are amplified; elsewhere the
usual t0 applies.
"""
import torch

from .guided_filter import guided_filter

SMOOTH_RADIUS = 15
SMOOTH_EPS = 1e-3


def bright_colourless_mask(I, A, threshold=0.8):
    """Binary H x W mask (float 0/1) of pixels with min_c I^c / A^c >= threshold."""
    return ((I / A.clamp_min(1e-6)).amin(dim=2) >= threshold).to(I.dtype)


def transmission_floor(I, A, cfg):
    """Per-pixel lower bound on t for Eq. 4: cfg["t0"] everywhere, raised to
    sky_mitigation.t0 inside bright, colourless regions when the mitigation is on."""
    sky = cfg.get("sky_mitigation", {})
    if not sky.get("enabled", False):
        return cfg["t0"]
    mask = bright_colourless_mask(I, A, sky["threshold"])
    gray = I.mean(dim=2)
    soft = guided_filter(gray, mask, SMOOTH_RADIUS, SMOOTH_EPS).clamp(0.0, 1.0)
    return cfg["t0"] + (sky["t0"] - cfg["t0"]) * soft


def sky_fraction(I, A, threshold=0.8):
    """Fraction of the image covered by bright, colourless pixels."""
    return float(bright_colourless_mask(I, A, threshold).mean())
