"""Guided filter and its subsampled (fast) variant."""
from .backend import resize
from .box_filter import box_filter


def _coefficients(G, p, r, eps):
    """Per-window least-squares fit p ~ a G + b with an eps * a^2 penalty:
    a = cov(G, p) / (var(G) + eps),  b = mean(p) - a mean(G).
    """
    mean_G = box_filter(G, r)
    mean_p = box_filter(p, r)
    cov_Gp = box_filter(G * p, r) - mean_G * mean_p
    var_G = box_filter(G * G, r) - mean_G * mean_G
    a = cov_Gp / (var_G + eps)
    b = mean_p - a * mean_G
    return a, b


def guided_filter(G, p, r, eps):
    """Filter p with a grayscale guide G: q = mean(a) G + mean(b)."""
    a, b = _coefficients(G, p, r, eps)
    return box_filter(a, r) * G + box_filter(b, r)


def fast_guided_filter(G, p, r, eps, s):
    """Guided filter with a, b computed on a 1/s-subsampled image and
    bilinearly upsampled before being applied to the full-resolution guide.
    """
    H, W = G.shape
    small = (max(1, H // s), max(1, W // s))
    r_s = max(1, int(round(r / s)))
    a, b = _coefficients(resize(G, small, "area"), resize(p, small, "area"), r_s, eps)
    mean_a = resize(box_filter(a, r_s), (H, W), "bilinear")
    mean_b = resize(box_filter(b, r_s), (H, W), "bilinear")
    return mean_a * G + mean_b
