"""Atmospheric light estimation."""
import math

import torch


def estimate_A(I, dark, top_fraction=0.001, method="brightest"):
    """Estimate the global atmospheric light A (RGB vector).

    The candidate set is the top `top_fraction` of pixels by dark-channel value.
    method="brightest": the candidate with the highest input intensity (R+G+B).
    method="mean_top":  the mean colour of all candidates (ablation variant).
    """
    flat_dark = dark.reshape(-1)
    n = max(1, math.ceil(top_fraction * flat_dark.numel()))
    idx = torch.topk(flat_dark, n).indices
    candidates = I.reshape(-1, 3)[idx]

    if method == "brightest":
        return candidates[candidates.sum(dim=1).argmax()]
    if method == "mean_top":
        return candidates.mean(dim=0)
    raise ValueError(f"unknown A method: {method}")
