import numpy as np
import torch

from dcp.backend import to_numpy, to_tensor
from dcp.io import load_config
from dcp.recover import recover
from dcp.sky import bright_colourless_mask, sky_fraction, transmission_floor

A = torch.tensor([0.9, 0.9, 0.9])


def _image():
    """Top half: bright grey sky (close to A). Bottom half: saturated red ground."""
    I = torch.zeros(40, 40, 3)
    I[:20] = 0.85
    I[20:, :, 0] = 0.8
    return I


def test_mask_marks_bright_colourless_pixels_only():
    mask = to_numpy(bright_colourless_mask(_image(), A, threshold=0.8))
    assert mask[:20].all() and not mask[20:].any()
    assert sky_fraction(_image(), A, threshold=0.8) == 0.5


def test_floor_is_plain_t0_when_mitigation_is_off():
    cfg = load_config()
    assert transmission_floor(_image(), A, cfg) == cfg["t0"]


def test_floor_is_raised_inside_the_mask_only():
    cfg = load_config(overrides={"device": "cpu", "sky_mitigation": {"enabled": True, "t0": 0.5}})
    floor = to_numpy(transmission_floor(_image(), A, cfg))
    assert np.allclose(floor[:10], 0.5, atol=0.02)      # deep inside the sky
    assert np.allclose(floor[30:], cfg["t0"], atol=0.02)  # deep inside the ground


def test_recover_accepts_a_floor_map(device):
    I = to_tensor(np.full((4, 4, 3), 0.5), device)
    A_dev = to_tensor([0.9, 0.9, 0.9], device)
    t = to_tensor(np.full((4, 4), 0.05), device)
    floor = to_tensor(np.array([[0.1] * 4, [0.1] * 4, [0.5] * 4, [0.5] * 4]), device)
    J = to_numpy(recover(I, A_dev, t, floor))
    np.testing.assert_allclose(J[:2], 0.0, atol=1e-6)                     # (0.5-0.9)/0.1+0.9 < 0
    np.testing.assert_allclose(J[2:], (0.5 - 0.9) / 0.5 + 0.9, atol=1e-6)
