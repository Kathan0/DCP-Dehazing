import cv2
import numpy as np
import pytest
import torch

from dcp.atmosphere import estimate_A
from dcp.backend import to_numpy, to_tensor
from dcp.dark_channel import dark_channel
from dcp.io import load_config
from dcp.min_filter import min_filter
from dcp.pipeline import dehaze
from dcp.recover import recover
from dcp.synth import add_haze
from dcp.transmission import raw_transmission


@pytest.mark.parametrize("size", [1, 3, 7, 15, 31])
@pytest.mark.parametrize("shape", [(40, 57), (13, 9), (100, 100)])
def test_min_filter_matches_opencv_erosion(size, shape, device):
    img = np.random.default_rng(0).random(shape, dtype=np.float32)
    ref = cv2.erode(img, np.ones((size, size), np.uint8))
    np.testing.assert_array_equal(to_numpy(min_filter(to_tensor(img, device), size)), ref)


def test_recover_inverts_haze_where_t_above_t0(device):
    rng = np.random.default_rng(1)
    J = to_tensor(rng.random((30, 40, 3)), device)
    t = to_tensor(rng.uniform(0.15, 1.0, (30, 40)), device)
    A = to_tensor([0.9, 0.85, 0.95], device)
    J_rec = recover(add_haze(J, t, A), A, t, t0=0.1)
    np.testing.assert_allclose(to_numpy(J_rec), to_numpy(J), atol=1e-5)


def _synthetic_scene():
    """Hazy image with known A and t, built so that the dark channel prior holds.

    J: random colours, with one channel forced to 0 on a 5-pixel lattice, so every
       15x15 window contains a zero-channel pixel (dark channel of J is 0).
    t: 0 on the top 20 rows (pure airlight, so the haziest pixels equal A), then a
       smooth ramp from 0.3 to 0.9.
    Returns NumPy arrays (I, J, t, A) and the sky height.
    """
    rng = np.random.default_rng(2)
    H, W, sky = 120, 120, 20
    J = rng.uniform(0.1, 0.9, (H, W, 3)).astype(np.float32)
    ys, xs = np.meshgrid(np.arange(0, H, 5), np.arange(0, W, 5), indexing="ij")
    J[ys, xs, rng.integers(0, 3, ys.shape)] = 0.0

    t = np.zeros((H, W), np.float32)
    t[sky:] = np.linspace(0.3, 0.9, H - sky, dtype=np.float32)[:, None]
    A = np.array([0.95, 0.97, 0.99], np.float32)
    I = J * t[..., None] + A * (1 - t[..., None])
    return I, J, t, A, sky


def test_round_trip_recovers_A_and_transmission(device):
    I, _, t, A, sky = _synthetic_scene()
    I = to_tensor(I, device)
    patch = 15
    A_est = estimate_A(I, dark_channel(I, patch), top_fraction=0.001)
    np.testing.assert_allclose(to_numpy(A_est), A, atol=1e-6)

    # Compare away from the sky boundary, where t is smooth inside each patch.
    valid = np.s_[sky + patch:, :]
    t_est = to_numpy(raw_transmission(I, A_est, omega=1.0, patch=patch))
    assert np.abs(t_est[valid] - t[valid]).max() < 0.05

    # With omega < 1 the estimate is the omega = 1 estimate pulled toward 1.
    t_omega = to_numpy(raw_transmission(I, A_est, omega=0.95, patch=patch))
    np.testing.assert_allclose(t_omega, 1 - 0.95 * (1 - t_est), atol=1e-6)


@pytest.mark.parametrize("refine", ["none", "guided", "fast_guided", "soft_matting"])
def test_pipeline_exposes_intermediates(refine, device):
    I, J, t, A, sky = _synthetic_scene()
    out = dehaze(I, load_config(overrides={"refine": refine, "device": device.type}))
    assert set(out) == {"dark", "A", "t_raw", "t_refined", "J", "depth"}
    assert out["J"].shape == I.shape
    assert out["t_refined"].shape == I.shape[:2]
    # Dehazing should bring the image closer to the clean scene than the input.
    assert np.abs(out["J"] - J)[sky:].mean() < np.abs(I - J)[sky:].mean()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("refine", ["none", "guided", "fast_guided", "soft_matting"])
def test_gpu_matches_cpu(refine):
    I = _synthetic_scene()[0]
    cpu = dehaze(I, load_config(overrides={"refine": refine, "device": "cpu"}))
    gpu = dehaze(I, load_config(overrides={"refine": refine, "device": "cuda"}))
    for key in cpu:
        np.testing.assert_allclose(gpu[key], cpu[key], atol=1e-4, err_msg=key)
