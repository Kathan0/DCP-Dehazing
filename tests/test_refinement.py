import cv2
import numpy as np
import pytest
import torch

from dcp.backend import to_numpy, to_tensor
from dcp.box_filter import box_filter
from dcp.guided_filter import fast_guided_filter, guided_filter
from dcp.soft_matting import conjugate_gradient, matting_laplacian, soft_matting


def _naive_box(x, r):
    H, W = x.shape
    out = np.empty_like(x)
    for i in range(H):
        for j in range(W):
            out[i, j] = x[max(0, i - r):i + r + 1, max(0, j - r):j + r + 1].mean()
    return out


@pytest.mark.parametrize("r", [0, 1, 4, 20])
def test_box_filter_matches_naive(r, device):
    x = np.random.default_rng(0).random((23, 31)).astype(np.float32)
    np.testing.assert_allclose(to_numpy(box_filter(to_tensor(x, device), r)), _naive_box(x, r), atol=1e-5)


def test_box_filter_multichannel(device):
    x = np.random.default_rng(1).random((15, 12, 3)).astype(np.float32)
    out = to_numpy(box_filter(to_tensor(x, device), 2))
    for c in range(3):
        np.testing.assert_allclose(out[..., c], _naive_box(x[..., c], 2), atol=1e-5)


@pytest.mark.parametrize("r,eps", [(4, 1e-3), (8, 1e-2)])
def test_guided_filter_matches_opencv_in_interior(r, eps, device):
    rng = np.random.default_rng(2)
    G = cv2.GaussianBlur(rng.random((80, 90)).astype(np.float32), (0, 0), 2)
    p = rng.random((80, 90)).astype(np.float32)
    ref = cv2.ximgproc.guidedFilter(G, p, r, eps)
    ours = to_numpy(guided_filter(to_tensor(G, device), to_tensor(p, device), r, eps))
    # Border handling differs (OpenCV reflects, we normalize), so compare at
    # least 2r pixels away from the border.
    m = 2 * r
    np.testing.assert_allclose(ours[m:-m, m:-m], ref[m:-m, m:-m], atol=1e-4)


def test_fast_guided_filter_with_s1_equals_guided_filter(device):
    rng = np.random.default_rng(3)
    G = to_tensor(rng.random((40, 50)), device)
    p = to_tensor(rng.random((40, 50)), device)
    np.testing.assert_allclose(to_numpy(fast_guided_filter(G, p, 5, 1e-3, s=1)),
                               to_numpy(guided_filter(G, p, 5, 1e-3)), atol=1e-6)


def test_matting_laplacian_properties(device):
    I = to_tensor(np.random.default_rng(4).random((12, 10, 3)), device, torch.float64)
    L = to_numpy(matting_laplacian(I).to_dense())
    np.testing.assert_allclose(L, L.T, atol=1e-8)
    np.testing.assert_allclose(L.sum(axis=1), 0.0, atol=1e-8)  # constants in null space
    assert np.linalg.eigvalsh(L).min() > -1e-6                 # positive semi-definite


def test_conjugate_gradient_solves_spd_system(device):
    rng = np.random.default_rng(6)
    B = rng.random((30, 30))
    A = to_tensor(B @ B.T + 30 * np.eye(30), device, torch.float64)
    b = to_tensor(rng.random(30), device, torch.float64)
    x = conjugate_gradient(A, b, torch.zeros_like(b), 1.0 / torch.diagonal(A), tol=1e-12)
    np.testing.assert_allclose(to_numpy(A @ x), to_numpy(b), atol=1e-9)


def test_soft_matting_keeps_constant_transmission(device):
    I = to_tensor(np.random.default_rng(5).random((20, 20, 3)), device)
    t = to_tensor(np.full((20, 20), 0.6), device)
    np.testing.assert_allclose(to_numpy(soft_matting(I, t)), 0.6, atol=1e-4)
