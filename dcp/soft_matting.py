"""Transmission refinement by soft matting.

The refined map t minimizes t^T L t + lambda (t - t~)^T (t - t~), i.e. it solves
the sparse system (L + lambda U) t = lambda t~, where L is the closed-form
matting Laplacian of the hazy image I. For 3x3 windows w_k (|w| = 9 pixels)
with colour mean mu_k and covariance Sigma_k:

    L_ij = sum_{k : (i, j) in w_k} ( delta_ij - (1/|w|) (1 + (I_i - mu_k)^T
               (Sigma_k + (eps/|w|) U_3)^{-1} (I_j - mu_k)) )
"""
import warnings

import torch

from .backend import resize

warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")

WINDOW = 9  # pixels in a 3x3 window, |w|


def matting_laplacian(I, eps=1e-7):
    """Sparse N x N matting Laplacian (coalesced COO) of an H x W x 3 image."""
    H, W, _ = I.shape
    N = H * W
    pixels = I.double().reshape(N, 3)
    index = torch.arange(N, device=I.device).reshape(H, W)

    # Flat pixel indices of every 3x3 window that lies fully inside the image.
    windows = torch.stack([index[dy:H - 2 + dy, dx:W - 2 + dx].reshape(-1)
                           for dy in range(3) for dx in range(3)], dim=1)   # (Nw, 9)

    # Per-window colour statistics.
    centered = pixels[windows]                                               # (Nw, 9, 3)
    centered = centered - centered.mean(dim=1, keepdim=True)                 # I_i - mu_k
    cov = centered.transpose(1, 2) @ centered / WINDOW                       # Sigma_k
    eye3 = torch.eye(3, dtype=cov.dtype, device=cov.device)
    inv_cov = torch.linalg.inv(cov + (eps / WINDOW) * eye3)

    # Contribution of window k to L_ij, for all 9 x 9 pixel pairs (i, j) in it.
    affinity = (1.0 + centered @ inv_cov @ centered.transpose(1, 2)) / WINDOW
    contrib = torch.eye(WINDOW, dtype=cov.dtype, device=cov.device) - affinity  # (Nw, 9, 9)

    # Scatter every window's 9 x 9 block into the N x N matrix; coalesce() sums
    # the contributions of overlapping windows.
    rows = windows[:, :, None].expand(-1, WINDOW, WINDOW).reshape(-1)
    cols = windows[:, None, :].expand(-1, WINDOW, WINDOW).reshape(-1)
    L = torch.sparse_coo_tensor(torch.stack([rows, cols]), contrib.reshape(-1), (N, N))
    return L.coalesce()


def _sparse_identity(n, dtype, device):
    diag = torch.arange(n, device=device)
    return torch.sparse_coo_tensor(torch.stack([diag, diag]),
                                   torch.ones(n, dtype=dtype, device=device), (n, n))


def _sparse_diagonal(A):
    """Diagonal of a coalesced sparse COO matrix, as a dense vector."""
    rows, cols = A.indices()
    on_diag = rows == cols
    diag = torch.zeros(A.shape[0], dtype=A.dtype, device=A.device)
    return diag.index_add_(0, rows[on_diag], A.values()[on_diag])


def conjugate_gradient(A, b, x0, M_inv, tol=1e-6, maxiter=2000):
    """Solve A x = b for symmetric positive-definite A (any matrix supporting @).

    M_inv is the elementwise inverse of a diagonal (Jacobi) preconditioner.
    Stops when the residual satisfies ||b - A x|| <= tol * ||b||.
    """
    def matvec(v):
        return (A @ v[:, None])[:, 0]

    x = x0.clone()
    residual = b - matvec(x)
    z = M_inv * residual               # preconditioned residual
    direction = z.clone()
    rz = residual @ z
    stop = tol * b.norm()

    for _ in range(maxiter):
        if residual.norm() <= stop:
            break
        A_dir = matvec(direction)
        step = rz / (direction @ A_dir)
        x += step * direction
        residual -= step * A_dir
        z = M_inv * residual
        rz_new = residual @ z
        direction = z + (rz_new / rz) * direction
        rz = rz_new
    return x


def soft_matting(I, t_raw, lam=1e-4, eps=1e-7, tol=1e-6, maxiter=2000, scale=1.0):
    """Refine t~ by solving (L + lambda U) t = lambda t~ with Jacobi-preconditioned CG.

    scale < 1 solves on a downscaled copy and upsamples the result.
    """
    H, W = t_raw.shape
    if scale != 1.0:
        size = (max(3, int(H * scale)), max(3, int(W * scale)))
        I, t_raw = resize(I, size, "area"), resize(t_raw, size, "area")

    L = matting_laplacian(I, eps)
    A = (L + lam * _sparse_identity(L.shape[0], L.dtype, L.device)).coalesce()
    M_inv = 1.0 / _sparse_diagonal(A)

    t_init = t_raw.reshape(-1).double()
    t = conjugate_gradient(A.to_sparse_csr(), lam * t_init, t_init, M_inv, tol, maxiter)
    t = t.reshape(t_raw.shape).to(t_raw.dtype)

    if scale != 1.0:
        t = resize(t, (H, W), "bilinear")
    return t
