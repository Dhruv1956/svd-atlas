"""
Phase 1: Image compression via truncated SVD.

Every function is checked by test_svd_compress.py against the Phase 0
theorems (Eckart-Young etc.).

Run from the project folder:   pytest -v
"""
import numpy as np


def truncated_svd(A, k):
    """Return the rank-k SVD factors of A as (Uk, Sk, Vtk).

    Shapes for A of shape (m, n):
        Uk  : (m, k)
        Sk  : (k,)     <- 1D array of the top-k singular values, NOT a matrix
        Vtk : (k, n)   <- this is V^T, rows are right singular vectors

    Raises ValueError unless 1 <= k <= min(m, n).

    Notes:
      - Economy SVD (full_matrices=False) returns U as (m, r) and Vt as
        (r, n) with r = min(m, n). Full SVD would build U as (m, m) and Vt as
        (n, n). For a 4000 x 3000 image that is a 4000 x 4000 matrix
        (128 MB in float64) when only 4000 x 3000 is ever needed.
      - np.linalg.svd returns the singular values sorted in descending order,
        so "the top k" is simply the first k entries.
    """
    A = np.asarray(A, dtype=float)
    if A.ndim != 2:
        raise ValueError(f"A must be 2D, got {A.ndim}D")
    m, n = A.shape
    if not (1 <= k <= min(m, n)):
        raise ValueError(f"k must satisfy 1 <= k <= {min(m, n)}, got {k}")

    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    return U[:, :k], S[:k], Vt[:k, :]       # Vt is sliced by ROWS


def reconstruct(Uk, Sk, Vtk, clip=(0, 255)):
    """Rebuild the matrix A_k = Uk @ diag(Sk) @ Vtk.

    If clip is a (lo, hi) tuple, clip the result into [lo, hi] (pixel range).
    If clip is None, return the raw reconstruction.

    Notes:
      - Uk has shape (m, k) and Sk has shape (k,). Broadcasting multiplies
        column j of Uk by Sk[j], which is exactly Uk @ diag(Sk) without ever
        building the k x k diagonal matrix. Cost O(mk) instead of O(mk^2).
      - Truncation can push values slightly outside [0, 255]; casting such
        values to uint8 without clipping wraps around (e.g. 257 -> 1).
    """
    Ak = (Uk * Sk) @ Vtk
    if clip is not None:
        lo, hi = clip
        Ak = np.clip(Ak, lo, hi)
    return Ak


def compress(A, k, clip=(0, 255)):
    """Rank-k approximation of A. Convenience wrapper: truncated_svd + reconstruct."""
    Uk, Sk, Vtk = truncated_svd(A, k)
    return reconstruct(Uk, Sk, Vtk, clip=clip)


def energy_retained(S, k):
    """Fraction of squared Frobenius norm kept by the top-k singular values.

        sum_{i<=k} sigma_i^2 / sum_i sigma_i^2

    S is the full 1D array of singular values (sorted descending).
    Returns 1.0 (within float error) when k == len(S).

    This equals 1 - ||A - A_k||_F^2 / ||A||_F^2, by Eckart-Young.
    """
    s2 = np.asarray(S, dtype=float) ** 2
    if not (1 <= k <= len(s2)):
        raise ValueError(f"k must satisfy 1 <= k <= {len(s2)}, got {k}")
    return float(s2[:k].sum() / s2.sum())


def choose_k(S, threshold):
    """Smallest k such that energy_retained(S, k) >= threshold.

    threshold is in (0, 1], e.g. 0.95.

    Notes:
      - cumsum gives the energy kept for every k at once, O(r) instead of
        calling energy_retained in a loop (O(r^2)).
      - The last cumulative value should be exactly 1 but can come out as
        0.9999999999999999, so a search for threshold == 1.0 would run off the
        end of the array. We pin it to 1.0.
    """
    if not (0 < threshold <= 1):
        raise ValueError(f"threshold must be in (0, 1], got {threshold}")
    s2 = np.asarray(S, dtype=float) ** 2
    cum = np.cumsum(s2) / s2.sum()
    cum[-1] = 1.0
    # first index i with cum[i] >= threshold  ->  k = i + 1
    return int(np.searchsorted(cum, threshold, side="left")) + 1


def storage_count(m, n, k):
    """Number of floats needed to store a rank-k factorization of an m x n matrix.

    Uk is m*k, Sk is k, Vtk is k*n   ->   k * (m + n + 1).
    """
    return k * (m + n + 1)


def break_even_k(m, n):
    """Largest integer k for which storage_count(m, n, k) < m * n.

    k (m + n + 1) < m n   <=>   k < m n / (m + n + 1).
    For integers, k < x with x = a/b is equivalent to k <= (a - 1) // b, which
    also handles the exact-equality case correctly (equality is NOT "<").
    Returns 0 when the factorization never saves space.
    """
    return (m * n - 1) // (m + n + 1)
