"""
Tests for svd_compress.py. Each test maps to a Phase 0 result.
Run:  pytest -v
"""
import numpy as np
import pytest

from svd_compress import (
    truncated_svd, reconstruct, compress,
    energy_retained, choose_k, storage_count, break_even_k,
)

RNG = np.random.default_rng(0)
M, N = 40, 30
A = RNG.normal(size=(M, N))
S_FULL = np.linalg.svd(A, compute_uv=False)  # reference singular values


# ---------- shapes and basic structure ----------

def test_factor_shapes():
    k = 7
    Uk, Sk, Vtk = truncated_svd(A, k)
    assert Uk.shape == (M, k)
    assert Sk.shape == (k,)          # 1D, not a diagonal matrix
    assert Vtk.shape == (k, N)       # V transposed


def test_singular_values_match_reference_and_sorted():
    Uk, Sk, Vtk = truncated_svd(A, 10)
    assert np.allclose(Sk, S_FULL[:10])
    assert np.all(np.diff(Sk) <= 1e-12)


def test_columns_orthonormal():
    k = 9
    Uk, Sk, Vtk = truncated_svd(A, k)
    assert np.allclose(Uk.T @ Uk, np.eye(k), atol=1e-10)
    assert np.allclose(Vtk @ Vtk.T, np.eye(k), atol=1e-10)


@pytest.mark.parametrize("bad_k", [0, -1, min(M, N) + 1])
def test_invalid_k_raises(bad_k):
    with pytest.raises(ValueError):
        truncated_svd(A, bad_k)


# ---------- reconstruction ----------

def test_full_rank_reconstructs_A():
    k = min(M, N)
    Ak = compress(A, k, clip=None)
    assert np.allclose(Ak, A, atol=1e-10)


def test_rank_of_approximation_is_k():
    k = 5
    Ak = compress(A, k, clip=None)
    assert np.linalg.matrix_rank(Ak) == k


def test_clip_keeps_pixels_in_range():
    img = 1000.0 * RNG.normal(size=(20, 25))     # wildly out of [0, 255]
    out = compress(img, 3, clip=(0, 255))
    assert out.min() >= 0 and out.max() <= 255


def test_no_clip_returns_raw():
    img = 1000.0 * RNG.normal(size=(20, 25))
    raw = compress(img, 3, clip=None)
    assert raw.min() < 0 or raw.max() > 255


# ---------- Eckart-Young ----------

@pytest.mark.parametrize("k", [1, 5, 12, 29])
def test_frobenius_error_formula(k):
    """||A - A_k||_F = sqrt(sum_{i>k} sigma_i^2)"""
    Ak = compress(A, k, clip=None)
    expected = np.sqrt(np.sum(S_FULL[k:] ** 2))
    assert np.isclose(np.linalg.norm(A - Ak, "fro"), expected)


@pytest.mark.parametrize("k", [1, 5, 12, 29])
def test_spectral_error_formula(k):
    """||A - A_k||_2 = sigma_{k+1}"""
    Ak = compress(A, k, clip=None)
    assert np.isclose(np.linalg.norm(A - Ak, 2), S_FULL[k])


def test_optimality_against_other_rank_k_matrices():
    """No rank-k matrix beats A_k in Frobenius norm."""
    k = 6
    best = np.linalg.norm(A - compress(A, k, clip=None), "fro")
    rng = np.random.default_rng(1)
    # (a) random rank-k matrices
    for _ in range(20):
        B = rng.normal(size=(M, k)) @ rng.normal(size=(k, N))
        assert np.linalg.norm(A - B, "fro") >= best
    # (b) perturbed versions of the optimal factors (still rank k)
    Uk, Sk, Vtk = truncated_svd(A, k)
    for _ in range(20):
        B = (Uk + 0.05 * rng.normal(size=Uk.shape)) * Sk @ Vtk
        assert np.linalg.norm(A - B, "fro") >= best - 1e-12


def test_error_decreases_with_k():
    errs = [np.linalg.norm(A - compress(A, k, clip=None), "fro") for k in range(1, 31)]
    assert all(errs[i] >= errs[i + 1] - 1e-12 for i in range(len(errs) - 1))


# ---------- energy and choosing k ----------

def test_energy_bounds_and_monotone():
    e = [energy_retained(S_FULL, k) for k in range(1, len(S_FULL) + 1)]
    assert np.isclose(e[-1], 1.0)
    assert all(0 < x <= 1 + 1e-12 for x in e)
    assert all(e[i] <= e[i + 1] + 1e-12 for i in range(len(e) - 1))


def test_energy_matches_frobenius_norm_identity():
    """energy = 1 - ||A - A_k||_F^2 / ||A||_F^2"""
    k = 8
    Ak = compress(A, k, clip=None)
    lhs = energy_retained(S_FULL, k)
    rhs = 1 - np.linalg.norm(A - Ak, "fro") ** 2 / np.linalg.norm(A, "fro") ** 2
    assert np.isclose(lhs, rhs)


@pytest.mark.parametrize("thr", [0.5, 0.9, 0.95, 0.99])
def test_choose_k_is_smallest(thr):
    k = choose_k(S_FULL, thr)
    assert energy_retained(S_FULL, k) >= thr
    if k > 1:
        assert energy_retained(S_FULL, k - 1) < thr


def test_choose_k_threshold_one():
    assert choose_k(S_FULL, 1.0) <= len(S_FULL)


# ---------- storage ----------

def test_storage_count_formula():
    assert storage_count(512, 768, 10) == 10 * (512 + 768 + 1)


def test_break_even_boundary():
    m, n = 512, 768
    k = break_even_k(m, n)
    assert storage_count(m, n, k) < m * n
    assert storage_count(m, n, k + 1) >= m * n


def test_break_even_exact_boundary_case():
    # m*n = k*(m+n+1) exactly when m=n=3, k=... pick m=2,n=3: mn=6, m+n+1=6 -> k=1 gives 6, NOT < 6
    assert break_even_k(2, 3) == 0
