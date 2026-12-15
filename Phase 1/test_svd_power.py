"""
Tests for svd_power.py.   Run:  pytest -v
"""
import numpy as np
import pytest

from svd_power import power_iteration, svd_deflation, randomized_svd


def make_matrix(m, n, sing, seed=0):
    """Matrix with EXACTLY the prescribed singular values `sing`."""
    rng = np.random.default_rng(seed)
    r = len(sing)
    U, _ = np.linalg.qr(rng.standard_normal((m, r)))
    V, _ = np.linalg.qr(rng.standard_normal((n, r)))
    return (U * sing) @ V.T


def tail_fro(A, k):
    S = np.linalg.svd(A, compute_uv=False)
    return np.sqrt((S[k:] ** 2).sum())


def fro_err(A, U, S, Vt):
    return np.linalg.norm(A - (U * S) @ Vt, "fro")


# ---------------- power_iteration ----------------

def test_power_iteration_matches_numpy():
    A = make_matrix(60, 40, np.linspace(10, 1, 40))
    u, s, v, hist = power_iteration(A, rng=1)
    assert np.isclose(s, 10.0, rtol=1e-8)
    assert np.isclose(np.linalg.norm(u), 1) and np.isclose(np.linalg.norm(v), 1)
    assert np.allclose(A @ v, s * u, atol=1e-8)          # defining relation
    assert np.allclose(A.T @ u, s * v, atol=1e-6)        # and its transpose


def test_power_iteration_history_converges_to_sigma1():
    A = make_matrix(50, 50, np.array([5.0, 1.0] + [0.5] * 48))
    _, s, _, hist = power_iteration(A, rng=2)
    assert hist[0] < hist[-1] or np.isclose(hist[0], hist[-1])
    assert np.isclose(hist[-1], 5.0, rtol=1e-8)
    assert len(hist) < 100                               # ratio 0.2 -> fast


def test_power_iteration_slower_with_small_gap():
    fast = make_matrix(50, 50, np.array([10.0, 1.0] + [0.5] * 48))
    slow = make_matrix(50, 50, np.array([10.0, 9.0] + [0.5] * 48))
    n_fast = len(power_iteration(fast, rng=3)[3])
    n_slow = len(power_iteration(slow, rng=3)[3])
    assert n_slow > 5 * n_fast


def test_power_iteration_zero_matrix():
    u, s, v, hist = power_iteration(np.zeros((5, 4)), rng=0)
    assert s == 0.0 and np.all(u == 0)


def test_power_iteration_rejects_non_2d():
    with pytest.raises(ValueError):
        power_iteration(np.ones(5))


# ---------------- svd_deflation ----------------

def test_deflation_singular_values_match_numpy():
    A = make_matrix(80, 60, 2.0 ** -np.arange(60) * 100)
    U, S, Vt = svd_deflation(A, 6, rng=0)
    assert np.allclose(S, np.linalg.svd(A, compute_uv=False)[:6], rtol=1e-6)


def test_deflation_factor_shapes_and_orthonormality():
    A = make_matrix(80, 60, 1.0 / np.arange(1, 61))
    U, S, Vt = svd_deflation(A, 5, rng=0)
    assert U.shape == (80, 5) and S.shape == (5,) and Vt.shape == (5, 60)
    assert np.allclose(U.T @ U, np.eye(5), atol=1e-6)
    assert np.allclose(Vt @ Vt.T, np.eye(5), atol=1e-6)


def test_deflation_error_is_near_eckart_young_optimum():
    A = make_matrix(80, 60, 1.0 / np.arange(1, 61) ** 1.5)
    U, S, Vt = svd_deflation(A, 5, rng=0)
    assert fro_err(A, U, S, Vt) <= tail_fro(A, 5) * (1 + 1e-5)


def test_deflation_returns_iteration_counts():
    A = make_matrix(40, 30, 1.0 / np.arange(1, 31))
    out = svd_deflation(A, 3, rng=0, return_iters=True)
    assert len(out) == 4 and len(out[3]) == 3 and all(i >= 1 for i in out[3])


def test_deflation_rank_deficient():
    A = make_matrix(30, 20, np.array([4.0, 2.0]))         # exact rank 2
    U, S, Vt = svd_deflation(A, 2, rng=0)
    assert fro_err(A, U, S, Vt) < 1e-6


@pytest.mark.parametrize("k", [0, 41])
def test_deflation_invalid_k(k):
    with pytest.raises(ValueError):
        svd_deflation(np.ones((50, 40)), k)


# ---------------- randomized_svd ----------------

def test_randomized_shapes_and_orthonormality():
    A = make_matrix(120, 90, 1.0 / np.arange(1, 91))
    U, S, Vt = randomized_svd(A, 10, rng=0)
    assert U.shape == (120, 10) and S.shape == (10,) and Vt.shape == (10, 90)
    assert np.allclose(U.T @ U, np.eye(10), atol=1e-10)
    assert np.allclose(Vt @ Vt.T, np.eye(10), atol=1e-10)


def test_randomized_exact_on_low_rank():
    A = make_matrix(100, 80, np.array([9.0, 5.0, 3.0, 1.0]))   # rank 4 <= k
    U, S, Vt = randomized_svd(A, 4, p=5, q=0, rng=0)
    assert fro_err(A, U, S, Vt) < 1e-10


def test_randomized_near_optimal_with_power_iterations():
    A = make_matrix(150, 120, 1.0 / np.arange(1, 121))
    U, S, Vt = randomized_svd(A, 10, p=10, q=2, rng=0)
    assert fro_err(A, U, S, Vt) <= 1.05 * tail_fro(A, 10)
    assert np.allclose(S, np.linalg.svd(A, compute_uv=False)[:10], rtol=1e-3)


def test_power_iterations_help_on_slow_decay():
    """Flat-ish spectrum: q = 0 is poor, q = 3 is much better."""
    A = make_matrix(200, 150, 1.0 / np.arange(1, 151) ** 0.3)
    e0 = fro_err(A, *randomized_svd(A, 10, q=0, rng=0))
    e3 = fro_err(A, *randomized_svd(A, 10, q=3, rng=0))
    assert e3 < e0


def test_randomized_never_beats_eckart_young():
    A = make_matrix(100, 80, 1.0 / np.arange(1, 81))
    for q in (0, 1, 2):
        err = fro_err(A, *randomized_svd(A, 8, q=q, rng=q))
        assert err >= tail_fro(A, 8) - 1e-12


def test_randomized_reproducible_with_seed():
    A = make_matrix(60, 50, 1.0 / np.arange(1, 51))
    S1 = randomized_svd(A, 5, rng=7)[1]
    S2 = randomized_svd(A, 5, rng=7)[1]
    assert np.array_equal(S1, S2)


def test_randomized_oversampling_capped_at_min_dim():
    A = make_matrix(20, 12, np.linspace(5, 1, 12))
    U, S, Vt = randomized_svd(A, 12, p=50, rng=0)             # l capped at 12
    assert np.allclose(S, np.linalg.svd(A, compute_uv=False), rtol=1e-8)


@pytest.mark.parametrize("k", [0, 13])
def test_randomized_invalid_k(k):
    with pytest.raises(ValueError):
        randomized_svd(np.ones((20, 12)), k)
