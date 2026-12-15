"""
Tests for als.py.   Run from this folder:  pytest -v
"""
import os
import sys

import numpy as np
import pytest

from als import (ridge_solve, train_als, predict, mean_loss,
                 train_biased_als, predict_biased, mean_loss_biased)


def synthetic(seed=0, n_u=40, n_i=50, k=3, density=0.4, noise=0.1):
    """Low-rank ratings plus noise, split into train/test (same recipe as the Phase 2 tests)."""
    rng = np.random.default_rng(seed)
    P, Q = rng.normal(0, 0.8, (n_u, k)), rng.normal(0, 0.8, (n_i, k))
    U, I = np.meshgrid(np.arange(n_u), np.arange(n_i), indexing="ij")
    u, i = U.ravel(), I.ravel()
    r = 3.5 + (P[u] * Q[i]).sum(1) + rng.normal(0, noise, u.size)
    m = rng.random(u.size) < density
    tr = m & (rng.random(u.size) < 0.8)
    te = m & ~tr
    return (u[tr], i[tr], r[tr]), (u[te], i[te], r[te]), n_u, n_i


def test_ridge_scalar_hand_computation():
    # k = 1, q = (1, 2, 3), r = (2, 4, 5), reg = 0.1, n_u = 3:  p = 25 / (14 + 0.3)
    p = ridge_solve(np.array([[1.0], [2.0], [3.0]]), np.array([2.0, 4.0, 5.0]), 0.1)
    assert p.shape == (1,)
    assert np.isclose(p[0], 25 / 14.3)


def test_ridge_gradient_is_zero_and_beats_neighbours():
    rng = np.random.default_rng(1)
    F, y, reg = rng.normal(size=(6, 3)), rng.normal(3.5, 1.0, 6), 0.1
    p = ridge_solve(F, y, reg)
    J = lambda v: np.sum((y - F @ v) ** 2) + reg * len(y) * np.sum(v ** 2)
    h = 1e-6
    grad = np.array([(J(p + h * e) - J(p - h * e)) / (2 * h) for e in np.eye(3)])
    assert np.linalg.norm(grad) < 1e-6
    assert min(J(p + 1e-2 * rng.normal(size=3)) - J(p) for _ in range(500)) >= -1e-12


def test_ridge_works_with_fewer_ratings_than_factors():
    # one rating, k = 2: Q^T Q is singular (rank 1) but the penalty makes the solve unique
    p = ridge_solve(np.array([[1.0, 2.0]]), np.array([3.0]), 0.1)
    assert np.all(np.isfinite(p))
    # and it is the minimiser: gradient of ||y - F p||^2 + reg*n*||p||^2 vanishes
    F, y = np.array([[1.0, 2.0]]), np.array([3.0])
    grad = -2 * F.T @ (y - F @ p) + 2 * 0.1 * 1 * p
    assert np.allclose(grad, 0, atol=1e-12)


def test_reg_must_be_positive():
    F, y = np.ones((2, 2)), np.ones(2)
    with pytest.raises(ValueError):
        ridge_solve(F, y, 0.0)
    train, _, n_u, n_i = synthetic()
    with pytest.raises(ValueError):
        train_als(train, n_u, n_i, reg=0.0)


def test_loss_never_increases_across_sweeps():
    train, _, n_u, n_i = synthetic()
    _, _, _, hist = train_als(train, n_u, n_i, k=3, reg=0.05, sweeps=15)
    loss = np.array(hist["loss"])
    assert np.all(np.diff(loss) <= 1e-9)
    assert loss[-1] < loss[0]


def test_sweep_matches_naive_loop_reference():
    """One sweep checked against a deliberately naive implementation:
    per user, a Python list of that user's ratings; P first with Q fixed, then Q with the NEW P."""
    train, _, n_u, n_i = synthetic(n_u=8, n_i=9, density=0.6)
    users, items, ratings = train
    k, reg = 2, 0.2
    Q0 = 0.1 * np.random.default_rng(5).standard_normal((n_i, k))
    P, Q, mu, _ = train_als(train, n_u, n_i, k=k, reg=reg, sweeps=1, Q0=Q0)

    mu_ref = ratings.mean()
    P_ref, Q_ref = np.zeros((n_u, k)), np.zeros((n_i, k))
    for u in range(n_u):
        rows = [j for j in range(len(ratings)) if users[j] == u]
        if rows:
            A = sum(np.outer(Q0[items[j]], Q0[items[j]]) for j in rows) + reg * len(rows) * np.eye(k)
            b = sum((ratings[j] - mu_ref) * Q0[items[j]] for j in rows)
            P_ref[u] = np.linalg.solve(A, b)
    for i in range(n_i):
        rows = [j for j in range(len(ratings)) if items[j] == i]
        if rows:
            A = sum(np.outer(P_ref[users[j]], P_ref[users[j]]) for j in rows) + reg * len(rows) * np.eye(k)
            b = sum((ratings[j] - mu_ref) * P_ref[users[j]] for j in rows)
            Q_ref[i] = np.linalg.solve(A, b)
    assert np.isclose(mu, mu_ref)
    assert np.allclose(P, P_ref) and np.allclose(Q, Q_ref)


def test_recovers_low_rank_structure():
    train, test, n_u, n_i = synthetic()
    _, _, _, hist = train_als(train, n_u, n_i, k=3, reg=0.02, sweeps=30, test=test)
    baseline = np.sqrt(np.mean((test[2] - train[2].mean()) ** 2))
    assert hist["test_rmse"][-1] < 0.5 * baseline


def test_converges_to_a_stationary_point():
    """After many sweeps the gradient of the mean loss w.r.t. every p_u and q_i is ~0."""
    train, _, n_u, n_i = synthetic()
    users, items, ratings = train
    reg = 0.1
    P, Q, mu, _ = train_als(train, n_u, n_i, k=3, reg=reg, sweeps=80)
    e = ratings - predict(P, Q, mu, users, items)
    gP, gQ = np.zeros_like(P), np.zeros_like(Q)
    np.add.at(gP, users, -2 * e[:, None] * Q[items] + 2 * reg * P[users])
    np.add.at(gQ, items, -2 * e[:, None] * P[users] + 2 * reg * Q[items])
    assert np.abs(gP).max() < 1e-3 and np.abs(gQ).max() < 1e-3


def test_empty_user_and_empty_movie_stay_zero():
    train, _, n_u, n_i = synthetic(n_u=10, n_i=12, density=0.6)
    users, items, ratings = train
    keep = (users != 3) & (items != 4)                   # user 3 and movie 4 have no ratings
    train2 = (users[keep], items[keep], ratings[keep])
    P, Q, mu, _ = train_als(train2, n_u, n_i, k=3, reg=0.1, sweeps=5)
    assert np.all(P[3] == 0) and np.all(Q[4] == 0)
    assert np.isclose(predict(P, Q, mu, np.array([3]), np.array([4]))[0], mu)


def test_zero_initialisation_stays_frozen():
    """Q = 0 gives P = 0 (right-hand side Q^T r = 0), then Q = 0 again: the factors never leave 0."""
    train, _, n_u, n_i = synthetic()
    P, Q, _, _ = train_als(train, n_u, n_i, k=3, reg=0.1, sweeps=3, Q0=np.zeros((n_i, 3)))
    assert np.all(P == 0) and np.all(Q == 0)


def test_deterministic_given_seed_and_history_shape():
    train, test, n_u, n_i = synthetic()
    a = train_als(train, n_u, n_i, k=3, reg=0.1, sweeps=4, seed=7, test=test)
    b = train_als(train, n_u, n_i, k=3, reg=0.1, sweeps=4, seed=7, test=test)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    for key in ("loss", "train_rmse", "test_rmse", "time"):
        assert len(a[3][key]) == 4


def test_loss_agrees_with_phase2_sgd_definition():
    """ALS minimises exactly the objective that mf_sgd.mean_loss measures."""
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.append(os.path.join(here, "..", "Phase 2"))
    sys.path.append(os.path.join(here, "..", "phase2"))
    mf_sgd = pytest.importorskip("mf_sgd")
    train, _, n_u, n_i = synthetic()
    P, Q, mu, _ = train_als(train, n_u, n_i, k=3, reg=0.1, sweeps=3)
    assert np.isclose(mean_loss(P, Q, mu, train, 0.1), mf_sgd.mean_loss(P, Q, mu, train, 0.1))


# ------------------------------- biased ALS -------------------------------

def synthetic_biased(seed=0, n_u=40, n_i=50, k=3, density=0.4, noise=0.1):
    """Low-rank interaction PLUS user and movie offsets, so biases genuinely matter."""
    rng = np.random.default_rng(seed)
    P, Q = rng.normal(0, 0.6, (n_u, k)), rng.normal(0, 0.6, (n_i, k))
    bu, bi = rng.normal(0, 0.7, n_u), rng.normal(0, 0.7, n_i)
    U, I = np.meshgrid(np.arange(n_u), np.arange(n_i), indexing="ij")
    u, i = U.ravel(), I.ravel()
    r = 3.5 + bu[u] + bi[i] + (P[u] * Q[i]).sum(1) + rng.normal(0, noise, u.size)
    m = rng.random(u.size) < density
    tr = m & (rng.random(u.size) < 0.8)
    te = m & ~tr
    return (u[tr], i[tr], r[tr]), (u[te], i[te], r[te]), n_u, n_i


def test_ridge_vector_penalty_matches_hand_computation_and_gradient():
    # two coordinates with DIFFERENT penalties: (F^T F + n diag(pen)) x = F^T y
    rng = np.random.default_rng(3)
    F, y, pen = rng.normal(size=(5, 2)), rng.normal(3.0, 1.0, 5), np.array([0.3, 0.01])
    x = ridge_solve(F, y, pen)
    expected = np.linalg.solve(F.T @ F + 5 * np.diag(pen), F.T @ y)
    assert np.allclose(x, expected)
    J = lambda v: np.sum((y - F @ v) ** 2) + 5 * np.sum(pen * v ** 2)
    h = 1e-6
    grad = np.array([(J(x + h * e) - J(x - h * e)) / (2 * h) for e in np.eye(2)])
    assert np.linalg.norm(grad) < 1e-6


def test_ridge_vector_penalty_validation_and_scalar_equivalence():
    F, y = np.random.default_rng(0).normal(size=(4, 3)), np.arange(4.0)
    assert np.allclose(ridge_solve(F, y, 0.2), ridge_solve(F, y, np.full(3, 0.2)))
    with pytest.raises(ValueError):
        ridge_solve(F, y, np.array([0.1, -0.1, 0.1]))        # negative entry
    with pytest.raises(ValueError):
        ridge_solve(F, y, np.zeros(3))                        # nothing penalised
    with pytest.raises(ValueError):
        ridge_solve(F, y, np.array([0.1, 0.1]))               # wrong length


def test_bias_column_of_ones_is_solvable_with_zero_bias_penalty():
    # one rating, k = 2 factors + a bias with penalty 0: still a unique solution because
    # the penalised factor block makes the matrix positive definite on that block
    F = np.array([[1.0, 2.0, 1.0]])
    x = ridge_solve(F, np.array([3.0]), np.array([0.1, 0.1, 0.0]))
    assert np.all(np.isfinite(x))


def test_biased_loss_never_increases_across_sweeps():
    train, _, n_u, n_i = synthetic_biased()
    *_, hist = train_biased_als(train, n_u, n_i, k=3, reg=0.05, reg_b=0.02, sweeps=15)
    loss = np.array(hist["loss"])
    assert np.all(np.diff(loss) <= 1e-9) and loss[-1] < loss[0]


def test_biased_sweep_matches_naive_loop_reference():
    """One biased sweep against a naive implementation that builds the augmented
    vectors [q_i, 1] by hand: users first (item biases start at 0), then movies with the NEW values."""
    train, _, n_u, n_i = synthetic_biased(n_u=8, n_i=9, density=0.6)
    users, items, ratings = train
    k, reg, reg_b = 2, 0.2, 0.05
    Q0 = 0.1 * np.random.default_rng(5).standard_normal((n_i, k))
    P, Q, bu, bi, mu, _ = train_biased_als(train, n_u, n_i, k=k, reg=reg, reg_b=reg_b, sweeps=1, Q0=Q0)

    mu_ref, D = ratings.mean(), np.diag([reg] * k + [reg_b])
    P_ref, bu_ref = np.zeros((n_u, k)), np.zeros(n_u)
    Q_ref, bi_ref = np.zeros((n_i, k)), np.zeros(n_i)
    bi0 = np.zeros(n_i)
    for u in range(n_u):
        rows = [j for j in range(len(ratings)) if users[j] == u]
        if rows:
            X = [np.append(Q0[items[j]], 1.0) for j in rows]
            A = sum(np.outer(x, x) for x in X) + len(rows) * D
            b = sum(x * (ratings[j] - mu_ref - bi0[items[j]]) for x, j in zip(X, rows))
            sol = np.linalg.solve(A, b)
            P_ref[u], bu_ref[u] = sol[:k], sol[k]
    for i in range(n_i):
        rows = [j for j in range(len(ratings)) if items[j] == i]
        if rows:
            X = [np.append(P_ref[users[j]], 1.0) for j in rows]
            A = sum(np.outer(x, x) for x in X) + len(rows) * D
            b = sum(x * (ratings[j] - mu_ref - bu_ref[users[j]]) for x, j in zip(X, rows))
            sol = np.linalg.solve(A, b)
            Q_ref[i], bi_ref[i] = sol[:k], sol[k]
    assert np.allclose(P, P_ref) and np.allclose(Q, Q_ref)
    assert np.allclose(bu, bu_ref) and np.allclose(bi, bi_ref)


def test_biased_beats_plain_when_data_has_offsets():
    train, test, n_u, n_i = synthetic_biased()
    *_, h_plain = train_als(train, n_u, n_i, k=3, reg=0.05, sweeps=30, test=test)
    *_, h_bias = train_biased_als(train, n_u, n_i, k=3, reg=0.05, sweeps=30, test=test)
    baseline = np.sqrt(np.mean((test[2] - train[2].mean()) ** 2))
    assert h_bias["test_rmse"][-1] < h_plain["test_rmse"][-1]
    assert h_bias["test_rmse"][-1] < 0.4 * baseline


def test_biased_converges_to_a_stationary_point_including_biases():
    train, _, n_u, n_i = synthetic_biased()
    users, items, ratings = train
    reg, reg_b = 0.1, 0.05
    P, Q, bu, bi, mu, _ = train_biased_als(train, n_u, n_i, k=3, reg=reg, reg_b=reg_b, sweeps=100)
    e = ratings - predict_biased(P, Q, bu, bi, mu, users, items)
    gP, gQ, gbu, gbi = np.zeros_like(P), np.zeros_like(Q), np.zeros_like(bu), np.zeros_like(bi)
    np.add.at(gP, users, -2 * e[:, None] * Q[items] + 2 * reg * P[users])
    np.add.at(gQ, items, -2 * e[:, None] * P[users] + 2 * reg * Q[items])
    np.add.at(gbu, users, -2 * e + 2 * reg_b * bu[users])
    np.add.at(gbi, items, -2 * e + 2 * reg_b * bi[items])
    assert max(np.abs(g).max() for g in (gP, gQ, gbu, gbi)) < 1e-3


def test_huge_bias_penalty_reduces_to_plain_als():
    train, _, n_u, n_i = synthetic_biased()
    P1, Q1, mu1, _ = train_als(train, n_u, n_i, k=3, reg=0.1, sweeps=6, seed=2)
    P2, Q2, bu, bi, mu2, _ = train_biased_als(train, n_u, n_i, k=3, reg=0.1, reg_b=1e12,
                                              sweeps=6, seed=2)
    assert np.allclose(bu, 0, atol=1e-9) and np.allclose(bi, 0, atol=1e-9)
    assert np.allclose(P1, P2, atol=1e-6) and np.allclose(Q1, Q2, atol=1e-6)


def test_biased_empty_user_and_movie_stay_zero():
    train, _, n_u, n_i = synthetic_biased(n_u=10, n_i=12, density=0.6)
    users, items, ratings = train
    keep = (users != 3) & (items != 4)
    train2 = (users[keep], items[keep], ratings[keep])
    P, Q, bu, bi, mu, _ = train_biased_als(train2, n_u, n_i, k=3, reg=0.1, sweeps=5)
    assert np.all(P[3] == 0) and bu[3] == 0 and np.all(Q[4] == 0) and bi[4] == 0
    assert np.isclose(predict_biased(P, Q, bu, bi, mu, np.array([3]), np.array([4]))[0], mu)


def test_zero_init_freezes_factors_but_biases_escape():
    """Phase 2 finding, now for ALS: with Q = 0 the bias column of ones still gives a
    non-zero right-hand side, so the biases move while all factor vectors stay at 0."""
    train, _, n_u, n_i = synthetic_biased()
    P, Q, bu, bi, _, _ = train_biased_als(train, n_u, n_i, k=3, reg=0.1, sweeps=4,
                                          Q0=np.zeros((n_i, 3)))
    assert np.all(P == 0) and np.all(Q == 0)
    assert np.abs(bu).max() > 0.1 and np.abs(bi).max() > 0.1


def test_biased_parameter_validation_determinism_and_history():
    train, test, n_u, n_i = synthetic_biased()
    with pytest.raises(ValueError):
        train_biased_als(train, n_u, n_i, reg=0.0)
    with pytest.raises(ValueError):
        train_biased_als(train, n_u, n_i, reg=0.1, reg_b=-1.0)
    a = train_biased_als(train, n_u, n_i, k=3, reg=0.1, sweeps=4, seed=7, test=test)
    b = train_biased_als(train, n_u, n_i, k=3, reg=0.1, sweeps=4, seed=7, test=test)
    for x, y in zip(a[:5], b[:5]):
        assert np.array_equal(x, y)
    for key in ("loss", "train_rmse", "test_rmse", "time"):
        assert len(a[5][key]) == 4


def test_biased_loss_agrees_with_phase2_sgd_definition():
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.append(os.path.join(here, "..", "Phase 2"))
    sys.path.append(os.path.join(here, "..", "phase2"))
    mf_sgd = pytest.importorskip("mf_sgd")
    train, _, n_u, n_i = synthetic_biased()
    P, Q, bu, bi, mu, _ = train_biased_als(train, n_u, n_i, k=3, reg=0.1, reg_b=0.03, sweeps=3)
    assert np.isclose(mean_loss_biased(P, Q, bu, bi, mu, train, 0.1, 0.03),
                      mf_sgd.mean_loss_biased(P, Q, bu, bi, mu, train, 0.1, 0.03))
