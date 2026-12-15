"""
Tests for mf_sgd.py.   Run:  pytest -v
"""
import numpy as np
import pytest

from mf_sgd import predict, mean_loss, train_mf, train_biased_mf, predict_biased


def synthetic(seed=0, n_u=40, n_i=50, k=3, density=0.4, noise=0.1):
    rng = np.random.default_rng(seed)
    P, Q = rng.normal(0, 0.8, (n_u, k)), rng.normal(0, 0.8, (n_i, k))
    U, I = np.meshgrid(np.arange(n_u), np.arange(n_i), indexing="ij")
    u, i = U.ravel(), I.ravel()
    r = 3.5 + (P[u] * Q[i]).sum(1) + rng.normal(0, noise, u.size)
    m = rng.random(u.size) < density
    mask_tr = m & (rng.random(u.size) < 0.8)
    mask_te = m & ~mask_tr
    return (u[mask_tr], i[mask_tr], r[mask_tr]), (u[mask_te], i[mask_te], r[mask_te]), n_u, n_i


def test_one_step_matches_hand_computation_and_uses_old_values():
    """The worked example: p=(1,0), q=(0.5,1), r=4, mu=0, no penalty.

    Convention: the code's lr already contains the factor 2 (lr = 2 * eta), so lr=0.01
    here is eta=0.005 in the un-absorbed form p - eta * (-2 e q).
    """
    train = (np.array([0]), np.array([0]), np.array([4.0]))
    P, Q, mu, _ = train_mf(train, 1, 1, k=2, lr=0.01, reg=0.0, epochs=1, mu=0.0,
                           P0=[[1.0, 0.0]], Q0=[[0.5, 1.0]])
    assert np.allclose(P, [[1.0175, 0.035]])             # p + lr * e * q,  e = 3.5
    assert np.allclose(Q, [[0.535, 1.0]])                # q + lr * e * p_OLD  (not p_new)


def test_one_step_with_penalty_matches_formulas():
    train = (np.array([0]), np.array([0]), np.array([0.0]))
    P, Q, _, _ = train_mf(train, 1, 1, k=2, lr=0.1, reg=0.5, epochs=1, mu=0.0,
                          P0=[[1.0, 1.0]], Q0=[[2.0, 0.0]])
    # here e = 0 - p.q = -2; check both update formulas, including the -reg*p and -reg*q terms
    p, q, e = np.array([1.0, 1.0]), np.array([2.0, 0.0]), -2.0
    assert np.allclose(P, [p + 0.1 * (e * q - 0.5 * p)])
    assert np.allclose(Q, [q + 0.1 * (e * p - 0.5 * q)])


def test_zero_initialisation_never_moves():
    """The saddle point: all-zero factors give zero gradient, so nothing ever changes."""
    train, test, n_u, n_i = synthetic()
    P, Q, mu, hist = train_mf(train, n_u, n_i, k=3, epochs=3, init_scale=0.0)
    assert np.all(P == 0) and np.all(Q == 0)
    assert np.allclose(hist["loss"], hist["loss"][0])


def test_training_is_deterministic_for_a_seed():
    train, test, n_u, n_i = synthetic()
    a = train_mf(train, n_u, n_i, k=3, epochs=3, seed=4)[0]
    b = train_mf(train, n_u, n_i, k=3, epochs=3, seed=4)[0]
    c = train_mf(train, n_u, n_i, k=3, epochs=3, seed=5)[0]
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_loss_decreases_over_training():
    train, test, n_u, n_i = synthetic()
    _, _, _, h = train_mf(train, n_u, n_i, k=3, lr=0.02, reg=0.02, epochs=25)
    assert h["loss"][-1] < 0.5 * h["loss"][0]
    assert h["train_rmse"][-1] < h["train_rmse"][0]


def test_beats_global_mean_on_held_out_data():
    train, test, n_u, n_i = synthetic()
    _, _, mu, h = train_mf(train, n_u, n_i, k=3, lr=0.02, reg=0.02, epochs=40, test=test)
    baseline = np.sqrt(np.mean((test[2] - train[2].mean()) ** 2))
    assert h["test_rmse"][-1] < 0.6 * baseline


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_huge_learning_rate_is_reported_not_hidden():
    train, test, n_u, n_i = synthetic()
    with pytest.raises(FloatingPointError):
        train_mf(train, n_u, n_i, k=3, lr=50.0, reg=0.0, epochs=5)


def test_history_lengths_and_shapes():
    train, test, n_u, n_i = synthetic()
    P, Q, mu, h = train_mf(train, n_u, n_i, k=4, epochs=3, test=test)
    assert P.shape == (n_u, 4) and Q.shape == (n_i, 4)
    assert len(h["loss"]) == len(h["train_rmse"]) == len(h["test_rmse"]) == 3
    assert np.isclose(mean_loss(P, Q, mu, train, 0.05), mean_loss(P, Q, mu, train, 0.05))
    assert predict(P, Q, mu, train[0][:5], train[1][:5]).shape == (5,)


# ---------------- biased model ----------------

def _bias_loss(p, q, b_u, b_i, r, mu, lam):
    e = r - mu - b_u - b_i - p @ q
    return e ** 2 + lam * (p @ p + q @ q + b_u ** 2 + b_i ** 2)


def test_bias_gradients_match_finite_differences():
    """The hand-derived  dl/db_u = -2e + 2 lam b_u  and  dl/db_i = -2e + 2 lam b_i."""
    rng = np.random.default_rng(3)
    for _ in range(100):
        k = int(rng.integers(1, 6))
        p, q = rng.normal(size=k), rng.normal(size=k)
        b_u, b_i = rng.normal(), rng.normal()
        r, mu, lam, h = float(rng.integers(1, 6)), 3.5, float(rng.uniform(0, 0.5)), 1e-6
        e = r - mu - b_u - b_i - p @ q
        num_u = (_bias_loss(p, q, b_u + h, b_i, r, mu, lam) - _bias_loss(p, q, b_u - h, b_i, r, mu, lam)) / (2 * h)
        num_i = (_bias_loss(p, q, b_u, b_i + h, r, mu, lam) - _bias_loss(p, q, b_u, b_i - h, r, mu, lam)) / (2 * h)
        assert np.isclose(num_u, -2 * e + 2 * lam * b_u, atol=1e-6)
        assert np.isclose(num_i, -2 * e + 2 * lam * b_i, atol=1e-6)


def test_biased_step_equals_old_minus_half_lr_times_gradient():
    """One SGD step with lr must equal  old - (lr/2) * (hand-derived gradient), for all four parameters."""
    p, q = np.array([1.0, 0.0]), np.array([0.5, 1.0])
    b_u, b_i, r, mu, lam, lr = 0.3, -0.2, 4.0, 3.5, 0.1, 0.04
    train = (np.array([0]), np.array([0]), np.array([r]))
    P, Q, bu, bi, _, _ = train_biased_mf(train, 1, 1, k=2, lr=lr, reg=lam, epochs=1, mu=mu,
                                         P0=[p], Q0=[q], bu0=[b_u], bi0=[b_i])
    e = r - mu - b_u - b_i - p @ q
    assert np.allclose(bu[0], b_u - lr / 2 * (-2 * e + 2 * lam * b_u))
    assert np.allclose(bi[0], b_i - lr / 2 * (-2 * e + 2 * lam * b_i))
    assert np.allclose(P[0], p - lr / 2 * (-2 * e * q + 2 * lam * p))
    assert np.allclose(Q[0], q - lr / 2 * (-2 * e * p + 2 * lam * q))      # uses the OLD p


def test_biases_escape_zero_initialisation_but_factors_do_not():
    train, test, n_u, n_i = synthetic()
    P, Q, bu, bi, mu, h = train_biased_mf(train, n_u, n_i, k=3, epochs=5, init_scale=0.0)
    assert np.all(P == 0) and np.all(Q == 0)           # factors stuck at the saddle point
    assert np.abs(bu).max() > 0 and np.abs(bi).max() > 0
    assert h["loss"][-1] < h["loss"][0]                 # but the biases still learn


def test_biased_model_beats_plain_when_data_has_biases():
    rng = np.random.default_rng(7)
    n_u, n_i = 60, 70
    bu_t, bi_t = rng.normal(0, 0.9, n_u), rng.normal(0, 0.9, n_i)
    U, I = np.meshgrid(np.arange(n_u), np.arange(n_i), indexing="ij")
    u, i = U.ravel(), I.ravel()
    r = 3.5 + bu_t[u] + bi_t[i] + rng.normal(0, 0.2, u.size)
    m = rng.random(u.size) < 0.25
    tr_mask = m & (rng.random(u.size) < 0.8); te_mask = m & ~tr_mask
    train = (u[tr_mask], i[tr_mask], r[tr_mask]); test = (u[te_mask], i[te_mask], r[te_mask])
    plain = train_mf(train, n_u, n_i, k=3, lr=0.02, reg=0.05, epochs=30, test=test)[3]["test_rmse"][-1]
    biased = train_biased_mf(train, n_u, n_i, k=3, lr=0.02, reg=0.05, epochs=30, test=test)[5]["test_rmse"][-1]
    assert biased < plain


def test_biased_history_shapes_and_predict():
    train, test, n_u, n_i = synthetic()
    P, Q, bu, bi, mu, h = train_biased_mf(train, n_u, n_i, k=4, epochs=3, test=test)
    assert bu.shape == (n_u,) and bi.shape == (n_i,)
    assert len(h["loss"]) == len(h["train_rmse"]) == len(h["test_rmse"]) == 3
    assert predict_biased(P, Q, bu, bi, mu, train[0][:5], train[1][:5]).shape == (5,)
