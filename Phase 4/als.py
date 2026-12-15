"""
Phase 4: matrix factorization trained by ALS (alternating least squares).

Model (ratings centred by the training mean mu), the same as Phase 2 without biases:

    r_hat(u, i) = mu + p_u . q_i

Objective (identical to the sum of the Phase 2 per-rating losses, because a user with
n_u ratings has ||p_u||^2 counted n_u times, a movie with m_i ratings has ||q_i||^2 counted m_i times):

    L(P, Q) = sum_{(u,i) in Omega} (r_ui - mu - p_u . q_i)^2
              + reg * ( sum_u n_u ||p_u||^2 + sum_i m_i ||q_i||^2 )

Fix Q: L splits into one independent ridge regression per user,

    J_u(p) = || r_u - Q_u p ||^2 + reg * n_u * ||p||^2,

where Q_u (n_u x k) stacks the q_i of the movies user u rated and r_u holds the
(centred) ratings. Setting the gradient to zero gives the normal equations

    ( Q_u^T Q_u + reg * n_u * I ) p_u = Q_u^T r_u .

The matrix on the left is symmetric positive definite for reg > 0, so the system
has exactly one solution. Fix P and the same formula gives every q_i.

One sweep = update all p_u with Q fixed, then all q_i with the NEW P. Each half-step
minimises L exactly over its block, so L never increases (tested).

Cost per sweep: O(|Omega| k^2 + (m + n) k^3), and every user (movie) is independent,
so each half-step is embarrassingly parallel.

A user or movie with no training ratings has no equation to solve: its vector is
left at 0, so the prediction falls back to mu.

Biased model (train_biased_als):

    r_hat(u, i) = mu + b_u + b_i + p_u . q_i

with the objective of mf_sgd.train_biased_mf (per-rating penalties, reg on the factors,
reg_b on the biases). Fix Q and the b_i: for each user the unknown is x_u = (p_u, b_u),
the design matrix is F_u = [Q_u | 1] (a column of ones appended) and the target is
y = r_u - mu - b_i. The penalty is a DIAGONAL matrix n_u * diag(reg, ..., reg, reg_b), so

    ( F_u^T F_u + n_u * diag(reg, ..., reg, reg_b) ) x_u = F_u^T y .

The same formula with the roles swapped gives (q_i, b_i). Every half-step is still an
exact block minimiser, so the loss still never increases.
"""
import time
import numpy as np


def ridge_solve(F, y, reg):
    """Solve  min_x ||y - F x||^2 + n * sum_j reg_j x_j^2  with n = len(y).

    F is n x k (the rows are the other side's factor vectors), y has length n.
    `reg` is either one number (same penalty on every coordinate: the plain case,
    must be > 0) or a vector of length k with one penalty per coordinate (all >= 0,
    at least one > 0; a zero is only safe on a coordinate whose column of F is not
    all zeros, e.g. a bias column of ones).
    Returns the exact minimiser  (F^T F + n diag(reg))^{-1} F^T y  via a linear solve
    (never an explicit inverse).
    """
    F, y = np.asarray(F, float), np.asarray(y, float)
    n, k = F.shape
    if n == 0:
        raise ValueError("no ratings: nothing to fit (callers skip empty users/movies)")
    if y.shape != (n,):
        raise ValueError(f"y must have shape ({n},), got {y.shape}")
    reg = np.asarray(reg, float)
    if reg.ndim == 0:
        if not reg > 0:
            raise ValueError(f"reg must be > 0 (else the system can be singular), got {float(reg)}")
        pen = np.full(k, float(reg))
    else:
        if reg.shape != (k,):
            raise ValueError(f"reg must be a number or have shape ({k},), got {reg.shape}")
        if np.any(reg < 0) or not np.any(reg > 0):
            raise ValueError(f"penalties must be >= 0 with at least one > 0, got {reg}")
        pen = reg
    return np.linalg.solve(F.T @ F + n * np.diag(pen), F.T @ y)


def _group_index(keys, n):
    """Positions of the ratings sorted by key, and indptr so that the ratings of
    key e sit at order[indptr[e]:indptr[e+1]]  (a CSR-style index)."""
    order = np.argsort(keys, kind="stable")
    counts = np.bincount(keys, minlength=n)
    indptr = np.concatenate(([0], np.cumsum(counts)))
    return order, indptr


def _update_side(other, other_ids, y, indptr, reg):
    """Solve one ridge regression per entity (all users, or all movies).

    other      (n_other x k) factors held fixed
    other_ids  for each rating, in order sorted by the entity being updated:
               the id on the OTHER side
    y          the centred ratings in that same order
    """
    n_ent, k = len(indptr) - 1, other.shape[1]
    out = np.zeros((n_ent, k))
    for e in range(n_ent):
        s, t = indptr[e], indptr[e + 1]
        if s == t:
            continue                       # no ratings: leave the vector at 0
        out[e] = ridge_solve(other[other_ids[s:t]], y[s:t], reg)
    return out


def predict(P, Q, mu, users, items):
    """mu + p_u . q_i for arrays of (user, item) pairs."""
    return mu + np.einsum("nk,nk->n", P[users], Q[items])


def mean_loss(P, Q, mu, triples, reg):
    """Mean per-rating loss (same definition as mf_sgd.mean_loss), i.e. L / |Omega|."""
    users, items, ratings = triples
    e = ratings - predict(P, Q, mu, users, items)
    pen = reg * (np.sum(P[users] ** 2, axis=1) + np.sum(Q[items] ** 2, axis=1))
    return float(np.mean(e ** 2 + pen))


def _rmse(P, Q, mu, triples, lo=1.0, hi=5.0):
    users, items, ratings = triples
    pred = np.clip(predict(P, Q, mu, users, items), lo, hi)
    return float(np.sqrt(np.mean((ratings - pred) ** 2)))


def train_als(train, n_users, n_items, k=20, reg=0.1, sweeps=10, init_scale=0.1,
              seed=0, test=None, mu=None, Q0=None, verbose=False):
    """Train by ALS. Returns (P, Q, mu, history)  (same shape as mf_sgd.train_mf).

    history has one entry per sweep: 'loss' (mean per-rating loss on train),
    'train_rmse', 'time' (seconds for that sweep) and 'test_rmse' if `test` is given.
    RMSE uses predictions clipped to [1, 5].

    Q starts random N(0, init_scale^2); P is solved first. Starting from Q = 0 would
    give P = 0 and then Q = 0 again, so the factors would stay frozen at zero.
    """
    if not reg > 0:
        raise ValueError(f"reg must be > 0, got {reg}")
    users, items, ratings = train
    mu = float(ratings.mean()) if mu is None else float(mu)
    y = ratings - mu
    rng = np.random.default_rng(seed)
    Q = init_scale * rng.standard_normal((n_items, k)) if Q0 is None else np.array(Q0, float)
    P = np.zeros((n_users, k))

    by_user, user_ptr = _group_index(users, n_users)
    by_item, item_ptr = _group_index(items, n_items)
    hist = {"loss": [], "train_rmse": [], "test_rmse": [], "time": []}

    for sweep in range(sweeps):
        t0 = time.perf_counter()
        P = _update_side(Q, items[by_user], y[by_user], user_ptr, reg)    # Q fixed
        Q = _update_side(P, users[by_item], y[by_item], item_ptr, reg)    # NEW P fixed
        hist["time"].append(time.perf_counter() - t0)
        hist["loss"].append(mean_loss(P, Q, mu, train, reg))
        hist["train_rmse"].append(_rmse(P, Q, mu, train))
        if test is not None:
            hist["test_rmse"].append(_rmse(P, Q, mu, test))
        if verbose:
            t = f"  test {hist['test_rmse'][-1]:.4f}" if test is not None else ""
            print(f"sweep {sweep + 1:>3}  loss {hist['loss'][-1]:.4f}  "
                  f"train {hist['train_rmse'][-1]:.4f}{t}  ({hist['time'][-1]:.2f}s)")
    return P, Q, mu, hist


# ------------------------------- biased ALS -------------------------------

def _update_side_biased(other, other_bias, other_ids, y, indptr, pen):
    """One ridge regression per entity for the unknown (factor vector, bias).

    other / other_bias   (n_other x k) factors and (n_other,) biases of the side held fixed
    other_ids, y         for each rating (sorted by the entity being updated): the id on the
                         other side and the rating centred by mu
    pen                  penalty vector (reg, ..., reg, reg_b) of length k + 1
    Returns (factors n_ent x k, biases n_ent).
    """
    n_ent, k = len(indptr) - 1, other.shape[1]
    fac, bias = np.zeros((n_ent, k)), np.zeros(n_ent)
    for e in range(n_ent):
        s, t = indptr[e], indptr[e + 1]
        if s == t:
            continue                       # no ratings: factor and bias stay 0
        ids = other_ids[s:t]
        F = np.hstack([other[ids], np.ones((t - s, 1))])     # [Q_u | 1]
        sol = ridge_solve(F, y[s:t] - other_bias[ids], pen)
        fac[e], bias[e] = sol[:k], sol[k]
    return fac, bias


def predict_biased(P, Q, bu, bi, mu, users, items):
    """mu + b_u + b_i + p_u . q_i for arrays of (user, item) pairs."""
    return mu + bu[users] + bi[items] + np.einsum("nk,nk->n", P[users], Q[items])


def mean_loss_biased(P, Q, bu, bi, mu, triples, reg, reg_b):
    """Mean per-rating loss (same definition as mf_sgd.mean_loss_biased)."""
    users, items, ratings = triples
    e = ratings - predict_biased(P, Q, bu, bi, mu, users, items)
    pen = (reg * (np.sum(P[users] ** 2, axis=1) + np.sum(Q[items] ** 2, axis=1))
           + reg_b * (bu[users] ** 2 + bi[items] ** 2))
    return float(np.mean(e ** 2 + pen))


def _rmse_biased(P, Q, bu, bi, mu, triples, lo=1.0, hi=5.0):
    users, items, ratings = triples
    pred = np.clip(predict_biased(P, Q, bu, bi, mu, users, items), lo, hi)
    return float(np.sqrt(np.mean((ratings - pred) ** 2)))


def train_biased_als(train, n_users, n_items, k=20, reg=0.1, reg_b=None, sweeps=10,
                     init_scale=0.1, seed=0, test=None, mu=None, Q0=None, verbose=False):
    """ALS for mu + b_u + b_i + p_u.q_i. Returns (P, Q, bu, bi, mu, history)
    (same shape as mf_sgd.train_biased_mf).

    reg_b (penalty on the biases) defaults to reg and may be 0. Q starts random
    N(0, init_scale^2) and the item biases at 0; users are solved first, then movies
    with the NEW user vectors and biases. history has 'loss', 'train_rmse', 'time' and
    'test_rmse' (if `test` is given), one entry per sweep.

    Starting from Q = 0 freezes the factors at 0 (as in the plain model) but the biases
    still move, because the bias column of ones does not depend on Q.
    """
    if not reg > 0:
        raise ValueError(f"reg must be > 0, got {reg}")
    reg_b = reg if reg_b is None else reg_b
    if reg_b < 0:
        raise ValueError(f"reg_b must be >= 0, got {reg_b}")
    users, items, ratings = train
    mu = float(ratings.mean()) if mu is None else float(mu)
    y = ratings - mu
    rng = np.random.default_rng(seed)
    Q = init_scale * rng.standard_normal((n_items, k)) if Q0 is None else np.array(Q0, float)
    bi = np.zeros(n_items)
    P, bu = np.zeros((n_users, k)), np.zeros(n_users)
    pen = np.append(np.full(k, float(reg)), float(reg_b))

    by_user, user_ptr = _group_index(users, n_users)
    by_item, item_ptr = _group_index(items, n_items)
    hist = {"loss": [], "train_rmse": [], "test_rmse": [], "time": []}

    for sweep in range(sweeps):
        t0 = time.perf_counter()
        P, bu = _update_side_biased(Q, bi, items[by_user], y[by_user], user_ptr, pen)   # (Q, b_i) fixed
        Q, bi = _update_side_biased(P, bu, users[by_item], y[by_item], item_ptr, pen)   # NEW (P, b_u) fixed
        hist["time"].append(time.perf_counter() - t0)
        hist["loss"].append(mean_loss_biased(P, Q, bu, bi, mu, train, reg, reg_b))
        hist["train_rmse"].append(_rmse_biased(P, Q, bu, bi, mu, train))
        if test is not None:
            hist["test_rmse"].append(_rmse_biased(P, Q, bu, bi, mu, test))
        if verbose:
            t = f"  test {hist['test_rmse'][-1]:.4f}" if test is not None else ""
            print(f"sweep {sweep + 1:>3}  loss {hist['loss'][-1]:.4f}  "
                  f"train {hist['train_rmse'][-1]:.4f}{t}  ({hist['time'][-1]:.2f}s)")
    return P, Q, bu, bi, mu, hist
