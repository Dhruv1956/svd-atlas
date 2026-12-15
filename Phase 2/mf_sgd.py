"""
Phase 2: matrix factorization trained by SGD, one rating at a time.

Model (ratings centred by the training mean mu):

    r_hat(u, i) = mu + p_u . q_i

Per-rating loss for an observed rating (u, i):

    l_ui = (r_ui - mu - p_u . q_i)^2 + reg * (||p_u||^2 + ||q_i||^2)

Gradients (derived by hand, checked against finite differences), e = r - mu - p.q:

    dl/dp = -2 e q + 2 reg p          dl/dq = -2 e p + 2 reg q

SGD step with the factor 2 absorbed into the learning rate lr:

    p_u <- p_u + lr (e q_i - reg p_u)
    q_i <- q_i + lr (e p_u - reg q_i)         # BOTH use the OLD p_u and q_i

Here lr = 2 * eta, where eta is the step size in  p - eta * grad  with the full gradient.

Note on the penalty: it is applied every time a rating is visited, so a user with
n_u ratings is penalised n_u times per epoch (heavy users are regularised more).
This is the usual "per-rating" form used in the Netflix-prize literature.
"""
import numpy as np


def predict(P, Q, mu, users, items):
    """mu + p_u . q_i for arrays of (user, item) pairs."""
    return mu + np.einsum("nk,nk->n", P[users], Q[items])


def mean_loss(P, Q, mu, triples, reg):
    """Mean per-rating loss l_ui over a set of ratings (the quantity SGD minimises)."""
    users, items, ratings = triples
    e = ratings - predict(P, Q, mu, users, items)
    pen = reg * (np.sum(P[users] ** 2, axis=1) + np.sum(Q[items] ** 2, axis=1))
    return float(np.mean(e ** 2 + pen))


def _rmse(P, Q, mu, triples, lo=1.0, hi=5.0):
    users, items, ratings = triples
    pred = np.clip(predict(P, Q, mu, users, items), lo, hi)
    return float(np.sqrt(np.mean((ratings - pred) ** 2)))


def train_mf(train, n_users, n_items, k=20, lr=0.01, reg=0.05, epochs=20,
             init_scale=0.1, seed=0, test=None, mu=None, P0=None, Q0=None, verbose=False):
    """Train by SGD. Returns (P, Q, mu, history).

    history has one entry per epoch: 'loss' (mean l_ui on train), 'train_rmse',
    and 'test_rmse' when `test` is given. RMSE uses predictions clipped to [1, 5].
    P0, Q0, mu can be supplied (used by the tests).
    """
    users, items, ratings = train
    mu = float(ratings.mean()) if mu is None else float(mu)
    rng = np.random.default_rng(seed)
    P = init_scale * rng.standard_normal((n_users, k)) if P0 is None else np.array(P0, float)
    Q = init_scale * rng.standard_normal((n_items, k)) if Q0 is None else np.array(Q0, float)
    n = len(ratings)
    hist = {"loss": [], "train_rmse": [], "test_rmse": []}
    for epoch in range(epochs):
        for idx in rng.permutation(n):                 # fresh random order every epoch
            u, i, r = users[idx], items[idx], ratings[idx]
            p_u, q_i = P[u].copy(), Q[i].copy()        # old values, used by both updates
            e = (r - mu) - p_u @ q_i
            P[u] = p_u + lr * (e * q_i - reg * p_u)
            Q[i] = q_i + lr * (e * p_u - reg * q_i)
        loss = mean_loss(P, Q, mu, train, reg)
        if not np.isfinite(loss):
            raise FloatingPointError(f"loss became {loss} at epoch {epoch + 1}: lr={lr} is too large")
        hist["loss"].append(loss)
        hist["train_rmse"].append(_rmse(P, Q, mu, train))
        if test is not None:
            hist["test_rmse"].append(_rmse(P, Q, mu, test))
        if verbose:
            t = f"  test {hist['test_rmse'][-1]:.4f}" if test is not None else ""
            print(f"epoch {epoch + 1:>3}  loss {loss:.4f}  train {hist['train_rmse'][-1]:.4f}{t}")
    return P, Q, mu, hist


# ======================= with bias terms =======================
#
#   r_hat(u, i) = mu + b_u + b_i + p_u . q_i
#   l_ui = e^2 + reg (||p_u||^2 + ||q_i||^2) + reg_b (b_u^2 + b_i^2),   e = r - mu - b_u - b_i - p_u . q_i
#
#   dl/db_u = -2 e + 2 reg_b b_u        dl/db_i = -2 e + 2 reg_b b_i      (hand-derived)
#
# SGD step (lr = 2 * eta), all four updates use the OLD values:
#   b_u <- b_u + lr (e - reg_b b_u)           b_i <- b_i + lr (e - reg_b b_i)
#   p_u <- p_u + lr (e q_i - reg p_u)         q_i <- q_i + lr (e p_u - reg q_i)
#
# Zero-initialising P and Q is NOT a dead end here: dl/db = -2e does not depend on p or q,
# so the biases learn even when every factor is exactly 0.

def predict_biased(P, Q, bu, bi, mu, users, items):
    """mu + b_u + b_i + p_u . q_i for arrays of (user, item) pairs."""
    return mu + bu[users] + bi[items] + np.einsum("nk,nk->n", P[users], Q[items])


def mean_loss_biased(P, Q, bu, bi, mu, triples, reg, reg_b):
    """Mean per-rating loss l_ui (with bias penalty) over a set of ratings."""
    users, items, ratings = triples
    e = ratings - predict_biased(P, Q, bu, bi, mu, users, items)
    pen = (reg * (np.sum(P[users] ** 2, axis=1) + np.sum(Q[items] ** 2, axis=1))
           + reg_b * (bu[users] ** 2 + bi[items] ** 2))
    return float(np.mean(e ** 2 + pen))


def _rmse_biased(P, Q, bu, bi, mu, triples, lo=1.0, hi=5.0):
    users, items, ratings = triples
    pred = np.clip(predict_biased(P, Q, bu, bi, mu, users, items), lo, hi)
    return float(np.sqrt(np.mean((ratings - pred) ** 2)))


def train_biased_mf(train, n_users, n_items, k=20, lr=0.02, reg=0.1, reg_b=None, epochs=20,
                    init_scale=0.1, seed=0, test=None, mu=None,
                    P0=None, Q0=None, bu0=None, bi0=None, verbose=False):
    """SGD for mu + b_u + b_i + p_u.q_i. Returns (P, Q, bu, bi, mu, history).

    reg_b (penalty on the biases) defaults to reg. Biases start at 0.
    history: 'loss', 'train_rmse' and (if `test` is given) 'test_rmse', one entry per epoch.
    """
    users, items, ratings = train
    reg_b = reg if reg_b is None else reg_b
    mu = float(ratings.mean()) if mu is None else float(mu)
    rng = np.random.default_rng(seed)
    P = init_scale * rng.standard_normal((n_users, k)) if P0 is None else np.array(P0, float)
    Q = init_scale * rng.standard_normal((n_items, k)) if Q0 is None else np.array(Q0, float)
    bu = np.zeros(n_users) if bu0 is None else np.array(bu0, float)
    bi = np.zeros(n_items) if bi0 is None else np.array(bi0, float)
    n = len(ratings)
    hist = {"loss": [], "train_rmse": [], "test_rmse": []}
    for epoch in range(epochs):
        for idx in rng.permutation(n):
            u, i, r = users[idx], items[idx], ratings[idx]
            p_u, q_i, b_u, b_i = P[u].copy(), Q[i].copy(), bu[u], bi[i]     # old values
            e = (r - mu) - b_u - b_i - p_u @ q_i
            bu[u] = b_u + lr * (e - reg_b * b_u)
            bi[i] = b_i + lr * (e - reg_b * b_i)
            P[u] = p_u + lr * (e * q_i - reg * p_u)
            Q[i] = q_i + lr * (e * p_u - reg * q_i)
        loss = mean_loss_biased(P, Q, bu, bi, mu, train, reg, reg_b)
        if not np.isfinite(loss):
            raise FloatingPointError(f"loss became {loss} at epoch {epoch + 1}: lr={lr} is too large")
        hist["loss"].append(loss)
        hist["train_rmse"].append(_rmse_biased(P, Q, bu, bi, mu, train))
        if test is not None:
            hist["test_rmse"].append(_rmse_biased(P, Q, bu, bi, mu, test))
        if verbose:
            t = f"  test {hist['test_rmse'][-1]:.4f}" if test is not None else ""
            print(f"epoch {epoch + 1:>3}  loss {loss:.4f}  train {hist['train_rmse'][-1]:.4f}{t}")
    return P, Q, bu, bi, mu, hist
