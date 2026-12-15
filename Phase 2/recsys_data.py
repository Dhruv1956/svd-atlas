"""
Phase 2: MovieLens 100K loading, train/test split, RMSE and baselines.

Data layout (from the MovieLens 100K zip, folder ml-100k/):
    u1.base / u1.test ... u5.base / u5.test   official 80/20 splits (5-fold CV)
    each line:  user_id <TAB> item_id <TAB> rating <TAB> timestamp,  ids start at 1.

Ratings are kept as three parallel arrays (users, items, ratings) = the COO
triples of the sparse matrix. SGD visits one triple at a time, so a dense
943 x 1682 matrix is never needed (only the naive-SVD demo builds one).
Ids are shifted to start at 0.

Every baseline is FITTED ON TRAIN ONLY and returns a function
predict(users, items) -> array of predicted ratings. Fitting on train+test
would leak test information into the evaluation.
"""
import os
import numpy as np


def load_ratings(path):
    """Read one MovieLens ratings file. Returns (users, items, ratings), ids 0-indexed."""
    raw = np.loadtxt(path, dtype=np.int64, delimiter="\t", usecols=(0, 1, 2), ndmin=2)
    users, items = raw[:, 0] - 1, raw[:, 1] - 1
    if users.min() < 0 or items.min() < 0:
        raise ValueError("ids must start at 1 (found an id < 1)")
    return users, items, raw[:, 2].astype(float)


def load_split(data_dir, fold=1):
    """Official split `fold` (1..5). Returns (train, test, n_users, n_items).

    train and test are (users, items, ratings) tuples. The matrix dimensions are
    taken over train AND test ids, because a user or movie that appears only in
    the test set still needs an index (it just has no training ratings).
    """
    if fold not in (1, 2, 3, 4, 5):
        raise ValueError(f"fold must be 1..5, got {fold}")
    train = load_ratings(os.path.join(data_dir, f"u{fold}.base"))
    test = load_ratings(os.path.join(data_dir, f"u{fold}.test"))
    n_users = int(max(train[0].max(), test[0].max())) + 1
    n_items = int(max(train[1].max(), test[1].max())) + 1
    return train, test, n_users, n_items


def random_split(path, test_frac=0.2, seed=0):
    """Seeded random per-rating split of the full ratings file (ml-100k/u.data).

    Returns (train, test, n_users, n_items) like load_split. Unlike the official
    u1..u5 folds, whose test sets are concentrated on a subset of users (fold 1:
    459 of 943 users hold all test ratings, the top 100 users hold 57% of them),
    every rating has the same chance of landing in test, so almost every user is
    evaluated. Dimensions come from the full file.
    """
    if not (0.0 < test_frac < 1.0):
        raise ValueError(f"test_frac must be in (0, 1), got {test_frac}")
    users, items, ratings = load_ratings(path)
    is_test = np.random.default_rng(seed).random(len(ratings)) < test_frac
    train = (users[~is_test], items[~is_test], ratings[~is_test])
    test = (users[is_test], items[is_test], ratings[is_test])
    return train, test, int(users.max()) + 1, int(items.max()) + 1


def rmse(y_true, y_pred):
    """Root mean squared error."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError(f"shapes must match and be non-empty, got {y_true.shape} and {y_pred.shape}")
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def clip_ratings(pred, lo=1.0, hi=5.0):
    """Clip predictions to the valid rating range (a prediction of 5.7 can only hurt)."""
    return np.clip(pred, lo, hi)


def density(train, n_users, n_items):
    """Fraction of the user x item matrix that is observed."""
    return len(train[2]) / (n_users * n_items)


def to_dense(triples, n_users, n_items):
    """Dense matrix with 0 where nothing is observed. ONLY for the naive-SVD demo:
    0 means 'unknown' here, not 'rated 0', which is exactly why plain SVD fails."""
    users, items, ratings = triples
    R = np.zeros((n_users, n_items))
    R[users, items] = ratings
    return R


# ---------------------------- baselines ----------------------------

def global_mean_predictor(train):
    """Predict the mean training rating for everything."""
    mu = train[2].mean()
    return lambda users, items: np.full(len(users), mu)


def _group_mean(keys, values, n, fallback):
    """Mean of `values` per key in 0..n-1; `fallback` where a key never occurs."""
    sums = np.bincount(keys, weights=values, minlength=n)
    cnt = np.bincount(keys, minlength=n)
    return np.where(cnt > 0, sums / np.maximum(cnt, 1), fallback)


def user_mean_predictor(train, n_users):
    """Each user's mean training rating (global mean for a user with no training ratings)."""
    users, _, r = train
    mean = _group_mean(users, r, n_users, r.mean())
    return lambda u, i: mean[u]


def item_mean_predictor(train, n_items):
    """Each movie's mean training rating (global mean for a movie with no training ratings)."""
    _, items, r = train
    mean = _group_mean(items, r, n_items, r.mean())
    return lambda u, i: mean[i]


def bias_predictor(train, n_users, n_items, reg_i=10.0, reg_u=15.0):
    """r_hat = mu + b_u + b_i  (Koren 2010 'baseline predictor').

    Two shrunken passes:
        b_i = sum_{u in R_i} (r_ui - mu)        / (reg_i + |R_i|)
        b_u = sum_{i in R_u} (r_ui - mu - b_i)  / (reg_u + |R_u|)
    The reg terms shrink the bias of a movie/user with few ratings towards 0.
    With no training ratings the count is 0, so the bias is exactly 0.
    """
    users, items, r = train
    mu = r.mean()
    cnt_i = np.bincount(items, minlength=n_items)
    b_i = np.bincount(items, weights=r - mu, minlength=n_items) / (reg_i + cnt_i)
    cnt_u = np.bincount(users, minlength=n_users)
    b_u = np.bincount(users, weights=r - mu - b_i[items], minlength=n_users) / (reg_u + cnt_u)
    return lambda u, i: mu + b_u[u] + b_i[i]
