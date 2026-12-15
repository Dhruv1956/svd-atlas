"""
Tests for recsys_data.py.   Run:  pytest -v
"""
import numpy as np
import pytest

from recsys_data import (
    load_ratings, load_split, random_split, rmse, clip_ratings, density, to_dense,
    global_mean_predictor, user_mean_predictor, item_mean_predictor, bias_predictor,
)


def write_ratings(path, rows):
    with open(path, "w") as f:
        for u, i, r in rows:
            f.write(f"{u}\t{i}\t{r}\t881250949\n")


# ---------------- loading ----------------

def test_load_ratings_zero_indexes_ids(tmp_path):
    p = tmp_path / "x.base"
    write_ratings(p, [(1, 1, 5), (2, 3, 4), (943, 1682, 1)])
    u, i, r = load_ratings(p)
    assert u.tolist() == [0, 1, 942] and i.tolist() == [0, 2, 1681]
    assert r.tolist() == [5.0, 4.0, 1.0] and r.dtype == float


def test_load_ratings_single_line(tmp_path):
    p = tmp_path / "one.base"
    write_ratings(p, [(7, 9, 3)])
    u, i, r = load_ratings(p)
    assert u.tolist() == [6] and i.tolist() == [8] and r.tolist() == [3.0]


def test_load_ratings_rejects_zero_id(tmp_path):
    p = tmp_path / "bad.base"
    write_ratings(p, [(0, 1, 3)])
    with pytest.raises(ValueError):
        load_ratings(p)


def test_load_split_dimensions_use_union_of_train_and_test(tmp_path):
    write_ratings(tmp_path / "u1.base", [(1, 1, 5), (2, 2, 3)])
    write_ratings(tmp_path / "u1.test", [(5, 1, 4), (1, 9, 2)])     # user 5, item 9 only in test
    train, test, n_users, n_items = load_split(tmp_path, 1)
    assert n_users == 5 and n_items == 9
    assert len(train[2]) == 2 and len(test[2]) == 2


def test_load_split_invalid_fold(tmp_path):
    with pytest.raises(ValueError):
        load_split(tmp_path, 6)


# ---------------- rmse / helpers ----------------

def test_rmse_known_value_and_zero():
    assert rmse([1, 2, 3], [1, 2, 3]) == 0.0
    assert np.isclose(rmse([0, 0], [3, 4]), np.sqrt((9 + 16) / 2))


def test_rmse_shape_mismatch_and_empty():
    with pytest.raises(ValueError):
        rmse([1, 2], [1])
    with pytest.raises(ValueError):
        rmse([], [])


def test_clip_ratings():
    assert clip_ratings(np.array([0.2, 3.3, 5.9])).tolist() == [1.0, 3.3, 5.0]


def test_density_and_to_dense():
    train = (np.array([0, 1]), np.array([2, 0]), np.array([4.0, 5.0]))
    assert np.isclose(density(train, 2, 4), 2 / 8)
    R = to_dense(train, 2, 4)
    assert R.shape == (2, 4) and R[0, 2] == 4.0 and R[1, 0] == 5.0 and R.sum() == 9.0


# ---------------- baselines ----------------

def make_train():
    users = np.array([0, 0, 1, 1, 1])
    items = np.array([0, 1, 0, 1, 2])
    r = np.array([5.0, 3.0, 4.0, 2.0, 1.0])
    return users, items, r


def test_global_mean_predictor():
    train = make_train()
    p = global_mean_predictor(train)(np.array([0, 5]), np.array([0, 7]))
    assert np.allclose(p, train[2].mean())


def test_user_mean_with_unseen_user_falls_back_to_global_mean():
    train = make_train()
    pred = user_mean_predictor(train, n_users=3)(np.array([0, 1, 2]), np.array([0, 0, 0]))
    assert np.allclose(pred, [4.0, 7 / 3, train[2].mean()])


def test_item_mean_with_unseen_item_falls_back_to_global_mean():
    train = make_train()
    pred = item_mean_predictor(train, n_items=4)(np.array([0, 0, 0, 0]), np.arange(4))
    assert np.allclose(pred, [4.5, 2.5, 1.0, train[2].mean()])


def test_bias_predictor_exact_on_balanced_additive_data():
    """Full grid, r = mu + bu_u + bi_i with zero-mean offsets, no shrinkage -> exact fit."""
    bu = np.array([-1.0, 0.0, 1.0])
    bi = np.array([-0.5, 0.5, 0.0, 0.0])
    U, I = np.meshgrid(np.arange(3), np.arange(4), indexing="ij")
    users, items = U.ravel(), I.ravel()
    r = 3.0 + bu[users] + bi[items]
    pred = bias_predictor((users, items, r), 3, 4, reg_i=0.0, reg_u=0.0)(users, items)
    assert np.allclose(pred, r)


def test_bias_predictor_unseen_user_and_item_get_global_mean():
    train = make_train()
    pred = bias_predictor(train, n_users=4, n_items=5)(np.array([3]), np.array([4]))
    assert np.isclose(pred[0], train[2].mean())


def test_bias_beats_global_mean_on_structured_data():
    rng = np.random.default_rng(0)
    n_u, n_i = 60, 80
    bu, bi = rng.normal(0, 0.8, n_u), rng.normal(0, 0.8, n_i)
    U, I = np.meshgrid(np.arange(n_u), np.arange(n_i), indexing="ij")
    u, i = U.ravel(), I.ravel()
    r = 3.5 + bu[u] + bi[i] + rng.normal(0, 0.3, u.size)
    mask = rng.random(u.size) < 0.3
    train = (u[mask], i[mask], r[mask])
    test_u, test_i, test_r = u[~mask], i[~mask], r[~mask]
    e_global = rmse(test_r, global_mean_predictor(train)(test_u, test_i))
    e_bias = rmse(test_r, bias_predictor(train, n_u, n_i)(test_u, test_i))
    assert e_bias < 0.6 * e_global


# ---------------- random_split ----------------

def test_random_split_partitions_the_data(tmp_path):
    rows = [(u, i, 1 + (u + i) % 5) for u in range(1, 21) for i in range(1, 31)]
    write_ratings(tmp_path / "u.data", rows)
    train, test, n_users, n_items = random_split(tmp_path / "u.data", 0.2, seed=1)
    assert n_users == 20 and n_items == 30
    assert len(train[2]) + len(test[2]) == len(rows)
    pairs_tr = set(zip(train[0].tolist(), train[1].tolist()))
    pairs_te = set(zip(test[0].tolist(), test[1].tolist()))
    assert pairs_tr.isdisjoint(pairs_te) and len(pairs_tr | pairs_te) == len(rows)
    assert 0.1 < len(test[2]) / len(rows) < 0.3


def test_random_split_reproducible_and_seed_dependent(tmp_path):
    rows = [(u, i, 3) for u in range(1, 21) for i in range(1, 31)]
    write_ratings(tmp_path / "u.data", rows)
    a = random_split(tmp_path / "u.data", 0.2, seed=5)[1]
    b = random_split(tmp_path / "u.data", 0.2, seed=5)[1]
    c = random_split(tmp_path / "u.data", 0.2, seed=6)[1]
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert len(a[0]) != len(c[0]) or not np.array_equal(a[1], c[1])


@pytest.mark.parametrize("frac", [0.0, 1.0, -0.1, 1.5])
def test_random_split_invalid_fraction(tmp_path, frac):
    write_ratings(tmp_path / "u.data", [(1, 1, 3)])
    with pytest.raises(ValueError):
        random_split(tmp_path / "u.data", frac)
