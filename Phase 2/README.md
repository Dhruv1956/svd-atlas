# Phase 2: Matrix-factorization recommender on MovieLens 100K

Biased matrix factorization trained with SGD, implemented from scratch in NumPy (no recommender
libraries), with a hand-derived gradient, a numerical gradient check, a careful evaluation
protocol and an error analysis.

## Results at a glance

Test RMSE on MovieLens 100K (lower is better). Predictions are clipped to [1, 5].

| Model | Random 80/20 split (seed 0) | Official u1–u5 folds (mean ± sample std) |
|---|---|---|
| Global mean | 1.1259 | – |
| User mean | 1.0425 | – |
| Movie mean | 1.0226 | – |
| Bias baseline (shrunken user + movie bias) | 0.9437 | 0.9472 ± 0.0091 |
| Plain MF, `k=20` (`r̂ = μ + p·q`) | 0.9284 (3 seeds, std 0.0009) | – |
| **Biased MF, `k=20`** | **0.9114** (seed 0); 0.9123 mean over 3 seeds, std 0.0009 | **0.9156 ± 0.0066** |
| Naive truncated SVD of the zero-filled matrix, `k=2…50` | 2.88 – 3.07 | – |

Per-fold (official folds, same hyperparameters for all five):

| Fold | Bias baseline | Biased MF |
|---|---|---|
| u1 | 0.9621 | 0.9265 |
| u2 | 0.9492 | 0.9173 |
| u3 | 0.9421 | 0.9109 |
| u4 | 0.9393 | 0.9116 |
| u5 | 0.9435 | 0.9118 |

Hyperparameters (`k=20`, `lr=0.02`, `reg=0.1`, 24 epochs) were chosen on a validation split taken
from the training data of the random split; the test set was not used for selection, and the same
values were reused unchanged on the official folds.

## Contents

- [Problem and model](#problem-and-model)
- [Data and evaluation protocol](#data-and-evaluation-protocol)
- [Why SVD of the zero-filled matrix fails](#why-svd-of-the-zero-filled-matrix-fails)
- [Training with SGD](#training-with-sgd)
- [Results](#results)
- [Error analysis](#error-analysis)
- [Limitations](#limitations)
- [Reproducing](#reproducing)
- [References](#references)

## Problem and model

The ratings form a 943 × 1682 matrix `R` of which only 6.3% of entries are observed (100,000
ratings). The task is to predict the missing entries. The model is

```
r̂_ui = μ + b_u + b_i + p_u · q_i ,        p_u, q_i ∈ R^k
```

with `μ` the training mean, `b_u`, `b_i` user and item biases, and `k`-dimensional latent vectors.
The fitted objective, a sum over observed ratings Ω only, is

```
sum over (u,i) in Ω of  (r_ui − μ − b_u − b_i − p_u·q_i)²  +  λ (‖p_u‖² + ‖q_i‖² + b_u² + b_i²)
```

The gradients and SGD updates were derived by hand, one step per line, and are typeset in
[`phase2_derivation.pdf`](phase2_derivation.pdf). A central-finite-difference check agrees with
the formulas to 2.5 × 10⁻⁸ (200 random trials, `h = 1e-6`).

## Data and evaluation protocol

- **Data:** [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) (943 users, 1682
  movies, 100,000 ratings; Harper and Konstan, 2015). The data is not redistributed here (see
  Reproducing).
- **Development split:** a seeded random 80/20 split of the ratings (80,000 train / 20,000 test,
  train density 5.04%). Hyperparameters were tuned on a 10% validation split of the training data.
- **Why not only the official folds:** the official `u1` split is skewed. Only 459 of 943 users
  have any test rating, the 100 most active users hold 57% of the test ratings, and 32 test
  ratings involve movies with no training rating. The bias-baseline RMSE varies across the five
  official folds with std 0.0091, against 0.0012 across five random 80/20 seeds. The random split
  is used for development, and the official five-fold average is reported for comparability with
  published numbers.
- **Baselines** are fitted on the training set only. The bias baseline uses shrunken user and
  item offsets (regularisers 15 and 10, after Koren).

## Why SVD of the zero-filled matrix fails

Phase 1 showed that the truncated SVD `A_k` is the best rank-`k` approximation of a matrix `A`
in Frobenius and spectral norm (Eckart–Young–Mirsky). Applied here with missing entries set to 0,
it minimises the error over *all* entries, so it fits "unknown" as "rated 0". On the test set this
gave RMSE 2.88–3.07 for `k = 2…50`, with a mean predicted rating of 0.72–0.90. Matrix
factorization instead minimises the error over observed entries only, which is a different
(non-convex) problem solved here by SGD.

## Training with SGD

Per observed rating, with residual `e = r − μ − b_u − b_i − p·q` and `lr = 2η`:

```
p_u ← p_u + lr (e q_i − λ p_u)
q_i ← q_i + lr (e p_u − λ q_i)
b_u ← b_u + lr (e − λ_b b_u)
b_i ← b_i + lr (e − λ_b b_i)
```

All four updates use the old values (simultaneous step). Ratings are visited in a fresh random
order each epoch. Training runs at roughly 0.5 s per epoch for `k = 20` on a laptop (the inner loop
is pure Python); the cost per epoch is `O(|Ω| · k)`.

Zero initialisation of `p, q` is a saddle point: both gradients vanish, so the factors never
move, while the biases do move because their gradient `−2e` does not depend on `p, q`. A small
random initialisation (scale 0.1) is used.

## Results

![Training curve](figures/training_curve.png)

![RMSE vs k](figures/rmse_vs_k.png)

Latent dimension (biased MF, seed 0, same hyperparameters):

| `k` | Train RMSE | Test RMSE |
|---|---|---|
| 1 | 0.8884 | 0.9278 |
| 2 | 0.8676 | 0.9201 |
| 5 | 0.8340 | 0.9178 |
| 10 | 0.8021 | 0.9127 |
| 20 | 0.7593 | 0.9114 |
| 50 | 0.7073 | 0.9092 |
| 100 | 0.6712 | 0.9076 |

- Most of the improvement over the baseline comes from the biases. Biased MF with `k = 1`
  (0.9278) already matches plain MF with `k = 20` (0.9284).
- Test RMSE keeps falling slowly up to `k = 100` while train RMSE falls much faster, so the
  train–test gap widens with `k`. `k = 20` was fixed before this sweep, not selected from it.
- Regularisation matters. For plain MF, validation RMSE was 0.9588 at `reg = 0.02`, 0.9383 at
  `reg = 0.1` (best) and 1.0114 at `reg = 0.3`. With `reg = 0.02` the model overfits: test RMSE
  reaches about 0.945 near epoch 7, then rises to about 1.02 while train RMSE falls to about 0.55.

## Error analysis

![Error by user and movie activity](figures/error_by_group.png)

Test RMSE of the bias baseline and biased MF, grouped by the number of *training* ratings of the
user or movie:

| User ratings | Test ratings | Baseline | Biased MF |
|---|---|---|---|
| ≤ 20 | 719 | 1.0639 | 1.0492 |
| 21–50 | 2602 | 0.9553 | 0.9403 |
| 51–100 | 3531 | 0.9473 | 0.9189 |
| 101–200 | 7014 | 0.9335 | 0.8965 |
| > 200 | 6261 | 0.9333 | 0.8944 |

| Movie ratings | Test ratings | Baseline | Biased MF |
|---|---|---|---|
| 0 (cold) | 28 | 1.0861 | 1.1674 |
| 1–5 | 281 | 1.0928 | 1.0968 |
| 6–20 | 1197 | 1.0551 | 1.0162 |
| 21–50 | 2807 | 0.9768 | 0.9517 |
| 51–100 | 4761 | 0.9470 | 0.9218 |
| > 100 | 11053 | 0.9160 | 0.8779 |

1. **Gain grows with data.** MF's improvement over the baseline is 0.015 for users with ≤ 20
   ratings and 0.039 for users with > 200, and about 0 for movies with 1–5 ratings against 0.038
   for movies with > 100. With few ratings, `p_u` (or `q_i`) is estimated from few points and,
   under SGD, receives few updates, so predictions stay close to the bias baseline. (The
   "few updates" explanation is a hypothesis; it was not tested by training longer.)
2. **Cold movies.** On the 28 test ratings of unseen movies MF is worse than the baseline
   (1.167 vs 1.086). The sample is far too small for a firm conclusion; one candidate cause is
   that an unseen movie keeps its random initial `q_i` while `b_i = 0`.
3. **Predictions shrink toward the middle.** Mean prediction for true ratings 1 to 5 is 2.68,
   3.06, 3.36, 3.68, 4.01, and RMSE by true rating is 1.83, 1.20, 0.61, 0.56, 1.09. Ratings 1, 2
   and 5 are about 39% of the test ratings but about 75% of the total squared error. This is
   consistent with squared loss, whose optimal prediction is the conditional mean.
4. **"Hard" movies are mostly polarising ones.** Across the 449 movies with ≥ 15 test ratings,
   per-movie MF RMSE correlates 0.80 with the standard deviation of that movie's test ratings,
   and MF RMSE is below the movie's own standard deviation for 78.8% of them (that standard
   deviation is the RMSE of an oracle that predicts the movie's own test mean).

![Per-movie error vs rating spread](figures/error_vs_spread.png)

## Limitations

- Single dataset (MovieLens 100K) and a single validation split for tuning; the ± values are
  across seeds or folds, not across independent resamplings of the tuning procedure.
- Official-fold numbers use hyperparameters tuned on a different (random) split, so they are
  comparable across models here but not a tuned-per-fold protocol.
- Published numbers use different protocols. For context, the
  [Surprise](https://github.com/NicolasHug/Surprise) README lists default-parameter SVD at 0.934
  and BaselineOnly at 0.944 on MovieLens 100K with 5-fold cross-validation; those folds and
  hyperparameters differ from the ones used here, so the comparison is indicative only.
- The error-analysis groups are small in places (28 cold-start ratings); explanations marked as
  hypotheses were not tested.
- Not implemented: ALS, SVD++ and implicit feedback, time effects, neural models. The SGD loop is
  pure Python and slow for large data.

## Reproducing

```bash
conda activate svdproj
cd "Phase 2"
curl -O https://files.grouplens.org/datasets/movielens/ml-100k.zip && unzip ml-100k.zip
pytest -q          # 34 tests
```

Then run `explore.ipynb`. `ml-100k/` must **not** be committed to a public repository
(MovieLens licence: no redistribution); add it to `.gitignore`.

Modules: `recsys_data.py` (loading, splits, baselines, RMSE), `mf_sgd.py` (plain and biased MF
with SGD). Tests: `test_recsys_data.py` (21), `test_mf_sgd.py` (13).

## References

- S. Funk, "Netflix Update: Try This at Home", 2006.
- Y. Koren, R. Bell, C. Volinsky, "Matrix factorization techniques for recommender systems",
  *IEEE Computer* 42(8), 2009.
- Y. Koren, "Factorization meets the neighborhood", KDD 2008 (SVD++).
- Y. Zhou, D. Wilkinson, R. Schreiber, R. Pan, "Large-scale parallel collaborative filtering for
  the Netflix Prize", AAIM 2008 (weighted-λ regularisation).
- E. Candès, B. Recht, "Exact matrix completion via convex optimization", *Found. Comput. Math.*
  9, 2009.
- S. Rendle, W. Krichene, L. Zhang, J. Anderson, "Neural collaborative filtering vs. matrix
  factorization revisited", RecSys 2020.
- F. M. Harper, J. A. Konstan, "The MovieLens datasets: history and context", *ACM TiiS* 5(4), 2015.
