# Phase 3: Alternating least squares on MovieLens 100K

The Phase 2 recommender, trained with **alternating least squares (ALS)** instead of SGD. Fixing one
side of the factorization turns each user (and each movie) into a small ridge regression with a
closed-form solution, derived by hand and implemented from scratch in NumPy. The result is compared
with the Phase 2 SGD models on identical splits.

## Results at a glance

Test RMSE on MovieLens 100K (lower is better). Predictions are clipped to [1, 5]. `k = 20` everywhere.

| Model | Random 80/20 split (seed 0) | Official u1–u5 folds (mean ± sample std) |
|---|---|---|
| Bias baseline (Phase 2) | 0.9437 | 0.9472 ± 0.0091 |
| Plain MF, SGD (Phase 2) | 0.9274 (0.9284 mean over 3 seeds) | – |
| Plain MF, **ALS** | 0.9396 (0.9390 ± 0.0005, 3 seeds) | 0.9413 ± 0.0095 |
| Biased MF, SGD (Phase 2) | 0.9114 (0.9123 ± 0.0009, 3 seeds) | 0.9156 ± 0.0066 |
| Biased MF, **ALS** | **0.9124** (0.9122 ± 0.0002, 3 seeds) | **0.9164 ± 0.0064** |

Per fold (official folds, one set of hyperparameters for all five):

| Fold | Bias baseline | Plain ALS | Biased ALS |
|---|---|---|---|
| u1 | 0.9621 | 0.9560 | 0.9267 |
| u2 | 0.9492 | 0.9445 | 0.9188 |
| u3 | 0.9421 | 0.9344 | 0.9119 |
| u4 | 0.9393 | 0.9320 | 0.9115 |
| u5 | 0.9435 | 0.9397 | 0.9133 |

Hyperparameters were chosen on a 10% validation slice of the training data of the random split
(plain: `reg = 0.15`; biased: `reg = 0.15`, `reg_b = 0.1`; 20 sweeps). The test set was used once per
model, and the same values were reused unchanged on the official folds.

**Speed.** On a MacBook Air, 20 ALS sweeps took 1.04 s (plain) and 1.66 s (biased), including the loss
and RMSE evaluation after every sweep. The Phase 2 SGD runs (24 epochs) took 10.9 s and 12.3 s.

**Main findings**

- Biased ALS matches biased SGD: 0.9124 vs 0.9114 for seed 0 (0.9122 vs 0.9123 averaged over three
  seeds) and 0.9164 vs 0.9156 on the official folds. The differences are far below the fold-to-fold
  standard deviation (about 0.006).
- ALS is within about 0.005 of its final RMSE after 4 to 5 sweeps (read off the convergence plots) and
  is 7 to 10 times faster in wall time here, with no learning rate to tune and a loss that never increases.
- The plain-model gap (ALS 0.9396 vs SGD 0.9274 at different `reg`) is explained by early stopping
  of SGD, not by the algorithm: run to convergence at the same `reg`, SGD reaches the ALS solution
  (see [ALS and SGD reach the same solution](#als-and-sgd-reach-the-same-solution)).

## Contents

- [Problem and model](#problem-and-model)
- [The ALS update](#the-als-update)
- [Implementation](#implementation)
- [Hyperparameter selection](#hyperparameter-selection)
- [ALS and SGD reach the same solution](#als-and-sgd-reach-the-same-solution)
- [Limitations](#limitations)
- [Reproducing](#reproducing)
- [References](#references)

## Problem and model

Same ratings matrix, split and objective as [Phase 2](../Phase%202/README.md). With centred ratings
`r_ui` (the training mean is subtracted) the plain model is `r̂_ui = μ + p_u · q_i` and the objective is

```
L(P, Q) = sum over (u,i) in Ω of (r_ui − p_u·q_i)²  +  λ ( sum_u n_u ‖p_u‖² + sum_i m_i ‖q_i‖² )
```

where `n_u` and `m_i` are the numbers of ratings of user `u` and movie `i`. This is the Phase 2
per-rating penalty written as a sum over users and movies, so the SGD and ALS objectives are identical.

## The ALS update

With `Q` fixed, `L` splits into one independent problem per user,

```
J_u(p) = ‖ r_u − Q_u p ‖²  +  λ n_u ‖p‖² ,
```

where `Q_u` (`n_u × k`) stacks the `q_i` of the movies user `u` rated. Setting the gradient to zero gives
the normal equations and the closed-form update:

```
( Q_uᵀ Q_u + λ n_u I ) p_u = Q_uᵀ r_u        =>        p_u = ( Q_uᵀ Q_u + λ n_u I )⁻¹ Q_uᵀ r_u
```

The matrix is symmetric positive definite for `λ > 0`, so the solution exists and is unique, even for a
user with fewer ratings than `k` (where `Q_uᵀ Q_u` alone is singular). Movies are symmetric:
`q_i = (P_iᵀ P_i + λ m_i I)⁻¹ P_iᵀ r_i`. One **sweep** solves all users with `Q` fixed, then all movies
with the new `P`. Each half-step is an exact block minimiser, so the loss never increases.

**Biases.** For `r̂ = μ + b_u + b_i + p_u·q_i` the unknown per user is `(p_u, b_u)`. Append a column of
ones to `Q_u`, subtract the item biases from the target, and use a diagonal penalty
`n_u · diag(λ, …, λ, λ_b)`; the update has the same form.

**Cost.** `O(|Ω| k² + (m + n) k³)` per sweep; every user (movie) is independent, so each half-step is
trivially parallel. The full derivation, with the invertibility argument and the failure at `λ = 0`,
is in [`phase3_derivation.pdf`](phase3_derivation.pdf).

## Implementation

`als.py` (NumPy only; `np.linalg.solve` for the `k × k` systems, never an explicit inverse):

- `ridge_solve(F, y, reg)`: the exact minimiser of one regression; `reg` is a number or one penalty per coordinate.
- `train_als(...)` and `train_biased_als(...)`: return `(P, Q, [bu, bi,] mu, history)` like the SGD trainers.
- Users or movies with no training ratings keep zero vectors, so their prediction is `μ`.
- `Q` must not start at zero: `Q = 0` gives `P = 0` and then `Q = 0` again (with biases, the factors stay at
  zero while the biases still move).

**Tests** (`test_als.py`, 24): the scalar hand example (25 / 14.3); zero gradient and no better
neighbour at the solution; the `n_u < k` case; monotone loss; one sweep against a naive loop
reference; recovery of planted low-rank structure; stationarity after many sweeps (including the
biases); empty users and movies; the zero-initialisation freeze; huge `reg_b` reducing to plain ALS;
agreement of the loss with the Phase 2 definition. Breaking the code on purpose (dropping the `n_u`
factor, using the old `P` in the movie step, forgetting the item biases, swapping the two penalties)
makes between 3 and 8 tests fail.

## Hyperparameter selection

Everything was selected on a validation slice (10% of the training ratings of the random split).
Plain ALS, best validation RMSE over 20 sweeps:

| `reg` | 0.05 | 0.1 | 0.15 | 0.2 | 0.3 |
|---|---|---|---|---|---|
| validation RMSE | 1.0036 | 0.9483 | **0.9433** | 0.9587 | 1.0018 |

Biased ALS (rows `reg`, columns `reg_b`):

| `reg` \ `reg_b` | 0.02 | 0.05 | 0.1 | 0.2 |
|---|---|---|---|---|
| 0.1 | 0.9304 | 0.9300 | 0.9306 | 0.9339 |
| 0.15 | 0.9222 | 0.9214 | **0.9212** | 0.9231 |
| 0.2 | 0.9313 | 0.9307 | 0.9303 | 0.9315 |

The validation error is U-shaped in `reg` and almost flat in `reg_b` over 0.02 to 0.1. The validation
curves of the plain model are flat after about 10 sweeps, so the choice of 20 sweeps is not sensitive.

## ALS and SGD reach the same solution

In the plain model, ALS (`reg = 0.15`) reached 0.9396 and Phase 2 SGD (`reg = 0.1`, 24 epochs) 0.9274.
These use different `reg`, so the comparison above is not at equal objectives. To compare like with
like, SGD was trained for 120 epochs at `reg = 0.1` on 90% of the training data and evaluated on the
validation slice, next to converged ALS at the same `reg`:

| | train RMSE | validation RMSE |
|---|---|---|
| SGD, best epoch (18) | – | 0.9379 |
| SGD, epoch 24 | 0.7448 | 0.9388 |
| SGD, epoch 120 | 0.6649 | 0.9496 |
| ALS, converged | 0.6551 | 0.9503 |

Validation RMSE of SGD is lowest around epoch 18, then rises and settles on the ALS value while the
training error keeps falling toward ALS's. So the two methods minimise the same objective and end at
the same place; the 24-epoch SGD model generalises better because it **stopped early**, which acts as an
additional regulariser on top of the `λ` penalty. (For linear least squares, early-stopped gradient
descent behaves like ridge regression; this problem is non-convex, so that is an analogy here, not a proof.)
This is one seed and one validation slice of about 8,000 ratings.

## Limitations

- One dataset (MovieLens 100K), one rank (`k = 20`), and hyperparameters selected on a single 10%
  validation slice; differences of about 0.001 between biased ALS and SGD are within seed and fold noise.
- The plain-model comparison with SGD mixes different `reg` values; the equal-`reg` experiment above
  covers one setting only.
- The loop over users and movies is plain Python and not parallelised; the speed-up comes from the
  exact solves, not from parallelism. Timings are from one laptop and include per-sweep evaluation.
- `L` is not jointly convex, so a convergent loss sequence does not prove convergence to a global minimiser.
- Explicit ratings only; the implicit-feedback variant of ALS (Hu, Koren, Volinsky) is not implemented.
  Cold-start users and movies fall back to `μ`.

## Reproducing

```bash
conda activate svdproj
cd "Phase 3"                # keep the Phase 2 folder (code and ml-100k/) next to this one
pytest -q                   # 24 tests
```

Then run `explore.ipynb` (plain ALS vs SGD, the hyperparameter selection, the figures) and
`explore_biased.ipynb` (biased ALS vs SGD). `ml-100k/` is not included and must not be redistributed
(MovieLens licence); see [Phase 2](../Phase%202/README.md#reproducing).

Files: `als.py`, `test_als.py`, `explore.ipynb`, `explore_biased.ipynb`, `phase3_derivation.tex`
and `.pdf`.

## References

- Y. Zhou, D. Wilkinson, R. Schreiber, R. Pan, "Large-scale parallel collaborative filtering for
  the Netflix Prize", AAIM 2008 (ALS with weighted-λ regularisation).
- Y. Hu, Y. Koren, C. Volinsky, "Collaborative filtering for implicit feedback datasets", ICDM 2008.
- Y. Koren, R. Bell, C. Volinsky, "Matrix factorization techniques for recommender systems",
  *IEEE Computer* 42(8), 2009.
- P. Jain, P. Netrapalli, S. Sanghavi, "Low-rank matrix completion using alternating minimization",
  STOC 2013.
- Y. Yao, L. Rosasco, A. Caponnetto, "On early stopping in gradient descent learning",
  *Constructive Approximation* 26, 2007.
- S. Rendle, W. Krichene, L. Zhang, J. Anderson, "Neural collaborative filtering vs. matrix
  factorization revisited", RecSys 2020.
- F. M. Harper, J. A. Konstan, "The MovieLens datasets: history and context", *ACM TiiS* 5(4), 2015.
