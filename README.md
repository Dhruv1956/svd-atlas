# SVD Atlas: from image compression to recommender systems

*Low-rank approximation from first principles: one idea, two applications.*

Singular Value Decomposition (SVD) implemented, tested and applied twice: to **image compression**
(Phase 1) and to a **matrix-factorization recommender** on MovieLens 100K, trained with SGD
(Phase 2) and with alternating least squares (Phase 3). The emphasis is
on understanding and verifying the mathematics: algorithms are written in NumPy without library
SVD or recommender packages, checked against theory, and evaluated with the limits stated.

## Key findings

**Phase 1: image compression with truncated SVD** (one 740 × 555 photograph; details and caveats in
[Phase 1/README.md](Phase%201/README.md))

- The measured Frobenius error of the rank-`k` approximation equals the Eckart–Young value
  `sqrt(sum_{i>k} σ_i²)` to machine precision for every `k` tested.
- Storing luma at a higher rank than chroma (YCbCr, default `k_c = k/2`) gains **+0.5 to +2.9 dB**
  PSNR over per-channel RGB at equal storage. Equal ranks on the three YCbCr channels is no better
  than RGB. The best chroma-to-luma split is image-dependent (about 0.15–0.23 `k` on this photo,
  about 0.5–0.6 `k` on a different one), so it should be tuned per image.
- Counting storage in *numbers*, `k(m+n+1)`, hides a factor of 2 to 4 in *bytes*. Float32 SVD
  factors at `k = 80` take 1.24 MB, more than the 1.23 MB raw image.
- At equal bytes (78 KB), SVD reaches 18.8 dB and JPEG 25.5 dB: JPEG needs roughly 8–13× fewer
  bytes for the same PSNR. SVD is the wrong tool for natural-image compression.
- Randomized SVD (2 power iterations) is within 1.0% of the optimal error at `k = 50` and about
  49× faster than the full SVD at `N = 2000`.

**Phase 2: matrix-factorization recommender** (MovieLens 100K; details in
[Phase 2/README.md](Phase%202/README.md))

| Model | Random 80/20 split | Official u1–u5 folds |
|---|---|---|
| Bias baseline (`μ + b_u + b_i`) | 0.9437 | 0.9472 ± 0.0091 |
| Plain MF, `k = 20` | 0.9284 | – |
| **Biased MF, `k = 20`** (SGD, hand-derived gradients) | **0.9114** | **0.9156 ± 0.0066** |
| Truncated SVD of the zero-filled matrix | 2.88 – 3.07 | – |

- Treating missing ratings as zeros makes SVD useless (RMSE ≈ 3); factorizing over observed
  entries only fixes this.
- Gradients and SGD updates were derived by hand and match finite differences to 2.5 × 10⁻⁸
  ([derivation note](Phase%202/phase2_derivation.pdf)).
- Most of the gain over the baseline comes from the biases: biased MF with `k = 1` already
  matches plain MF with `k = 20`.
- The official `u1` split is skewed (459 of 943 users have test ratings), so development used a
  seeded random split and the official folds are reported for comparability.
- Error analysis: the gain over the baseline grows with the number of ratings per user and per
  movie, predictions shrink toward the mean for extreme ratings, and "hard" movies are mostly
  polarising ones (correlation 0.80 between per-movie RMSE and rating spread).

**Phase 3: alternating least squares** (same data, split and objective as Phase 2; details in
[Phase 3/README.md](Phase%203/README.md))

| Model | Random 80/20 split | Official u1–u5 folds |
|---|---|---|
| Plain MF, ALS | 0.9396 | 0.9413 ± 0.0095 |
| **Biased MF, ALS** | **0.9124** | **0.9164 ± 0.0064** |

- Fixing one side turns every user (and movie) into a ridge regression with a closed-form solution,
  `p_u = (Q_uᵀ Q_u + λ n_u I)⁻¹ Q_uᵀ r_u`, derived by hand
  ([derivation note](Phase%203/phase3_derivation.pdf)); the matrix is positive definite for `λ > 0`.
- Biased ALS matches biased SGD (0.9122 vs 0.9123 averaged over three seeds) and is 7 to 10 times
  faster in wall time here, with no learning rate and a loss that never increases.
- The remaining gap in the plain model is early stopping: run long enough at the same `λ`, SGD
  reaches the ALS solution, and its validation error rises to the ALS value after its minimum
  at epoch 18.

## Repository layout

```
Phase 1/   truncated SVD, colour, power iteration / deflation / randomized SVD, SVD vs JPEG
           svd_*.py, test_svd_*.py (74 tests), explore.ipynb, README.md
Phase 2/   MovieLens loading and baselines, biased MF with SGD, error analysis
           recsys_data.py, mf_sgd.py, test_*.py (34 tests), explore.ipynb, figures/,
           phase2_derivation.pdf / .tex, README.md
Phase 3/   alternating least squares (plain and biased), compared with the Phase 2 SGD models
           als.py, test_als.py (24 tests), explore.ipynb, explore_biased.ipynb,
           phase3_derivation.pdf / .tex, README.md
```

Phase 2 reuses `randomized_svd` from Phase 1 in its zero-filled-SVD demonstration
(`sys.path.append("../Phase 1")` in the notebook), and the Phase 3 notebooks and tests use the Phase 2
code and data (`../Phase 2`), so keep the folders side by side.

## Quick start

```bash
conda create -n svdproj python=3.11 -y && conda activate svdproj
pip install -r requirements.txt

cd "Phase 1" && pytest -q                      # 74 tests
cd "../Phase 2"
curl -O https://files.grouplens.org/datasets/movielens/ml-100k.zip && unzip ml-100k.zip
pytest -q                                      # 34 tests
cd "../Phase 3" && pytest -q                   # 24 tests
```

Then open `explore.ipynb` in any phase folder (Phase 3 also has `explore_biased.ipynb`). Tested with Python 3.11.

## Limitations

- Phase 1 uses a single photograph (a second photo gave different chroma-allocation and
  SVD-vs-JPEG numbers, so they should not be generalised); Phase 2 uses a single dataset and
  tunes on a single validation split.
- Phases 2 and 4 report RMSE only, not ranking metrics (precision@k, NDCG), and use explicit ratings
  only. ALS is implemented for explicit ratings; there is no SVD++ and no implicit-feedback ALS.
- The SGD loop is pure Python (about 0.5 s per epoch on 80,000 ratings), so it does not scale to
  large data as written. The ALS loops over users and movies are also plain Python (unparallelised);
  its speed-up comes from the exact solves.
- Biased ALS and biased SGD differ by about 0.001 RMSE, far below the fold-to-fold spread (about 0.006);
  hyperparameters were tuned on a single validation slice.
- Explanations in the error analysis that were not tested are labelled as hypotheses in the
  Phase 2 README.

## Data

MovieLens 100K is **not** included (its licence forbids redistribution): download it from
[GroupLens](https://grouplens.org/datasets/movielens/100k/) as shown above.

## References

- C. Eckart, G. Young, "The approximation of one matrix by another of lower rank", 1936;
  L. Mirsky, 1960.
- N. Halko, P.-G. Martinsson, J. Tropp, "Finding structure with randomness", *SIAM Review*, 2011.
- Y. Koren, R. Bell, C. Volinsky, "Matrix factorization techniques for recommender systems",
  *IEEE Computer*, 2009.
- Y. Zhou, D. Wilkinson, R. Schreiber, R. Pan, "Large-scale parallel collaborative filtering for
  the Netflix Prize", AAIM 2008 (ALS with weighted-λ regularisation).
- E. Candès, B. Recht, "Exact matrix completion via convex optimization", *FoCM*, 2009.
- F. M. Harper, J. A. Konstan, "The MovieLens datasets: history and context", *ACM TiiS*, 2015.

Author: Dhruva R M Upadhyaya, B.Tech Mathematics and Computing, MIT Manipal.
