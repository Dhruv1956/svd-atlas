# Phase 1: Image compression with truncated SVD

Truncated SVD image compression implemented and tested against theory, extended to colour,
compared against from-scratch SVD algorithms, and benchmarked honestly against JPEG in bytes.

**Headline results** (one 740x555 photograph taken by the author, `photo.png`; see *Limitations*)

- The measured Frobenius error of the rank-k approximation equals the Eckart-Young formula
  $\sqrt{\sum_{i>k}\sigma_i^2}$ to machine precision for every $k$ tested.
- Colour: storing the luma plane at higher rank than the chroma planes (YCbCr, default
  $k_c=k/2$) gains **+0.5 to +2.9 dB** PSNR over per-channel RGB at equal storage. Equal ranks on
  all three YCbCr channels is no better than RGB (0.05 to 0.15 dB *below*), so the gain comes only
  from *unequal allocation*. The best split is image-dependent: here $k_c\approx 0.15$ to $0.23k$.
- Counting storage in numbers, $k(m+n+1)$, hides a factor of 2 to 4 in bytes. Measured in bytes,
  SVD factors stored as float32 at $k=80$ take **1.24 MB, more than the 1.23 MB raw image**.
- At equal bytes (78 KB) the SVD reconstruction scores **18.8 dB** and JPEG scores **25.5 dB**.
  For the same PSNR, JPEG needs roughly **8 to 13x fewer bytes**.
- Randomized SVD with 2 power iterations is within 1.0% of the optimal error at $k=50$ and about
  **49x faster** than the full SVD at $N=2000$.

## Contents

| File | What it does |
|---|---|
| `svd_compress.py` | truncated SVD, reconstruction with clipping, energy retained, choice of $k$, storage counts |
| `svd_color.py` | RGB vs YCbCr compression, PSNR, equal-storage rank allocation |
| `svd_power.py` | power iteration, deflation SVD, randomized SVD (no `np.linalg.svd`) |
| `svd_jpeg.py` | byte-exact SVD and JPEG round trips for the comparison |
| `test_*.py` | 74 tests (`pytest -q`): theorems, shapes, edge cases, invalid inputs |
| `explore.ipynb` | all experiments and plots |

```bash
conda activate svdproj
pytest -q                # 74 passed
jupyter lab explore.ipynb   # or open the notebook in VS Code
```

## 1. Method and verified theory

For $A\in\mathbb{R}^{m\times n}$ with SVD $A=U\Sigma V^\top$, the rank-$k$ truncation
$A_k=\sum_{i\le k}\sigma_i u_i v_i^\top$ satisfies (Eckart-Young-Mirsky)

$$\|A-A_k\|_2=\sigma_{k+1},\qquad \|A-A_k\|_F=\Big(\sum_{i>k}\sigma_i^2\Big)^{1/2}.$$

Both identities are tested, and the Frobenius one is also checked visually
(measured vs formula, overlaid, `np.allclose` is `True`). Further tests check that
no random or perturbed rank-$k$ matrix beats $A_k$ and that the error never increases with $k$.

Reconstruction uses `(Uk * Sk) @ Vtk` (broadcasting, $O(mk)$ instead of building
$\mathrm{diag}(S)$) and clips to $[0,255]$; casting unclipped values to `uint8` wraps around.

Storage, counted in numbers: $k(m+n+1)$, which beats $mn$ only for
$k<mn/(m+n+1)$ (break-even $k=316$ for the grayscale test image).

## 2. Energy is not perceptual quality

Energy retained is $\sum_{i\le k}\sigma_i^2/\sum_i\sigma_i^2$. On the test image (grayscale):

| target energy | $k$ | storage (numbers) |
|---|---|---|
| 90% | 15 | 4.7% |
| 95% | 57 | 18.0% |
| 99% | 208 | 65.6% |

Yet low-rank reconstructions look bad (at $k=5$ the image is a grid of coloured streaks).
$\sigma_1$ alone holds 79.6% of the energy because all pixels are positive, so the first
component is essentially mean brightness. Energy is a squared-error measure and is dominated by
smooth, bright regions; it is not a perceptual measure. This photograph is heavily textured
(foliage, rock, water), so reaching 99% of the energy takes $k=208$, which costs 65.6% of the
original storage.
(Mean-centering before the SVD is the PCA view.)

## 3. Colour: RGB vs YCbCr at equal storage

Storage in numbers is proportional to $k_y+2k_c$ for YCbCr and $3k$ for RGB, so equal storage means
$k_y+2k_c=3k$. PSNR measured in RGB space:

| $k$ (RGB) | $k_y$ | $k_c$ | storage (numbers) | PSNR RGB | PSNR YCbCr | gain |
|---|---|---|---|---|---|---|
| 2 | 4 | 1 | 0.6% | 15.85 | 16.38 | +0.54 dB |
| 5 | 11 | 2 | 1.6% | 16.79 | 17.78 | +1.00 dB |
| 10 | 20 | 5 | 3.2% | 17.88 | 18.84 | +0.96 dB |
| 20 | 40 | 10 | 6.3% | 19.09 | 20.23 | +1.14 dB |
| 40 | 80 | 20 | 12.6% | 20.56 | 22.21 | +1.65 dB |
| 80 | 160 | 40 | 25.2% | 22.67 | 25.52 | +2.85 dB |

**Finding.** Sweeping the split at a fixed budget shows an interior optimum, but where it sits
depends on the image. On this photograph (mostly green foliage, little chroma variation) the best
split is $k_c=3$ at $k=20$ ($0.15k$; 20.55 dB against 20.23 dB for the default $k_c=k/2$) and stays
at 0.15 to 0.23 of $k$ for $k=5\ldots80$; a quarter-rank chroma ($k_c=k/4$) beats RGB at all six
$k$ tested (+0.5 to +3.6 dB). On an earlier test photograph (a butterfly on an orange flower, no
longer included because of its licence) the optimum was at 0.50 to 0.61 of $k$ and $k_c=k/4$ lost
to RGB at four of six values of $k$. So there is no universal chroma-to-luma ratio: it should be
chosen per image, which is cheap because the sweep costs one SVD per plane. With $k_c=k$ (same
rank on all channels) YCbCr is 0.05 to 0.15 dB *below* RGB at every $k$ tested.

Caveat: PSNR weights all RGB errors equally. Human vision tolerates chroma error better than
luma error, so a perceptual metric such as SSIM would probably favour a smaller $k_c$. Not tested.

## 4. SVD without `np.linalg.svd`

**Power iteration** on $A^\top A$ without forming it ($v\leftarrow A^\top(Av)$, normalise). The angle
error contracts by $(\sigma_2/\sigma_1)^2$ per step, and the singular-value estimate
$\|Av\|$, whose error is quadratic in the angle, contracts like $(\sigma_2/\sigma_1)^{4i}$.
This was verified numerically (fitted factor 0.6561 = $0.9^4$ on a controlled matrix; on the
photo, $\sigma_2/\sigma_1=0.172$ and the error follows the line until it hits machine precision at
iteration 5, converged in 11). The stopping rule uses $\|v_{new}-v\|$, not $\sigma$, because a
tolerance on $\sigma$ leaves $v$ only half as accurate.

**Deflation** (subtract $\sigma u v^\top$, repeat) reproduces the 40 largest singular values to relative
error $2.9\times10^{-15}$. The iterations needed per component follow
$\ln(10^{-10})/\ln((\sigma_{j+1}/\sigma_j)^2)$ with correlation 0.996 against the measurement;
spikes are near-ties between neighbouring singular values.

**Randomized SVD** (Halko-Martinsson-Tropp): sketch $Y=A\Omega$, orthonormalise, optional power
iterations, exact SVD of the small matrix $Q^\top A$. Error relative to the Eckart-Young optimum
($1.0$ is optimal and is a lower bound):

| $k$ | deflation | randomized $q=0$ | $q=1$ | $q=2$ |
|---|---|---|---|---|
| 5 | 1.00000 | 1.1104 | 1.0021 | 1.0001 |
| 20 | 1.00000 | 1.1967 | 1.0131 | 1.0022 |
| 50 | 1.00000 | 1.2637 | 1.0331 | 1.0104 |

Timings on the author's laptop (Anaconda Intel build under Rosetta), $N\times N$ matrix with
$\sigma_i=1/i$, $k=20$, oversampling $p=10$:

| $N$ | full SVD | deflation | randomized ($q=2$) |
|---|---|---|---|
| 300 | 0.029 s | 0.108 s | 0.0050 s |
| 1000 | 0.561 s | 0.638 s | 0.0238 s |
| 2000 | 2.614 s | 2.846 s | 0.0532 s |

Absolute times and the deflation-vs-LAPACK ordering depend on the BLAS build (on another machine
deflation was about 2x slower than the full SVD); the randomized speed-up held on both.
Deflation is a teaching tool; production code uses Lanczos/ARPACK or randomized methods.

## 5. SVD vs JPEG, measured in bytes

Raw pixels cost 1 byte; SVD factors cost 4 bytes (float32) or 2 bytes (float16, singular values
kept in float32 since $\sigma_1\sim10^5$ overflows float16). Every size below is a real byte count
(JPEG: Pillow, 4:2:0, optimized Huffman tables). Raw image: 1232 KB.

| method | size | PSNR |
|---|---|---|
| JPEG q=20 | 42.8 KB | 23.38 dB |
| JPEG q=50 | 83.1 KB | 25.78 dB |
| JPEG q=75 | 128.2 KB | 28.24 dB |
| JPEG q=90 | 208.6 KB | 32.24 dB |
| SVD YCbCr $k=10$, float16 | 77.8 KB | 18.84 dB |
| SVD YCbCr $k=40$, float16 | 311.3 KB | 22.21 dB |
| SVD YCbCr $k=80$, float16 | 622.6 KB | 25.52 dB |
| SVD YCbCr $k=80$, float32 | 1244.2 KB | 25.52 dB |

At 78 KB: SVD 18.8 dB vs JPEG (q about 45, 77 KB) 25.5 dB. For the same PSNR as the float16 SVD points,
interpolated JPEG sizes are about 6 KB ($k=10$), 28 KB ($k=40$) and 77 KB ($k=80$), i.e. JPEG needs
roughly 13x, 11x and 8x fewer bytes. The gap is much smaller than on the earlier butterfly photo
(about 20 dB at equal bytes) because texture is expensive for every method.

**Why JPEG wins.** SVD exploits one *global* low-rank structure, but a photograph is not globally
low-rank: an edge or texture anywhere raises the rank everywhere, producing the streaking visible in
low-$k$ reconstructions. JPEG works on 8x8 blocks, so detail stays local; its DCT basis is fixed
(nothing to store); coefficients are quantised with perceptual weights and then entropy-coded. The
SVD stores unquantised floats with no entropy coding.

SVD remains the right tool where the data really is low-rank: recommender matrices (Phase 2),
PCA/LSA, and denoising.

## Limitations

- One image, and it is already lossy (a phone JPEG, downscaled to 740x555), which slightly
  distorts the JPEG comparison. The chroma-allocation finding and the size of the SVD-vs-JPEG gap
  both changed between the two photographs tried, so single-image numbers should not be
  generalised; results should be repeated on several lossless photographs.
- PSNR only; no SSIM or other perceptual metric.
- SVD factors are stored as raw floats. Quantising them to 8 bits and entropy-coding would narrow
  the gap with JPEG; this was not tested.
- JPEG sizes and PSNRs vary slightly between libjpeg builds (e.g. q=90: 207.7 KB / 32.07 dB on one
  machine, 208.6 KB / 32.24 dB in the notebook run).
- Timings are hardware- and BLAS-dependent.

## References

- C. Eckart, G. Young, "The approximation of one matrix by another of lower rank", Psychometrika 1936.
- L. Mirsky, "Symmetric gauge functions and unitarily invariant norms", Q. J. Math. 1960.
- N. Halko, P.-G. Martinsson, J. Tropp, "Finding structure with randomness", SIAM Review 2011.
- M. Gavish, D. Donoho, "The optimal hard threshold for singular values is $4/\sqrt3$", IEEE Trans. Inf. Theory 2014.
- L. Trefethen, D. Bau, *Numerical Linear Algebra*, SIAM 1997.
- G. Wallace, "The JPEG still picture compression standard", IEEE Trans. Consumer Electronics 1992.
