"""
Phase 1: computing the truncated SVD without np.linalg.svd.

Three algorithms, all returning factors in the same convention as
svd_compress.truncated_svd:  Uk (m, k),  Sk (k,),  Vtk (k, n).

  power_iteration    top singular triplet (u1, s1, v1) of A.
  svd_deflation      top-k triplets: power iteration, subtract s u v^T, repeat.
  randomized_svd     Halko-Martinsson-Tropp: sketch the range of A with a random
                     matrix, then do an exact SVD of the small projected matrix.

Complexity for A of shape (m, n):
  full SVD (np.linalg.svd)   O(m n min(m, n))
  power_iteration            O(m n) per iteration (two mat-vecs)
  svd_deflation              O(k * T * m n),  T = iterations per component
  randomized_svd             O(m n (k + p) (2q + 2)) + O((m + n)(k + p)^2)

Nothing here ever forms A^T A: that would square the condition number and cost
O(m n^2). We apply A and A^T to vectors instead (v <- A^T (A v)).
"""
import numpy as np


def _check(A, k=None):
    A = np.asarray(A, dtype=float)
    if A.ndim != 2:
        raise ValueError(f"A must be 2D, got {A.ndim}D")
    if k is not None and not (1 <= k <= min(A.shape)):
        raise ValueError(f"k must satisfy 1 <= k <= {min(A.shape)}, got {k}")
    return A


def power_iteration(A, max_iter=5000, tol=1e-10, rng=None):
    """Top singular triplet of A by power iteration on A^T A.

    Iterates  v <- A^T A v / ||A^T A v||  from a random start.
    Stops when ||v_new - v|| <= tol (the iterate itself, not the singular
    value: sigma = ||A v|| has error ~ (angle error)^2, so a tolerance on sigma
    would leave v only half as accurate as it looks).

    Returns (u, s, v, history) with
        s        estimate of sigma_1,
        u, v     unit vectors with A v = s u,
        history  array of the sigma estimate ||A v_i|| at each iteration
                 (len(history) = iterations used; == max_iter means not converged).

    The sign of (u, v) is arbitrary: (-u, -v) is an equally valid pair.
    Convergence rate: the component of v along v_2 shrinks by (sigma_2/sigma_1)^2
    per iteration. If sigma_1 ~ sigma_2 this is very slow.
    """
    A = _check(A)
    m, n = A.shape
    rng = np.random.default_rng(rng)
    v = rng.standard_normal(n)
    v /= np.linalg.norm(v)
    hist = []
    for _ in range(max_iter):
        Av = A @ v
        hist.append(np.linalg.norm(Av))
        w = A.T @ Av
        nw = np.linalg.norm(w)
        if nw == 0.0:                       # v is in the null space of A (or A == 0)
            return np.zeros(m), 0.0, v, np.array(hist)
        v_new = w / nw
        done = np.linalg.norm(v_new - v) <= tol
        v = v_new
        if done:
            break
    Av = A @ v
    s = float(np.linalg.norm(Av))
    u = Av / s if s > 0 else np.zeros(m)
    return u, s, v, np.array(hist)


def svd_deflation(A, k, max_iter=5000, tol=1e-10, rng=None, return_iters=False):
    """Top-k SVD by repeated power iteration with explicit deflation.

    R <- A;  for j = 1..k:  (u_j, s_j, v_j) = power_iteration(R);  R <- R - s_j u_j v_j^T.

    Cost O(k T m n) plus k rank-one updates of the full m x n residual.
    Weakness: every error in (u_j, s_j, v_j) is baked into R, so later triplets
    inherit it and orthogonality to earlier ones degrades; with close singular
    values T explodes. This is why practical code uses block/subspace methods
    or Lanczos instead.
    """
    A = _check(A, k)
    m, n = A.shape
    rng = np.random.default_rng(rng)
    R = A.copy()
    U = np.zeros((m, k))
    S = np.zeros(k)
    Vt = np.zeros((k, n))
    iters = []
    for j in range(k):
        u, s, v, hist = power_iteration(R, max_iter=max_iter, tol=tol, rng=rng)
        U[:, j], S[j], Vt[j, :] = u, s, v
        iters.append(len(hist))
        R -= s * np.outer(u, v)
    if return_iters:
        return U, S, Vt, iters
    return U, S, Vt


def randomized_svd(A, k, p=10, q=2, rng=None):
    """Randomized truncated SVD (Halko, Martinsson, Tropp 2011, Alg. 4.4 + 5.1).

    1. Omega ~ N(0,1) of shape (n, l), l = k + p  (p = oversampling).
    2. Y = A Omega;  Q = orth(Y).  Q approximately spans the top-k left singular space.
    3. q power iterations  Q <- orth(A orth(A^T Q))  sharpen the spectrum:
       singular values sigma_i become sigma_i^(2q+1), so a slow decay becomes
       fast. We re-orthonormalize after EVERY multiplication; without it the
       columns all collapse onto the dominant direction in floating point.
    4. B = Q^T A  (l x n, small);  exact SVD  B = Ub S Vt.
    5. U = Q Ub.  Return the top k.

    Expected error (HMT Thm 10.6, q = 0): E||A - QQ^T A||_2 <= (1 + sqrt(k/(p-1))) sigma_{k+1}
    + (e sqrt(k+p)/p) (sum_{j>k} sigma_j^2)^(1/2); each power iteration shrinks the
    sigma_{k+1} factor's excess by a power 1/(2q+1).
    """
    A = _check(A, k)
    m, n = A.shape
    rng = np.random.default_rng(rng)
    l = min(k + p, min(m, n))
    Omega = rng.standard_normal((n, l))
    Q, _ = np.linalg.qr(A @ Omega)
    for _ in range(q):
        Z, _ = np.linalg.qr(A.T @ Q)
        Q, _ = np.linalg.qr(A @ Z)
    B = Q.T @ A
    Ub, S, Vt = np.linalg.svd(B, full_matrices=False)
    U = Q @ Ub
    return U[:, :k], S[:k], Vt[:k, :]
