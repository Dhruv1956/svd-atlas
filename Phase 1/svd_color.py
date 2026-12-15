"""
Phase 1: colour image compression with truncated SVD.

Two strategies:
  * RGB   : compress the R, G and B channels separately with the same k.
  * YCbCr : convert to luma (Y) + two chroma channels (Cb, Cr), compress Y with
            a larger rank and Cb/Cr with a smaller one, convert back.

Why YCbCr can win: Y carries most of the energy and the edges, so it deserves
more rank than Cb and Cr. Measured on the two test photographs tried: YCbCr
with the SAME rank on all three channels is no better than RGB (0.05 to 0.15 dB
below it on the final photo), and the whole gain comes from allocating
unequally. The best chroma rank depends on the image: about 0.5-0.6 of the RGB
rank k on a photo with strong colour, 0.15-0.23 k on a mostly green photo. So
there is no universal ratio; sweep k_c per image (see README, section 3).

All functions take/return numpy arrays of shape (m, n, 3), dtype uint8,
except where stated.
"""
import numpy as np
from PIL import Image

from svd_compress import compress, storage_count


def psnr(a, b, peak=255.0):
    """Peak signal-to-noise ratio in dB (higher is better, inf if identical)."""
    mse = np.mean((np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) ** 2)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(peak ** 2 / mse))


def compress_channels(X, ks):
    """Compress every channel of X (m, n, c) with rank ks[i]; ks may be one int."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 3:
        raise ValueError(f"X must be (m, n, c), got shape {X.shape}")
    c = X.shape[2]
    if np.isscalar(ks):
        ks = [ks] * c
    if len(ks) != c:
        raise ValueError(f"need {c} ranks, got {len(ks)}")
    return np.stack([compress(X[:, :, i], int(ks[i])) for i in range(c)], axis=2)


def compress_rgb(img, k):
    """Same rank k for R, G, B. img is a PIL image. Returns uint8 (m, n, 3)."""
    arr = np.asarray(img.convert("RGB"), dtype=float)
    return np.rint(compress_channels(arr, k)).astype(np.uint8)


def compress_ycbcr(img, k_y, k_c):
    """Rank k_y for Y and k_c for Cb and Cr. img is a PIL image. Returns RGB uint8."""
    ycc = np.asarray(img.convert("YCbCr"), dtype=float)
    out = np.rint(compress_channels(ycc, [k_y, k_c, k_c])).astype(np.uint8)
    bands = [Image.fromarray(out[:, :, i]) for i in range(3)]
    return np.asarray(Image.merge("YCbCr", bands).convert("RGB"))


def storage_rgb(m, n, k):
    """Floats stored by the RGB scheme: three rank-k factorizations."""
    return 3 * storage_count(m, n, k)


def storage_ycbcr(m, n, k_y, k_c):
    """Floats stored by the YCbCr scheme: one rank-k_y plus two rank-k_c."""
    return storage_count(m, n, k_y) + 2 * storage_count(m, n, k_c)


def equal_storage_ranks(k, m, n, chroma_fraction=2):
    """YCbCr ranks (k_y, k_c) that use exactly the storage of RGB at rank k.

    Storage is proportional to k_y + 2 k_c, so matching RGB means
    k_y + 2 k_c = 3 k. We set k_c = max(1, k // chroma_fraction) and give the
    rest to luma, capped at min(m, n).
    """
    k_c = max(1, k // chroma_fraction)     # default 2: a middle-of-the-road choice, tune per image
    k_y = min(3 * k - 2 * k_c, min(m, n))
    return k_y, k_c
