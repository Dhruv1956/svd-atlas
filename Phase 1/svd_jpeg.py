"""
Phase 1: an honest SVD-vs-JPEG comparison, measured in BYTES.

Earlier steps counted storage in numbers (k(m+n+1)). That hides a factor:
raw pixels are 1 byte each, but SVD factors are floats (4 bytes as float32,
2 as float16). Here every method is charged the bytes it would really occupy.

  jpeg_roundtrip(img, quality)          -> (bytes, decoded RGB uint8)
  svd_ycbcr_roundtrip(img, k_y, k_c)    -> (bytes, decoded RGB uint8)
  raw_bytes(img)                        -> m * n * 3
"""
import io
import numpy as np
from PIL import Image

from svd_compress import truncated_svd, reconstruct


def raw_bytes(img):
    """Bytes of the uncompressed 8-bit RGB image."""
    w, h = img.size
    return w * h * 3


def jpeg_roundtrip(img, quality, subsampling=2):
    """Encode with Pillow's JPEG encoder and decode again.

    subsampling=2 is 4:2:0 (chroma at quarter resolution), the usual default.
    Returns (size in bytes of the JPEG file, decoded RGB array).
    """
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=int(quality),
                            optimize=True, subsampling=subsampling)
    data = buf.getvalue()
    out = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    return len(data), out


def svd_ycbcr_roundtrip(img, k_y, k_c, dtype=np.float32):
    """Rank-k_y on Y, rank-k_c on Cb and Cr; factors STORED as `dtype`.

    U and V^T are cast to `dtype` (this really loses precision, and the
    reconstruction uses the cast values). The singular values stay float32:
    sigma_1 of a bright channel is ~1e5, which overflows float16 (max 65504).
    Returns (bytes of the factors, decoded RGB array).
    """
    ycc = np.asarray(img.convert("YCbCr"), dtype=float)
    ranks = [k_y, k_c, k_c]
    itemsize = np.dtype(dtype).itemsize
    nbytes = 0
    planes = []
    for i in range(3):
        U, S, Vt = truncated_svd(ycc[:, :, i], int(ranks[i]))
        U, Vt = U.astype(dtype), Vt.astype(dtype)
        S = S.astype(np.float32)
        nbytes += (U.size + Vt.size) * itemsize + S.size * 4
        plane = reconstruct(U.astype(float), S.astype(float), Vt.astype(float))
        planes.append(np.rint(plane).astype(np.uint8))
    bands = [Image.fromarray(p) for p in planes]
    return nbytes, np.asarray(Image.merge("YCbCr", bands).convert("RGB"))
