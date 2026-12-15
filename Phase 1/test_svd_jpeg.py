"""
Tests for svd_jpeg.py.   Run:  pytest -v
"""
import numpy as np
import pytest
from PIL import Image

from svd_color import psnr
from svd_jpeg import raw_bytes, jpeg_roundtrip, svd_ycbcr_roundtrip

M, N = 48, 64
yy, xx = np.mgrid[0:M, 0:N]
RGB = np.stack([
    120 + 80 * np.sin(xx / 9.0),
    120 + 80 * np.cos(yy / 7.0),
    120 + 60 * np.sin((xx + yy) / 11.0),
], axis=2).astype(np.uint8)
IMG = Image.fromarray(RGB)


def test_raw_bytes():
    assert raw_bytes(IMG) == M * N * 3


def test_jpeg_shape_and_type():
    nbytes, out = jpeg_roundtrip(IMG, 75)
    assert out.shape == (M, N, 3) and out.dtype == np.uint8 and nbytes > 0


def test_jpeg_size_increases_with_quality():
    sizes = [jpeg_roundtrip(IMG, q)[0] for q in (10, 50, 90)]
    assert sizes[0] < sizes[1] < sizes[2]


def test_jpeg_psnr_increases_with_quality():
    p = [psnr(RGB, jpeg_roundtrip(IMG, q)[1]) for q in (10, 50, 90)]
    assert p[0] < p[1] < p[2]


def test_svd_shape_type_and_byte_count():
    nbytes, out = svd_ycbcr_roundtrip(IMG, 10, 4)
    assert out.shape == (M, N, 3) and out.dtype == np.uint8
    # float32 U and Vt, float32 S:  (m+n+1) k floats per channel * 4 bytes
    assert nbytes == 4 * ((M + N + 1) * 10 + 2 * (M + N + 1) * 4)


def test_float16_halves_the_factor_bytes():
    b32, _ = svd_ycbcr_roundtrip(IMG, 10, 4, dtype=np.float32)
    b16, _ = svd_ycbcr_roundtrip(IMG, 10, 4, dtype=np.float16)
    sv_bytes = 4 * (10 + 4 + 4)                      # singular values stay float32
    assert b16 - sv_bytes == (b32 - sv_bytes) // 2


def test_float16_has_no_overflow_on_bright_image():
    bright = Image.fromarray(np.full((400, 500, 3), 250, dtype=np.uint8))
    _, out = svd_ycbcr_roundtrip(bright, 2, 1, dtype=np.float16)
    assert np.abs(out.astype(int) - 250).max() <= 3  # sigma_1 ~ 1e5 would be inf in float16


def test_float16_close_to_float32_quality():
    _, a = svd_ycbcr_roundtrip(IMG, 10, 4, dtype=np.float32)
    _, b = svd_ycbcr_roundtrip(IMG, 10, 4, dtype=np.float16)
    assert abs(psnr(RGB, a) - psnr(RGB, b)) < 0.5


def test_svd_psnr_increases_with_rank():
    p = [psnr(RGB, svd_ycbcr_roundtrip(IMG, ky, kc)[1]) for ky, kc in [(2, 1), (6, 3), (16, 8)]]
    assert p[0] < p[1] < p[2]
