"""
Tests for svd_color.py.   Run:  pytest -v
"""
import numpy as np
import pytest
from PIL import Image

from svd_color import (
    psnr, compress_channels, compress_rgb, compress_ycbcr,
    storage_rgb, storage_ycbcr, equal_storage_ranks,
)

# smooth synthetic colour image (no saturated noise, so colour-space round trips are tame)
M, N = 48, 64
yy, xx = np.mgrid[0:M, 0:N]
RGB = np.stack([
    120 + 80 * np.sin(xx / 9.0),
    120 + 80 * np.cos(yy / 7.0),
    120 + 60 * np.sin((xx + yy) / 11.0),
], axis=2).astype(np.uint8)
IMG = Image.fromarray(RGB)


def test_psnr_identical_is_inf():
    assert psnr(RGB, RGB) == float("inf")


def test_psnr_known_value():
    a = np.zeros((10, 10))
    b = np.full((10, 10), 5.0)          # mse = 25
    assert np.isclose(psnr(a, b), 10 * np.log10(255 ** 2 / 25))


def test_compress_channels_shape_and_validation():
    out = compress_channels(RGB, 5)
    assert out.shape == RGB.shape
    with pytest.raises(ValueError):
        compress_channels(RGB, [5, 5])           # wrong number of ranks
    with pytest.raises(ValueError):
        compress_channels(RGB[:, :, 0], 5)       # not 3D


def test_rgb_output_type_and_shape():
    out = compress_rgb(IMG, 6)
    assert out.shape == (M, N, 3) and out.dtype == np.uint8


def test_rgb_full_rank_is_lossless():
    out = compress_rgb(IMG, min(M, N))
    assert np.array_equal(out, RGB)


def test_rgb_psnr_improves_with_k():
    scores = [psnr(RGB, compress_rgb(IMG, k)) for k in (1, 3, 8, 20)]
    assert all(scores[i] < scores[i + 1] for i in range(len(scores) - 1))


def test_ycbcr_output_type_and_shape():
    out = compress_ycbcr(IMG, 10, 3)
    assert out.shape == (M, N, 3) and out.dtype == np.uint8


def test_ycbcr_full_rank_is_nearly_lossless():
    """Only the YCbCr <-> RGB rounding remains, a few grey levels at most."""
    out = compress_ycbcr(IMG, min(M, N), min(M, N))
    assert np.max(np.abs(out.astype(int) - RGB.astype(int))) <= 4


def test_storage_formulas():
    assert storage_rgb(100, 200, 10) == 3 * 10 * 301
    assert storage_ycbcr(100, 200, 20, 5) == 20 * 301 + 2 * 5 * 301


@pytest.mark.parametrize("k", [4, 8, 20, 50])
def test_equal_storage_ranks_match_rgb_budget(k):
    k_y, k_c = equal_storage_ranks(k, 500, 700)
    assert storage_ycbcr(500, 700, k_y, k_c) == storage_rgb(500, 700, k)
    assert k_y > k_c >= 1


def test_equal_storage_ranks_cap_luma_rank():
    k_y, k_c = equal_storage_ranks(40, 50, 60)       # 3*40 - 2*10 = 100 > 50
    assert k_y == 50
