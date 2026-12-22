"""Tests for features/handcrafted.py."""

from __future__ import annotations

import numpy as np

from data.scan_sim import jpeg_recompress
from features.handcrafted import (
    compute_dct_grid_map,
    compute_ela_map,
    compute_resampling_map,
    compute_srm_residual_maps,
)


def _synth_doc_rgb() -> np.ndarray:
    rng = np.random.default_rng(1)
    img = np.full((128, 128, 3), 240, dtype=np.uint8)
    img[20:40, 20:100] = 30
    img = np.clip(img.astype(np.int32) + rng.integers(-3, 4, size=img.shape), 0, 255).astype(np.uint8)
    return jpeg_recompress(img, quality=85)


def test_ela_map_shape_and_nonneg() -> None:
    img = _synth_doc_rgb()
    ela = compute_ela_map(img, quality=90)
    assert ela.shape == (128, 128)
    assert ela.dtype == np.float32
    assert float(ela.min()) >= 0.0
    assert np.isfinite(ela).all()


def test_dct_grid_map_shape_and_finite() -> None:
    img = _synth_doc_rgb()
    grid = compute_dct_grid_map(img, window=32, stride=16)
    assert grid.shape == (128, 128)
    assert np.isfinite(grid).all()


def test_resampling_map_shape_and_finite() -> None:
    img = _synth_doc_rgb()
    rs = compute_resampling_map(img, window=32, stride=16)
    assert rs.shape == (128, 128)
    assert np.isfinite(rs).all()


def test_srm_residual_maps_detect_variance_shift() -> None:
    img = np.full((128, 128, 3), 235, dtype=np.uint8)
    rng = np.random.default_rng(9)
    # Add high noise to bottom-right patch only.
    img[64:112, 64:112] = np.clip(
        235 + rng.normal(0, 12, size=(48, 48, 3)), 0, 255
    ).astype(np.uint8)
    stack, dev = compute_srm_residual_maps(img, var_window=15)
    assert stack.shape == (128, 128, 3)
    assert dev.shape == (128, 128)
    assert float(dev[72:104, 72:104].mean()) > float(dev[10:50, 10:50].mean()) + 2.0
