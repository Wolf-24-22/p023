"""Tests for forensics/postprocess.py."""

from __future__ import annotations

import numpy as np

from forensics.postprocess import morphological_close, remove_small_regions, smooth_heatmap


def test_smooth_heatmap_bounds() -> None:
    hm = np.zeros((64, 64), dtype=np.float32)
    hm[20:40, 20:40] = 1.0
    out = smooth_heatmap(hm, sigma=2.0)
    assert out.shape == hm.shape
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


def test_remove_small_regions_and_close() -> None:
    mask = np.zeros((64, 64), dtype=bool)
    mask[5:7, 5:7] = True  # area 4 (should drop)
    mask[20:40, 20:40] = True  # area 400 (keep)
    mask[30, 30] = False  # pinhole (close)

    cleaned = remove_small_regions(mask, min_area_px=20)
    assert not cleaned[5:7, 5:7].any()
    assert cleaned[20:25, 20:25].all()

    closed = morphological_close(cleaned, kernel_size=5)
    assert bool(closed[30, 30]) is True
