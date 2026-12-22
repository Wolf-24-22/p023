"""Tests for forensics/threshold.py."""

from __future__ import annotations

import numpy as np

from forensics.threshold import (
    adaptive_threshold_per_document,
    oracle_threshold_per_image,
    select_fixed_threshold_on_dev,
)


def test_adaptive_rejects_flat_pristine_heatmap() -> None:
    flat = np.full((64, 64), 0.12, dtype=np.float32)
    mask, t_used = adaptive_threshold_per_document(flat)
    assert not mask.any()
    assert t_used == 1.0


def test_adaptive_segments_strong_bimodal_edit() -> None:
    hm = np.full((80, 80), 0.08, dtype=np.float32)
    hm[20:50, 20:55] = 0.85
    mask, t_used = adaptive_threshold_per_document(hm)
    assert 0.30 <= t_used <= 0.85
    assert mask[25:45, 25:50].all()
    assert not mask[:10, :10].any()


def test_fixed_and_oracle_thresholds() -> None:
    gt = np.zeros((64, 64), dtype=bool)
    gt[16:40, 16:40] = True
    hm = np.where(gt, 0.78, 0.10).astype(np.float32)
    t_dev = select_fixed_threshold_on_dev([hm], [gt], min_area_px=16)
    assert 0.15 <= t_dev <= 0.80
    mask_o, t_o, f1_o = oracle_threshold_per_image(hm, gt)
    assert mask_o.shape == gt.shape
    assert f1_o > 0.99
    assert 0.10 <= t_o <= 0.78
