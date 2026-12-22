"""Tests for baselines/jpeg_grid.py."""

from __future__ import annotations

import numpy as np

from baselines.jpeg_grid import JPEGGridDetector
from data.scan_sim import jpeg_recompress


def test_jpeg_grid_detector_calibrates_and_predicts() -> None:
    img = jpeg_recompress(np.full((64, 64, 3), 235, dtype=np.uint8), quality=80)
    det = JPEGGridDetector(window=32, stride=16)
    det.fit_calibration([img])
    hm = det.predict_heatmap(img)
    assert hm.shape == (64, 64)
    assert float(hm.min()) >= 0.0 and float(hm.max()) <= 1.0
