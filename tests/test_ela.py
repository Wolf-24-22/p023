"""Tests for baselines/ela.py."""

from __future__ import annotations

import numpy as np

from baselines.ela import ELADetector
from data.scan_sim import jpeg_recompress


def test_ela_detector_calibrates_and_predicts() -> None:
    img = jpeg_recompress(np.full((64, 64, 3), 240, dtype=np.uint8), quality=85)
    det = ELADetector(quality=90)
    det.fit_calibration([img])
    hm = det.predict_heatmap(img)
    assert hm.shape == (64, 64)
    assert float(hm.min()) >= 0.0 and float(hm.max()) <= 1.0
