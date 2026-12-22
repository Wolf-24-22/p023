"""Tests for baselines/noise_variance.py."""

from __future__ import annotations

import numpy as np

from baselines.noise_variance import NoiseVarianceDetector


def test_noise_variance_detector_calibrates_and_predicts() -> None:
    rng = np.random.default_rng(4)
    img = np.clip(240 + rng.normal(0, 2, size=(64, 64, 3)), 0, 255).astype(np.uint8)
    det = NoiseVarianceDetector(var_window=15)
    det.fit_calibration([img])
    hm = det.predict_heatmap(img)
    assert hm.shape == (64, 64)
    assert float(hm.min()) >= 0.0 and float(hm.max()) <= 1.0
