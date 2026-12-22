"""Tests for eval/zero_shot.py."""

from __future__ import annotations

import numpy as np

from data.doctamper import ExternalForgerySample
from eval.zero_shot import evaluate_zero_shot_samples


class _OracleLikeDet:
    def __init__(self, mask: np.ndarray) -> None:
        self._mask = mask

    def predict_heatmap(self, img_rgb: np.ndarray) -> np.ndarray:
        return np.where(self._mask, 0.9, 0.1).astype(np.float32)


def test_zero_shot_empty_reports_h1() -> None:
    res = evaluate_zero_shot_samples({}, {}, [], "DocTamper")
    assert res["status"] == "NOT_AVAILABLE_H1"


def test_zero_shot_evaluates_mock_samples() -> None:
    gt = np.zeros((32, 32), dtype=bool)
    gt[8:20, 8:20] = True
    smp = [
        ExternalForgerySample("t1", "mock", "s", np.zeros((32, 32, 3), dtype=np.uint8), gt, True, "g1"),
        ExternalForgerySample("p1", "mock", "s", np.zeros((32, 32, 3), dtype=np.uint8), np.zeros((32, 32), bool), False, "g2"),
    ]
    res = evaluate_zero_shot_samples({"D": _OracleLikeDet(gt)}, {"D": 0.5}, smp, "mock")
    assert res["status"] == "EVALUATED"
    assert res["detectors"]["D"]["mean_pixel_auc"] == 1.0
