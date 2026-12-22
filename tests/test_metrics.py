"""Tests for eval/metrics.py (including strict independence AST check)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from eval.metrics import (
    compute_binary_mask_metrics,
    compute_image_auroc,
    compute_pixel_auc,
    compute_pristine_false_alarm_rate,
    compute_threshold_gap_bundle,
    independent_fixed_mask,
    independent_oracle_f1,
    profile_detector_cost,
)


def test_metrics_does_not_import_methods_or_forensics() -> None:
    """Hard rule: eval/metrics.py must be independent of models/, forensics/, baselines/."""
    tree = ast.parse(Path("eval/metrics.py").read_text(encoding="utf-8"))
    forbidden_roots = {"models", "forensics", "baselines"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_roots
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden_roots


def test_pixel_auc_and_binary_metrics() -> None:
    gt = np.zeros((32, 32), dtype=bool)
    gt[8:20, 8:20] = True
    hm = np.where(gt, 0.9, 0.1).astype(np.float32)
    assert compute_pixel_auc(hm, gt) == 1.0
    assert compute_pixel_auc(hm, np.zeros_like(gt)) is None

    bm = compute_binary_mask_metrics(independent_fixed_mask(hm, 0.5), gt)
    assert bm.f1 == 1.0 and bm.iou == 1.0
    assert independent_oracle_f1(hm, gt) > 0.99


def test_threshold_gap_and_far() -> None:
    gap = compute_threshold_gap_bundle([0.9], [0.4], [0.7], [0.8])
    assert np.isclose(gap.auc_minus_fixed_f1, 0.5)
    assert np.isclose(gap.oracle_minus_fixed_f1, 0.4)
    assert np.isclose(gap.gap_closed_fraction, 0.75)

    p1 = np.zeros((32, 32), dtype=bool)
    p2 = np.zeros((32, 32), dtype=bool)
    p2[:5, :5] = True  # 25 pixels >= 20
    assert compute_pristine_false_alarm_rate([p1, p2], min_alarm_pixels=20) == 0.5
    assert compute_image_auroc([0.1, 0.2, 0.8, 0.9], [False, False, True, True]) == 1.0


def test_profile_detector_cost() -> None:
    class Dummy:
        def predict_heatmap(self, img: np.ndarray) -> np.ndarray:
            return np.zeros(img.shape[:2], dtype=np.float32)

    prof = profile_detector_cost(Dummy(), np.zeros((32, 32, 3), dtype=np.uint8), n_runs=2)
    assert prof.ms_per_page_cpu >= 0.0
    assert prof.num_params == 0
