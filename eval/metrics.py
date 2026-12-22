"""Independent evaluation metrics and cost profiler.

INDEPENDENCE INVARIANT:
This module MUST NOT import from `models`, `forensics`, or `baselines` so the
evaluation checker shares zero implementation code with any evaluated method.
This invariant is enforced automatically by an AST test in `tests/test_metrics.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score


@dataclass(frozen=True)
class BinaryMaskMetrics:
    f1: float
    iou: float
    precision: float
    recall: float


@dataclass(frozen=True)
class ThresholdGapSummary:
    """Contribution D2: quantify gap between threshold-free AUC, fixed, adaptive, and oracle F1."""

    mean_pixel_auc: float
    fixed_f1: float
    adaptive_f1: float
    oracle_f1: float
    auc_minus_fixed_f1: float
    oracle_minus_fixed_f1: float
    adaptive_minus_fixed_f1: float
    gap_closed_fraction: float


@dataclass(frozen=True)
class CostProfile:
    ms_per_page_cpu: float
    ms_per_page_gpu: float | None
    num_params: int
    size_mb: float


def compute_pixel_auc(heatmap: np.ndarray, gt_mask: np.ndarray) -> float | None:
    """Compute pixel-level ROC-AUC on a single tampered page (None if single-class mask)."""
    y = np.asarray(gt_mask, dtype=bool).ravel()
    s = np.asarray(heatmap, dtype=np.float32).ravel()
    if y.all() or not y.any():
        return None
    return float(roc_auc_score(y.astype(np.int64), s))


def compute_binary_mask_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> BinaryMaskMetrics:
    """Compute F1, IoU, precision, and recall for a binary prediction against ground truth."""
    pred = np.asarray(pred_mask, dtype=bool)
    gt = np.asarray(gt_mask, dtype=bool)
    tp = float(np.logical_and(pred, gt).sum())
    fp = float(np.logical_and(pred, ~gt).sum())
    fn = float(np.logical_and(~pred, gt).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    return BinaryMaskMetrics(f1=f1, iou=iou, precision=prec, recall=rec)


def independent_fixed_mask(heatmap: np.ndarray, threshold: float, min_area_px: int = 16) -> np.ndarray:
    """Independent fixed-threshold binarization with small-component cleanup."""
    raw = (np.asarray(heatmap, dtype=np.float32) >= float(threshold)).astype(np.uint8)
    if min_area_px <= 1 or raw.sum() == 0:
        return raw.astype(bool)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    out = np.zeros_like(raw, dtype=bool)
    for lbl in range(1, num):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_area_px:
            out |= labels == lbl
    return out


def independent_oracle_f1(heatmap: np.ndarray, gt_mask: np.ndarray, n_grid: int = 45) -> float:
    """Independent oracle per-image best F1 (upper bound; never deployable)."""
    gt = np.asarray(gt_mask, dtype=bool)
    hm = np.asarray(heatmap, dtype=np.float32)
    if not gt.any():
        return 0.0
    lo, hi = float(hm.min()), float(hm.max())
    if hi <= lo + 1e-6:
        return 0.0
    best = 0.0
    gt_sum = float(gt.sum())
    for t in np.linspace(lo, hi, n_grid):
        pred = hm >= t
        tp = float(np.logical_and(pred, gt).sum())
        denom = float(pred.sum()) + gt_sum
        f1 = (2.0 * tp) / denom if denom > 0 else 0.0
        if f1 > best:
            best = f1
    return float(best)


def compute_image_auroc(scores: list[float], is_tampered: list[bool]) -> float:
    """Compute image-level detection AUROC across pristine and tampered pages."""
    y = np.asarray(is_tampered, dtype=np.int64)
    if len(np.unique(y)) < 2:
        return 0.5
    return float(roc_auc_score(y, np.asarray(scores, dtype=np.float64)))


def compute_pristine_false_alarm_rate(
    pristine_masks: list[np.ndarray],
    min_alarm_pixels: int = 20,
) -> float:
    """Fraction of pristine pages with >= `min_alarm_pixels` predicted positive."""
    if not pristine_masks:
        return 0.0
    alarms = sum(1 for m in pristine_masks if int(np.asarray(m, dtype=bool).sum()) >= min_alarm_pixels)
    return float(alarms / len(pristine_masks))


def compute_threshold_gap_bundle(
    pixel_aucs: list[float],
    fixed_f1s: list[float],
    adaptive_f1s: list[float],
    oracle_f1s: list[float],
) -> ThresholdGapSummary:
    """Summarize D2 threshold gap and fraction of (oracle - fixed) closed by adaptive."""
    mean_auc = float(np.mean(pixel_aucs)) if pixel_aucs else 0.5
    fixed_f1 = float(np.mean(fixed_f1s)) if fixed_f1s else 0.0
    adaptive_f1 = float(np.mean(adaptive_f1s)) if adaptive_f1s else 0.0
    oracle_f1 = float(np.mean(oracle_f1s)) if oracle_f1s else 0.0
    oracle_gap = oracle_f1 - fixed_f1
    adapt_gain = adaptive_f1 - fixed_f1
    gap_closed = float(adapt_gain / oracle_gap) if oracle_gap > 1e-6 else 0.0
    return ThresholdGapSummary(
        mean_pixel_auc=mean_auc,
        fixed_f1=fixed_f1,
        adaptive_f1=adaptive_f1,
        oracle_f1=oracle_f1,
        auc_minus_fixed_f1=mean_auc - fixed_f1,
        oracle_minus_fixed_f1=oracle_gap,
        adaptive_minus_fixed_f1=adapt_gain,
        gap_closed_fraction=gap_closed,
    )


def profile_detector_cost(detector: Any, sample_img_rgb: np.ndarray, n_runs: int = 3) -> CostProfile:
    """Measure per-page inference time and approximate parameter count / weight size."""
    # Warm-up
    _ = detector.predict_heatmap(sample_img_rgb)
    t0 = time.perf_counter()
    for _ in range(max(1, n_runs)):
        _ = detector.predict_heatmap(sample_img_rgb)
    elapsed_ms = ((time.perf_counter() - t0) / max(1, n_runs)) * 1000.0

    num_params = 0
    model = getattr(detector, "model", None)
    if model is not None and hasattr(model, "parameters"):
        num_params = int(sum(int(p.numel()) for p in model.parameters()))
    size_mb = (num_params * 4) / (1024.0 * 1024.0)
    return CostProfile(
        ms_per_page_cpu=float(elapsed_ms),
        ms_per_page_gpu=None,
        num_params=num_params,
        size_mb=float(size_mb),
    )
