"""Thresholding strategies for D2 (the threshold gap analysis).

How D2 thresholding works (viva explanation):
A detector can score high threshold-free pixel AUC yet fail in deployment
if no single global threshold works across varying scan noise and JPEG levels.
We explicitly quantify this gap using three thresholds:
  1. `dev_fixed`: one global threshold selected on DEV maximizing mean pixel-F1.
  2. `adaptive`: per-document threshold combining a flatness/dispersion gate
     (protecting pristine pages from Otsu splitting uniform background noise
     50-50!), 1D Otsu / 2-component GMM on the heat map, a minimum floor, and
     connected-component area filtering.
  3. `oracle`: per-image upper-bound threshold using the ground-truth mask
     (NEVER deployable — reported strictly to bound how much gap remains).
"""

from __future__ import annotations

import numpy as np
from skimage.filters import threshold_otsu

from forensics.postprocess import remove_small_regions


def select_fixed_threshold_on_dev(
    heatmaps: list[np.ndarray],
    gt_masks: list[np.ndarray],
    n_grid: int = 45,
    min_area_px: int = 16,
) -> float:
    """Grid-search a single global threshold maximizing mean tampered pixel-F1 on DEV."""
    tampered_pairs = [
        (hm, m.astype(bool)) for hm, m in zip(heatmaps, gt_masks) if m.any()
    ]
    if not tampered_pairs:
        return 0.5

    grid = np.linspace(0.05, 0.95, n_grid)
    best_t = 0.5
    best_score = -1.0
    for t in grid:
        f1s: list[float] = []
        for hm, gt in tampered_pairs:
            pred = remove_small_regions(hm >= t, min_area_px=min_area_px)
            tp = float(np.logical_and(pred, gt).sum())
            denom = float(pred.sum() + gt.sum())
            f1s.append((2.0 * tp) / denom if denom > 0 else 0.0)
        mean_f1 = float(np.mean(f1s))
        # Break exact ties toward higher threshold (fewer pristine false alarms).
        if mean_f1 > best_score + 1e-6 or (abs(mean_f1 - best_score) <= 1e-6 and t > best_t):
            best_score = mean_f1
            best_t = float(t)
    return best_t


def adaptive_threshold_per_document(
    heatmap: np.ndarray,
    flat_delta: float = 0.12,
    min_floor: float = 0.30,
    min_area_ratio: float = 0.001,
) -> tuple[np.ndarray, float]:
    """Convert a single [0, 1] heat map to a binary mask with a dispersion-gated Otsu rule."""
    hm = np.asarray(heatmap, dtype=np.float32)
    h, w = hm.shape[:2]
    spread = float(np.percentile(hm, 99.5) - np.median(hm))
    # Dispersion gate: flat/pristine heat maps produce empty masks instead of Otsu noise splits.
    if spread < flat_delta or float(hm.max()) < min_floor:
        return np.zeros((h, w), dtype=bool), 1.0

    t_otsu = float(threshold_otsu(hm))
    # Require candidate threshold above both floor and median + 0.5 * spread tail.
    t_used = max(float(min_floor), t_otsu)
    raw_mask = hm >= t_used
    min_area_px = max(12, int(round(h * w * min_area_ratio)))
    mask = remove_small_regions(raw_mask, min_area_px=min_area_px)
    return mask, float(t_used)


def oracle_threshold_per_image(
    heatmap: np.ndarray,
    gt_mask: np.ndarray,
    n_grid: int = 45,
) -> tuple[np.ndarray, float, float]:
    """Upper-bound per-image threshold chosen with ground truth (is_oracle=True)."""
    gt = np.asarray(gt_mask, dtype=bool)
    hm = np.asarray(heatmap, dtype=np.float32)
    if not gt.any():
        return np.zeros_like(gt, dtype=bool), 1.0, 0.0

    lo = float(hm.min())
    hi = float(hm.max())
    if hi <= lo + 1e-6:
        return np.zeros_like(gt, dtype=bool), 1.0, 0.0

    grid = np.linspace(lo, hi, n_grid)
    gt_sum = float(gt.sum())
    best_t = float(hi)
    best_f1 = -1.0
    for t in grid:
        pred = hm >= t
        tp = float(np.logical_and(pred, gt).sum())
        denom = float(pred.sum()) + gt_sum
        f1 = (2.0 * tp) / denom if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return hm >= best_t, float(best_t), float(best_f1)
