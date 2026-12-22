"""D3 zero-shot evaluation on public forged-document datasets (DocTamper, Find-It-Again!)."""

from __future__ import annotations

from typing import Any

import numpy as np

from data.doctamper import ExternalForgerySample
from eval.metrics import (
    compute_binary_mask_metrics,
    compute_image_auroc,
    compute_pixel_auc,
    independent_fixed_mask,
    independent_oracle_f1,
)
from forensics.inconsistency import page_tamper_score
from forensics.threshold import adaptive_threshold_per_document


def evaluate_zero_shot_samples(
    detectors: dict[str, Any],
    fixed_thresholds: dict[str, float],
    samples: list[ExternalForgerySample],
    dataset_label: str,
) -> dict[str, Any]:
    """Evaluate already-trained detectors zero-shot (no tuning on external data)."""
    if not samples:
        return {"dataset": dataset_label, "status": "NOT_AVAILABLE_H1", "n_samples": 0, "detectors": {}}

    results: dict[str, dict[str, float]] = {}
    for det_name, det in detectors.items():
        t_fix = float(fixed_thresholds.get(det_name, 0.5))
        aucs: list[float] = []
        fix_f1s: list[float] = []
        adp_f1s: list[float] = []
        ora_f1s: list[float] = []
        img_scores: list[float] = []
        img_labels: list[bool] = []
        for s in samples:
            hm = det.predict_heatmap(s.image_rgb)
            img_scores.append(page_tamper_score(hm))
            img_labels.append(bool(s.is_tampered))
            if s.is_tampered and s.gt_mask.any():
                auc = compute_pixel_auc(hm, s.gt_mask)
                if auc is not None:
                    aucs.append(auc)
                fix_f1s.append(compute_binary_mask_metrics(independent_fixed_mask(hm, t_fix), s.gt_mask).f1)
                amask, _ = adaptive_threshold_per_document(hm)
                adp_f1s.append(compute_binary_mask_metrics(amask, s.gt_mask).f1)
                ora_f1s.append(independent_oracle_f1(hm, s.gt_mask, n_grid=25))
        results[det_name] = {
            "mean_pixel_auc": float(np.mean(aucs)) if aucs else 0.5,
            "fixed_f1": float(np.mean(fix_f1s)) if fix_f1s else 0.0,
            "adaptive_f1": float(np.mean(adp_f1s)) if adp_f1s else 0.0,
            "oracle_f1": float(np.mean(ora_f1s)) if ora_f1s else 0.0,
            "image_auroc": compute_image_auroc(img_scores, img_labels),
        }

    return {
        "dataset": dataset_label,
        "status": "EVALUATED",
        "n_samples": len(samples),
        "n_tampered": sum(1 for s in samples if s.is_tampered),
        "detectors": results,
    }
