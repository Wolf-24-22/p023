"""D3 leave-one-tamper-operation-out (LOO) generalization matrix."""

from __future__ import annotations

from typing import Any

import numpy as np

from baselines.unet_rgb import train_unet_baseline
from config.schema import ProjectConfig
from data.tamper import ALL_TAMPER_OPS, DocumentSample, TamperOp
from eval.metrics import compute_binary_mask_metrics, compute_pixel_auc, independent_fixed_mask
from forensics.threshold import adaptive_threshold_per_document, select_fixed_threshold_on_dev


def run_loo_operation_matrix(
    cfg: ProjectConfig,
    train_samples: list[DocumentSample],
    eval_samples: list[DocumentSample],
    fixed_detectors: dict[str, Any],
    seed: int = 42,
    device: str = "cpu",
    ops: tuple[TamperOp, ...] = ALL_TAMPER_OPS,
) -> dict[str, dict[str, dict[str, float]]]:
    """Train UNet without op X and compare against self-supervised detectors ONLY on op X."""
    matrix: dict[str, dict[str, dict[str, float]]] = {}
    for held_op in ops:
        target_eval = [s for s in eval_samples if s.meta.is_tampered and s.meta.operation == held_op]
        if not target_eval:
            continue
        # Remove held-out operation X from both training AND threshold calibration.
        tr_filtered = [s for s in train_samples if s.meta.operation != held_op]
        cal_filtered = [s for s in eval_samples if s.meta.is_tampered and s.meta.operation != held_op]

        unet_res = train_unet_baseline(cfg, tr_filtered, seed=seed, device=device, name=f"UNet_no_{held_op}")
        detectors = {**fixed_detectors, "UNet_LOO": unet_res.detector}

        op_row: dict[str, dict[str, float]] = {}
        for det_name, det in detectors.items():
            # Select fixed threshold without ever seeing held_op.
            if cal_filtered:
                cal_hms = [det.predict_heatmap(s.image_rgb) for s in cal_filtered]
                cal_gts = [s.gt_mask for s in cal_filtered]
                t_dev = select_fixed_threshold_on_dev(cal_hms, cal_gts, min_area_px=12)
            else:
                t_dev = 0.5

            aucs: list[float] = []
            fix_f1s: list[float] = []
            adp_f1s: list[float] = []
            for s in target_eval:
                hm = det.predict_heatmap(s.image_rgb)
                auc = compute_pixel_auc(hm, s.gt_mask)
                if auc is not None:
                    aucs.append(auc)
                fix_f1s.append(compute_binary_mask_metrics(independent_fixed_mask(hm, t_dev, 12), s.gt_mask).f1)
                amask, _ = adaptive_threshold_per_document(hm)
                adp_f1s.append(compute_binary_mask_metrics(amask, s.gt_mask).f1)

            op_row[det_name] = {
                "n_eval": len(target_eval),
                "mean_pixel_auc": float(np.mean(aucs)) if aucs else 0.5,
                "fixed_f1": float(np.mean(fix_f1s)) if fix_f1s else 0.0,
                "adaptive_f1": float(np.mean(adp_f1s)) if adp_f1s else 0.0,
            }
        matrix[held_op] = op_row
        import torch

        del unet_res, detectors
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return matrix
