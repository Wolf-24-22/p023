"""D1 cross-resolution robustness sweep evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np

from data.scan_sim import final_save_pipeline, jpeg_recompress, resample_image
from data.tamper import DocumentSample
from eval.metrics import compute_pixel_auc, independent_oracle_f1


def evaluate_by_metadata_bucket(
    detectors: dict[str, Any],
    samples: list[DocumentSample],
    key: str,
) -> dict[str, dict[str, dict[str, float]]]:
    """Group tampered samples by `scale_factor` or `source_jpeg_q` and report AUC/oracle-F1."""
    tampered = [s for s in samples if s.meta.is_tampered and s.gt_mask.any()]
    buckets: dict[str, list[DocumentSample]] = {}
    for s in tampered:
        val = getattr(s.meta, key)
        if val is None:
            continue
        bkey = f"{float(val):.2f}" if key == "scale_factor" else str(int(val))
        buckets.setdefault(bkey, []).append(s)

    out: dict[str, dict[str, dict[str, float]]] = {}
    for det_name, det in detectors.items():
        det_res: dict[str, dict[str, float]] = {}
        for bkey in sorted(buckets.keys(), key=lambda x: float(x)):
            aucs: list[float] = []
            f1s: list[float] = []
            for s in buckets[bkey]:
                hm = det.predict_heatmap(s.image_rgb)
                auc = compute_pixel_auc(hm, s.gt_mask)
                if auc is not None:
                    aucs.append(auc)
                f1s.append(independent_oracle_f1(hm, s.gt_mask, n_grid=25))
            det_res[bkey] = {
                "n": len(buckets[bkey]),
                "mean_pixel_auc": float(np.mean(aucs)) if aucs else 0.5,
                "mean_oracle_f1": float(np.mean(f1s)) if f1s else 0.0,
            }
        out[det_name] = det_res
    return out


def evaluate_hide_it_attacks(
    detectors: dict[str, Any],
    samples: list[DocumentSample],
    post_rescales: tuple[float, ...] = (0.5, 0.75, 1.0),
    post_jpeg_qs: tuple[int, ...] = (55, 75, 95),
    max_samples: int = 12,
) -> dict[str, dict[str, dict[str, float]]]:
    """Evaluate whole-page post-tamper rescale and JPEG recompression ("hide-it" attacks)."""
    tampered = [s for s in samples if s.meta.is_tampered and s.gt_mask.any()][:max_samples]
    out: dict[str, dict[str, dict[str, float]]] = {name: {} for name in detectors}
    if not tampered:
        return out

    # Post-tamper whole-page rescale sweep.
    for rs in post_rescales:
        tag = f"post_rescale_{rs:.2f}"
        for det_name, det in detectors.items():
            aucs: list[float] = []
            for s in tampered:
                attacked = resample_image(s.image_rgb, rs, kernel="bicubic", roundtrip_to_original=True)
                hm = det.predict_heatmap(attacked)
                auc = compute_pixel_auc(hm, s.gt_mask)
                if auc is not None:
                    aucs.append(auc)
            out[det_name][tag] = {"n": len(aucs), "mean_pixel_auc": float(np.mean(aucs)) if aucs else 0.5}

    # Post-tamper whole-page JPEG recompression sweep.
    for q in post_jpeg_qs:
        tag = f"post_jpeg_{int(q)}"
        for det_name, det in detectors.items():
            aucs = []
            for s in tampered:
                attacked = jpeg_recompress(s.image_rgb, int(q))
                hm = det.predict_heatmap(attacked)
                auc = compute_pixel_auc(hm, s.gt_mask)
                if auc is not None:
                    aucs.append(auc)
            out[det_name][tag] = {"n": len(aucs), "mean_pixel_auc": float(np.mean(aucs)) if aucs else 0.5}

    # Combined sanity using final_save_pipeline interface kept explicit for audits.
    _ = final_save_pipeline
    return out
