"""Shortcut, trivial-edge, and difficulty controls run strictly on DEV.

Controls implemented:
  1. Global-stats shortcut control: predicts `is_tampered` using ONLY file size,
     bpp, JPEG quality, image size, aspect ratio, RGB mean/std, and 16-bin
     luminance histogram. Must stay near chance (AUROC < 0.60); otherwise H4!
  2. Border-only shortcut control: predicts `is_tampered` using ONLY the outer
     `border_px` strip where tampering never lands. Must stay AUROC < 0.60.
  3. Trivial-edge control: measures how strongly Sobel gradient magnitude along
     the ground-truth mask perimeter separates hard-edge vs seamless variants.
  4. Difficulty check: runs simple ELA and high-pass residual variance on dev
     tampered pages and warns if either already reaches mean pixel-F1 > 0.80.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config.schema import enforce_real_run_clean_git, load_config, stamp_payload
from data.scan_sim import jpeg_recompress
from data.splits import build_synthetic_split_manifest, load_split_documents_from_config
from data.tamper import DocumentSample, generate_dataset_split

SHORTCUT_AUROC_THRESHOLD = 0.60
TOO_EASY_F1_THRESHOLD = 0.80


@dataclass(frozen=True)
class ShortcutReport:
    """Summary of all Phase 4 shortcut, trivial-cue, and difficulty controls."""

    n_samples: int
    n_pristine: int
    n_tampered: int
    global_auroc: float
    border_auroc: float
    shortcut_detected: bool
    border_shortcut_detected: bool
    hard_edge_boundary_auroc: float
    seamless_boundary_auroc: float
    hard_edge_ratio: float
    seamless_edge_ratio: float
    ela_mean_pixel_f1: float
    noise_var_mean_pixel_f1: float
    too_easy_warning: bool


def extract_global_features(sample: DocumentSample) -> np.ndarray:
    """Extract 28 global-only statistics (no spatial edit localization allowed)."""
    img = sample.image_rgb
    h, w = img.shape[:2]
    n_bytes = float(len(sample.jpeg_bytes))
    bpp = (n_bytes * 8.0) / float(max(1, h * w))
    q = float(sample.meta.save_meta.final_jpeg_q)
    aspect = float(w) / float(max(1, h))
    rgb_f = img.astype(np.float32)
    rgb_mean = rgb_f.mean(axis=(0, 1))
    rgb_std = rgb_f.std(axis=(0, 1))
    gray = 0.299 * rgb_f[:, :, 0] + 0.587 * rgb_f[:, :, 1] + 0.114 * rgb_f[:, :, 2]
    hist, _ = np.histogram(gray, bins=16, range=(0.0, 256.0), density=True)
    return np.concatenate(
        [
            np.array([n_bytes, bpp, q, float(h), float(w), aspect], dtype=np.float64),
            rgb_mean.astype(np.float64),
            rgb_std.astype(np.float64),
            hist.astype(np.float64),
        ]
    )


def extract_border_features(sample: DocumentSample, border_px: int = 12) -> np.ndarray:
    """Extract statistics ONLY from the outer border strip where tampering never lands."""
    img = sample.image_rgb.astype(np.float32)
    h, w = img.shape[:2]
    b = max(2, min(border_px, min(h, w) // 8))
    mask = np.zeros((h, w), dtype=bool)
    mask[:b, :] = True
    mask[-b:, :] = True
    mask[:, :b] = True
    mask[:, -b:] = True

    strip = img[mask]
    mean_rgb = strip.mean(axis=0)
    std_rgb = strip.std(axis=0)

    gray = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
    hp = cv2.Laplacian(gray, ddepth=cv2.CV_32F, ksize=3)
    hp_strip = np.abs(hp[mask])
    hp_mean = float(hp_strip.mean())
    hp_std = float(hp_strip.std())

    # 8x8 JPEG block boundary vs interior gradient ratio strictly inside border strip.
    dx = np.abs(np.diff(gray, axis=1))
    b_cols = np.zeros_like(dx, dtype=bool)
    b_cols[:, 7::8] = True
    strip_dx = mask[:, :-1] & mask[:, 1:]
    bound_vals = dx[strip_dx & b_cols]
    inter_vals = dx[strip_dx & (~b_cols)]
    grid_ratio = float(bound_vals.mean() / (inter_vals.mean() + 1e-6)) if bound_vals.size and inter_vals.size else 1.0

    return np.concatenate(
        [
            mean_rgb.astype(np.float64),
            std_rgb.astype(np.float64),
            np.array([hp_mean, hp_std, grid_ratio], dtype=np.float64),
        ]
    )


def _cv_group_auroc(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int = 42) -> float:
    """Compute cross-validated AUROC using StratifiedGroupKFold logistic regression."""
    unique_cls = np.unique(y)
    if len(unique_cls) < 2:
        return 0.5
    unique_groups_per_class = [
        len(np.unique(groups[y == c])) for c in unique_cls
    ]
    n_splits = min(5, min(unique_groups_per_class))
    if n_splits < 2:
        return 0.5

    oof = np.zeros(len(y), dtype=np.float64)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train_idx, val_idx in cv.split(X, y, groups):
        clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("logreg", LogisticRegression(C=0.1, max_iter=500, random_state=seed)),
            ]
        )
        clf.fit(X[train_idx], y[train_idx])
        oof[val_idx] = clf.predict_proba(X[val_idx])[:, 1]
    return float(roc_auc_score(y, oof))


def run_global_shortcut_control(samples: list[DocumentSample], seed: int = 42) -> float:
    """Return CV AUROC of a global-stats-only classifier predicting is_tampered."""
    X = np.vstack([extract_global_features(s) for s in samples])
    y = np.array([int(s.meta.is_tampered) for s in samples], dtype=np.int64)
    groups = np.array([s.meta.source_group_id for s in samples])
    return _cv_group_auroc(X, y, groups, seed=seed)


def run_border_shortcut_control(
    samples: list[DocumentSample], border_px: int = 12, seed: int = 42
) -> float:
    """Return CV AUROC of a border-patch-only classifier predicting is_tampered."""
    X = np.vstack([extract_border_features(s, border_px=border_px) for s in samples])
    y = np.array([int(s.meta.is_tampered) for s in samples], dtype=np.int64)
    groups = np.array([s.meta.source_group_id for s in samples])
    return _cv_group_auroc(X, y, groups, seed=seed)


def run_trivial_edge_control(samples: list[DocumentSample]) -> dict[str, float]:
    """Measure how well Sobel gradient magnitude traces mask boundaries (hard vs seamless)."""
    stats: dict[str, dict[str, list[float]]] = {
        "hard": {"auroc": [], "ratio": []},
        "seamless": {"auroc": [], "ratio": []},
    }
    kernel = np.ones((5, 5), dtype=np.uint8)
    for s in samples:
        if not s.meta.is_tampered or s.meta.blend_mode not in stats or not s.gt_mask.any():
            continue
        gray = cv2.cvtColor(s.image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy)

        m_u8 = s.gt_mask.astype(np.uint8)
        dil = cv2.dilate(m_u8, kernel, iterations=1)
        ero = cv2.erode(m_u8, kernel, iterations=1)
        band = (dil - ero).astype(bool)
        rest = ~band
        if band.sum() < 5 or rest.sum() < 5:
            continue
        labels = band.astype(np.int64).ravel()
        scores = grad.ravel()
        stats[s.meta.blend_mode]["auroc"].append(float(roc_auc_score(labels, scores)))
        stats[s.meta.blend_mode]["ratio"].append(
            float(grad[band].mean() / (grad[rest].mean() + 1e-6))
        )

    def _mean(vals: list[float]) -> float:
        return float(np.mean(vals)) if vals else 0.5

    return {
        "hard_edge_boundary_auroc": _mean(stats["hard"]["auroc"]),
        "seamless_boundary_auroc": _mean(stats["seamless"]["auroc"]),
        "hard_edge_ratio": _mean(stats["hard"]["ratio"]),
        "seamless_edge_ratio": _mean(stats["seamless"]["ratio"]),
    }


def _best_f1(score_map: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute oracle pixel F1 for quick difficulty sanity checking on DEV."""
    flat_s = score_map.ravel()
    flat_y = gt_mask.ravel().astype(bool)
    if not flat_y.any():
        return 0.0
    thresholds = np.quantile(flat_s, np.linspace(0.5, 0.995, 25))
    best = 0.0
    gt_sum = float(flat_y.sum())
    for t in thresholds:
        pred = flat_s >= t
        tp = float(np.logical_and(pred, flat_y).sum())
        pred_sum = float(pred.sum())
        f1 = (2.0 * tp) / (pred_sum + gt_sum + 1e-8)
        if f1 > best:
            best = f1
    return float(best)


def run_difficulty_check(samples: list[DocumentSample]) -> dict[str, float]:
    """Check whether simple ELA or local noise-variance already exceeds F1 > 0.80."""
    ela_f1s: list[float] = []
    nvar_f1s: list[float] = []
    for s in samples:
        if not s.meta.is_tampered or not s.gt_mask.any():
            continue
        # Simple ELA map
        recomp = jpeg_recompress(s.image_rgb, quality=90)
        ela = np.abs(s.image_rgb.astype(np.float32) - recomp.astype(np.float32)).mean(axis=2)
        ela_s = cv2.GaussianBlur(ela, (0, 0), sigmaX=2.0)
        ela_f1s.append(_best_f1(ela_s, s.gt_mask))

        # Simple Laplacian local variance deviation map
        gray = cv2.cvtColor(s.image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        hp = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
        sq = hp * hp
        loc_var = cv2.boxFilter(sq, ddepth=cv2.CV_32F, ksize=(15, 15))
        dev_map = np.abs(loc_var - float(np.median(loc_var)))
        nvar_f1s.append(_best_f1(dev_map, s.gt_mask))

    return {
        "ela_mean_pixel_f1": float(np.mean(ela_f1s)) if ela_f1s else 0.0,
        "noise_var_mean_pixel_f1": float(np.mean(nvar_f1s)) if nvar_f1s else 0.0,
    }


def run_all_controls(samples: list[DocumentSample], border_px: int = 12, seed: int = 42) -> ShortcutReport:
    """Execute all Phase 4 controls on DEV samples and return a structured report."""
    n_tampered = sum(1 for s in samples if s.meta.is_tampered)
    n_pristine = len(samples) - n_tampered
    global_auroc = run_global_shortcut_control(samples, seed=seed)
    border_auroc = run_border_shortcut_control(samples, border_px=border_px, seed=seed)
    edge_info = run_trivial_edge_control(samples)
    diff_info = run_difficulty_check(samples)

    too_easy = (
        diff_info["ela_mean_pixel_f1"] > TOO_EASY_F1_THRESHOLD
        or diff_info["noise_var_mean_pixel_f1"] > TOO_EASY_F1_THRESHOLD
    )
    return ShortcutReport(
        n_samples=len(samples),
        n_pristine=n_pristine,
        n_tampered=n_tampered,
        global_auroc=global_auroc,
        border_auroc=border_auroc,
        shortcut_detected=global_auroc >= SHORTCUT_AUROC_THRESHOLD,
        border_shortcut_detected=border_auroc >= SHORTCUT_AUROC_THRESHOLD,
        hard_edge_boundary_auroc=edge_info["hard_edge_boundary_auroc"],
        seamless_boundary_auroc=edge_info["seamless_boundary_auroc"],
        hard_edge_ratio=edge_info["hard_edge_ratio"],
        seamless_edge_ratio=edge_info["seamless_edge_ratio"],
        ela_mean_pixel_f1=diff_info["ela_mean_pixel_f1"],
        noise_var_mean_pixel_f1=diff_info["noise_var_mean_pixel_f1"],
        too_easy_warning=too_easy,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 shortcut and difficulty controls on DEV.")
    parser.add_argument("--config", default="config/tiny.yaml")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config(args.config)
    git_hash = enforce_real_run_clean_git(cfg)
    manifest = build_synthetic_split_manifest(cfg.n_train_docs, cfg.n_dev_docs, cfg.n_test_docs, seed=args.seed)
    dev_docs = load_split_documents_from_config(cfg, manifest, "dev", allow_test_access=False)
    dev_samples = generate_dataset_split(dev_docs, "dev", cfg, seed=args.seed + 100)

    report = run_all_controls(dev_samples, border_px=max(8, cfg.border_margin_px - 4), seed=args.seed)
    out_dir = cfg.output_path()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "shortcuts_dev.json"
    payload: dict[str, Any] = stamp_payload(asdict(report), cfg, git_hash)
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))

    if cfg.is_real and (report.shortcut_detected or report.border_shortcut_detected):
        raise RuntimeError(
            "H4 TRIGGERED: Shortcut control AUROC >= 0.60 on real DEV! "
            f"global_auroc={report.global_auroc:.3f}, border_auroc={report.border_auroc:.3f}"
        )


if __name__ == "__main__":
    main()
