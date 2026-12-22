"""Tests for eval/robustness.py."""

from __future__ import annotations

import numpy as np

from config.schema import load_config
from data.splits import build_synthetic_split_manifest, render_split_documents
from data.tamper import generate_dataset_split
from eval.robustness import evaluate_by_metadata_bucket, evaluate_hide_it_attacks


class _ConstDetector:
    def predict_heatmap(self, img_rgb: np.ndarray) -> np.ndarray:
        return np.full(img_rgb.shape[:2], 0.3, dtype=np.float32)


def test_robustness_buckets_and_hide_it() -> None:
    cfg = load_config("config/tiny.yaml")
    m = build_synthetic_split_manifest(6, 8, 4, seed=1)
    docs = render_split_documents(m.dev, (128, 128))
    samples = generate_dataset_split(docs, "dev", cfg, seed=9)
    dets = {"Const": _ConstDetector()}
    by_scale = evaluate_by_metadata_bucket(dets, samples, "scale_factor")
    assert "Const" in by_scale and len(by_scale["Const"]) >= 1
    hide = evaluate_hide_it_attacks(dets, samples, post_rescales=(0.5,), post_jpeg_qs=(60,), max_samples=2)
    assert "post_rescale_0.50" in hide["Const"]
    assert "post_jpeg_60" in hide["Const"]
