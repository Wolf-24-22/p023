"""Tests for baselines/unet_rgb.py."""

from __future__ import annotations

import numpy as np

from config.schema import load_config
from data.splits import build_synthetic_split_manifest, render_split_documents
from data.tamper import generate_dataset_split
from baselines.unet_rgb import train_unet_baseline


def test_unet_baseline_trains_and_predicts_cpu() -> None:
    cfg = load_config("config/tiny.yaml")
    manifest = build_synthetic_split_manifest(6, 2, 2, seed=5)
    docs = render_split_documents(manifest.train, (128, 128))
    samples = generate_dataset_split(docs, "train", cfg, seed=55)
    res = train_unet_baseline(cfg, samples, seed=42, device="cpu")
    assert len(res.loss_history) == cfg.train_epochs
    assert np.isfinite(res.loss_history).all()
    hm = res.detector.predict_heatmap(samples[0].image_rgb)
    assert hm.shape == (128, 128)
    assert float(hm.min()) >= 0.0 and float(hm.max()) <= 1.0
