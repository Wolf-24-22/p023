"""Tests for data/shortcuts.py."""

from __future__ import annotations

import numpy as np

from config.schema import load_config
from data.scan_sim import final_save_pipeline
from data.shortcuts import (
    SHORTCUT_AUROC_THRESHOLD,
    run_all_controls,
    run_border_shortcut_control,
    run_global_shortcut_control,
)
from data.splits import build_synthetic_split_manifest, render_split_documents
from data.tamper import DocumentSample, TamperMetadata, generate_dataset_split


def test_shortcut_detector_catches_broken_save_pipeline() -> None:
    """Positive control: deliberately different JPEG quality MUST yield AUROC > 0.90."""
    rng = np.random.default_rng(7)
    samples: list[DocumentSample] = []
    for idx in range(20):
        img = np.full((128, 128, 3), 240, dtype=np.uint8)
        img[20:100, 20:100] = rng.integers(0, 255, size=(80, 80, 3), dtype=np.uint8)
        is_t = idx % 2 == 1
        # BROKEN pipeline: pristine saved at Q95, tampered saved at Q35!
        q = 35 if is_t else 95
        dec, raw, smeta = final_save_pipeline(img, page_seed=idx, quality_range=(q, q))
        meta = TamperMetadata(
            doc_id=f"d{idx}",
            source_group_id=f"g{idx}",
            split="dev",
            is_tampered=is_t,
            operation="copy_move" if is_t else "pristine",
            blend_mode="hard" if is_t else "none",
            host_device_id=0,
            host_device_name="flatbed_300_ccd",
            host_native_dpi=300,
            source_device_id=0 if is_t else None,
            source_native_dpi=300 if is_t else None,
            scale_factor=1.0,
            resample_kernel="bicubic",
            source_jpeg_q=None,
            edit_bbox=(32, 32, 64, 64) if is_t else None,
            mask_area_px=1024 if is_t else 0,
            page_seed=idx,
            save_meta=smeta,
        )
        gt = np.zeros((128, 128), dtype=bool)
        if is_t:
            gt[32:64, 32:64] = True
        samples.append(DocumentSample(image_rgb=dec, gt_mask=gt, jpeg_bytes=raw, meta=meta))

    global_auroc = run_global_shortcut_control(samples, seed=42)
    assert global_auroc > 0.90


def test_symmetric_pipeline_controls_run_cleanly() -> None:
    cfg = load_config("config/tiny.yaml")
    manifest = build_synthetic_split_manifest(cfg.n_train_docs, cfg.n_dev_docs, cfg.n_test_docs, seed=42)
    dev_docs = render_split_documents(manifest.dev, cfg.image_size)
    samples = generate_dataset_split(dev_docs, "dev", cfg, seed=142)

    report = run_all_controls(samples, border_px=12, seed=42)
    assert report.n_samples == cfg.n_dev_docs
    assert 0.0 <= report.global_auroc <= 1.0
    assert 0.0 <= report.border_auroc <= 1.0
    assert 0.0 <= report.ela_mean_pixel_f1 <= 1.0
    assert 0.0 <= report.noise_var_mean_pixel_f1 <= 1.0
    # Verify our clean symmetric pipeline avoids massive shortcut leakage.
    assert report.global_auroc < SHORTCUT_AUROC_THRESHOLD + 0.15
    assert report.border_auroc < SHORTCUT_AUROC_THRESHOLD + 0.15
