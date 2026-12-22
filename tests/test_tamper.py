"""Tests for data/tamper.py."""

from __future__ import annotations

import numpy as np
import pytest

from config.schema import load_config
from data.invoices import render_synthetic_document
from data.scan_sim import get_device_profile, simulate_device_acquisition
from data.splits import build_synthetic_split_manifest, render_split_documents
from data.tamper import (
    ALL_BLEND_MODES,
    ALL_TAMPER_OPS,
    apply_tamper_operation,
    generate_dataset_split,
    make_pristine_sample,
)


def _host_and_donor():
    host = render_synthetic_document("h1", "gh1", "inv_modern", "DejaVuSans", 300, 11, (256, 256))
    donor = render_synthetic_document("d1", "gd1", "receipt_itemized", "DejaVuSerif", 150, 22, (256, 256))
    h_acq, h_meta = simulate_device_acquisition(host.image_rgb, get_device_profile(0), np.random.default_rng(1))
    d_acq, d_meta = simulate_device_acquisition(donor.image_rgb, get_device_profile(1), np.random.default_rng(2))
    return (host, h_acq, h_meta), (donor, d_acq, d_meta)


@pytest.mark.parametrize("op", ALL_TAMPER_OPS)
@pytest.mark.parametrize("blend", ALL_BLEND_MODES)
def test_all_ops_mask_area_and_margin(op, blend) -> None:
    (host, h_acq, h_meta), (donor, d_acq, d_meta) = _host_and_donor()
    margin = 16
    sample = apply_tamper_operation(
        host_doc=host,
        host_acq_rgb=h_acq,
        host_acq_meta=h_meta,
        operation=op,
        blend_mode=blend,
        scale_factor=0.75,
        resample_kernel="bicubic",
        source_jpeg_q=70,
        page_seed=999,
        rng=np.random.default_rng(55),
        donor_doc=donor,
        donor_acq_rgb=d_acq,
        donor_acq_meta=d_meta,
        border_margin_px=margin,
    )
    assert sample.image_rgb.shape == (256, 256, 3)
    assert sample.gt_mask.dtype == bool
    assert sample.meta.edit_bbox is not None
    x0, y0, x1, y1 = sample.meta.edit_bbox
    box_area = (x1 - x0) * (y1 - y0)
    mask_area = int(sample.gt_mask.sum())
    assert mask_area == sample.meta.mask_area_px
    if blend == "hard":
        assert mask_area == box_area
    else:
        # Seamless feathered alpha>=0.05 covers the core and narrow feather rim.
        assert 0.85 * box_area <= mask_area <= 2.4 * box_area
    # Ensure edit_bbox strictly respects interior margin (no border tampering).
    assert x0 >= margin and y0 >= margin and x1 <= 256 - margin and y1 <= 256 - margin


def test_reproducibility_with_seed() -> None:
    (host, h_acq, h_meta), (donor, d_acq, d_meta) = _host_and_donor()
    kwargs = dict(
        host_doc=host,
        host_acq_rgb=h_acq,
        host_acq_meta=h_meta,
        operation="amount_edit",
        blend_mode="seamless",
        scale_factor=1.5,
        resample_kernel="lanczos",
        source_jpeg_q=85,
        page_seed=4242,
        donor_doc=donor,
        donor_acq_rgb=d_acq,
        donor_acq_meta=d_meta,
    )
    s1 = apply_tamper_operation(rng=np.random.default_rng(77), **kwargs)
    s2 = apply_tamper_operation(rng=np.random.default_rng(77), **kwargs)
    assert np.array_equal(s1.image_rgb, s2.image_rgb)
    assert np.array_equal(s1.gt_mask, s2.gt_mask)
    assert s1.jpeg_bytes == s2.jpeg_bytes


def test_pristine_zero_mask_and_shared_save_metadata() -> None:
    (host, h_acq, h_meta), _ = _host_and_donor()
    s = make_pristine_sample(host, h_acq, h_meta, page_seed=1234, quality_range=(75, 96))
    assert not s.meta.is_tampered
    assert not s.gt_mask.any()
    assert 75 <= s.meta.save_meta.final_jpeg_q <= 96


def test_generate_dataset_split_balanced() -> None:
    cfg = load_config("config/tiny.yaml")
    manifest = build_synthetic_split_manifest(cfg.n_train_docs, 10, cfg.n_test_docs, seed=42)
    docs = render_split_documents(manifest.dev, cfg.image_size)
    samples = generate_dataset_split(docs, "dev", cfg, seed=101)
    assert len(samples) == 10
    assert sum(1 for s in samples if s.meta.is_tampered) == 5
    assert sum(1 for s in samples if not s.meta.is_tampered) == 5
