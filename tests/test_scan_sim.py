"""Tests for data/scan_sim.py."""

from __future__ import annotations

import numpy as np

from data.scan_sim import (
    DEVICE_PROFILES,
    final_save_pipeline,
    get_device_profile,
    resample_image,
    simulate_device_acquisition,
)


def _blank_paper(h: int = 128, w: int = 128) -> np.ndarray:
    return np.full((h, w, 3), 245, dtype=np.uint8)


def test_device_acquisition_deterministic() -> None:
    img = _blank_paper()
    prof = get_device_profile("flatbed_300_ccd")
    out1, m1 = simulate_device_acquisition(img, prof, np.random.default_rng(99))
    out2, m2 = simulate_device_acquisition(img, prof, np.random.default_rng(99))
    assert np.array_equal(out1, out2)
    assert m1 == m2
    assert out1.dtype == np.uint8 and out1.shape == img.shape


def test_devices_have_distinct_residual_correlations() -> None:
    img = _blank_paper(192, 192)
    horiz_corrs: dict[str, float] = {}
    for prof in (DEVICE_PROFILES[0], DEVICE_PROFILES[1]):  # CCD horizontal vs CIS vertical
        acq, _ = simulate_device_acquisition(
            img, prof, np.random.default_rng(123), apply_device_jpeg=False
        )
        gray = acq.astype(np.float32).mean(axis=2)
        res = gray - gray.mean()
        h_corr = float(np.corrcoef(res[:, :-1].ravel(), res[:, 1:].ravel())[0, 1])
        v_corr = float(np.corrcoef(res[:-1, :].ravel(), res[1:, :].ravel())[0, 1])
        horiz_corrs[prof.name] = h_corr - v_corr
    # CCD horizontal kernel must have strictly higher (h_corr - v_corr) than CIS vertical kernel.
    assert horiz_corrs["flatbed_300_ccd"] > horiz_corrs["office_mfp_200_cis"] + 0.15


def test_final_save_pipeline_symmetric_parity() -> None:
    img = _blank_paper()
    img[30:60, 40:90, :] = 30
    d1, b1, m1 = final_save_pipeline(img, page_seed=2025, quality_range=(75, 96))
    d2, b2, m2 = final_save_pipeline(img, page_seed=2025, quality_range=(75, 96))
    assert b1 == b2
    assert np.array_equal(d1, d2)
    assert m1 == m2
    assert 75 <= m1.final_jpeg_q <= 96


def test_final_save_pipeline_post_rescale_and_override_q() -> None:
    img = _blank_paper()
    img[20:40, 20:80, :] = 10
    dec, raw, meta = final_save_pipeline(
        img, page_seed=7, post_rescale=0.5, post_jpeg_q=60, resample_kernel="bilinear"
    )
    assert dec.shape == img.shape
    assert meta.final_jpeg_q == 60
    assert meta.post_rescale == 0.5
    assert len(raw) > 0


def test_resample_image_roundtrip() -> None:
    img = np.arange(64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)
    out = resample_image(img, 0.75, kernel="lanczos", roundtrip_to_original=True)
    assert out.shape == img.shape
    out_raw = resample_image(img, 0.5, kernel="nearest", roundtrip_to_original=False)
    assert out_raw.shape == (32, 32, 3)
