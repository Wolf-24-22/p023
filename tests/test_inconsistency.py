"""Tests for forensics/inconsistency.py."""

from __future__ import annotations

import numpy as np

from forensics.inconsistency import (
    NoiseprintDetector,
    calibrate_inconsistency_scale,
    compute_inconsistency_heatmap,
    page_tamper_score,
)
from models.noise_net import NoiseNet


def test_inconsistency_heatmap_bounds_and_detector() -> None:
    net = NoiseNet(in_channels=3, feat_channels=12, hidden_channels=16, num_layers=3)
    rng = np.random.default_rng(1)
    pristine = np.clip(240 + rng.normal(0, 2, size=(128, 128, 3)), 0, 255).astype(np.uint8)
    tau = calibrate_inconsistency_scale(net, [pristine], patch_size=32, stride=16, device="cpu")
    assert tau >= 0.05

    tampered = pristine.copy()
    tampered[40:88, 40:88] = rng.integers(0, 255, size=(48, 48, 3), dtype=np.uint8)
    hm_p = compute_inconsistency_heatmap(net, pristine, patch_size=32, stride=16, tau_cal=tau)
    hm_t = compute_inconsistency_heatmap(net, tampered, patch_size=32, stride=16, tau_cal=tau)

    assert hm_p.shape == (128, 128)
    assert float(hm_p.min()) >= 0.0 and float(hm_p.max()) <= 1.0
    assert float(hm_t.min()) >= 0.0 and float(hm_t.max()) <= 1.0
    assert page_tamper_score(hm_t) > page_tamper_score(hm_p)

    det = NoiseprintDetector(net, patch_size=32, stride=16, tau_cal=tau)
    assert det.predict_heatmap(tampered).shape == (128, 128)
