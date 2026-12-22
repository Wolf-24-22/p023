"""Tests for models/noise_net.py."""

from __future__ import annotations

import torch

from models.noise_net import NoiseNet, extract_patch_descriptors


def test_noise_net_preserves_spatial_shape() -> None:
    net = NoiseNet(in_channels=3, feat_channels=16, hidden_channels=24, num_layers=4)
    x = torch.rand(2, 3, 64, 80)
    out = net(x)
    assert out.shape == (2, 16, 64, 80)
    assert torch.isfinite(out).all()


def test_extract_patch_descriptors_unit_norm() -> None:
    net = NoiseNet(in_channels=3, feat_channels=12, hidden_channels=16, num_layers=3)
    x = torch.rand(1, 3, 64, 64)
    fmap = net(x)
    desc = extract_patch_descriptors(fmap, patch_size=32, stride=16)
    assert desc.shape == (1, 12, 3, 3)
    norms = torch.linalg.vector_norm(desc, ord=2, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)
