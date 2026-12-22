"""Tests for models/seg_unet.py."""

from __future__ import annotations

import torch

from models.seg_unet import SegUNet


def test_seg_unet_handles_divisible_and_odd_sizes() -> None:
    net = SegUNet(in_channels=3, base_channels=8)
    for h, w in [(64, 64), (73, 91)]:
        x = torch.rand(2, 3, h, w)
        logits = net(x)
        assert logits.shape == (2, 1, h, w)
        assert torch.isfinite(logits).all()
