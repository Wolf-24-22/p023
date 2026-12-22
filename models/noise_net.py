"""Fully convolutional noise-residual fingerprint extractor (Noiseprint-style)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from features.handcrafted import SRM_KERNELS


class NoiseNet(nn.Module):
    """Stride-1 FCN mapping RGB pages to dense L2-normalizable residual fingerprints.

    Layer 0 initializes the first 3 output channels with classic SRM high-pass
    kernels so the network begins by suppressing document ink/layout luminance
    and amplifying sensor/scanner/resampling traces.
    """

    def __init__(
        self,
        in_channels: int = 3,
        feat_channels: int = 16,
        hidden_channels: int = 32,
        num_layers: int = 5,
    ) -> None:
        super().__init__()
        if num_layers < 2:
            raise ValueError(f"num_layers must be >= 2, got {num_layers}")

        self.in_channels = in_channels
        self.feat_channels = feat_channels
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers

        stem = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False)
        self._init_srm_stem(stem)
        layers: list[nn.Module] = [stem, nn.BatchNorm2d(hidden_channels), nn.ReLU(inplace=True)]

        for layer_idx in range(1, num_layers - 1):
            dilation = 2 if (layer_idx % 2 == 0) else 1
            layers.extend(
                [
                    nn.Conv2d(
                        hidden_channels,
                        hidden_channels,
                        kernel_size=3,
                        padding=dilation,
                        dilation=dilation,
                        bias=False,
                    ),
                    nn.BatchNorm2d(hidden_channels),
                    nn.ReLU(inplace=True),
                ]
            )
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv2d(hidden_channels, feat_channels, kernel_size=1, bias=True)

    @staticmethod
    def _init_srm_stem(conv: nn.Conv2d) -> None:
        with torch.no_grad():
            nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
            # Seed first 3 channels with SRM high-pass filters applied across RGB luminance.
            for idx, k_np in enumerate(SRM_KERNELS):
                if idx >= conv.weight.shape[0]:
                    break
                k_t = torch.from_numpy(k_np)
                for ch in range(conv.weight.shape[1]):
                    conv.weight[idx, ch] = k_t / float(conv.weight.shape[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return dense residual fingerprint map of shape (B, feat_channels, H, W)."""
        feat = self.body(x)
        return self.head(feat)


def extract_patch_descriptors(
    fmap: torch.Tensor,
    patch_size: int = 32,
    stride: int = 16,
) -> torch.Tensor:
    """Pool dense fingerprint map into L2-normalized patch descriptors (B, D, Hy, Wx)."""
    h, w = fmap.shape[-2], fmap.shape[-1]
    ps = max(2, min(int(patch_size), h, w))
    st = max(1, int(stride))
    pooled = F.avg_pool2d(fmap, kernel_size=ps, stride=st)
    return F.normalize(pooled, p=2, dim=1, eps=1e-6)
