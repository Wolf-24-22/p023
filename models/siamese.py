"""Self-supervised Siamese patch loss and rescale-robust NoiseNet training (D1).

How the Siamese fingerprint loss works (viva explanation):
We extract random crops from pristine pages acquired by simulated scanners
(devices d in {0..5}). Each device is a pseudo-label for its characteristic
sensor/optical noise signature. Two crops from the SAME device (one possibly
rescaled and JPEG-recompressed when `use_rescale_aug=True`) form a positive
pair; crops from DIFFERENT devices form negative pairs.

We minimize a multi-positive InfoNCE (Supervised Contrastive) loss on
L2-normalized patch embeddings z_i:
    L_i = - (1 / |P(i)|) * sum_{p in P(i)} log [ exp(z_i . z_p / tau) /
                                                 sum_{a != i} exp(z_i . z_a / tau) ]
With rescale/recompression augmentation (D1), NoiseNet learns to ignore
resampling scale and JPEG shifts so cross-resolution tampering still triggers
inconsistency against the host page's dominant device fingerprint.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config.schema import ProjectConfig
from data.scan_sim import ResampleKernel, jpeg_recompress, resample_image
from data.tamper import DocumentSample
from models.noise_net import NoiseNet

_AUG_KERNELS: tuple[ResampleKernel, ...] = ("nearest", "bilinear", "bicubic", "lanczos")


@dataclass
class NoiseNetTrainResult:
    """Trained NoiseNet together with its epoch loss curve."""

    model: NoiseNet
    loss_history: list[float]
    use_rescale_aug: bool
    seed: int


def augment_patch_rescale_recompress(
    patch_rgb: np.ndarray,
    rng: np.random.Generator,
    scale_range: tuple[float, float] = (0.5, 2.0),
    jpeg_range: tuple[int, int] = (65, 98),
) -> np.ndarray:
    """Apply random rescale + kernel + JPEG recompression to enforce D1 invariance."""
    scale = float(rng.uniform(scale_range[0], scale_range[1]))
    kernel = _AUG_KERNELS[int(rng.integers(0, len(_AUG_KERNELS)))]
    out = resample_image(patch_rgb, scale_factor=scale, kernel=kernel, roundtrip_to_original=True)
    q = int(rng.integers(jpeg_range[0], jpeg_range[1] + 1))
    return jpeg_recompress(out, quality=q)


class SiamesePatchLoss(nn.Module):
    """Multi-positive InfoNCE (SupCon) loss over L2-normalized patch embeddings."""

    def __init__(self, temperature: float = 0.15) -> None:
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, embeddings: torch.Tensor, device_labels: torch.Tensor) -> torch.Tensor:
        """Compute supervised contrastive loss given (N, D) embeddings and (N,) device IDs."""
        if embeddings.ndim != 2:
            raise ValueError(f"Expected (N, D) embeddings, got {embeddings.shape}")
        n = embeddings.shape[0]
        if n < 2:
            return embeddings.sum() * 0.0

        z = F.normalize(embeddings, p=2, dim=1, eps=1e-6)
        sim = torch.matmul(z, z.T) / self.temperature  # (N, N)

        eye = torch.eye(n, device=z.device, dtype=torch.bool)
        pos_mask = (device_labels[:, None] == device_labels[None, :]) & (~eye)

        # Log-softmax over all a != i (numerically stabilized).
        sim_masked = sim.masked_fill(eye, -1e9)
        log_prob = sim_masked - torch.logsumexp(sim_masked, dim=1, keepdim=True)

        pos_counts = pos_mask.sum(dim=1)
        valid = pos_counts > 0
        if not valid.any():
            return z.sum() * 0.0

        mean_log_pos = (log_prob * pos_mask.float()).sum(dim=1)[valid] / pos_counts[valid].float()
        return -mean_log_pos.mean()


def _sample_patch(img_rgb: np.ndarray, patch_size: int, rng: np.random.Generator) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    ps = min(int(patch_size), h, w)
    y0 = int(rng.integers(0, max(1, h - ps + 1)))
    x0 = int(rng.integers(0, max(1, w - ps + 1)))
    return img_rgb[y0 : y0 + ps, x0 : x0 + ps].copy()


def _to_tensor_batch(patches: Sequence[np.ndarray], device: torch.device) -> torch.Tensor:
    arr = np.stack(patches, axis=0).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().to(device)


def train_noise_net(
    cfg: ProjectConfig,
    pristine_samples: list[DocumentSample],
    seed: int = 42,
    use_rescale_aug: bool = True,
    device: str = "cpu",
    max_steps_per_epoch: int | None = None,
) -> NoiseNetTrainResult:
    """Train NoiseNet self-supervised on pristine multi-device patches."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # Group pristine pages by simulated device ID.
    by_device: dict[int, list[DocumentSample]] = {}
    for s in pristine_samples:
        if not s.meta.is_tampered:
            by_device.setdefault(s.meta.host_device_id, []).append(s)
    device_ids = sorted(by_device.keys())
    if len(device_ids) < 2:
        raise ValueError(
            f"Need pristine pages from >= 2 simulated devices for Siamese training, got {device_ids}"
        )

    dev = torch.device(device)
    model = NoiseNet(
        in_channels=3,
        feat_channels=cfg.noise_net_channels,
        hidden_channels=max(16, cfg.noise_net_channels * 2),
        num_layers=cfg.noise_net_layers,
    ).to(dev)
    criterion = SiamesePatchLoss(temperature=0.15)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)

    loss_history: list[float] = []
    steps_per_epoch = max_steps_per_epoch if max_steps_per_epoch is not None else max(4, min(20, len(pristine_samples)))
    views_per_device = max(2, min(4, max(2, cfg.batch_size // max(1, len(device_ids)))))

    model.train()
    for _epoch in range(cfg.train_epochs):
        epoch_losses: list[float] = []
        for _step in range(steps_per_epoch):
            patches: list[np.ndarray] = []
            labels: list[int] = []
            for d_id in device_ids:
                pool = by_device[d_id]
                for _v in range(views_per_device):
                    src = pool[int(rng.integers(0, len(pool)))]
                    p = _sample_patch(src.image_rgb, cfg.patch_size, rng)
                    if use_rescale_aug:
                        p = augment_patch_rescale_recompress(p, rng)
                    patches.append(p)
                    labels.append(d_id)

            x = _to_tensor_batch(patches, dev)
            y = torch.tensor(labels, dtype=torch.long, device=dev)

            optimizer.zero_grad(set_to_none=True)
            fmap = model(x)  # (N, D, ps, ps)
            emb = fmap.mean(dim=(-2, -1))  # (N, D)
            loss = criterion(emb, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu().item()))
        loss_history.append(float(np.mean(epoch_losses)))

    model.eval()
    return NoiseNetTrainResult(
        model=model,
        loss_history=loss_history,
        use_rescale_aug=use_rescale_aug,
        seed=seed,
    )
