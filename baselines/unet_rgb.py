"""Strong supervised RGB U-Net baseline trained on synthetic tampering."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from config.schema import ProjectConfig
from data.tamper import DocumentSample
from models.seg_unet import SegUNet


def _dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


@dataclass
class UNetTrainResult:
    detector: "SupervisedUNetDetector"
    loss_history: list[float]
    seed: int


class SupervisedUNetDetector:
    """Supervised RGB U-Net baseline wrapper implementing `.predict_heatmap()`."""

    def __init__(self, model: SegUNet, device: str = "cpu", name: str = "UNet_RGB") -> None:
        self.model = model
        self.device = device
        self.name = name

    def predict_heatmap(self, img_rgb: np.ndarray) -> np.ndarray:
        self.model.eval()
        use_amp = str(self.device).startswith("cuda")
        x = (
            torch.from_numpy(img_rgb.astype(np.float32) / 255.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.device)
        )
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = self.model(x)
            probs = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
        return np.clip(probs, 0.0, 1.0).astype(np.float32)


def train_unet_baseline(
    cfg: ProjectConfig,
    train_samples: list[DocumentSample],
    seed: int = 42,
    device: str = "cpu",
    name: str = "UNet_RGB",
) -> UNetTrainResult:
    """Train SegUNet with BCE + Dice loss using micro-batch grad accum + CUDA FP16 AMP."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    dev = torch.device(device)
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    model = SegUNet(in_channels=3, base_channels=cfg.unet_base_channels, out_channels=1).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([4.0], device=dev))

    n = len(train_samples)
    bs = max(1, min(cfg.batch_size, n))
    # Cap micro-batch on high-resolution pages (e.g. 768x512) to fit comfortably in 15 GB T4 VRAM
    # while accumulating gradients to preserve the exact effective batch size `bs`.
    h0, w0 = train_samples[0].image_rgb.shape[:2] if n > 0 else (256, 256)
    micro_bs = min(bs, 4) if (h0 * w0 > 131072) else bs
    loss_history: list[float] = []

    model.train()
    for _epoch in range(cfg.train_epochs):
        order = rng.permutation(n)
        epoch_losses: list[float] = []
        for start in range(0, n, bs):
            batch_idx = order[start : start + bs]
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            total_in_batch = float(len(batch_idx))
            for m_start in range(0, len(batch_idx), micro_bs):
                sub_idx = batch_idx[m_start : m_start + micro_bs]
                imgs = np.stack([train_samples[int(i)].image_rgb for i in sub_idx], axis=0).astype(np.float32) / 255.0
                masks = np.stack([train_samples[int(i)].gt_mask.astype(np.float32) for i in sub_idx], axis=0)
                x = torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous().to(dev)
                y = torch.from_numpy(masks).unsqueeze(1).contiguous().to(dev)

                weight = float(len(sub_idx)) / total_in_batch
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(x)
                    loss = (0.5 * bce(logits, y) + 0.5 * _dice_loss(logits, y)) * weight
                scaler.scale(loss).backward()
                step_loss += float(loss.detach().cpu().item())

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
            epoch_losses.append(step_loss)
        loss_history.append(float(np.mean(epoch_losses)))

    model.eval()
    return UNetTrainResult(
        detector=SupervisedUNetDetector(model=model, device=device, name=name),
        loss_history=loss_history,
        seed=seed,
    )
