"""Single-page Noiseprint self-consistency heat map (no reference device needed).

How the inconsistency map works (viva explanation):
At test time we do NOT know which scanner or camera captured the document.
Instead, we assume most of the page belongs to a single authentic host device:
  1. NoiseNet extracts a dense L2-normalizable residual fingerprint map F.
  2. Sliding-window average pooling produces unit-norm patch descriptors z_p.
  3. We estimate the dominant host prototype mu_host using 2-step trimmed
     centroid estimation (discarding the 20% furthest outlier patches so a
     large splice cannot pull mu_host toward itself).
  4. Each patch gets raw cosine distance d_p = 1 - (z_p . mu_host).
  5. Raw distances are upsampled to full page resolution and mapped to a
     calibrated [0, 1] heat map via:
         h(y, x) = 1 - exp(-max(0, d(y, x)) / tau_cal)
     where tau_cal is fit ONLY on pristine training pages' 95th-percentile
     distance. That calibration is crucial: per-image min-max scaling would
     falsely paint pristine pages bright red!
"""

from __future__ import annotations

import cv2
import numpy as np
import torch

from forensics.postprocess import smooth_heatmap
from models.noise_net import NoiseNet, extract_patch_descriptors


def _robust_host_centroid(desc_flat: np.ndarray, trim_frac: float = 0.20, steps: int = 2) -> np.ndarray:
    """Compute a trimmed L2-normalized dominant-page fingerprint prototype."""
    # Start from coordinate-wise median (robust to large splices).
    mu = np.median(desc_flat, axis=0)
    mu /= float(np.linalg.norm(mu)) + 1e-8
    n = desc_flat.shape[0]
    keep_n = max(1, int(round(n * (1.0 - trim_frac))))
    for _ in range(steps):
        dists = 1.0 - desc_flat @ mu
        keep_idx = np.argpartition(dists, keep_n - 1)[:keep_n]
        mu = desc_flat[keep_idx].mean(axis=0)
        mu /= float(np.linalg.norm(mu)) + 1e-8
    return mu


def compute_raw_inconsistency_map(
    model: NoiseNet,
    img_rgb: np.ndarray,
    patch_size: int = 32,
    stride: int = 16,
    device: str = "cpu",
    trim_frac: float = 0.20,
) -> np.ndarray:
    """Return uncalibrated per-pixel cosine-distance inconsistency map."""
    h, w = img_rgb.shape[:2]
    x = torch.from_numpy(img_rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        fmap = model(x)
        desc = extract_patch_descriptors(fmap, patch_size=patch_size, stride=stride)  # (1, D, Hy, Wx)
    desc_np = desc[0].permute(1, 2, 0).cpu().numpy()  # (Hy, Wx, D)
    hy, wx, d = desc_np.shape
    flat = desc_np.reshape(hy * wx, d)
    if flat.shape[0] < 2:
        return np.zeros((h, w), dtype=np.float32)

    mu = _robust_host_centroid(flat, trim_frac=trim_frac)
    dist_grid = np.clip(1.0 - (desc_np @ mu), 0.0, 2.0).astype(np.float32)
    full = cv2.resize(dist_grid, (w, h), interpolation=cv2.INTER_LINEAR)
    return full.astype(np.float32)


def calibrate_inconsistency_scale(
    model: NoiseNet,
    pristine_images: list[np.ndarray],
    patch_size: int = 32,
    stride: int = 16,
    device: str = "cpu",
    quantile: float = 95.0,
) -> float:
    """Calibrate exponential heat-map scale tau_cal using ONLY pristine pages."""
    if not pristine_images:
        return 0.25
    q_vals: list[float] = []
    for img in pristine_images:
        raw = compute_raw_inconsistency_map(model, img, patch_size=patch_size, stride=stride, device=device)
        q_vals.append(float(np.percentile(raw, quantile)))
    # Scale so a pristine page's 95th percentile maps to ~0.39 (well below tamper peaks).
    tau = float(np.median(q_vals)) * 2.0
    return max(0.05, tau)


def compute_inconsistency_heatmap(
    model: NoiseNet,
    img_rgb: np.ndarray,
    patch_size: int = 32,
    stride: int = 16,
    tau_cal: float = 0.25,
    device: str = "cpu",
    smooth_sigma: float = 2.0,
) -> np.ndarray:
    """Return calibrated [0, 1] single-page tamper inconsistency heat map."""
    raw = compute_raw_inconsistency_map(model, img_rgb, patch_size=patch_size, stride=stride, device=device)
    hm = 1.0 - np.exp(-np.maximum(raw, 0.0) / max(1e-4, float(tau_cal)))
    return smooth_heatmap(hm, sigma=smooth_sigma)


def page_tamper_score(heatmap: np.ndarray, percentile: float = 99.0) -> float:
    """Aggregate a pixel heat map into a scalar page-level tamper score."""
    return float(np.percentile(heatmap, percentile))


class NoiseprintDetector:
    """Unified detector wrapper around a trained NoiseNet + pristine-calibrated tau_cal."""

    def __init__(
        self,
        model: NoiseNet,
        patch_size: int = 32,
        stride: int = 16,
        tau_cal: float = 0.25,
        device: str = "cpu",
        name: str = "NoiseNet_Aug",
    ) -> None:
        self.model = model
        self.patch_size = patch_size
        self.stride = stride
        self.tau_cal = float(tau_cal)
        self.device = device
        self.name = name

    def predict_heatmap(self, img_rgb: np.ndarray) -> np.ndarray:
        return compute_inconsistency_heatmap(
            self.model,
            img_rgb,
            patch_size=self.patch_size,
            stride=self.stride,
            tau_cal=self.tau_cal,
            device=self.device,
        )
