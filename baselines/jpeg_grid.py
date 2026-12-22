"""JPEG 8x8 DCT grid anomaly baseline detector."""

from __future__ import annotations

import numpy as np

from features.handcrafted import compute_dct_grid_map, compute_resampling_map
from forensics.postprocess import smooth_heatmap


class JPEGGridDetector:
    """Calibrated JPEG block-grid + resampling anomaly baseline."""

    name = "JPEG_Grid"

    def __init__(self, window: int = 32, stride: int = 16, scale: float = 0.5) -> None:
        self.window = int(window)
        self.stride = int(stride)
        self.scale = max(1e-3, float(scale))

    def _raw(self, img_rgb: np.ndarray) -> np.ndarray:
        g = compute_dct_grid_map(img_rgb, window=self.window, stride=self.stride)
        r = compute_resampling_map(img_rgb, window=self.window, stride=self.stride)
        return (0.7 * g + 0.3 * np.clip(r / 5.0, 0.0, 2.0)).astype(np.float32)

    def fit_calibration(self, pristine_images: list[np.ndarray]) -> None:
        if not pristine_images:
            return
        vals = [float(np.percentile(self._raw(img), 95)) for img in pristine_images]
        self.scale = max(0.05, float(np.median(vals)) * 2.0)

    def predict_heatmap(self, img_rgb: np.ndarray) -> np.ndarray:
        raw = self._raw(img_rgb)
        hm = 1.0 - np.exp(-np.maximum(raw, 0.0) / self.scale)
        return smooth_heatmap(hm, sigma=1.5)
