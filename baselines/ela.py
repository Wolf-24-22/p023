"""Error Level Analysis (ELA) baseline detector."""

from __future__ import annotations

import numpy as np

from features.handcrafted import compute_ela_map


class ELADetector:
    """Calibrated ELA baseline outputting [0, 1] heat maps."""

    name = "ELA"

    def __init__(self, quality: int = 90, scale: float = 10.0) -> None:
        self.quality = int(quality)
        self.scale = max(1e-3, float(scale))

    def fit_calibration(self, pristine_images: list[np.ndarray]) -> None:
        """Calibrate normalization scale using pristine training pages only."""
        if not pristine_images:
            return
        vals = [float(np.percentile(compute_ela_map(img, self.quality), 98)) for img in pristine_images]
        self.scale = max(1.0, float(np.median(vals)) * 2.5)

    def predict_heatmap(self, img_rgb: np.ndarray) -> np.ndarray:
        raw = compute_ela_map(img_rgb, quality=self.quality)
        hm = 1.0 - np.exp(-np.maximum(raw, 0.0) / self.scale)
        return np.clip(hm, 0.0, 1.0).astype(np.float32)
