"""SRM noise-residual local variance baseline detector."""

from __future__ import annotations

import numpy as np

from features.handcrafted import compute_srm_residual_maps
from forensics.postprocess import smooth_heatmap


class NoiseVarianceDetector:
    """Calibrated SRM residual local-variance deviation baseline."""

    name = "NoiseVar_SRM"

    def __init__(self, var_window: int = 15, scale: float = 4.0) -> None:
        self.var_window = int(var_window)
        self.scale = max(1e-3, float(scale))

    def fit_calibration(self, pristine_images: list[np.ndarray]) -> None:
        if not pristine_images:
            return
        vals = [
            float(np.percentile(compute_srm_residual_maps(img, self.var_window)[1], 95))
            for img in pristine_images
        ]
        self.scale = max(0.5, float(np.median(vals)) * 2.0)

    def predict_heatmap(self, img_rgb: np.ndarray) -> np.ndarray:
        _, dev = compute_srm_residual_maps(img_rgb, var_window=self.var_window)
        hm = 1.0 - np.exp(-np.maximum(dev, 0.0) / self.scale)
        return smooth_heatmap(hm, sigma=1.5)
