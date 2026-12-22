"""Optional external pretrained detector wrapper (H1 — never downloads or fakes)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class PretrainedSpec:
    name: str
    weights_path: Path
    license: str
    available: bool
    reason: str


class PretrainedExternalDetector:
    """Stub wrapper for optional zero-shot external weights placed in weights/external/.

    Per hard rules: never download weights implicitly and never claim comparison
    against a baseline that was not actually run.
    """

    def __init__(
        self,
        name: str,
        weights_path: str | Path = "weights/external/external_detector.pt",
        license_name: str = "Verify upstream license before use (H1)",
    ) -> None:
        self.name = name
        self.weights_path = Path(weights_path)
        self.license_name = license_name
        self.available = self.weights_path.exists()

    def status(self) -> PretrainedSpec:
        if self.available:
            return PretrainedSpec(
                name=self.name,
                weights_path=self.weights_path,
                license=self.license_name,
                available=True,
                reason="Weights file present; requires matching loader hook for execution.",
            )
        return PretrainedSpec(
            name=self.name,
            weights_path=self.weights_path,
            license=self.license_name,
            available=False,
            reason=f"NOT_AVAILABLE_H1: missing {self.weights_path}. Not included in evaluation.",
        )

    def predict_heatmap(self, img_rgb: np.ndarray) -> np.ndarray:
        if not self.available:
            raise FileNotFoundError(self.status().reason)
        raise NotImplementedError(
            f"External architecture adapter not configured for {self.name!r}. "
            "Add model loader matching the verified weight checkpoint."
        )
