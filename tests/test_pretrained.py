"""Tests for baselines/pretrained.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from baselines.pretrained import PretrainedExternalDetector


def test_pretrained_missing_weights_reports_h1(tmp_path: Path) -> None:
    det = PretrainedExternalDetector("ExternalStub", tmp_path / "missing.pt")
    st = det.status()
    assert st.available is False
    assert "NOT_AVAILABLE_H1" in st.reason
    with pytest.raises(FileNotFoundError, match="NOT_AVAILABLE_H1"):
        det.predict_heatmap(np.zeros((32, 32, 3), dtype=np.uint8))
