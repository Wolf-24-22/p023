"""Tests for data/doctamper.py."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from data.doctamper import load_doctamper_subset
from data.sources import DatasetUnavailableError


def test_load_doctamper_missing_raises_h1(tmp_path: Path) -> None:
    with pytest.raises(DatasetUnavailableError, match="H1"):
        load_doctamper_subset(tmp_path / "missing", subset="TestingSet")


def test_load_doctamper_mock_pairs(tmp_path: Path) -> None:
    sub = tmp_path / "doctamper" / "FCD"
    (sub / "images").mkdir(parents=True)
    (sub / "masks").mkdir(parents=True)
    img = np.full((64, 64, 3), 240, dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[10:25, 10:25] = 255
    cv2.imwrite(str(sub / "images" / "doc01.png"), img)
    cv2.imwrite(str(sub / "masks" / "doc01.png"), mask)

    out = load_doctamper_subset(tmp_path / "doctamper", subset="FCD", target_size=(32, 32))
    assert len(out) == 1
    assert out[0].is_tampered is True
    assert out[0].image_rgb.shape == (32, 32, 3)
    assert out[0].gt_mask.any()
