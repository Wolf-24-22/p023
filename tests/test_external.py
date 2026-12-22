"""Tests for data/external.py."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from data.external import load_find_it_again
from data.sources import DatasetUnavailableError


def test_find_it_again_missing_raises_h1(tmp_path: Path) -> None:
    with pytest.raises(DatasetUnavailableError, match="H1"):
        load_find_it_again(tmp_path / "missing")


def test_find_it_again_mock_bboxes(tmp_path: Path) -> None:
    root = tmp_path / "fia"
    (root / "images").mkdir(parents=True)
    cv2.imwrite(str(root / "images" / "r1.png"), np.full((64, 64, 3), 230, dtype=np.uint8))
    cv2.imwrite(str(root / "images" / "r2.png"), np.full((64, 64, 3), 230, dtype=np.uint8))
    (root / "annotations.json").write_text(
        json.dumps({"r1": {"is_tampered": True, "bboxes": [[10, 10, 30, 30]]}, "r2": {"is_tampered": False, "bboxes": []}}),
        encoding="utf-8",
    )
    recs = load_find_it_again(root)
    assert len(recs) == 2
    by_id = {r.sample_id: r for r in recs}
    assert by_id["find_it_again_r1"].is_tampered is True
    assert int(by_id["find_it_again_r1"].gt_mask.sum()) == 400
    assert by_id["find_it_again_r2"].is_tampered is False
    assert not by_id["find_it_again_r2"].gt_mask.any()
