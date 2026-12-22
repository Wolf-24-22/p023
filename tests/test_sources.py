"""Tests for data/sources.py."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from data.sources import (
    DATASET_REGISTRY,
    DatasetUnavailableError,
    check_sroie_finditagain_leakage,
    load_cord_v2,
    load_funsd,
    load_sroie,
)


def test_registry_has_expected_sources() -> None:
    assert {"synthetic", "cord_v2", "funsd", "sroie"}.issubset(DATASET_REGISTRY.keys())
    assert DATASET_REGISTRY["cord_v2"].license == "CC-BY-4.0"


def test_sroie_finditagain_leakage_guard() -> None:
    with pytest.raises(ValueError, match="Leakage guard"):
        check_sroie_finditagain_leakage(["synthetic", "sroie"], ["find_it_again"])
    # Safe when Find-It-Again! is not used or SROIE is not used.
    check_sroie_finditagain_leakage(["synthetic", "cord_v2"], ["find_it_again"])
    check_sroie_finditagain_leakage(["sroie"], ["doctamper"])


def test_missing_dirs_fail_loudly(tmp_path: Path) -> None:
    with pytest.raises(DatasetUnavailableError, match="cord_v2"):
        load_cord_v2(tmp_path / "missing_cord")
    with pytest.raises(DatasetUnavailableError, match="FUNSD"):
        load_funsd(tmp_path / "missing_funsd")
    with pytest.raises(DatasetUnavailableError, match="SROIE"):
        load_sroie(tmp_path / "missing_sroie", external_test_sets=("doctamper",))


def test_load_cord_v2_from_local_mock(tmp_path: Path) -> None:
    img_dir = tmp_path / "cord" / "train"
    img_dir.mkdir(parents=True)
    img = np.full((64, 48, 3), 240, dtype=np.uint8)
    cv2.imwrite(str(img_dir / "r01.png"), img)
    recs = load_cord_v2(tmp_path / "cord", target_size=(32, 32))
    assert len(recs) == 1
    assert recs[0].source_name == "cord_v2"
    assert recs[0].image_rgb.shape == (32, 32, 3)
