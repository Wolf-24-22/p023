"""Tests for data/splits.py."""

from __future__ import annotations

import pytest

from data.invoices import HELDOUT_TEST_FONTS, HELDOUT_TEST_LAYOUTS
from data.splits import (
    DocumentSpec,
    SplitManifest,
    assert_no_leakage,
    build_synthetic_split_manifest,
    render_split_documents,
)


def test_build_manifest_no_leakage() -> None:
    manifest = build_synthetic_split_manifest(n_train=12, n_dev=12, n_test=8, seed=42)
    assert_no_leakage(manifest)
    assert len(manifest.train) == 12
    assert len(manifest.dev) == 12
    assert len(manifest.test) == 8
    assert all(s.font_family in HELDOUT_TEST_FONTS for s in manifest.test_heldout_fonts)
    assert all(s.template_id in HELDOUT_TEST_LAYOUTS for s in manifest.test_heldout_layouts)


def test_assert_no_leakage_catches_group_overlap() -> None:
    s1 = DocumentSpec("a", "shared_grp", "train", "inv_modern", "DejaVuSans", 300, 1)
    s2 = DocumentSpec("b", "shared_grp", "dev", "inv_modern", "DejaVuSans", 300, 2)
    bad = SplitManifest(train=(s1,), dev=(s2,), test=(), test_heldout_fonts=(), test_heldout_layouts=())
    with pytest.raises(AssertionError, match="Group leakage"):
        assert_no_leakage(bad)


def test_assert_no_leakage_catches_heldout_font_in_dev() -> None:
    s1 = DocumentSpec("a", "g1", "dev", "inv_modern", HELDOUT_TEST_FONTS[0], 300, 1)
    bad = SplitManifest(train=(), dev=(s1,), test=(), test_heldout_fonts=(), test_heldout_layouts=())
    with pytest.raises(AssertionError, match="Held-out font"):
        assert_no_leakage(bad)


def test_test_split_locked_by_default() -> None:
    manifest = build_synthetic_split_manifest(n_train=2, n_dev=2, n_test=2, seed=1)
    with pytest.raises(PermissionError, match="locked"):
        render_split_documents(manifest.test, target_size=(128, 128), allow_test_access=False)
    with pytest.raises(PermissionError, match="locked"):
        render_split_documents(manifest.test_heldout_fonts, target_size=(128, 128))
    # Train and dev render freely.
    dev_docs = render_split_documents(manifest.dev, target_size=(128, 128))
    assert len(dev_docs) == 2
