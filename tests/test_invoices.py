"""Tests for data/invoices.py."""

from __future__ import annotations

import numpy as np

from data.invoices import (
    HELDOUT_TEST_FONTS,
    HELDOUT_TEST_LAYOUTS,
    TRAIN_DEV_FONTS,
    TRAIN_DEV_LAYOUTS,
    render_synthetic_document,
    render_text_patch,
)


def test_font_and_layout_partitions_disjoint() -> None:
    assert set(TRAIN_DEV_FONTS).isdisjoint(set(HELDOUT_TEST_FONTS))
    assert set(TRAIN_DEV_LAYOUTS).isdisjoint(set(HELDOUT_TEST_LAYOUTS))


def test_render_synthetic_document_determinism_and_regions() -> None:
    d1 = render_synthetic_document(
        doc_id="inv_0",
        source_group_id="g_0",
        template_id="inv_modern",
        font_family="DejaVuSans",
        native_dpi=300,
        seed=123,
        target_size=(256, 256),
    )
    d2 = render_synthetic_document(
        doc_id="inv_0",
        source_group_id="g_0",
        template_id="inv_modern",
        font_family="DejaVuSans",
        native_dpi=300,
        seed=123,
        target_size=(256, 256),
    )
    assert d1.image_rgb.shape == (256, 256, 3)
    assert d1.image_rgb.dtype == np.uint8
    assert np.array_equal(d1.image_rgb, d2.image_rgb)
    kinds = {r.kind for r in d1.regions}
    assert {"header", "line_item", "amount", "logo", "stamp"}.issubset(kinds)
    for r in d1.regions:
        x0, y0, x1, y1 = r.bbox
        assert 0 <= x0 < x1 <= 256
        assert 0 <= y0 < y1 <= 256
        assert r.native_dpi == 300


def test_all_templates_render_non_blank() -> None:
    for tpl in TRAIN_DEV_LAYOUTS + HELDOUT_TEST_LAYOUTS:
        font = TRAIN_DEV_FONTS[0] if tpl in TRAIN_DEV_LAYOUTS else HELDOUT_TEST_FONTS[0]
        doc = render_synthetic_document(
            doc_id=f"t_{tpl}",
            source_group_id=f"g_{tpl}",
            template_id=tpl,
            font_family=font,
            native_dpi=150,
            seed=7,
            target_size=(256, 256),
        )
        assert doc.image_rgb.std() > 5.0


def test_render_text_patch() -> None:
    patch = render_text_patch("$9,999.00", "DejaVuSerif", 10.0, (24, 90), native_dpi=450, align_right=True)
    assert patch.shape == (24, 90, 3)
    assert patch.dtype == np.uint8
    assert patch.min() < 150
