"""Deterministic group splitting with strict leakage and test-split locks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from config.schema import ProjectConfig
from data.invoices import (
    DEFAULT_NATIVE_DPIS,
    DocumentRegion,
    HELDOUT_TEST_FONTS,
    HELDOUT_TEST_LAYOUTS,
    TRAIN_DEV_FONTS,
    TRAIN_DEV_LAYOUTS,
    RenderedDocument,
    render_synthetic_document,
)
from data.sources import load_cord_v2

LOCKED_TEST_SPLITS: frozenset[str] = frozenset(
    {"test", "test_heldout_fonts", "test_heldout_layouts"}
)


@dataclass(frozen=True)
class DocumentSpec:
    """Metadata-only specification for a document before image rendering."""

    doc_id: str
    source_group_id: str
    split: str
    template_id: str
    font_family: str
    native_dpi: int
    seed: int


@dataclass(frozen=True)
class SplitManifest:
    """Complete split manifest across train, dev, and locked test partitions."""

    train: tuple[DocumentSpec, ...]
    dev: tuple[DocumentSpec, ...]
    test: tuple[DocumentSpec, ...]
    test_heldout_fonts: tuple[DocumentSpec, ...]
    test_heldout_layouts: tuple[DocumentSpec, ...]

    def all_splits(self) -> dict[str, tuple[DocumentSpec, ...]]:
        return {
            "train": self.train,
            "dev": self.dev,
            "test": self.test,
            "test_heldout_fonts": self.test_heldout_fonts,
            "test_heldout_layouts": self.test_heldout_layouts,
        }


def build_synthetic_split_manifest(
    n_train: int,
    n_dev: int,
    n_test: int,
    seed: int = 42,
    n_heldout_fonts: int | None = None,
    n_heldout_layouts: int | None = None,
) -> SplitManifest:
    """Build deterministic group-disjoint split metadata for synthetic documents."""
    rng = np.random.default_rng(seed)
    if n_heldout_fonts is None:
        n_heldout_fonts = max(4, n_test // 2)
    if n_heldout_layouts is None:
        n_heldout_layouts = max(4, n_test // 2)

    def _make_specs(
        prefix: str,
        split_name: str,
        count: int,
        fonts: tuple[str, ...],
        layouts: tuple[str, ...],
    ) -> tuple[DocumentSpec, ...]:
        specs: list[DocumentSpec] = []
        for idx in range(count):
            doc_seed = int(rng.integers(1, 2**31 - 1))
            doc_id = f"{prefix}_{idx:05d}"
            # Distinct group ID per source template+document instance guarantees zero group leakage.
            group_id = f"grp_{prefix}_{idx:05d}"
            specs.append(
                DocumentSpec(
                    doc_id=doc_id,
                    source_group_id=group_id,
                    split=split_name,
                    template_id=layouts[idx % len(layouts)],
                    font_family=fonts[idx % len(fonts)],
                    native_dpi=int(DEFAULT_NATIVE_DPIS[idx % len(DEFAULT_NATIVE_DPIS)]),
                    seed=doc_seed,
                )
            )
        return tuple(specs)

    manifest = SplitManifest(
        train=_make_specs("tr", "train", n_train, TRAIN_DEV_FONTS, TRAIN_DEV_LAYOUTS),
        dev=_make_specs("dv", "dev", n_dev, TRAIN_DEV_FONTS, TRAIN_DEV_LAYOUTS),
        test=_make_specs("te", "test", n_test, TRAIN_DEV_FONTS, TRAIN_DEV_LAYOUTS),
        test_heldout_fonts=_make_specs(
            "thf", "test_heldout_fonts", n_heldout_fonts, HELDOUT_TEST_FONTS, TRAIN_DEV_LAYOUTS
        ),
        test_heldout_layouts=_make_specs(
            "thl", "test_heldout_layouts", n_heldout_layouts, TRAIN_DEV_FONTS, HELDOUT_TEST_LAYOUTS
        ),
    )
    assert_no_leakage(manifest)
    return manifest


def assert_no_leakage(manifest: SplitManifest) -> None:
    """Assert strict group-ID disjointness and zero held-out font/layout leakage into train/dev."""
    seen_groups: dict[str, str] = {}
    seen_ids: set[str] = set()
    heldout_fonts = set(HELDOUT_TEST_FONTS)
    heldout_layouts = set(HELDOUT_TEST_LAYOUTS)

    for split_name, specs in manifest.all_splits().items():
        for spec in specs:
            if spec.doc_id in seen_ids:
                raise AssertionError(f"Duplicate doc_id {spec.doc_id!r} in split {split_name}")
            seen_ids.add(spec.doc_id)

            prev_split = seen_groups.get(spec.source_group_id)
            if prev_split is not None and prev_split != split_name:
                raise AssertionError(
                    f"Group leakage detected: {spec.source_group_id!r} appears in "
                    f"both {prev_split!r} and {split_name!r}"
                )
            seen_groups[spec.source_group_id] = split_name

            if split_name in {"train", "dev"}:
                if spec.font_family in heldout_fonts:
                    raise AssertionError(
                        f"Held-out font {spec.font_family!r} leaked into {split_name}"
                    )
                if spec.template_id in heldout_layouts:
                    raise AssertionError(
                        f"Held-out layout {spec.template_id!r} leaked into {split_name}"
                    )


def render_split_documents(
    specs: Iterable[DocumentSpec],
    target_size: tuple[int, int],
    allow_test_access: bool = False,
) -> list[RenderedDocument]:
    """Render documents for a split, blocking test splits until explicitly unlocked."""
    rendered: list[RenderedDocument] = []
    for spec in specs:
        if spec.split in LOCKED_TEST_SPLITS and not allow_test_access:
            raise PermissionError(
                f"Test split {spec.split!r} is locked until Phase 8 freeze commit and H3 resume."
            )
        rendered.append(
            render_synthetic_document(
                doc_id=spec.doc_id,
                source_group_id=spec.source_group_id,
                template_id=spec.template_id,
                font_family=spec.font_family,
                native_dpi=spec.native_dpi,
                seed=spec.seed,
                target_size=target_size,
            )
        )
    return rendered


def _cord_regions_for_canvas(img_h: int, img_w: int, margin_px: int) -> list[DocumentRegion]:
    """Generate 4 safe interior target boxes for tampering on real receipt scans."""
    m = max(8, min(margin_px, min(img_h, img_w) // 8))
    ih = max(32, img_h - 2 * m)
    iw = max(48, img_w - 2 * m)
    bh = max(16, int(ih * 0.14))
    bw = max(36, int(iw * 0.42))
    x_left = m + int(iw * 0.05)
    x_right = max(m, img_w - m - bw - int(iw * 0.05))
    return [
        DocumentRegion((x_left, m + int(ih * 0.08), x_left + bw, m + int(ih * 0.08) + bh), "header", "RECEIPT", TRAIN_DEV_FONTS[0], 11.0, (245, 245, 245), 300),
        DocumentRegion((x_right, m + int(ih * 0.25), x_right + bw, m + int(ih * 0.25) + bh), "date", "2025-01-01", TRAIN_DEV_FONTS[0], 9.5, (245, 245, 245), 300),
        DocumentRegion((x_left, m + int(ih * 0.48), x_left + bw, m + int(ih * 0.48) + bh), "line_item", "Item x1", TRAIN_DEV_FONTS[0], 9.5, (245, 245, 245), 300),
        DocumentRegion((x_right, m + int(ih * 0.72), x_right + bw, m + int(ih * 0.72) + bh), "amount", "$125.00", TRAIN_DEV_FONTS[0], 10.5, (245, 245, 245), 300),
    ]


def load_split_documents_from_config(
    cfg: ProjectConfig,
    manifest: SplitManifest,
    split_name: str,
    cord_dir: str | Path = "datasets/cord_v2",
    allow_test_access: bool = False,
) -> list[RenderedDocument]:
    """Load split documents honoring test lock and mixing CORD v2 when enabled in config.

    When 'cord_v2' is listed in `cfg.sources`, CORD records are deterministically
    partitioned 70/15/15 into train/dev/test (group-disjoint by receipt stem) and
    replace up to half of the synthetic docs in that split.
    """
    if split_name in LOCKED_TEST_SPLITS and not allow_test_access:
        raise PermissionError(
            f"Test split {split_name!r} is locked until Phase 8 freeze commit and H3 resume."
        )
    all_sp = manifest.all_splits()
    if split_name not in all_sp:
        raise ValueError(f"Unknown split_name: {split_name!r}")

    synth_specs = all_sp[split_name]
    use_cord = ("cord_v2" in cfg.sources) and (split_name in {"train", "dev", "test"})
    if not use_cord:
        return render_split_documents(synth_specs, cfg.image_size, allow_test_access=allow_test_access)

    # Load CORD v2 (raises DatasetUnavailableError loudly if missing).
    cord_records = load_cord_v2(cord_dir, target_size=cfg.image_size)
    rng = np.random.default_rng(202601)
    order = rng.permutation(len(cord_records))
    n_total = len(order)
    n_tr = int(round(0.70 * n_total))
    n_dv = int(round(0.15 * n_total))
    if split_name == "train":
        picked = [cord_records[int(i)] for i in order[:n_tr]]
    elif split_name == "dev":
        picked = [cord_records[int(i)] for i in order[n_tr : n_tr + n_dv]]
    else:
        picked = [cord_records[int(i)] for i in order[n_tr + n_dv :]]

    n_target = len(synth_specs)
    n_cord_take = min(len(picked), n_target // 2)
    n_synth_take = n_target - n_cord_take

    docs = render_split_documents(
        synth_specs[:n_synth_take], cfg.image_size, allow_test_access=allow_test_access
    )
    h, w = cfg.image_size
    regions = _cord_regions_for_canvas(h, w, cfg.border_margin_px)
    for rec in picked[:n_cord_take]:
        bg = tuple(int(v) for v in np.percentile(rec.image_rgb.reshape(-1, 3), 85, axis=0))
        docs.append(
            RenderedDocument(
                doc_id=rec.doc_id,
                source_group_id=rec.source_group_id,
                template_id="cord_v2_receipt",
                font_family=TRAIN_DEV_FONTS[0],
                native_dpi=300,
                image_rgb=rec.image_rgb,
                regions=list(regions),
                paper_rgb=(bg[0], bg[1], bg[2]),
                page_size_pt=(400.0, 400.0 * (h / float(w))),
            )
        )
    return docs
