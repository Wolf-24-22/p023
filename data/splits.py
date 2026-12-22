"""Deterministic group splitting with strict leakage and test-split locks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from data.invoices import (
    DEFAULT_NATIVE_DPIS,
    HELDOUT_TEST_FONTS,
    HELDOUT_TEST_LAYOUTS,
    TRAIN_DEV_FONTS,
    TRAIN_DEV_LAYOUTS,
    RenderedDocument,
    render_synthetic_document,
)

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
