"""Pristine document source loaders, download instructions, and leakage guards."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


class DatasetUnavailableError(FileNotFoundError):
    """Raised when an external dataset is not yet present locally (Trigger H1)."""


@dataclass(frozen=True)
class PristineSourceSpec:
    """Metadata describing a pristine document source and its license."""

    name: str
    url: str
    license: str
    requires_human_action: bool
    notes: str


DATASET_REGISTRY: dict[str, PristineSourceSpec] = {
    "synthetic": PristineSourceSpec(
        name="synthetic",
        url="internal://data/invoices.py",
        license="MIT (project-generated)",
        requires_human_action=False,
        notes="Deterministic vector invoices/receipts/certificates rendered via reportlab + pypdfium2.",
    ),
    "cord_v2": PristineSourceSpec(
        name="cord_v2",
        url="https://huggingface.co/datasets/naver-clova-ix/cord-v2",
        license="CC-BY-4.0",
        requires_human_action=False,
        notes="NAVER CLOVA Consolidated Receipt Dataset v2. Publicly downloadable via Hugging Face datasets.",
    ),
    "funsd": PristineSourceSpec(
        name="funsd",
        url="https://guillaumejaume.github.io/FUNSD/",
        license="Non-commercial research/education only (18+, RVL-CDIP derived)",
        requires_human_action=True,
        notes="Requires agreeing to official terms of use before downloading (H1).",
    ),
    "sroie": PristineSourceSpec(
        name="sroie",
        url="https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE",
        license="Non-commercial research (ICDAR 2019 RRC; mirrors vary CC-BY-2.0/4.0)",
        requires_human_action=True,
        notes="BLOCKED from train/dev when Find-It-Again! is used for zero-shot test (same base receipts).",
    ),
}


@dataclass
class PristineSourceRecord:
    """A single loaded pristine document page."""

    doc_id: str
    source_name: str
    source_group_id: str
    image_rgb: np.ndarray


def check_sroie_finditagain_leakage(
    train_sources: tuple[str, ...] | list[str],
    external_test_sets: tuple[str, ...] | list[str],
) -> None:
    """Prevent leakage between SROIE and Find-It-Again! (which reuses SROIE receipts)."""
    train_lower = {s.lower() for s in train_sources}
    ext_lower = {s.lower() for s in external_test_sets}
    if "sroie" in train_lower and "find_it_again" in ext_lower:
        raise ValueError(
            "Leakage guard triggered: 'sroie' cannot be used in train/dev when "
            "'find_it_again' is an external zero-shot test set because Find-It-Again! "
            "is derived directly from SROIE receipt images."
        )


def _load_images_from_dir(
    root: Path,
    source_name: str,
    target_size: tuple[int, int] | None = None,
    max_items: int | None = None,
) -> list[PristineSourceRecord]:
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    if max_items is not None:
        files = files[:max_items]
    records: list[PristineSourceRecord] = []
    for path in files:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if target_size is not None and (rgb.shape[0] != target_size[0] or rgb.shape[1] != target_size[1]):
            rgb = cv2.resize(rgb, (target_size[1], target_size[0]), interpolation=cv2.INTER_AREA)
        doc_id = f"{source_name}_{path.stem}"
        records.append(
            PristineSourceRecord(
                doc_id=doc_id,
                source_name=source_name,
                source_group_id=f"{source_name}:{path.stem}",
                image_rgb=rgb,
            )
        )
    return records


def load_cord_v2(
    data_dir: str | Path = "datasets/cord_v2",
    target_size: tuple[int, int] | None = None,
    max_items: int | None = None,
) -> list[PristineSourceRecord]:
    """Load CORD v2 receipt images from a local directory; fail loudly if absent."""
    root = Path(data_dir)
    if not root.exists():
        raise DatasetUnavailableError(
            f"CORD v2 directory not found at {root}. To download (CC-BY-4.0), run:\n"
            f"  python -m data.sources --download cord_v2 --target-dir {root}"
        )
    records = _load_images_from_dir(root, "cord_v2", target_size=target_size, max_items=max_items)
    if not records:
        raise DatasetUnavailableError(f"No images found under {root} for cord_v2.")
    return records


def load_funsd(
    data_dir: str | Path = "datasets/funsd",
    target_size: tuple[int, int] | None = None,
    max_items: int | None = None,
) -> list[PristineSourceRecord]:
    """Load FUNSD form images from a local directory; fail loudly with H1 instructions."""
    root = Path(data_dir)
    if not root.exists():
        raise DatasetUnavailableError(
            f"FUNSD directory not found at {root} (H1).\n"
            "Visit https://guillaumejaume.github.io/FUNSD/ , accept the 18+ non-commercial\n"
            "research license, download and extract dataset.zip into datasets/funsd/."
        )
    records = _load_images_from_dir(root, "funsd", target_size=target_size, max_items=max_items)
    if not records:
        raise DatasetUnavailableError(f"No images found under {root} for funsd.")
    return records


def load_sroie(
    data_dir: str | Path = "datasets/sroie",
    target_size: tuple[int, int] | None = None,
    max_items: int | None = None,
    external_test_sets: tuple[str, ...] = ("find_it_again",),
) -> list[PristineSourceRecord]:
    """Load SROIE receipts with an automatic leakage guard against Find-It-Again!."""
    check_sroie_finditagain_leakage(["sroie"], external_test_sets)
    root = Path(data_dir)
    if not root.exists():
        raise DatasetUnavailableError(
            f"SROIE directory not found at {root} (H1).\n"
            "Download ICDAR 2019 SROIE (e.g. from Kaggle/HF mirror) into datasets/sroie/."
        )
    records = _load_images_from_dir(root, "sroie", target_size=target_size, max_items=max_items)
    if not records:
        raise DatasetUnavailableError(f"No images found under {root} for sroie.")
    return records


def download_cord_v2(target_dir: str | Path = "datasets/cord_v2", split: str = "train", max_items: int = 400) -> int:
    """Explicit CLI action to download CC-BY-4.0 CORD v2 images via Hugging Face datasets."""
    from datasets import load_dataset  # Lazy import so tests stay fast and offline.

    out = Path(target_dir) / split
    out.mkdir(parents=True, exist_ok=True)
    ds: Any = load_dataset("naver-clova-ix/cord-v2", split=split)
    count = 0
    for idx, row in enumerate(ds):
        if idx >= max_items:
            break
        img = row["image"].convert("RGB")
        img.save(out / f"cord_{split}_{idx:05d}.png")
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Pristine document source utilities.")
    parser.add_argument("--download", choices=["cord_v2"], required=True)
    parser.add_argument("--target-dir", default="datasets/cord_v2")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-items", type=int, default=400)
    args = parser.parse_args()

    if args.download == "cord_v2":
        n = download_cord_v2(args.target_dir, split=args.split, max_items=args.max_items)
        print(f"Downloaded {n} cord_v2 ({args.split}) images to {args.target_dir}")


if __name__ == "__main__":
    main()
