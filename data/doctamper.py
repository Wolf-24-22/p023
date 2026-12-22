"""Offline-testable loader for DocTamper (CVPR 2023) subsets (H1)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from data.sources import DatasetUnavailableError

DOCTAMPER_SUBSETS: tuple[str, ...] = ("TestingSet", "FCD", "SCD")


@dataclass
class ExternalForgerySample:
    """Standardized sample from a public forged-document dataset."""

    sample_id: str
    dataset_name: str
    subset: str
    image_rgb: np.ndarray  # uint8 (H, W, 3)
    gt_mask: np.ndarray  # bool (H, W)
    is_tampered: bool
    source_group_id: str


def _load_image_mask_pairs(
    images_dir: Path,
    masks_dir: Path,
    dataset_name: str,
    subset: str,
    target_size: tuple[int, int] | None = None,
    max_items: int | None = None,
) -> list[ExternalForgerySample]:
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    img_files = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if max_items is not None:
        img_files = img_files[:max_items]

    samples: list[ExternalForgerySample] = []
    for img_path in img_files:
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mask_path = None
        for ext in (".png", ".bmp", ".tif", ".jpg"):
            cand = masks_dir / f"{img_path.stem}{ext}"
            if cand.exists():
                mask_path = cand
                break
        if mask_path is not None:
            m_raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            gt = (m_raw > 127) if m_raw is not None else np.zeros(rgb.shape[:2], dtype=bool)
        else:
            gt = np.zeros(rgb.shape[:2], dtype=bool)

        if target_size is not None and (rgb.shape[0] != target_size[0] or rgb.shape[1] != target_size[1]):
            rgb = cv2.resize(rgb, (target_size[1], target_size[0]), interpolation=cv2.INTER_AREA)
            gt = cv2.resize(gt.astype(np.uint8), (target_size[1], target_size[0]), interpolation=cv2.INTER_NEAREST) > 0

        samples.append(
            ExternalForgerySample(
                sample_id=f"{dataset_name}_{subset}_{img_path.stem}",
                dataset_name=dataset_name,
                subset=subset,
                image_rgb=rgb,
                gt_mask=gt.astype(bool),
                is_tampered=bool(gt.any()),
                source_group_id=f"{dataset_name}:{subset}:{img_path.stem}",
            )
        )
    return samples


def load_doctamper_subset(
    data_dir: str | Path = "datasets/doctamper",
    subset: str = "TestingSet",
    target_size: tuple[int, int] | None = None,
    max_items: int | None = None,
) -> list[ExternalForgerySample]:
    """Load an extracted DocTamper subset (`<root>/<subset>/images` + `masks/`).

    Raises DatasetUnavailableError with exact H1 institutional-access steps if missing.
    """
    if subset not in DOCTAMPER_SUBSETS:
        raise ValueError(f"Unknown DocTamper subset {subset!r}; expected one of {DOCTAMPER_SUBSETS}")
    sub_dir = Path(data_dir) / subset
    images_dir = sub_dir / "images"
    masks_dir = sub_dir / "masks"
    if not images_dir.exists() or not masks_dir.exists():
        raise DatasetUnavailableError(
            f"DocTamper subset {subset!r} not found at {sub_dir} (H1).\n"
            "DocTamper requires academic non-commercial approval/password via:\n"
            "  https://github.com/qcf-568/DocTamper\n"
            "Extract image/mask pairs into datasets/doctamper/<subset>/{images,masks}/."
        )
    return _load_image_mask_pairs(
        images_dir, masks_dir, "doctamper", subset, target_size=target_size, max_items=max_items
    )
