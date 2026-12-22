"""Offline-testable loader for external forged-document benchmarks (Find-It-Again!, RTM)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from data.doctamper import ExternalForgerySample
from data.sources import DatasetUnavailableError


def _mask_from_bboxes(height: int, width: int, bboxes: list[list[float]]) -> np.ndarray:
    mask = np.zeros((height, width), dtype=bool)
    for box in bboxes:
        if len(box) != 4:
            continue
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        x0 = max(0, min(width, x0))
        x1 = max(x0, min(width, x1))
        y0 = max(0, min(height, y0))
        y1 = max(y0, min(height, y1))
        mask[y0:y1, x0:x1] = True
    return mask


def load_find_it_again(
    data_dir: str | Path = "datasets/find_it_again",
    target_size: tuple[int, int] | None = None,
    max_items: int | None = None,
) -> list[ExternalForgerySample]:
    """Load Find-It-Again! receipts from `images/` + optional `masks/` or `annotations.json`.

    Expected `annotations.json` format (optional alternative to `masks/`):
      {"<stem>": {"is_tampered": true, "bboxes": [[x0, y0, x1, y1], ...]}}
    """
    root = Path(data_dir)
    images_dir = root / "images"
    masks_dir = root / "masks"
    ann_path = root / "annotations.json"
    if not images_dir.exists():
        raise DatasetUnavailableError(
            f"Find-It-Again! directory not found at {images_dir} (H1).\n"
            "Download 'Find it again! Dataset' from Kaggle (ICDAR receipt forgery benchmark)\n"
            "and place images under datasets/find_it_again/images/ with masks/ or annotations.json."
        )

    anns: dict[str, dict] = {}
    if ann_path.exists():
        anns = json.loads(ann_path.read_text(encoding="utf-8"))

    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    files = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if max_items is not None:
        files = files[:max_items]

    samples: list[ExternalForgerySample] = []
    for p in files:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        mask_file = masks_dir / f"{p.stem}.png" if masks_dir.exists() else None
        if mask_file is not None and mask_file.exists():
            m_raw = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
            gt = (m_raw > 127) if m_raw is not None else np.zeros((h, w), dtype=bool)
            is_t = bool(gt.any())
        elif p.stem in anns:
            entry = anns[p.stem]
            gt = _mask_from_bboxes(h, w, entry.get("bboxes", []))
            is_t = bool(entry.get("is_tampered", gt.any()))
        else:
            gt = np.zeros((h, w), dtype=bool)
            is_t = False

        if target_size is not None and (h != target_size[0] or w != target_size[1]):
            rgb = cv2.resize(rgb, (target_size[1], target_size[0]), interpolation=cv2.INTER_AREA)
            gt = cv2.resize(gt.astype(np.uint8), (target_size[1], target_size[0]), interpolation=cv2.INTER_NEAREST) > 0

        samples.append(
            ExternalForgerySample(
                sample_id=f"find_it_again_{p.stem}",
                dataset_name="find_it_again",
                subset="receipts",
                image_rgb=rgb,
                gt_mask=gt.astype(bool),
                is_tampered=is_t,
                source_group_id=f"find_it_again:{p.stem}",
            )
        )
    return samples
