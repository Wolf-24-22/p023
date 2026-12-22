"""Controlled, seeded cross-resolution document tamper generator.

Every operation accepts explicit cross-resolution controls:
  - `scale_factor`: rescale factor applied to the pasted/synthesized content
  - `resample_kernel`: interpolation kernel ("nearest", "bilinear", "bicubic", "lanczos")
  - `source_jpeg_q`: optional pre-paste JPEG compression quality of the pasted source
  - `blend_mode`: "hard" (binary box alpha) or "seamless" (feathered + tone matched)

Both pristine and tampered pages pass through the IDENTICAL `final_save_pipeline`
using a `page_seed` independent of `is_tampered` (shortcut prevention).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Literal

import cv2
import numpy as np

from config.schema import ProjectConfig, SMOKE_BANNER
from data.invoices import (
    DocumentRegion,
    HELDOUT_TEST_FONTS,
    RenderedDocument,
    TRAIN_DEV_FONTS,
    render_text_patch,
)
from data.scan_sim import (
    AcquisitionMetadata,
    DEVICE_PROFILES,
    ResampleKernel,
    SavePipelineMetadata,
    final_save_pipeline,
    get_device_profile,
    jpeg_recompress,
    resample_image,
    simulate_device_acquisition,
)

TamperOp = Literal[
    "copy_move",
    "cross_doc_splice",
    "font_splice",
    "amount_edit",
    "erasure_refill",
]
BlendMode = Literal["hard", "seamless"]

ALL_TAMPER_OPS: tuple[TamperOp, ...] = (
    "copy_move",
    "cross_doc_splice",
    "font_splice",
    "amount_edit",
    "erasure_refill",
)
ALL_BLEND_MODES: tuple[BlendMode, ...] = ("hard", "seamless")
DEFAULT_SCALE_FACTORS: tuple[float, ...] = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
DEFAULT_RESAMPLE_KERNELS: tuple[ResampleKernel, ...] = ("nearest", "bilinear", "bicubic", "lanczos")
DEFAULT_SOURCE_JPEG_QS: tuple[int, ...] = (50, 70, 85, 95)


@dataclass(frozen=True)
class TamperMetadata:
    """Exact provenance metadata for a pristine or tampered sample."""

    doc_id: str
    source_group_id: str
    split: str
    is_tampered: bool
    operation: str  # "pristine" or one of ALL_TAMPER_OPS
    blend_mode: str  # "none", "hard", or "seamless"
    host_device_id: int
    host_device_name: str
    host_native_dpi: int
    source_device_id: int | None
    source_native_dpi: int | None
    scale_factor: float
    resample_kernel: str
    source_jpeg_q: int | None
    edit_bbox: tuple[int, int, int, int] | None  # (x0, y0, x1, y1)
    mask_area_px: int
    page_seed: int
    save_meta: SavePipelineMetadata


@dataclass
class DocumentSample:
    """Final post-save-pipeline document sample ready for shortcuts, training, and eval."""

    image_rgb: np.ndarray  # uint8 (H, W, 3)
    gt_mask: np.ndarray  # bool (H, W)
    jpeg_bytes: bytes
    meta: TamperMetadata


def _clamp_bbox(
    bbox: tuple[int, int, int, int],
    img_h: int,
    img_w: int,
    margin_px: int = 16,
    min_h: int = 12,
    min_w: int = 24,
) -> tuple[int, int, int, int]:
    """Clamp a bbox strictly inside the interior margin so border patches remain edit-free."""
    m = max(0, min(margin_px, min(img_h, img_w) // 6))
    x0, y0, x1, y1 = bbox
    x0 = max(m, min(img_w - m - min_w, int(x0)))
    y0 = max(m, min(img_h - m - min_h, int(y0)))
    x1 = max(x0 + min_w, min(img_w - m, int(x1)))
    y1 = max(y0 + min_h, min(img_h - m, int(y1)))
    return (x0, y0, x1, y1)


def _pick_region(
    regions: list[DocumentRegion],
    preferred_kinds: tuple[str, ...],
    rng: np.random.Generator,
    img_h: int,
    img_w: int,
    margin_px: int,
) -> DocumentRegion:
    candidates = [r for r in regions if r.kind in preferred_kinds]
    if not candidates:
        candidates = list(regions)
    if not candidates:
        return DocumentRegion(
            bbox=_clamp_bbox((img_w // 4, img_h // 3, img_w // 4 + 64, img_h // 3 + 22), img_h, img_w, margin_px),
            kind="amount",
            text="$123.45",
            font_family=TRAIN_DEV_FONTS[0],
            font_size_pt=9.5,
            bg_rgb=(248, 248, 246),
            native_dpi=300,
        )
    return candidates[int(rng.integers(0, len(candidates)))]


def _pick_non_overlapping_slot(
    src_bbox: tuple[int, int, int, int],
    img_h: int,
    img_w: int,
    margin_px: int,
    rng: np.random.Generator,
) -> tuple[int, int, int, int]:
    """Select a destination box of matching size inside margin that does not overlap src_bbox."""
    sx0, sy0, sx1, sy1 = src_bbox
    bw = min(sx1 - sx0, max(24, img_w - 2 * margin_px - 8))
    bh = min(sy1 - sy0, max(12, img_h - 2 * margin_px - 8))
    max_x = max(margin_px + 1, img_w - margin_px - bw)
    max_y = max(margin_px + 1, img_h - margin_px - bh)

    for _ in range(40):
        tx0 = int(rng.integers(margin_px, max_x))
        ty0 = int(rng.integers(margin_px, max_y))
        tx1 = tx0 + bw
        ty1 = ty0 + bh
        if tx1 <= sx0 or tx0 >= sx1 or ty1 <= sy0 or ty0 >= sy1:
            return (tx0, ty0, tx1, ty1)

    # Deterministic fallback: shift vertically to opposite half of safe interior.
    ty0 = margin_px + 4 if sy0 > img_h // 2 else max(margin_px + 4, img_h - margin_px - bh - 4)
    tx0 = min(max_x - 1, max(margin_px + 2, sx0))
    return _clamp_bbox((tx0, ty0, tx0 + bw, ty0 + bh), img_h, img_w, margin_px, min_h=bh, min_w=bw)


def _alter_amount_text(orig: str, rng: np.random.Generator) -> str:
    """Alter numeric digits in an amount string so the edited value differs."""
    digits = re.findall(r"\d", orig)
    if not digits:
        return f"${int(rng.integers(100, 9999)):,}.{int(rng.integers(0, 100)):02d}"
    new_chars = list(orig)
    changed = 0
    for i, ch in enumerate(new_chars):
        if ch.isdigit() and changed < 2:
            old_d = int(ch)
            delta = int(rng.integers(1, 9))
            new_chars[i] = str((old_d + delta) % 10)
            changed += 1
    out = "".join(new_chars)
    if out == orig:
        out = orig[:-1] + str((int(orig[-1]) + 3) % 10) if orig[-1].isdigit() else orig + "0"
    return out


def _apply_patch_degradations(
    patch_rgb: np.ndarray,
    scale_factor: float,
    resample_kernel: ResampleKernel,
    source_jpeg_q: int | None,
    target_hw: tuple[int, int],
) -> np.ndarray:
    """Apply cross-resolution resampling and optional pre-paste JPEG compression to a patch."""
    work = patch_rgb.astype(np.uint8)
    th, tw = target_hw
    if work.shape[0] != th or work.shape[1] != tw:
        work = cv2.resize(work, (tw, th), interpolation=cv2.INTER_CUBIC)
    work = resample_image(work, scale_factor=scale_factor, kernel=resample_kernel, roundtrip_to_original=True)
    if source_jpeg_q is not None:
        work = jpeg_recompress(work, quality=int(source_jpeg_q))
    return work


def _match_local_tone(patch_rgb: np.ndarray, host_crop_rgb: np.ndarray) -> np.ndarray:
    """Shift patch background luminance slightly to match host border tone for seamless blends."""
    patch_f = patch_rgb.astype(np.float32)
    host_f = host_crop_rgb.astype(np.float32)
    # Match using the 75th percentile (paper background) so dark ink does not bias tone.
    p_bg = np.percentile(patch_f, 75, axis=(0, 1), keepdims=True)
    h_bg = np.percentile(host_f, 75, axis=(0, 1), keepdims=True)
    return np.clip(patch_f + (h_bg - p_bg), 0, 255).astype(np.float32)


def _composite_with_alpha(
    host_rgb: np.ndarray,
    patch_rgb: np.ndarray,
    edit_bbox: tuple[int, int, int, int],
    blend_mode: BlendMode,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite patch onto host and compute exact ground-truth mask from alpha.

    Mask rule (docs/LABELING_RULE.md):
      - "hard":     binary box alpha in {0, 1}; gt_mask = (alpha >= 0.5)
      - "seamless": Gaussian-feathered boundary alpha in [0, 1]; gt_mask = (alpha >= 0.05)
    """
    h, w = host_rgb.shape[:2]
    x0, y0, x1, y1 = edit_bbox
    bh, bw = y1 - y0, x1 - x0

    alpha = np.zeros((h, w), dtype=np.float32)
    if blend_mode == "hard":
        alpha[y0:y1, x0:x1] = 1.0
        patch_f = patch_rgb.astype(np.float32)
        gt_mask = alpha >= 0.5
    elif blend_mode == "seamless":
        raw = np.zeros((h, w), dtype=np.float32)
        raw[y0:y1, x0:x1] = 1.0
        # Feather strictly inside/around a 3-4 px rim to reduce sharp splice edges.
        sigma = 2.0
        feathered = cv2.GaussianBlur(raw, (9, 9), sigmaX=sigma, sigmaY=sigma)
        # Keep interior near 1.0 while smoothly tapering boundary.
        max_val = float(feathered.max())
        alpha = np.clip(feathered / max(max_val, 1e-6), 0.0, 1.0)
        # Ensure pure box core stays opaque enough for authentic digit edits.
        if bh > 8 and bw > 8:
            alpha[y0 + 3 : y1 - 3, x0 + 3 : x1 - 3] = 1.0
        patch_f = _match_local_tone(patch_rgb, host_rgb[y0:y1, x0:x1])
        gt_mask = alpha >= 0.05
    else:
        raise ValueError(f"Unknown blend_mode: {blend_mode!r}")

    out = host_rgb.astype(np.float32).copy()
    sub_alpha = alpha[y0:y1, x0:x1, None]
    out[y0:y1, x0:x1] = (1.0 - sub_alpha) * out[y0:y1, x0:x1] + sub_alpha * patch_f

    # If seamless feathering leaked slightly outside edit_bbox, blend padded rim cleanly.
    if blend_mode == "seamless":
        pad = 4
        px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
        px1, py1 = min(w, x1 + pad), min(h, y1 + pad)
        padded_patch = cv2.copyMakeBorder(
            patch_f,
            y0 - py0,
            py1 - y1,
            x0 - px0,
            px1 - x1,
            borderType=cv2.BORDER_REPLICATE,
        )
        pa = alpha[py0:py1, px0:px1, None]
        out[py0:py1, px0:px1] = (1.0 - pa) * host_rgb[py0:py1, px0:px1].astype(np.float32) + pa * padded_patch

    if not gt_mask.any():
        raise AssertionError(f"Generated empty gt_mask for edit_bbox={edit_bbox}, blend={blend_mode}")
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), gt_mask


def apply_tamper_operation(
    host_doc: RenderedDocument,
    host_acq_rgb: np.ndarray,
    host_acq_meta: AcquisitionMetadata,
    operation: TamperOp,
    blend_mode: BlendMode,
    scale_factor: float,
    resample_kernel: ResampleKernel,
    source_jpeg_q: int | None,
    page_seed: int,
    quality_range: tuple[int, int] = (75, 96),
    rng: np.random.Generator | None = None,
    donor_doc: RenderedDocument | None = None,
    donor_acq_rgb: np.ndarray | None = None,
    donor_acq_meta: AcquisitionMetadata | None = None,
    border_margin_px: int = 16,
    allow_heldout_fonts: bool = False,
    post_rescale: float = 1.0,
    post_jpeg_q: int | None = None,
    split_name: str = "dev",
) -> DocumentSample:
    """Apply a single controlled tamper operation and pass through `final_save_pipeline`."""
    if rng is None:
        rng = np.random.default_rng(page_seed)
    h, w = host_acq_rgb.shape[:2]

    src_device_id: int | None = host_acq_meta.device_id
    src_native_dpi: int | None = host_doc.native_dpi

    if operation == "copy_move":
        reg = _pick_region(host_doc.regions, ("amount", "stamp", "logo", "date"), rng, h, w, border_margin_px)
        src_bbox = _clamp_bbox(reg.bbox, h, w, border_margin_px)
        edit_bbox = _pick_non_overlapping_slot(src_bbox, h, w, border_margin_px, rng)
        sx0, sy0, sx1, sy1 = src_bbox
        ex0, ey0, ex1, ey1 = edit_bbox
        raw_patch = host_acq_rgb[sy0:sy1, sx0:sx1].copy()
        patch = _apply_patch_degradations(raw_patch, scale_factor, resample_kernel, source_jpeg_q, (ey1 - ey0, ex1 - ex0))

    elif operation == "cross_doc_splice":
        if donor_doc is None or donor_acq_rgb is None or donor_acq_meta is None:
            raise ValueError("cross_doc_splice requires donor_doc, donor_acq_rgb, and donor_acq_meta")
        src_device_id = donor_acq_meta.device_id
        src_native_dpi = donor_doc.native_dpi
        d_reg = _pick_region(donor_doc.regions, ("amount", "line_item", "stamp", "date"), rng, h, w, border_margin_px)
        h_reg = _pick_region(host_doc.regions, ("amount", "line_item", "date", "stamp"), rng, h, w, border_margin_px)
        dh, dw = donor_acq_rgb.shape[:2]
        sb = _clamp_bbox(d_reg.bbox, dh, dw, border_margin_px)
        edit_bbox = _clamp_bbox(h_reg.bbox, h, w, border_margin_px)
        ex0, ey0, ex1, ey1 = edit_bbox
        raw_patch = donor_acq_rgb[sb[1] : sb[3], sb[0] : sb[2]].copy()
        patch = _apply_patch_degradations(raw_patch, scale_factor, resample_kernel, source_jpeg_q, (ey1 - ey0, ex1 - ex0))

    elif operation == "font_splice":
        reg = _pick_region(host_doc.regions, ("line_item", "header", "amount", "date"), rng, h, w, border_margin_px)
        edit_bbox = _clamp_bbox(reg.bbox, h, w, border_margin_px)
        ex0, ey0, ex1, ey1 = edit_bbox
        font_pool = (TRAIN_DEV_FONTS + HELDOUT_TEST_FONTS) if allow_heldout_fonts else TRAIN_DEV_FONTS
        alt_fonts = [f for f in font_pool if f != reg.font_family]
        alt_font = alt_fonts[int(rng.integers(0, len(alt_fonts)))]
        src_dpi = max(72, int(round(host_doc.native_dpi * scale_factor)))
        src_native_dpi = src_dpi
        src_device_id = None
        rendered_patch = render_text_patch(
            text=reg.text,
            font_family=alt_font,
            font_size_pt=reg.font_size_pt,
            box_size_px=(ey1 - ey0, ex1 - ex0),
            bg_rgb=reg.bg_rgb,
            native_dpi=src_dpi,
            align_right=(reg.kind == "amount"),
        )
        # Apply mild white-sensor noise consistent with an external pasted raster snippet.
        noise = rng.normal(0.0, 1.5, size=rendered_patch.shape).astype(np.float32)
        rendered_patch = np.clip(rendered_patch.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        patch = _apply_patch_degradations(rendered_patch, scale_factor, resample_kernel, source_jpeg_q, (ey1 - ey0, ex1 - ex0))

    elif operation == "amount_edit":
        reg = _pick_region(host_doc.regions, ("amount",), rng, h, w, border_margin_px)
        edit_bbox = _clamp_bbox(reg.bbox, h, w, border_margin_px)
        ex0, ey0, ex1, ey1 = edit_bbox
        new_text = _alter_amount_text(reg.text, rng)
        src_dpi = max(72, int(round(host_doc.native_dpi * scale_factor)))
        src_native_dpi = src_dpi
        src_device_id = None
        rendered_patch = render_text_patch(
            text=new_text,
            font_family=reg.font_family if reg.font_family in TRAIN_DEV_FONTS or allow_heldout_fonts else TRAIN_DEV_FONTS[0],
            font_size_pt=reg.font_size_pt,
            box_size_px=(ey1 - ey0, ex1 - ex0),
            bg_rgb=reg.bg_rgb,
            native_dpi=src_dpi,
            align_right=True,
        )
        noise = rng.normal(0.0, 1.5, size=rendered_patch.shape).astype(np.float32)
        rendered_patch = np.clip(rendered_patch.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        patch = _apply_patch_degradations(rendered_patch, scale_factor, resample_kernel, source_jpeg_q, (ey1 - ey0, ex1 - ex0))

    elif operation == "erasure_refill":
        reg = _pick_region(host_doc.regions, ("amount", "date", "line_item", "stamp"), rng, h, w, border_margin_px)
        edit_bbox = _clamp_bbox(reg.bbox, h, w, border_margin_px)
        ex0, ey0, ex1, ey1 = edit_bbox
        bg_tone = np.percentile(host_acq_rgb[ey0:ey1, ex0:ex1].astype(np.float32), 80, axis=(0, 1))
        # Resampled smoothed paper fill (replaces original ink and device-colored noise).
        fill = np.broadcast_to(bg_tone[None, None, :], (ey1 - ey0, ex1 - ex0, 3)).astype(np.float32)
        fill = fill + rng.normal(0.0, 1.2, size=fill.shape).astype(np.float32)
        fill_u8 = np.clip(np.rint(fill), 0, 255).astype(np.uint8)
        patch = _apply_patch_degradations(fill_u8, scale_factor, resample_kernel, source_jpeg_q, (ey1 - ey0, ex1 - ex0))
        src_device_id = None
        src_native_dpi = None
    else:
        raise ValueError(f"Unknown tamper operation: {operation!r}")

    tampered_pre_save, gt_mask = _composite_with_alpha(host_acq_rgb, patch, edit_bbox, blend_mode)
    # SHORTCUT RULE: pass tampered page through the exact same final_save_pipeline as pristine pages.
    final_rgb, raw_bytes, save_meta = final_save_pipeline(
        tampered_pre_save,
        page_seed=page_seed,
        quality_range=quality_range,
        post_rescale=post_rescale,
        post_jpeg_q=post_jpeg_q,
        resample_kernel=resample_kernel,
    )

    meta = TamperMetadata(
        doc_id=host_doc.doc_id,
        source_group_id=host_doc.source_group_id,
        split=split_name,
        is_tampered=True,
        operation=operation,
        blend_mode=blend_mode,
        host_device_id=host_acq_meta.device_id,
        host_device_name=host_acq_meta.device_name,
        host_native_dpi=host_doc.native_dpi,
        source_device_id=src_device_id,
        source_native_dpi=src_native_dpi,
        scale_factor=float(scale_factor),
        resample_kernel=resample_kernel,
        source_jpeg_q=source_jpeg_q,
        edit_bbox=edit_bbox,
        mask_area_px=int(gt_mask.sum()),
        page_seed=int(page_seed),
        save_meta=save_meta,
    )
    return DocumentSample(image_rgb=final_rgb, gt_mask=gt_mask, jpeg_bytes=raw_bytes, meta=meta)


def make_pristine_sample(
    host_doc: RenderedDocument,
    host_acq_rgb: np.ndarray,
    host_acq_meta: AcquisitionMetadata,
    page_seed: int,
    quality_range: tuple[int, int] = (75, 96),
    post_rescale: float = 1.0,
    post_jpeg_q: int | None = None,
    split_name: str = "dev",
) -> DocumentSample:
    """Wrap an acquired pristine page through the IDENTICAL `final_save_pipeline`."""
    final_rgb, raw_bytes, save_meta = final_save_pipeline(
        host_acq_rgb,
        page_seed=page_seed,
        quality_range=quality_range,
        post_rescale=post_rescale,
        post_jpeg_q=post_jpeg_q,
    )
    gt_mask = np.zeros(final_rgb.shape[:2], dtype=bool)
    meta = TamperMetadata(
        doc_id=host_doc.doc_id,
        source_group_id=host_doc.source_group_id,
        split=split_name,
        is_tampered=False,
        operation="pristine",
        blend_mode="none",
        host_device_id=host_acq_meta.device_id,
        host_device_name=host_acq_meta.device_name,
        host_native_dpi=host_doc.native_dpi,
        source_device_id=None,
        source_native_dpi=None,
        scale_factor=1.0,
        resample_kernel="none",
        source_jpeg_q=None,
        edit_bbox=None,
        mask_area_px=0,
        page_seed=int(page_seed),
        save_meta=save_meta,
    )
    return DocumentSample(image_rgb=final_rgb, gt_mask=gt_mask, jpeg_bytes=raw_bytes, meta=meta)


def generate_dataset_split(
    docs: list[RenderedDocument],
    split_name: str,
    cfg: ProjectConfig,
    seed: int = 42,
    allowed_ops: tuple[TamperOp, ...] = ALL_TAMPER_OPS,
    allow_heldout_fonts: bool = False,
) -> list[DocumentSample]:
    """Generate a balanced split of pristine and tampered DocumentSamples.

    Each document receives a deterministic `page_seed` and simulated device
    independent of whether it is labeled pristine or tampered, ensuring zero
    save-pipeline leakage.
    """
    rng = np.random.default_rng(seed)
    n_docs = len(docs)
    if n_docs == 0:
        return []

    # Assign pristine vs tampered independently of document/template order using a
    # seeded permutation (prevents modulo-2 parity confounds with device or layout).
    n_tampered = n_docs // 2
    order = rng.permutation(n_docs)
    tampered_indices = set(int(i) for i in order[:n_tampered])

    # Balance simulated devices equally inside pristine and tampered subsets so
    # capture device identity can never predict is_tampered.
    pristine_order = [int(i) for i in order[n_tampered:]]
    tampered_order = [int(i) for i in order[:n_tampered]]
    device_by_idx: dict[int, int] = {}
    for rank, doc_i in enumerate(pristine_order):
        device_by_idx[doc_i] = DEVICE_PROFILES[rank % len(DEVICE_PROFILES)].device_id
    for rank, doc_i in enumerate(tampered_order):
        device_by_idx[doc_i] = DEVICE_PROFILES[rank % len(DEVICE_PROFILES)].device_id

    # Pre-acquire all documents once with their balanced device profiles.
    acquired: list[tuple[np.ndarray, AcquisitionMetadata]] = []
    for idx, doc in enumerate(docs):
        prof = get_device_profile(device_by_idx[idx])
        acq_rng = np.random.default_rng(int(rng.integers(1, 2**31 - 1)))
        acquired.append(simulate_device_acquisition(doc.image_rgb, prof, acq_rng))

    samples: list[DocumentSample] = []
    tamper_counter = 0
    for idx, host_doc in enumerate(docs):
        host_rgb, host_meta = acquired[idx]
        page_seed = int(rng.integers(1, 2**31 - 1))
        is_tampered = idx in tampered_indices

        if not is_tampered:
            samples.append(
                make_pristine_sample(
                    host_doc,
                    host_rgb,
                    host_meta,
                    page_seed=page_seed,
                    quality_range=cfg.quality_range,
                    split_name=split_name,
                )
            )
            continue

        op = allowed_ops[tamper_counter % len(allowed_ops)]
        blend: BlendMode = ALL_BLEND_MODES[tamper_counter % len(ALL_BLEND_MODES)]
        tamper_counter += 1
        scale = float(DEFAULT_SCALE_FACTORS[int(rng.integers(0, len(DEFAULT_SCALE_FACTORS)))])
        kernel = DEFAULT_RESAMPLE_KERNELS[int(rng.integers(0, len(DEFAULT_RESAMPLE_KERNELS)))]
        src_q: int | None = int(DEFAULT_SOURCE_JPEG_QS[int(rng.integers(0, len(DEFAULT_SOURCE_JPEG_QS)))])

        # Select a donor from a DIFFERENT document and preferably a DIFFERENT device inside the SAME split.
        donor_idx = (idx + 1) % n_docs
        if n_docs > 2:
            for step in range(1, n_docs):
                cand = (idx + step) % n_docs
                if acquired[cand][1].device_id != host_meta.device_id:
                    donor_idx = cand
                    break
        donor_doc = docs[donor_idx]
        donor_rgb, donor_meta = acquired[donor_idx]

        samples.append(
            apply_tamper_operation(
                host_doc=host_doc,
                host_acq_rgb=host_rgb,
                host_acq_meta=host_meta,
                operation=op,
                blend_mode=blend,
                scale_factor=scale,
                resample_kernel=kernel,
                source_jpeg_q=src_q,
                page_seed=page_seed,
                quality_range=cfg.quality_range,
                rng=np.random.default_rng(int(rng.integers(1, 2**31 - 1))),
                donor_doc=donor_doc,
                donor_acq_rgb=donor_rgb,
                donor_acq_meta=donor_meta,
                border_margin_px=cfg.border_margin_px,
                allow_heldout_fonts=allow_heldout_fonts,
                split_name=split_name,
            )
        )
    return samples


def save_smoke_samples(samples: list[DocumentSample], out_dir: str | Path = "results_smoke/smoke_samples", max_items: int = 6) -> Path:
    """Save a few smoke images and mask overlays stamped 'SMOKE - NOT RESULTS'."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for idx, s in enumerate(samples[:max_items]):
        vis = s.image_rgb.copy()
        if s.gt_mask.any():
            vis[s.gt_mask, 0] = np.clip(vis[s.gt_mask, 0].astype(np.int32) + 80, 0, 255).astype(np.uint8)
        cv2.putText(vis, SMOKE_BANNER, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 0, 0), 1, cv2.LINE_AA)
        tag = f"{idx:02d}_{s.meta.operation}_{s.meta.blend_mode}_s{s.meta.scale_factor:.2f}.png"
        cv2.imwrite(str(out / tag), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    return out
