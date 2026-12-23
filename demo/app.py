"""Offline Streamlit research prototype for document forgery localization.

Works completely offline from `results/test/demo_samples.npz` (cached Stage B
samples + precomputed heat maps) or deterministic synthetic documents, and
optionally accepts uploaded synthetic/public document images.

Research prototype only — not legal or forensic evidence.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
# `streamlit run demo/app.py` puts demo/ rather than the repo root on sys.path.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
import numpy as np
from PIL import Image
import streamlit as st

from baselines.ela import ELADetector
from baselines.jpeg_grid import JPEGGridDetector
from baselines.noise_variance import NoiseVarianceDetector
from baselines.unet_rgb import SupervisedUNetDetector
from config.schema import load_config
from data.invoices import TRAIN_DEV_FONTS, TRAIN_DEV_LAYOUTS, render_synthetic_document
from data.scan_sim import get_device_profile, simulate_device_acquisition
from data.tamper import ALL_BLEND_MODES, ALL_TAMPER_OPS, apply_tamper_operation, make_pristine_sample
from eval.metrics import (
    compute_binary_mask_metrics,
    compute_pixel_auc,
    independent_fixed_mask,
)
from forensics.inconsistency import NoiseprintDetector, page_tamper_score
from forensics.threshold import adaptive_threshold_per_document
from models.noise_net import NoiseNet
from models.seg_unet import SegUNet

DETECTORS: tuple[str, ...] = (
    "NoiseNet_Aug",
    "NoiseNet_NoAug",
    "UNet_RGB",
    "NoiseVar_SRM",
    "JPEG_Grid",
    "ELA",
)
CACHE_PATH = REPO_ROOT / "results" / "test" / "demo_samples.npz"
FREEZE_PATH = REPO_ROOT / "results" / "protocol_freeze.json"
WEIGHTS_DIR = REPO_ROOT / "weights"


def _colorize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    cmap = matplotlib.colormaps["inferno"]
    rgba = cmap(np.clip(heatmap.astype(np.float32), 0.0, 1.0))
    return (rgba[:, :, :3] * 255.0).astype(np.uint8)


@st.cache_data
def load_frozen_thresholds() -> dict[str, float]:
    if FREEZE_PATH.exists():
        data = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
        return {k: float(v) for k, v in data.get("dev_thresholds", {}).items()}
    return {d: 0.30 for d in DETECTORS}


@st.cache_data
def load_cached_demo_samples(cache_path: str) -> list[dict[str, Any]]:
    path = Path(cache_path)
    if not path.exists():
        return []
    npz = np.load(str(path), allow_pickle=False)
    det_names = [str(x) for x in npz["detector_names"]]
    images = npz["images"]
    masks = npz["gt_masks"]
    metas = [json.loads(str(m)) for m in npz["meta_json"]]
    items: list[dict[str, Any]] = []
    for idx in range(len(images)):
        heatmaps = {name: npz[f"hm_{name}"][idx].astype(np.float32) for name in det_names}
        items.append(
            {
                "label": f"{idx + 1}. {metas[idx]['doc_id']} — {metas[idx]['operation']} ({metas[idx]['blend_mode']})",
                "image_rgb": images[idx],
                "gt_mask": masks[idx].astype(bool),
                "meta": metas[idx],
                "heatmaps": heatmaps,
            }
        )
    return items


@st.cache_data
def generate_synthetic_demo_item(op_name: str, blend_mode: str, scale_factor: float) -> dict[str, Any]:
    host = render_synthetic_document("demo_host", "g_dh", TRAIN_DEV_LAYOUTS[0], TRAIN_DEV_FONTS[0], 300, 101, (512, 384))
    donor = render_synthetic_document("demo_donor", "g_dd", TRAIN_DEV_LAYOUTS[2], TRAIN_DEV_FONTS[2], 150, 202, (512, 384))
    h_acq, h_meta = simulate_device_acquisition(host.image_rgb, get_device_profile(0), np.random.default_rng(11))
    d_acq, d_meta = simulate_device_acquisition(donor.image_rgb, get_device_profile(1), np.random.default_rng(22))
    if op_name == "pristine":
        smp = make_pristine_sample(host, h_acq, h_meta, page_seed=777, split_name="demo")
    else:
        smp = apply_tamper_operation(
            host_doc=host,
            host_acq_rgb=h_acq,
            host_acq_meta=h_meta,
            operation=op_name,  # type: ignore[arg-type]
            blend_mode=blend_mode,  # type: ignore[arg-type]
            scale_factor=float(scale_factor),
            resample_kernel="bicubic",
            source_jpeg_q=70,
            page_seed=777,
            rng=np.random.default_rng(88),
            donor_doc=donor,
            donor_acq_rgb=d_acq,
            donor_acq_meta=d_meta,
            split_name="demo",
        )
    return {
        "image_rgb": smp.image_rgb,
        "gt_mask": smp.gt_mask,
        "meta": {
            "doc_id": smp.meta.doc_id,
            "is_tampered": smp.meta.is_tampered,
            "operation": smp.meta.operation,
            "blend_mode": smp.meta.blend_mode,
            "scale_factor": smp.meta.scale_factor,
            "source_jpeg_q": smp.meta.source_jpeg_q,
        },
    }


@st.cache_resource
def load_live_detectors() -> dict[str, Any]:
    import torch

    cfg = load_config(REPO_ROOT / "config" / "full.yaml")
    dets: dict[str, Any] = {
        "ELA": ELADetector(quality=90),
        "JPEG_Grid": JPEGGridDetector(window=32, stride=16),
        "NoiseVar_SRM": NoiseVarianceDetector(var_window=15),
    }

    p_aug = WEIGHTS_DIR / "noisenet_aug_seed2026.pt"
    nn_aug = NoiseNet(3, cfg.noise_net_channels, max(16, cfg.noise_net_channels * 2), cfg.noise_net_layers)
    if p_aug.exists():
        nn_aug.load_state_dict(torch.load(p_aug, map_location="cpu", weights_only=True))
    dets["NoiseNet_Aug"] = NoiseprintDetector(nn_aug, cfg.patch_size, cfg.patch_stride, tau_cal=0.25, device="cpu", name="NoiseNet_Aug")

    p_no = WEIGHTS_DIR / "noisenet_noaug_seed2026.pt"
    nn_no = NoiseNet(3, cfg.noise_net_channels, max(16, cfg.noise_net_channels * 2), cfg.noise_net_layers)
    if p_no.exists():
        nn_no.load_state_dict(torch.load(p_no, map_location="cpu", weights_only=True))
    dets["NoiseNet_NoAug"] = NoiseprintDetector(nn_no, cfg.patch_size, cfg.patch_stride, tau_cal=0.25, device="cpu", name="NoiseNet_NoAug")

    p_un = WEIGHTS_DIR / "unet_rgb_seed2026.pt"
    unet_m = SegUNet(3, cfg.unet_base_channels, 1)
    if p_un.exists():
        unet_m.load_state_dict(torch.load(p_un, map_location="cpu", weights_only=True))
    dets["UNet_RGB"] = SupervisedUNetDetector(unet_m, device="cpu", name="UNet_RGB")
    return dets


st.set_page_config(page_title="Document forgery localization prototype", layout="wide")

st.title("Cross-resolution document forgery localization")
st.warning(
    "This application is an academic research prototype evaluated on synthetic and public "
    "document datasets. Outputs are not legal or forensic evidence. Never upload real personal "
    "or financial documents.",
    title="Research prototype — not legal evidence",
    icon=":material/warning:",
)

frozen_thresholds = load_frozen_thresholds()
cached_items = load_cached_demo_samples(str(CACHE_PATH))

with st.container(border=True):
    source_options = ["Cached test samples", "Generate synthetic sample", "Upload image"]
    source_mode = st.segmented_control(
        "Document source",
        options=source_options,
        default="Cached test samples" if cached_items else "Generate synthetic sample",
        key="source_mode",
    )
    if source_mode is None:
        source_mode = "Cached test samples" if cached_items else "Generate synthetic sample"

    c_det, c_thr = st.columns([2, 1], vertical_alignment="bottom")
    with c_det:
        selected_det = st.segmented_control(
            "Detection method",
            options=list(DETECTORS),
            default="UNet_RGB",
            key="detector_choice",
        )
        if selected_det is None:
            selected_det = "UNet_RGB"
    with c_thr:
        thresh_mode = st.segmented_control(
            "Threshold strategy",
            options=["Adaptive per-document", "Frozen dev-fixed"],
            default="Adaptive per-document",
            key="thresh_mode",
        )
        if thresh_mode is None:
            thresh_mode = "Adaptive per-document"

active_img: np.ndarray | None = None
active_gt: np.ndarray | None = None
active_meta: dict[str, Any] = {}
cached_hms: dict[str, np.ndarray] | None = None

if source_mode == "Cached test samples":
    if not cached_items:
        st.info("Offline cache results/test/demo_samples.npz not found. Switch to synthetic generation.")
    else:
        labels = [it["label"] for it in cached_items]
        picked_label = st.selectbox("Select cached one-shot test page", options=labels, key="cached_idx")
        item = cached_items[labels.index(picked_label)]
        active_img = item["image_rgb"]
        active_gt = item["gt_mask"]
        active_meta = item["meta"]
        cached_hms = item["heatmaps"]
elif source_mode == "Generate synthetic sample":
    g1, g2, g3 = st.columns(3)
    with g1:
        op_choice = st.selectbox("Tamper operation", options=["pristine", *ALL_TAMPER_OPS], index=2, key="synth_op")
    with g2:
        blend_choice = st.segmented_control("Blend mode", options=list(ALL_BLEND_MODES), default="seamless", key="synth_blend")
        if blend_choice is None:
            blend_choice = "seamless"
    with g3:
        scale_choice = st.select_slider("Cross-resolution scale factor", options=[0.5, 0.75, 1.0, 1.25, 1.5, 2.0], value=0.75, key="synth_scale")
    gen = generate_synthetic_demo_item(op_choice, blend_choice, float(scale_choice))
    active_img = gen["image_rgb"]
    active_gt = gen["gt_mask"]
    active_meta = gen["meta"]
else:
    uploaded = st.file_uploader(
        "Upload a synthetic or public document image (PNG/JPEG)",
        type=["png", "jpg", "jpeg"],
        key="upload_doc",
    )
    if uploaded is not None:
        pil_img = Image.open(uploaded).convert("RGB")
        # Resize oversized uploads to keep CPU inference responsive.
        if max(pil_img.size) > 768:
            pil_img.thumbnail((768, 768))
        active_img = np.asarray(pil_img, dtype=np.uint8)
        active_meta = {"doc_id": uploaded.name, "operation": "unknown", "blend_mode": "unknown"}

if active_img is not None:
    if cached_hms is not None and selected_det in cached_hms:
        heatmap = cached_hms[selected_det]
    else:
        dets = load_live_detectors()
        heatmap = dets[selected_det].predict_heatmap(active_img)

    if thresh_mode == "Adaptive per-document":
        pred_mask, t_used = adaptive_threshold_per_document(heatmap)
    else:
        t_used = float(frozen_thresholds.get(selected_det, 0.30))
        pred_mask = independent_fixed_mask(heatmap, t_used, min_area_px=12)

    st.subheader(f"Localization output — {selected_det}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Page tamper score (p99)", f"{page_tamper_score(heatmap):.3f}")
    m2.metric("Threshold used", f"{t_used:.3f}")
    m3.metric("Flagged area", f"{100.0 * float(pred_mask.mean()):.2f}%")
    if active_gt is not None and active_gt.any():
        auc_v = compute_pixel_auc(heatmap, active_gt)
        bm = compute_binary_mask_metrics(pred_mask, active_gt)
        m4.metric("Pixel AUC / F1 / IoU", f"{auc_v:.3f} / {bm.f1:.3f} / {bm.iou:.3f}" if auc_v is not None else "N/A")
    elif active_gt is not None:
        m4.metric("Ground truth", "Pristine (no edit)")
    else:
        m4.metric("Ground truth", "Unavailable")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.image(
            active_img,
            caption=f"Input ({active_meta.get('operation', 'unknown')})",
            alt="Input document page under inspection",
            width="stretch",
        )
    with col2:
        st.image(
            _colorize_heatmap(heatmap),
            caption=f"{selected_det} heat map",
            alt=f"Colorized tamper inconsistency heat map produced by {selected_det}",
            width="stretch",
        )
    with col3:
        st.image(
            (pred_mask.astype(np.uint8) * 255),
            caption=f"Predicted mask ({thresh_mode})",
            alt=f"Binary tamper prediction mask using {thresh_mode} thresholding",
            width="stretch",
        )
    with col4:
        if active_gt is not None:
            st.image(
                (active_gt.astype(np.uint8) * 255),
                caption="Ground-truth mask",
                alt="Ground-truth tampered region mask where white indicates edited pixels",
                width="stretch",
            )
        else:
            st.info("Ground-truth mask unavailable for uploaded images.")

    if cached_hms is not None:
        comp_rows = []
        for dname in DETECTORS:
            hm_d = cached_hms[dname]
            pm_d, td = (
                adaptive_threshold_per_document(hm_d)
                if thresh_mode == "Adaptive per-document"
                else (independent_fixed_mask(hm_d, float(frozen_thresholds.get(dname, 0.30)), 12), float(frozen_thresholds.get(dname, 0.30)))
            )
            row: dict[str, Any] = {
                "Detector": dname,
                "Threshold": round(td, 3),
                "Page score (p99)": round(page_tamper_score(hm_d), 3),
                "Flagged %": round(100.0 * float(pm_d.mean()), 2),
            }
            if active_gt is not None and active_gt.any():
                auc_d = compute_pixel_auc(hm_d, active_gt)
                bm_d = compute_binary_mask_metrics(pm_d, active_gt)
                row["Pixel AUC"] = round(auc_d, 3) if auc_d is not None else None
                row["Pixel F1"] = round(bm_d.f1, 3)
                row["Pixel IoU"] = round(bm_d.iou, 3)
            comp_rows.append(row)
        st.subheader("All-detector comparison on selected cached page")
        st.dataframe(
            comp_rows,
            alt="Comparison table of scores, thresholds, and mask metrics across all six detectors",
            width="stretch",
        )
