"""Post-freeze ONE-SHOT TEST evaluation runner with strict lock enforcement.

Stage B protocol invariants:
  1. Verifies `docs/PROTOCOL.md` contains `FROZEN: true` AND its SHA-256 matches
     `results/protocol_freeze.json` AND `git_hash != "uncommitted"`.
  2. Refuses to rerun if `results/test/test_ran.lock` exists.
  3. Loads pre-trained Stage A weights (`weights/*.pt`) and uses FROZEN
     DEV-chosen thresholds (`results/protocol_freeze.json["dev_thresholds"]`).
     Never tunes thresholds or hyperparameters on any test split!
  4. Streams live progress with `flush=True` so Colab output is never silent.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from baselines.ela import ELADetector
from baselines.jpeg_grid import JPEGGridDetector
from baselines.noise_variance import NoiseVarianceDetector
from baselines.unet_rgb import SupervisedUNetDetector
from config.schema import enforce_real_run_clean_git, load_config, stamp_payload
from data.doctamper import DOCTAMPER_SUBSETS, load_doctamper_subset
from data.external import load_find_it_again
from data.sources import DatasetUnavailableError
from data.splits import (
    build_synthetic_split_manifest,
    load_split_documents_from_config,
    render_split_documents,
)
from data.tamper import DocumentSample, generate_dataset_split
from eval.loo_ops import run_loo_operation_matrix
from eval.metrics import (
    compute_binary_mask_metrics,
    compute_image_auroc,
    compute_pixel_auc,
    compute_pristine_false_alarm_rate,
    compute_threshold_gap_bundle,
    independent_fixed_mask,
    independent_oracle_f1,
    profile_detector_cost,
)
from eval.robustness import evaluate_by_metadata_bucket, evaluate_hide_it_attacks
from eval.stats import aggregate_across_seeds, clustered_bootstrap_ci, paired_clustered_bootstrap_diff
from eval.zero_shot import evaluate_zero_shot_samples
from forensics.inconsistency import (
    NoiseprintDetector,
    calibrate_inconsistency_scale,
    page_tamper_score,
)
from forensics.threshold import adaptive_threshold_per_document
from models.noise_net import NoiseNet
from models.seg_unet import SegUNet


def verify_test_unlock(
    protocol_path: str | Path = "docs/PROTOCOL.md",
    freeze_manifest_path: str | Path = "results/protocol_freeze.json",
    lock_path: str | Path = "results/test/test_ran.lock",
) -> str:
    """Block ANY execution of the test split before Phase 8 freeze or after one-shot run."""
    proto = Path(protocol_path)
    if not proto.exists():
        raise PermissionError(f"Test split locked: missing {proto}")
    text = proto.read_text(encoding="utf-8")
    if "FROZEN: true" not in text:
        raise PermissionError(
            "Test split locked: docs/PROTOCOL.md does not declare 'FROZEN: true'. "
            "Complete Phase 7 (H2+H3) and Phase 8 freeze commit first."
        )

    freeze_p = Path(freeze_manifest_path)
    if not freeze_p.exists():
        raise PermissionError(f"Test split locked: missing freeze manifest {freeze_p}.")
    freeze_data = json.loads(freeze_p.read_text(encoding="utf-8"))
    proto_hash = hashlib.sha256(proto.read_bytes()).hexdigest()
    if freeze_data.get("protocol_sha256") != proto_hash:
        raise PermissionError(
            "Test split locked: docs/PROTOCOL.md SHA-256 differs from results/protocol_freeze.json!"
        )

    lock = Path(lock_path)
    if lock.exists():
        raise RuntimeError(
            f"ONE-SHOT RULE VIOLATION: test split was already evaluated (lock exists at {lock}). "
            "Never rerun test with changed settings."
        )
    return proto_hash


def _eval_with_frozen_threshold(
    det: Any,
    samples: list[DocumentSample],
    t_frozen: float,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, list[float]], list[str]]:
    """Evaluate a detector strictly with a frozen dev-chosen threshold (zero test tuning)."""
    pixel_aucs: list[float] = []
    auc_groups: list[str] = []
    fixed_f1s: list[float] = []
    fixed_ious: list[float] = []
    adapt_f1s: list[float] = []
    adapt_ious: list[float] = []
    oracle_f1s: list[float] = []
    pristine_fixed_masks: list[np.ndarray] = []
    pristine_adapt_masks: list[np.ndarray] = []
    img_scores: list[float] = []
    img_labels: list[bool] = []

    for s in samples:
        hm = det.predict_heatmap(s.image_rgb)
        img_scores.append(page_tamper_score(hm))
        img_labels.append(bool(s.meta.is_tampered))
        f_mask = independent_fixed_mask(hm, t_frozen, min_area_px=12)
        a_mask, _ = adaptive_threshold_per_document(hm)

        if s.meta.is_tampered and s.gt_mask.any():
            auc = compute_pixel_auc(hm, s.gt_mask)
            if auc is not None:
                pixel_aucs.append(auc)
                auc_groups.append(s.meta.source_group_id)
            fm = compute_binary_mask_metrics(f_mask, s.gt_mask)
            am = compute_binary_mask_metrics(a_mask, s.gt_mask)
            fixed_f1s.append(fm.f1)
            fixed_ious.append(fm.iou)
            adapt_f1s.append(am.f1)
            adapt_ious.append(am.iou)
            oracle_f1s.append(independent_oracle_f1(hm, s.gt_mask, n_grid=25))
        else:
            pristine_fixed_masks.append(f_mask)
            pristine_adapt_masks.append(a_mask)

    gap = compute_threshold_gap_bundle(pixel_aucs, fixed_f1s, adapt_f1s, oracle_f1s)
    auc_ci = clustered_bootstrap_ci(pixel_aucs, auc_groups, n_bootstrap=n_bootstrap, seed=seed)
    fix_ci = clustered_bootstrap_ci(fixed_f1s, auc_groups, n_bootstrap=n_bootstrap, seed=seed)
    adp_ci = clustered_bootstrap_ci(adapt_f1s, auc_groups, n_bootstrap=n_bootstrap, seed=seed)

    summary = {
        "frozen_dev_threshold": float(t_frozen),
        "pixel_auc": asdict(auc_ci),
        "fixed_f1": asdict(fix_ci),
        "adaptive_f1": asdict(adp_ci),
        "fixed_iou": float(np.mean(fixed_ious)) if fixed_ious else 0.0,
        "adaptive_iou": float(np.mean(adapt_ious)) if adapt_ious else 0.0,
        "oracle_f1": gap.oracle_f1,
        "threshold_gap": asdict(gap),
        "image_auroc": compute_image_auroc(img_scores, img_labels),
        "pristine_far_fixed": compute_pristine_false_alarm_rate(pristine_fixed_masks),
        "pristine_far_adaptive": compute_pristine_false_alarm_rate(pristine_adapt_masks),
    }
    raw = {"pixel_auc": pixel_aucs, "fixed_f1": fixed_f1s, "adaptive_f1": adapt_f1s}
    return summary, raw, auc_groups


def _save_failure_gallery(
    samples: list[DocumentSample],
    det_nn: Any,
    det_unet: Any,
    out_path: Path,
) -> Path:
    """Save 3-row qualitative/failure gallery: missed subtle edit, pristine FA, cross-res splice."""
    missed = None
    best_miss_score = 2.0
    pristine_fa = None
    best_fa_score = -1.0
    splice_hit = None
    best_hit_score = -1.0

    for s in samples:
        hm_nn = det_nn.predict_heatmap(s.image_rgb)
        if s.meta.is_tampered and s.gt_mask.any():
            auc = compute_pixel_auc(hm_nn, s.gt_mask) or 0.5
            if s.meta.blend_mode == "seamless" and auc < best_miss_score:
                best_miss_score = auc
                missed = (s, hm_nn, auc)
            if s.meta.operation == "cross_doc_splice" and auc > best_hit_score:
                best_hit_score = auc
                splice_hit = (s, hm_nn, auc)
        else:
            sc = float(np.max(hm_nn))
            if sc > best_fa_score:
                best_fa_score = sc
                pristine_fa = (s, hm_nn, sc)

    chosen = [
        ("Missed Seamless Edit", missed),
        ("Pristine False-Alarm Check", pristine_fa),
        ("Cross-Res Splice Detection", splice_hit),
    ]
    rows = [(lbl, item) for lbl, item in chosen if item is not None]
    if not rows:
        rows = [("Sample", (samples[0], det_nn.predict_heatmap(samples[0].image_rgb), 0.0))]

    fig, axes = plt.subplots(len(rows), 5, figsize=(15, 3.2 * len(rows)), squeeze=False)
    col_titles = ["Input RGB", "GT Mask", "NoiseNet_Aug HM", "Adaptive Mask", "UNet_RGB HM"]
    for r, (label, (s, hm_nn, metric_val)) in enumerate(rows):
        amask, t_adp = adaptive_threshold_per_document(hm_nn)
        hm_un = det_unet.predict_heatmap(s.image_rgb)
        panels = [
            (s.image_rgb, None),
            (s.gt_mask.astype(np.float32), "gray"),
            (hm_nn, "inferno"),
            (amask.astype(np.float32), "gray"),
            (hm_un, "inferno"),
        ]
        for c, (arr, cmap) in enumerate(panels):
            ax = axes[r, c]
            if cmap is None:
                ax.imshow(arr)
            else:
                ax.imshow(arr, cmap=cmap, vmin=0.0, vmax=1.0)
            if r == 0:
                ax.set_title(col_titles[c], fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{label}\n{s.meta.operation} ({metric_val:.2f})", fontsize=8)
            if c == 3:
                ax.set_xlabel(f"t={t_adp:.2f}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("One-Shot TEST Qualitative & Failure Gallery", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def _save_offline_demo_cache(
    samples: list[DocumentSample],
    detectors: dict[str, Any],
    out_path: Path,
    max_pristine: int = 2,
    max_tampered: int = 4,
) -> Path:
    """Save 6 representative test pages + precomputed heatmaps for offline Streamlit demo."""
    pristine = [s for s in samples if not s.meta.is_tampered][:max_pristine]
    tampered_all = [s for s in samples if s.meta.is_tampered and s.gt_mask.any()]
    seen_ops: set[str] = set()
    tampered: list[DocumentSample] = []
    for s in tampered_all:
        if s.meta.operation not in seen_ops:
            tampered.append(s)
            seen_ops.add(s.meta.operation)
        if len(tampered) >= max_tampered:
            break
    picked = pristine + tampered

    det_names = sorted(detectors.keys())
    payload: dict[str, Any] = {
        "detector_names": np.array(det_names),
        "images": np.stack([s.image_rgb for s in picked], axis=0),
        "gt_masks": np.stack([s.gt_mask.astype(np.uint8) for s in picked], axis=0),
        "meta_json": np.array(
            [
                json.dumps(
                    {
                        "doc_id": s.meta.doc_id,
                        "is_tampered": s.meta.is_tampered,
                        "operation": s.meta.operation,
                        "blend_mode": s.meta.blend_mode,
                        "scale_factor": s.meta.scale_factor,
                        "source_jpeg_q": s.meta.source_jpeg_q,
                    }
                )
                for s in picked
            ]
        ),
    }
    for name in det_names:
        hms = [detectors[name].predict_heatmap(s.image_rgb).astype(np.float16) for s in picked]
        payload[f"hm_{name}"] = np.stack(hms, axis=0)

    np.savez_compressed(str(out_path), **payload)
    return out_path


def _load_stageA_weight(path: Path, model: torch.nn.Module, device: str) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing pre-trained Stage A checkpoint: {path}. "
            "Ensure all 9 Stage A .pt files are present before running Stage B."
        )
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()


def run_test_once(
    cfg_path: str | Path = "config/full.yaml",
    protocol_path: str | Path = "docs/PROTOCOL.md",
    freeze_manifest_path: str | Path = "results/protocol_freeze.json",
    lock_path: str | Path = "results/test/test_ran.lock",
    weights_dir: str | Path = "weights",
    device: str | None = None,
    cord_dir: str | Path = "datasets/cord_v2",
    doctamper_dir: str | Path = "datasets/doctamper",
    finditagain_dir: str | Path = "datasets/find_it_again",
) -> dict[str, Any]:
    """Verify freeze + clean git + one-shot lock and execute Stage B test evaluation ONCE."""
    proto_hash = verify_test_unlock(protocol_path, freeze_manifest_path, lock_path)
    cfg = load_config(cfg_path)
    git_hash = enforce_real_run_clean_git(cfg)
    if device is None:
        device = "cuda" if torch.cuda.is_available() and cfg.is_real else "cpu"

    freeze_data = json.loads(Path(freeze_manifest_path).read_text(encoding="utf-8"))
    frozen_thresholds: dict[str, float] = {k: float(v) for k, v in freeze_data["dev_thresholds"].items()}

    out_dir = cfg.output_path() / "test"
    out_dir.mkdir(parents=True, exist_ok=True)
    w_dir = Path(weights_dir)

    print(f"[Stage B] Freeze verified (protocol_sha256={proto_hash[:12]}..., git={git_hash}, device={device})", flush=True)
    print("[Stage B] Loading train (for calibration/LOO) and locked test/held-out splits...", flush=True)
    manifest = build_synthetic_split_manifest(cfg.n_train_docs, cfg.n_dev_docs, cfg.n_test_docs, seed=42)
    train_docs = load_split_documents_from_config(cfg, manifest, "train", cord_dir=cord_dir, allow_test_access=False)
    test_docs = load_split_documents_from_config(cfg, manifest, "test", cord_dir=cord_dir, allow_test_access=True)
    hf_docs = render_split_documents(manifest.test_heldout_fonts, cfg.image_size, allow_test_access=True)
    hl_docs = render_split_documents(manifest.test_heldout_layouts, cfg.image_size, allow_test_access=True)

    train_samples = generate_dataset_split(train_docs, "train", cfg, seed=101)
    test_samples = generate_dataset_split(test_docs, "test", cfg, seed=303)
    hf_samples = generate_dataset_split(hf_docs, "test_heldout_fonts", cfg, seed=404, allow_heldout_fonts=True)
    hl_samples = generate_dataset_split(hl_docs, "test_heldout_layouts", cfg, seed=505)
    pristine_train_imgs = [s.image_rgb for s in train_samples if not s.meta.is_tampered]

    print(
        f"[Stage B] Loaded train={len(train_samples)}, test={len(test_samples)}, "
        f"heldout_fonts={len(hf_samples)}, heldout_layouts={len(hl_samples)}",
        flush=True,
    )

    # Calibrate handcrafted baselines ONLY on pristine train images (never test).
    cal_imgs = pristine_train_imgs[:24]
    ela_det = ELADetector(quality=90)
    ela_det.fit_calibration(cal_imgs)
    jpg_det = JPEGGridDetector(window=min(32, cfg.patch_size), stride=cfg.patch_stride)
    jpg_det.fit_calibration(cal_imgs)
    nvar_det = NoiseVarianceDetector(var_window=15)
    nvar_det.fit_calibration(cal_imgs)

    split_bundles = {
        "test": test_samples,
        "heldout_fonts": hf_samples,
        "heldout_layouts": hl_samples,
    }
    per_seed_metrics: dict[str, dict[str, list[dict[str, float]]]] = {k: {} for k in split_bundles}
    last_seed_tables: dict[str, dict[str, Any]] = {k: {} for k in split_bundles}
    cached_hc: dict[str, dict[str, tuple[dict[str, Any], dict[str, list[float]], list[str]]]] = {k: {} for k in split_bundles}
    handcrafted = {"ELA", "JPEG_Grid", "NoiseVar_SRM"}

    last_raw_test: dict[str, dict[str, list[float]]] = {}
    last_groups_test: list[str] = []
    detectors_last: dict[str, Any] = {}

    for seed in cfg.seeds:
        print(f"[Stage B] Loading Stage A weights and evaluating seed {seed}...", flush=True)
        nn_aug = NoiseNet(3, cfg.noise_net_channels, max(16, cfg.noise_net_channels * 2), cfg.noise_net_layers).to(device)
        _load_stageA_weight(w_dir / f"noisenet_aug_seed{seed}.pt", nn_aug, device)
        tau_aug = calibrate_inconsistency_scale(nn_aug, pristine_train_imgs[:12], cfg.patch_size, cfg.patch_stride, device=device)
        det_aug = NoiseprintDetector(nn_aug, cfg.patch_size, cfg.patch_stride, tau_aug, device, "NoiseNet_Aug")

        nn_no = NoiseNet(3, cfg.noise_net_channels, max(16, cfg.noise_net_channels * 2), cfg.noise_net_layers).to(device)
        _load_stageA_weight(w_dir / f"noisenet_noaug_seed{seed}.pt", nn_no, device)
        tau_no = calibrate_inconsistency_scale(nn_no, pristine_train_imgs[:12], cfg.patch_size, cfg.patch_stride, device=device)
        det_no = NoiseprintDetector(nn_no, cfg.patch_size, cfg.patch_stride, tau_no, device, "NoiseNet_NoAug")

        unet_m = SegUNet(3, cfg.unet_base_channels, 1).to(device)
        _load_stageA_weight(w_dir / f"unet_rgb_seed{seed}.pt", unet_m, device)
        det_unet = SupervisedUNetDetector(unet_m, device=device, name="UNet_RGB")

        detectors = {
            "NoiseNet_Aug": det_aug,
            "NoiseNet_NoAug": det_no,
            "UNet_RGB": det_unet,
            "ELA": ela_det,
            "JPEG_Grid": jpg_det,
            "NoiseVar_SRM": nvar_det,
        }
        detectors_last = detectors

        for sp_name, sp_samples in split_bundles.items():
            for det_name, det in detectors.items():
                if det_name in handcrafted and det_name in cached_hc[sp_name]:
                    res, raw, grps = cached_hc[sp_name][det_name]
                else:
                    res, raw, grps = _eval_with_frozen_threshold(
                        det, sp_samples, frozen_thresholds[det_name], n_bootstrap=cfg.n_bootstrap, seed=seed
                    )
                    if det_name in handcrafted:
                        cached_hc[sp_name][det_name] = (res, raw, grps)
                last_seed_tables[sp_name][det_name] = res
                if sp_name == "test" and seed == cfg.seeds[-1]:
                    last_raw_test[det_name] = raw
                    last_groups_test = grps
                per_seed_metrics[sp_name].setdefault(det_name, []).append(
                    {
                        "pixel_auc": res["pixel_auc"]["mean"],
                        "fixed_f1": res["fixed_f1"]["mean"],
                        "adaptive_f1": res["adaptive_f1"]["mean"],
                        "oracle_f1": res["oracle_f1"],
                        "image_auroc": res["image_auroc"],
                        "pristine_far_fixed": res["pristine_far_fixed"],
                        "pristine_far_adaptive": res["pristine_far_adaptive"],
                        "gap_closed_fraction": res["threshold_gap"]["gap_closed_fraction"],
                    }
                )
        print(f"[Stage B] Seed {seed} finished.", flush=True)
        if seed != cfg.seeds[-1]:
            del nn_aug, nn_no, det_aug, det_no, det_unet, detectors
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print("[Stage B] Computing paired clustered bootstrap tests & cost table...", flush=True)
    paired_tests = {
        "NoiseNet_Aug_vs_NoAug_auc": asdict(
            paired_clustered_bootstrap_diff(
                last_raw_test["NoiseNet_Aug"]["pixel_auc"],
                last_raw_test["NoiseNet_NoAug"]["pixel_auc"],
                last_groups_test,
                n_bootstrap=cfg.n_bootstrap,
                seed=cfg.seeds[-1],
            )
        ),
        "UNet_RGB_vs_NoiseNet_Aug_auc": asdict(
            paired_clustered_bootstrap_diff(
                last_raw_test["UNet_RGB"]["pixel_auc"],
                last_raw_test["NoiseNet_Aug"]["pixel_auc"],
                last_groups_test,
                n_bootstrap=cfg.n_bootstrap,
                seed=cfg.seeds[-1],
            )
        ),
        "NoiseNet_Aug_adaptive_vs_fixed_f1": asdict(
            paired_clustered_bootstrap_diff(
                last_raw_test["NoiseNet_Aug"]["adaptive_f1"],
                last_raw_test["NoiseNet_Aug"]["fixed_f1"],
                last_groups_test,
                n_bootstrap=cfg.n_bootstrap,
                seed=cfg.seeds[-1],
            )
        ),
        "UNet_RGB_adaptive_vs_fixed_f1": asdict(
            paired_clustered_bootstrap_diff(
                last_raw_test["UNet_RGB"]["adaptive_f1"],
                last_raw_test["UNet_RGB"]["fixed_f1"],
                last_groups_test,
                n_bootstrap=cfg.n_bootstrap,
                seed=cfg.seeds[-1],
            )
        ),
        "JPEG_Grid_adaptive_vs_fixed_f1": asdict(
            paired_clustered_bootstrap_diff(
                last_raw_test["JPEG_Grid"]["adaptive_f1"],
                last_raw_test["JPEG_Grid"]["fixed_f1"],
                last_groups_test,
                n_bootstrap=cfg.n_bootstrap,
                seed=cfg.seeds[-1],
            )
        ),
    }

    cost_table = {
        name: asdict(profile_detector_cost(det, test_samples[0].image_rgb, n_runs=2))
        for name, det in detectors_last.items()
    }

    print("[Stage B] Running D1 cross-resolution & hide-it robustness sweeps on TEST...", flush=True)
    robustness = {
        "by_scale_factor": evaluate_by_metadata_bucket(detectors_last, test_samples, "scale_factor"),
        "by_source_jpeg_q": evaluate_by_metadata_bucket(detectors_last, test_samples, "source_jpeg_q"),
        "hide_it_attacks": evaluate_hide_it_attacks(
            detectors_last,
            test_samples,
            post_rescales=(0.5, 0.75, 1.0),
            post_jpeg_qs=(55, 75, 95),
            max_samples=24,
        ),
    }

    print("[Stage B] Running D3 5-op Leave-One-Operation-Out matrix on TEST...", flush=True)
    loo_ops = ("copy_move", "cross_doc_splice", "font_splice", "amount_edit", "erasure_refill")
    loo_matrix: dict[str, Any] = {}
    for idx, op in enumerate(loo_ops, start=1):
        print(f"  [Stage B] LOO {idx}/5 ({op})...", flush=True)
        part = run_loo_operation_matrix(
            cfg,
            train_samples,
            test_samples,
            fixed_detectors={
                "NoiseNet_Aug": detectors_last["NoiseNet_Aug"],
                "NoiseNet_NoAug": detectors_last["NoiseNet_NoAug"],
            },
            seed=cfg.seeds[0],
            device=device,
            ops=(op,),  # type: ignore[arg-type]
        )
        loo_matrix.update(part)

    print("[Stage B] Running D3 external zero-shot checks (if obtained via H1)...", flush=True)
    zero_shot: dict[str, Any] = {}
    for subset in DOCTAMPER_SUBSETS:
        key = f"doctamper_{subset}"
        try:
            ext_smp = load_doctamper_subset(doctamper_dir, subset=subset, target_size=cfg.image_size, max_items=100)
            zero_shot[key] = evaluate_zero_shot_samples(detectors_last, frozen_thresholds, ext_smp, key)
        except DatasetUnavailableError:
            zero_shot[key] = {"dataset": key, "status": "NOT_AVAILABLE_H1", "n_samples": 0, "detectors": {}}

    try:
        fia_smp = load_find_it_again(finditagain_dir, target_size=cfg.image_size, max_items=200)
        zero_shot["find_it_again"] = evaluate_zero_shot_samples(detectors_last, frozen_thresholds, fia_smp, "find_it_again")
    except DatasetUnavailableError:
        zero_shot["find_it_again"] = {"dataset": "find_it_again", "status": "NOT_AVAILABLE_H1", "n_samples": 0, "detectors": {}}

    print("[Stage B] Saving failure gallery and offline demo cache...", flush=True)
    fig_path = _save_failure_gallery(test_samples, detectors_last["NoiseNet_Aug"], detectors_last["UNet_RGB"], out_dir / "failure_gallery.png")
    demo_path = _save_offline_demo_cache(test_samples, detectors_last, out_dir / "demo_samples.npz")

    payload = stamp_payload(
        {
            "protocol_sha256": proto_hash,
            "stageA_git_hash": freeze_data["stageA_git_hash"],
            "device": device,
            "config_snapshot": dict(cfg.raw),
            "frozen_dev_thresholds": frozen_thresholds,
            "test_multiseed": {k: aggregate_across_seeds(v) for k, v in per_seed_metrics["test"].items()},
            "heldout_fonts_multiseed": {k: aggregate_across_seeds(v) for k, v in per_seed_metrics["heldout_fonts"].items()},
            "heldout_layouts_multiseed": {k: aggregate_across_seeds(v) for k, v in per_seed_metrics["heldout_layouts"].items()},
            "test_last_seed": last_seed_tables["test"],
            "heldout_fonts_last_seed": last_seed_tables["heldout_fonts"],
            "heldout_layouts_last_seed": last_seed_tables["heldout_layouts"],
            "paired_bootstrap_tests": paired_tests,
            "robustness": robustness,
            "loo_matrix": loo_matrix,
            "zero_shot": zero_shot,
            "cost_table": cost_table,
            "failure_gallery_fig": fig_path.name,
            "demo_cache_file": demo_path.name,
        },
        cfg,
        git_hash,
    )
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write one-shot lock strictly AFTER successful completion.
    lock = Path(lock_path)
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(
        json.dumps({"protocol_sha256": proto_hash, "git_hash": git_hash}, indent=2),
        encoding="utf-8",
    )
    print(f"[Stage B] COMPLETE -> {out_dir / 'summary.json'} (lock written to {lock})", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="One-shot locked TEST runner (post-Phase 8 freeze only).")
    parser.add_argument("--config", default="config/full.yaml")
    parser.add_argument("--device", default=None)
    parser.add_argument("--weights-dir", default="weights")
    parser.add_argument("--cord-dir", default="datasets/cord_v2")
    parser.add_argument("--doctamper-dir", default="datasets/doctamper")
    parser.add_argument("--finditagain-dir", default="datasets/find_it_again")
    args = parser.parse_args()
    run_test_once(
        cfg_path=args.config,
        weights_dir=args.weights_dir,
        device=args.device,
        cord_dir=args.cord_dir,
        doctamper_dir=args.doctamper_dir,
        finditagain_dir=args.finditagain_dir,
    )


if __name__ == "__main__":
    main()
