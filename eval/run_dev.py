"""DEV evaluation suite runner (supports CPU smoke and resumable Colab Stage A)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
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
from baselines.pretrained import PretrainedExternalDetector
from baselines.unet_rgb import SupervisedUNetDetector, train_unet_baseline
from config.schema import ProjectConfig, SMOKE_BANNER, enforce_real_run_clean_git, load_config, stamp_payload
from data.shortcuts import run_all_controls
from data.splits import build_synthetic_split_manifest, load_split_documents_from_config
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
from eval.stats import aggregate_across_seeds, clustered_bootstrap_ci
from forensics.inconsistency import (
    NoiseprintDetector,
    calibrate_inconsistency_scale,
    page_tamper_score,
)
from forensics.threshold import adaptive_threshold_per_document, select_fixed_threshold_on_dev


def _evaluate_detector_on_split(
    det: Any,
    samples: list[DocumentSample],
    t_dev: float | None = None,
    n_bootstrap: int = 100,
    seed: int = 42,
) -> tuple[dict[str, Any], float]:
    heatmaps = [det.predict_heatmap(s.image_rgb) for s in samples]
    gts = [s.gt_mask for s in samples]
    if t_dev is None:
        t_dev = select_fixed_threshold_on_dev(heatmaps, gts, min_area_px=12)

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

    for s, hm in zip(samples, heatmaps):
        img_scores.append(page_tamper_score(hm))
        img_labels.append(bool(s.meta.is_tampered))
        f_mask = independent_fixed_mask(hm, t_dev, min_area_px=12)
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

    out = {
        "dev_fixed_threshold": float(t_dev),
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
    return out, float(t_dev)


def _save_sample_predictions_figure(
    samples: list[DocumentSample],
    det_aug: Any,
    det_unet: Any,
    out_path: Path,
    banner: str | None = None,
    max_rows: int = 3,
) -> Path:
    """Save a compact diagnostic grid showing input, GT mask, NoiseNet, adaptive mask, and U-Net."""
    tampered = [s for s in samples if s.meta.is_tampered and s.gt_mask.any()][:max_rows]
    if not tampered:
        tampered = samples[:max(1, min(max_rows, len(samples)))]
    n_rows = len(tampered)
    fig, axes = plt.subplots(n_rows, 5, figsize=(15, 3.0 * n_rows), squeeze=False)
    col_titles = ["Input RGB", "GT Mask", "NoiseNet_Aug HM", "Adaptive Mask", "UNet_RGB HM"]
    for row_idx, s in enumerate(tampered):
        hm_nn = det_aug.predict_heatmap(s.image_rgb)
        amask, t_adp = adaptive_threshold_per_document(hm_nn)
        hm_un = det_unet.predict_heatmap(s.image_rgb)
        panels = [
            (s.image_rgb, None),
            (s.gt_mask.astype(np.float32), "gray"),
            (hm_nn, "inferno"),
            (amask.astype(np.float32), "gray"),
            (hm_un, "inferno"),
        ]
        for col_idx, (img, cmap) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            if cmap is None:
                ax.imshow(img)
            else:
                ax.imshow(img, cmap=cmap, vmin=0.0, vmax=1.0)
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=10)
            if col_idx == 0:
                ax.set_ylabel(f"{s.meta.operation}\n({s.meta.blend_mode}, s={s.meta.scale_factor:.2f})", fontsize=8)
            if col_idx == 3:
                ax.set_xlabel(f"t={t_adp:.2f}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])

    title = f"{banner} — DEV Sample Predictions" if banner else "DEV Sample Predictions"
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def run_dev_suite(
    cfg: ProjectConfig,
    device: str | None = None,
    stage: str = "all",
    weights_dir: str | Path = "weights",
    save_weights: bool = False,
) -> dict[str, Any]:
    """Run DEV controls, training (3 seeds), main metrics, D1 robustness, D2 gap, and D3 LOO."""
    git_hash = enforce_real_run_clean_git(cfg)
    if device is None:
        device = "cuda" if torch.cuda.is_available() and cfg.is_real else "cpu"

    out_dir = cfg.output_path() / "dev"
    out_dir.mkdir(parents=True, exist_ok=True)
    w_dir = Path(weights_dir)
    if save_weights:
        w_dir.mkdir(parents=True, exist_ok=True)

    # Fixed manifest — NEVER touches test splits!
    manifest = build_synthetic_split_manifest(cfg.n_train_docs, cfg.n_dev_docs, cfg.n_test_docs, seed=42)
    train_docs = load_split_documents_from_config(cfg, manifest, "train", allow_test_access=False)
    dev_docs = load_split_documents_from_config(cfg, manifest, "dev", allow_test_access=False)
    train_samples = generate_dataset_split(train_docs, "train", cfg, seed=101)
    dev_samples = generate_dataset_split(dev_docs, "dev", cfg, seed=202)
    pristine_train = [s for s in train_samples if not s.meta.is_tampered]
    pristine_train_imgs = [s.image_rgb for s in pristine_train]

    shortcuts = asdict(run_all_controls(dev_samples, border_px=max(8, cfg.border_margin_px - 4), seed=42))
    if stage == "data_and_controls":
        payload = stamp_payload({"shortcuts": shortcuts}, cfg, git_hash)
        (out_dir / "shortcuts_dev.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    # Handcrafted baselines (calibrated ONLY on pristine train images, capped for speed).
    cal_imgs = pristine_train_imgs[:24]
    ela_det = ELADetector(quality=90)
    ela_det.fit_calibration(cal_imgs)
    jpg_det = JPEGGridDetector(window=min(32, cfg.patch_size), stride=cfg.patch_stride)
    jpg_det.fit_calibration(cal_imgs)
    nvar_det = NoiseVarianceDetector(var_window=15)
    nvar_det.fit_calibration(cal_imgs)

    ext_status = asdict(PretrainedExternalDetector("ExternalPretrained").status())
    ext_status["weights_path"] = str(ext_status["weights_path"])

    from models.noise_net import NoiseNet
    from models.seg_unet import SegUNet
    from models.siamese import train_noise_net

    per_seed_summary: dict[str, list[dict[str, float]]] = {}
    cached_handcrafted: dict[str, tuple[dict[str, Any], float]] = {}
    main_results_last: dict[str, Any] = {}
    thresholds_last: dict[str, float] = {}
    cost_table: dict[str, Any] = {}
    detectors_last: dict[str, Any] = {}
    patch_ablation: dict[str, dict[str, float]] = {}
    handcrafted_names = {"ELA", "JPEG_Grid", "NoiseVar_SRM"}

    for seed in cfg.seeds:
        p_aug = w_dir / f"noisenet_aug_seed{seed}.pt"
        p_no = w_dir / f"noisenet_noaug_seed{seed}.pt"
        p_unet = w_dir / f"unet_rgb_seed{seed}.pt"

        # Resumable loading when checkpoint exists and save_weights=True (Colab disconnects).
        if save_weights and p_aug.exists():
            nn_aug_model = NoiseNet(3, cfg.noise_net_channels, max(16, cfg.noise_net_channels * 2), cfg.noise_net_layers).to(device)
            nn_aug_model.load_state_dict(torch.load(p_aug, map_location=device, weights_only=True))
            nn_aug_model.eval()
        else:
            nn_aug_model = train_noise_net(cfg, pristine_train, seed=seed, use_rescale_aug=True, device=device).model
            if save_weights:
                torch.save(nn_aug_model.state_dict(), p_aug)

        tau_aug = calibrate_inconsistency_scale(
            nn_aug_model, pristine_train_imgs[:12], cfg.patch_size, cfg.patch_stride, device=device
        )
        det_aug = NoiseprintDetector(nn_aug_model, cfg.patch_size, cfg.patch_stride, tau_aug, device, "NoiseNet_Aug")

        if save_weights and p_no.exists():
            nn_no_model = NoiseNet(3, cfg.noise_net_channels, max(16, cfg.noise_net_channels * 2), cfg.noise_net_layers).to(device)
            nn_no_model.load_state_dict(torch.load(p_no, map_location=device, weights_only=True))
            nn_no_model.eval()
        else:
            nn_no_model = train_noise_net(cfg, pristine_train, seed=seed, use_rescale_aug=False, device=device).model
            if save_weights:
                torch.save(nn_no_model.state_dict(), p_no)

        tau_no = calibrate_inconsistency_scale(
            nn_no_model, pristine_train_imgs[:12], cfg.patch_size, cfg.patch_stride, device=device
        )
        det_no = NoiseprintDetector(nn_no_model, cfg.patch_size, cfg.patch_stride, tau_no, device, "NoiseNet_NoAug")

        if save_weights and p_unet.exists():
            unet_model = SegUNet(3, cfg.unet_base_channels, 1).to(device)
            unet_model.load_state_dict(torch.load(p_unet, map_location=device, weights_only=True))
            unet_model.eval()
            det_unet = SupervisedUNetDetector(unet_model, device=device, name="UNet_RGB")
        else:
            det_unet = train_unet_baseline(cfg, train_samples, seed=seed, device=device, name="UNet_RGB").detector
            if save_weights:
                torch.save(det_unet.model.state_dict(), p_unet)

        if stage == "train":
            continue

        detectors = {
            "NoiseNet_Aug": det_aug,
            "NoiseNet_NoAug": det_no,
            "UNet_RGB": det_unet,
            "ELA": ela_det,
            "JPEG_Grid": jpg_det,
            "NoiseVar_SRM": nvar_det,
        }
        detectors_last = detectors

        for det_name, det in detectors.items():
            if det_name in handcrafted_names and det_name in cached_handcrafted:
                res, t_dev = cached_handcrafted[det_name]
            else:
                res, t_dev = _evaluate_detector_on_split(
                    det, dev_samples, t_dev=None, n_bootstrap=cfg.n_bootstrap, seed=seed
                )
                if det_name in handcrafted_names:
                    cached_handcrafted[det_name] = (res, t_dev)
            main_results_last[det_name] = res
            thresholds_last[det_name] = t_dev
            per_seed_summary.setdefault(det_name, []).append(
                {
                    "pixel_auc": res["pixel_auc"]["mean"],
                    "fixed_f1": res["fixed_f1"]["mean"],
                    "adaptive_f1": res["adaptive_f1"]["mean"],
                    "oracle_f1": res["oracle_f1"],
                    "image_auroc": res["image_auroc"],
                    "pristine_far_adaptive": res["pristine_far_adaptive"],
                    "gap_closed_fraction": res["threshold_gap"]["gap_closed_fraction"],
                }
            )

        if seed == cfg.seeds[-1]:
            # Patch-size ablation on final seed.
            for ps in cfg.ablation_patch_sizes:
                tau_ps = calibrate_inconsistency_scale(
                    nn_aug_model, pristine_train_imgs[:8], ps, max(8, ps // 2), device=device
                )
                det_ps = NoiseprintDetector(nn_aug_model, ps, max(8, ps // 2), tau_ps, device, f"NoiseNet_ps{ps}")
                r_ps, _ = _evaluate_detector_on_split(det_ps, dev_samples, n_bootstrap=cfg.n_bootstrap, seed=seed)
                patch_ablation[str(ps)] = {
                    "pixel_auc": r_ps["pixel_auc"]["mean"],
                    "adaptive_f1": r_ps["adaptive_f1"]["mean"],
                    "oracle_f1": r_ps["oracle_f1"],
                }
        else:
            # Release earlier seeds' GPU tensors before starting the next seed.
            del nn_aug_model, nn_no_model, det_aug, det_no, det_unet, detectors
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if stage == "train":
        return stamp_payload({"status": "trained_only", "seeds": list(cfg.seeds)}, cfg, git_hash)

    sample_img = dev_samples[0].image_rgb
    for det_name, det in detectors_last.items():
        cost_table[det_name] = asdict(profile_detector_cost(det, sample_img, n_runs=2))

    agg_summary = {k: aggregate_across_seeds(v) for k, v in per_seed_summary.items()}
    robustness = {
        "by_scale_factor": evaluate_by_metadata_bucket(detectors_last, dev_samples, "scale_factor"),
        "by_source_jpeg_q": evaluate_by_metadata_bucket(detectors_last, dev_samples, "source_jpeg_q"),
        "hide_it_attacks": evaluate_hide_it_attacks(
            detectors_last,
            dev_samples,
            post_rescales=(0.5, 0.75, 1.0),
            post_jpeg_qs=(55, 75, 95),
            max_samples=6 if cfg.is_smoke else 24,
        ),
    }

    # D3 LOO matrix on DEV (quick subset of ops in smoke mode to keep CPU runtime crisp).
    loo_ops = ("copy_move", "font_splice") if cfg.is_smoke else ("copy_move", "cross_doc_splice", "font_splice", "amount_edit", "erasure_refill")
    loo_matrix = run_loo_operation_matrix(
        cfg,
        train_samples,
        dev_samples,
        fixed_detectors={
            "NoiseNet_Aug": detectors_last["NoiseNet_Aug"],
            "NoiseNet_NoAug": detectors_last["NoiseNet_NoAug"],
        },
        seed=cfg.seeds[0],
        device=device,
        ops=loo_ops,  # type: ignore[arg-type]
    )

    fig_path = _save_sample_predictions_figure(
        dev_samples,
        detectors_last["NoiseNet_Aug"],
        detectors_last["UNet_RGB"],
        out_dir / "sample_predictions.png",
        banner=SMOKE_BANNER if cfg.is_smoke else None,
        max_rows=3,
    )

    payload = stamp_payload(
        {
            "config_snapshot": dict(cfg.raw),
            "device": device,
            "shortcuts": shortcuts,
            "external_pretrained_status": ext_status,
            "dev_thresholds": thresholds_last,
            "main_table_last_seed": main_results_last,
            "main_table_multiseed": agg_summary,
            "patch_size_ablation": patch_ablation,
            "robustness": robustness,
            "loo_matrix": loo_matrix,
            "cost_table": cost_table,
            "sample_predictions_fig": str(fig_path.name),
        },
        cfg,
        git_hash,
    )
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def build_dev_analysis_report(
    dev_summary_path: str | Path = "results/dev/summary.json",
    shortcuts_path: str | Path = "results/dev/shortcuts_dev.json",
    audit_summary_path: str | Path = "results/audit/audit_summary.json",
    out_path: str | Path = "results/dev/dev_analysis.json",
) -> dict[str, Any]:
    """Assemble Phase 8 DEV analysis from verified Stage A + H3 artifacts only."""
    summary = json.loads(Path(dev_summary_path).read_text(encoding="utf-8"))
    shortcuts = json.loads(Path(shortcuts_path).read_text(encoding="utf-8"))
    audit = json.loads(Path(audit_summary_path).read_text(encoding="utf-8"))

    main_ms = summary["main_table_multiseed"]
    main_last = summary["main_table_last_seed"]
    scale_aug = summary["robustness"]["by_scale_factor"]["NoiseNet_Aug"]
    scale_no = summary["robustness"]["by_scale_factor"]["NoiseNet_NoAug"]
    scale_wins = [
        k for k in sorted(scale_aug.keys(), key=float)
        if k in scale_no and scale_aug[k]["mean_pixel_auc"] > scale_no[k]["mean_pixel_auc"]
    ]

    gap_table = {
        det_name: {
            "pixel_auc": float(row["pixel_auc"]["mean"]),
            "fixed_f1": float(row["fixed_f1"]["mean"]),
            "adaptive_f1": float(row["adaptive_f1"]["mean"]),
            "oracle_f1": float(row["oracle_f1"]["mean"]),
            "pristine_far_adaptive": float(row["pristine_far_adaptive"]["mean"]),
            "dev_fixed_threshold": float(summary["dev_thresholds"][det_name]),
            "auc_minus_fixed_f1_last_seed": float(main_last[det_name]["threshold_gap"]["auc_minus_fixed_f1"]),
            "gap_closed_fraction_last_seed": float(main_last[det_name]["threshold_gap"]["gap_closed_fraction"]),
        }
        for det_name, row in main_ms.items()
    }

    report: dict[str, Any] = {
        "stageA_git_hash": summary["git_hash"],
        "device": summary["device"],
        "seeds": list(summary["config_snapshot"]["seeds"]),
        "shortcut_controls": {
            "global_auroc": float(shortcuts["global_auroc"]),
            "border_auroc": float(shortcuts["border_auroc"]),
            "shortcut_detected": bool(shortcuts["shortcut_detected"]),
            "border_shortcut_detected": bool(shortcuts["border_shortcut_detected"]),
            "ela_mean_pixel_f1": float(shortcuts["ela_mean_pixel_f1"]),
            "noise_var_mean_pixel_f1": float(shortcuts["noise_var_mean_pixel_f1"]),
            "too_easy_warning": bool(shortcuts["too_easy_warning"]),
        },
        "d1_cross_resolution": {
            "scale_factors_aug_beats_noaug": scale_wins,
            "by_scale_factor_noisenet_aug": scale_aug,
            "by_scale_factor_noisenet_noaug": scale_no,
            "cross_doc_splice_aug_auc": float(summary["loo_matrix"]["cross_doc_splice"]["NoiseNet_Aug"]["mean_pixel_auc"]),
            "cross_doc_splice_noaug_auc": float(summary["loo_matrix"]["cross_doc_splice"]["NoiseNet_NoAug"]["mean_pixel_auc"]),
        },
        "d2_threshold_gap": gap_table,
        "d3_dev_loo_matrix": summary["loo_matrix"],
        "patch_size_ablation": summary["patch_size_ablation"],
        "h3_human_audit": {
            "key_sha256_verified": bool(audit["key_sha256_verified"]),
            "mean_human_detection_rate": float(audit["mean_human_detection_rate"]),
            "annotator_1_detection_rate": float(audit["annotator_1"]["detection_rate"]),
            "annotator_2_detection_rate": float(audit["annotator_2"]["detection_rate"]),
            "cohen_kappa": float(audit["cohen_kappa"]),
            "mask_match_rate": audit["mask_match_rate"],
            "plausibility_rate": audit["plausibility_rate"],
        },
        "frozen_dev_thresholds": dict(summary["dev_thresholds"]),
    }
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DEV evaluation suite.")
    parser.add_argument("--config", default="config/tiny.yaml")
    parser.add_argument("--device", default=None)
    parser.add_argument("--stage", choices=["all", "data_and_controls", "train", "eval_dev"], default="all")
    parser.add_argument("--weights-dir", default="weights")
    parser.add_argument("--save-weights", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    res = run_dev_suite(
        cfg,
        device=args.device,
        stage=args.stage,
        weights_dir=args.weights_dir,
        save_weights=args.save_weights,
    )
    out = cfg.output_path() / "dev" / "summary.json"
    print(f"DEV suite finished (stage={args.stage}, mode={res['mode']}) -> {out}")


if __name__ == "__main__":
    main()
