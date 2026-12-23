"""Tests for eval/run_dev.py."""

from __future__ import annotations

from pathlib import Path

from config.schema import ProjectConfig, SMOKE_BANNER, load_config
from eval.run_dev import run_dev_suite


def test_run_dev_suite_data_and_controls_smoke() -> None:
    cfg = load_config("config/tiny.yaml")
    res = run_dev_suite(cfg, device="cpu", stage="data_and_controls")
    assert res["banner"] == SMOKE_BANNER
    assert "shortcuts" in res


def test_run_dev_suite_full_stage_all_smoke(tmp_path: Path) -> None:
    out_root = tmp_path / "results_smoke"
    cfg = ProjectConfig(
        mode="smoke",
        output_dir=str(out_root),
        seeds=(42,),
        sources=("synthetic",),
        image_size=(128, 128),
        n_train_docs=6,
        n_dev_docs=6,
        n_test_docs=4,
        patch_size=32,
        patch_stride=16,
        noise_net_channels=8,
        noise_net_layers=3,
        unet_base_channels=8,
        train_epochs=1,
        batch_size=4,
        lr=0.002,
        n_bootstrap=10,
        ablation_patch_sizes=(16, 32),
    )
    res = run_dev_suite(cfg, device="cpu", stage="all", weights_dir=tmp_path / "weights", save_weights=True)
    assert res["banner"] == SMOKE_BANNER
    assert (out_root / "dev" / "summary.json").exists()
    assert (out_root / "dev" / "sample_predictions.png").exists()
    assert (tmp_path / "weights" / "noisenet_aug_seed42.pt").exists()
    assert "NoiseNet_Aug" in res["main_table_multiseed"]
    assert "fixed_f1" in res["main_table_last_seed"]["NoiseNet_Aug"]


def test_build_dev_analysis_report(tmp_path: Path) -> None:
    import json
    from eval.run_dev import build_dev_analysis_report

    out_p = tmp_path / "dev_analysis.json"
    rep = build_dev_analysis_report(
        "results/dev/summary.json",
        "results/dev/shortcuts_dev.json",
        "results/audit/audit_summary.json",
        out_path=out_p,
    )
    assert out_p.exists()
    assert rep["shortcut_controls"]["shortcut_detected"] is False
    assert rep["h3_human_audit"]["key_sha256_verified"] is True
    assert "NoiseNet_Aug" in rep["frozen_dev_thresholds"]
    loaded = json.loads(out_p.read_text(encoding="utf-8"))
    assert loaded["stageA_git_hash"] == "596e8fee273e"
