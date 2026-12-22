"""Tests for config/schema.py."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest

from config.schema import (
    SMOKE_BANNER,
    enforce_real_run_clean_git,
    get_git_hash,
    load_config,
    stamp_payload,
)


def _git(cwd: Path, *args: str) -> None:
    env = {**os.environ, "PYTHONUTF8": "1"}
    res = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=True,
    )
    assert res.returncode == 0


def test_load_tiny_and_full_configs() -> None:
    tiny = load_config("config/tiny.yaml")
    full = load_config("config/full.yaml")

    assert tiny.is_smoke is True
    assert tiny.banner == SMOKE_BANNER
    assert tiny.image_size == (256, 256)
    assert len(tiny.seeds) == 3

    assert full.is_real is True
    assert full.banner is None
    assert full.image_size == (768, 512)
    assert "cord_v2" in full.sources


def test_smoke_output_isolation(tmp_path: Path) -> None:
    bad_cfg_path = tmp_path / "bad.yaml"
    bad_cfg_path.write_text(
        """
mode: "smoke"
output_dir: "results"
seeds: [42]
sources: ["synthetic"]
image_size: [128, 128]
n_train_docs: 4
n_dev_docs: 4
n_test_docs: 4
patch_size: 16
patch_stride: 8
noise_net_channels: 8
noise_net_layers: 3
unet_base_channels: 8
train_epochs: 1
batch_size: 2
lr: 0.001
n_bootstrap: 10
""",
        encoding="utf-8",
    )
    cfg = load_config(bad_cfg_path)
    with pytest.raises(ValueError, match="results_smoke"):
        cfg.output_path(tmp_path)


def test_git_hash_and_real_run_guard(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-b", "main")
    _git(tmp_path, "config", "user.name", "Test User")
    _git(tmp_path, "config", "user.email", "test@example.com")
    f = tmp_path / "a.txt"
    f.write_text("hello", encoding="utf-8")

    # Dirty repo -> uncommitted
    assert get_git_hash(tmp_path) == "uncommitted"
    full = load_config("config/full.yaml")
    with pytest.raises(RuntimeError, match="uncommitted"):
        enforce_real_run_clean_git(full, cwd=tmp_path)

    # Smoke mode allowed when dirty
    tiny = load_config("config/tiny.yaml")
    assert enforce_real_run_clean_git(tiny, cwd=tmp_path) == "uncommitted"

    # Clean commit -> valid SHA
    _git(tmp_path, "add", "a.txt")
    _git(tmp_path, "commit", "-m", "init")
    sha = get_git_hash(tmp_path)
    assert sha != "uncommitted"
    assert len(sha) == 12
    assert enforce_real_run_clean_git(full, cwd=tmp_path) == sha

    # Untracked output under results/ keeps clean SHA for resumable Stage A cells.
    res_out = tmp_path / "results" / "dev" / "out.json"
    res_out.parent.mkdir(parents=True)
    res_out.write_text("{}", encoding="utf-8")
    assert get_git_hash(tmp_path) == sha

    # Untracked file outside results/ marks repo uncommitted.
    stray = tmp_path / "stray.py"
    stray.write_text("x = 1\n", encoding="utf-8")
    assert get_git_hash(tmp_path) == "uncommitted"


def test_stamp_payload_smoke_banner() -> None:
    tiny = load_config("config/tiny.yaml")
    full = load_config("config/full.yaml")
    stamped_smoke = stamp_payload({"x": 1}, tiny, "uncommitted")
    assert stamped_smoke["banner"] == SMOKE_BANNER
    stamped_real = stamp_payload({"x": 1}, full, "abc123def456")
    assert "banner" not in stamped_real
    assert stamped_real["git_hash"] == "abc123def456"
