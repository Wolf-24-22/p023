"""Configuration schema, git cleanliness guard, and smoke banner utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import subprocess
from typing import Any

import yaml

SMOKE_BANNER = "SMOKE - NOT RESULTS"


@dataclass(frozen=True)
class ProjectConfig:
    """Typed configuration for smoke (`tiny.yaml`) and real (`full.yaml`) runs."""

    mode: str
    output_dir: str
    seeds: tuple[int, ...]
    sources: tuple[str, ...]
    image_size: tuple[int, int]  # (height, width)
    n_train_docs: int
    n_dev_docs: int
    n_test_docs: int
    patch_size: int
    patch_stride: int
    noise_net_channels: int
    noise_net_layers: int
    unet_base_channels: int
    train_epochs: int
    batch_size: int
    lr: float
    n_bootstrap: int
    quality_range: tuple[int, int] = (75, 96)
    border_margin_px: int = 16
    ablation_patch_sizes: tuple[int, ...] = (24, 32, 48)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def is_smoke(self) -> bool:
        return self.mode == "smoke"

    @property
    def is_real(self) -> bool:
        return self.mode == "real"

    @property
    def banner(self) -> str | None:
        return SMOKE_BANNER if self.is_smoke else None

    def output_path(self, repo_root: Path | None = None) -> Path:
        """Resolve output directory, enforcing smoke isolation."""
        root = Path.cwd() if repo_root is None else Path(repo_root)
        out = Path(self.output_dir)
        resolved = out if out.is_absolute() else root / out
        if self.is_smoke and "results_smoke" not in resolved.parts:
            raise ValueError(
                f"Smoke mode must write inside results_smoke/, got {resolved}"
            )
        return resolved


def load_config(path: str | Path) -> ProjectConfig:
    """Load and validate a YAML config file into a ProjectConfig."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in config {cfg_path}")

    mode = str(data["mode"])
    if mode not in {"smoke", "real"}:
        raise ValueError(f"Invalid mode {mode!r}; expected 'smoke' or 'real'")

    image_size = tuple(int(v) for v in data["image_size"])
    if len(image_size) != 2 or image_size[0] <= 0 or image_size[1] <= 0:
        raise ValueError(f"image_size must be two positive ints, got {image_size}")

    quality_range = tuple(int(v) for v in data.get("quality_range", [75, 96]))
    if len(quality_range) != 2 or not (1 <= quality_range[0] <= quality_range[1] <= 100):
        raise ValueError(f"Invalid quality_range: {quality_range}")

    ablation_ps = tuple(int(v) for v in data.get("ablation_patch_sizes", [24, 32, 48]))

    return ProjectConfig(
        mode=mode,
        output_dir=str(data["output_dir"]),
        seeds=tuple(int(s) for s in data["seeds"]),
        sources=tuple(str(s) for s in data["sources"]),
        image_size=(image_size[0], image_size[1]),
        n_train_docs=int(data["n_train_docs"]),
        n_dev_docs=int(data["n_dev_docs"]),
        n_test_docs=int(data["n_test_docs"]),
        patch_size=int(data["patch_size"]),
        patch_stride=int(data["patch_stride"]),
        noise_net_channels=int(data["noise_net_channels"]),
        noise_net_layers=int(data["noise_net_layers"]),
        unet_base_channels=int(data["unet_base_channels"]),
        train_epochs=int(data["train_epochs"]),
        batch_size=int(data["batch_size"]),
        lr=float(data["lr"]),
        n_bootstrap=int(data["n_bootstrap"]),
        quality_range=(quality_range[0], quality_range[1]),
        border_margin_px=int(data.get("border_margin_px", 16)),
        ablation_patch_sizes=ablation_ps,
        raw=dict(data),
    )


def _run_git(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONUTF8": "1"}
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=False,
    )


def get_git_hash(cwd: Path | None = None) -> str:
    """Return short HEAD SHA if tracked files and non-results untracked files are clean.

    Newly generated untracked artifacts under `results/` (e.g. written during
    multi-cell Colab Stage A execution) do not mark the code commit dirty,
    while any modified tracked file or untracked file outside `results/` returns
    'uncommitted'.
    """
    rev = _run_git(["rev-parse", "--short=12", "HEAD"], cwd=cwd)
    if rev.returncode != 0 or not rev.stdout.strip():
        return "uncommitted"
    diff_unstaged = _run_git(["diff", "--quiet"], cwd=cwd)
    if diff_unstaged.returncode != 0:
        return "uncommitted"
    diff_staged = _run_git(["diff", "--cached", "--quiet"], cwd=cwd)
    if diff_staged.returncode != 0:
        return "uncommitted"
    untracked = _run_git(
        ["ls-files", "--others", "--exclude-standard", "--", ".", ":(exclude)results"],
        cwd=cwd,
    )
    if untracked.returncode != 0 or untracked.stdout.strip():
        return "uncommitted"
    return rev.stdout.strip()


def enforce_real_run_clean_git(cfg: ProjectConfig, cwd: Path | None = None) -> str:
    """Refuse to start a real run when git_hash is 'uncommitted'."""
    git_hash = get_git_hash(cwd=cwd)
    if cfg.is_real and git_hash == "uncommitted":
        raise RuntimeError(
            "Real run refused: git working tree is dirty or HEAD is missing "
            "(git_hash='uncommitted'). Commit all changes before running full.yaml."
        )
    return git_hash


def stamp_payload(payload: dict[str, Any], cfg: ProjectConfig, git_hash: str) -> dict[str, Any]:
    """Attach provenance metadata and smoke banner when applicable."""
    stamped = dict(payload)
    stamped["mode"] = cfg.mode
    stamped["git_hash"] = git_hash
    if cfg.is_smoke:
        stamped["banner"] = SMOKE_BANNER
    return stamped
