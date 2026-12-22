"""Tests for eval/loo_ops.py."""

from __future__ import annotations

import numpy as np

from config.schema import load_config
from data.splits import build_synthetic_split_manifest, render_split_documents
from data.tamper import generate_dataset_split
from eval.loo_ops import run_loo_operation_matrix


class _DummyDet:
    def predict_heatmap(self, img_rgb: np.ndarray) -> np.ndarray:
        return np.full(img_rgb.shape[:2], 0.4, dtype=np.float32)


def test_loo_operation_matrix_runs_offline() -> None:
    cfg = load_config("config/tiny.yaml")
    m = build_synthetic_split_manifest(8, 8, 4, seed=2)
    tr = generate_dataset_split(render_split_documents(m.train, (128, 128)), "train", cfg, seed=1)
    dv = generate_dataset_split(render_split_documents(m.dev, (128, 128)), "dev", cfg, seed=2)
    present_op = next(s.meta.operation for s in dv if s.meta.is_tampered)
    mat = run_loo_operation_matrix(cfg, tr, dv, {"Dummy": _DummyDet()}, seed=42, ops=(present_op,))  # type: ignore[arg-type]
    assert present_op in mat
    assert "UNet_LOO" in mat[present_op]
    assert "Dummy" in mat[present_op]
