"""Tests for eval/run_test.py (enforces pre-freeze lock & one-shot rule)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from eval.run_test import _eval_with_frozen_threshold, verify_test_unlock


def test_verify_test_unlock_blocks_unfrozen_and_rerun(tmp_path: Path) -> None:
    proto = tmp_path / "PROTOCOL.md"
    freeze = tmp_path / "protocol_freeze.json"
    lock = tmp_path / "test_ran.lock"

    proto.write_text("FROZEN: false\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="FROZEN: true"):
        verify_test_unlock(proto, freeze, lock)

    proto.write_text("FROZEN: true\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="freeze manifest"):
        verify_test_unlock(proto, freeze, lock)

    digest = hashlib.sha256(proto.read_bytes()).hexdigest()
    freeze.write_text(json.dumps({"protocol_sha256": digest}), encoding="utf-8")
    assert verify_test_unlock(proto, freeze, lock) == digest

    # Hash mismatch must fail.
    freeze.write_text(json.dumps({"protocol_sha256": "deadbeef"}), encoding="utf-8")
    with pytest.raises(PermissionError, match="SHA-256 differs"):
        verify_test_unlock(proto, freeze, lock)

    # Restore valid hash, create lock -> one-shot violation must fail.
    freeze.write_text(json.dumps({"protocol_sha256": digest}), encoding="utf-8")
    lock.write_text("ran", encoding="utf-8")
    with pytest.raises(RuntimeError, match="ONE-SHOT"):
        verify_test_unlock(proto, freeze, lock)


def test_real_frozen_protocol_hash_and_post_stageB_lock() -> None:
    """Confirm committed PROTOCOL.md matches freeze manifest and one-shot lock holds."""
    proto_sha = hashlib.sha256(Path("docs/PROTOCOL.md").read_bytes()).hexdigest()
    freeze = json.loads(Path("results/protocol_freeze.json").read_text(encoding="utf-8"))
    assert proto_sha == freeze["protocol_sha256"]
    assert len(proto_sha) == 64

    lock_path = Path("results/test/test_ran.lock")
    if lock_path.exists():
        with pytest.raises(RuntimeError, match="ONE-SHOT"):
            verify_test_unlock("docs/PROTOCOL.md", "results/protocol_freeze.json", lock_path)
    else:
        assert verify_test_unlock("docs/PROTOCOL.md", "results/protocol_freeze.json", lock_path) == proto_sha


def test_eval_with_frozen_threshold_uses_given_threshold() -> None:
    from data.scan_sim import SavePipelineMetadata
    from data.tamper import DocumentSample, TamperMetadata

    gt = np.zeros((32, 32), dtype=bool)
    gt[8:20, 8:20] = True
    smeta = SavePipelineMetadata(85, 1.0, None, 32, 32, 512)
    t_smp = DocumentSample(
        image_rgb=np.zeros((32, 32, 3), dtype=np.uint8),
        gt_mask=gt,
        jpeg_bytes=b"",
        meta=TamperMetadata("t1", "g1", "test", True, "copy_move", "hard", 0, "d", 300, 0, 300, 1.0, "bicubic", 85, (8, 8, 20, 20), 144, 1, smeta),
    )

    class _Det:
        def predict_heatmap(self, img: np.ndarray) -> np.ndarray:
            return np.where(gt, 0.7, 0.1).astype(np.float32)

    res, raw, grps = _eval_with_frozen_threshold(_Det(), [t_smp], t_frozen=0.5, n_bootstrap=10, seed=1)
    assert res["frozen_dev_threshold"] == 0.5
    assert res["pixel_auc"]["mean"] == 1.0
    assert res["fixed_f1"]["mean"] == 1.0
    assert grps == ["g1"]
    assert raw["pixel_auc"] == [1.0]
