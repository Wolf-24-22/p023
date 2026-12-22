"""Tests for eval/run_test.py (enforces pre-freeze lock & one-shot rule)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from eval.run_test import verify_test_unlock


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
