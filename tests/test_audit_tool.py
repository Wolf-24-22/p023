"""Tests for eval/audit_tool.py."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from config.schema import load_config
from data.splits import build_synthetic_split_manifest, render_split_documents
from data.tamper import generate_dataset_split
from eval.audit_tool import export_audit_sheets, score_audit_sheets


def test_export_and_score_audit_sheets_with_hash_verification(tmp_path: Path) -> None:
    cfg = load_config("config/tiny.yaml")
    m = build_synthetic_split_manifest(4, 6, 2, seed=3)
    dv = generate_dataset_split(render_split_documents(m.dev, (128, 128)), "dev", cfg, seed=33)
    tampered = [s for s in dv if s.meta.is_tampered]

    audit_dir = tmp_path / "audit"
    hash_file = tmp_path / "audit_key_hash.json"
    rec = export_audit_sheets(tampered, out_dir=audit_dir, hash_out=hash_file, n_detect=4, n_plausibility=4, seed=7)
    assert hash_file.exists()
    assert len(rec["key_sha256"]) == 64

    key = json.loads((audit_dir / ".blind_key.json").read_text(encoding="utf-8"))
    # Simulate annotator 1 clicking center of every edit, annotator 2 missing half.
    for ann_idx, ann_name in enumerate(("annotator_1.csv", "annotator_2.csv")):
        with (audit_dir / "detectability" / ann_name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["sheet_id", "found_edit", "click_x", "click_y", "x0", "y0", "x1", "y1", "notes"])
            for i, e in enumerate(key["entries"]):
                x0, y0, x1, y1 = e["edit_bbox"]
                if ann_idx == 0 or i % 2 == 0:
                    w.writerow([e["sheet_id"], "1", (x0 + x1) / 2, (y0 + y1) / 2, "", "", "", "", ""])
                else:
                    w.writerow([e["sheet_id"], "0", "", "", "", "", "", "", ""])

    scored = score_audit_sheets(audit_dir, hash_file)
    assert scored["key_sha256_verified"] is True
    assert scored["annotator_1"]["detection_rate"] == 1.0
    assert scored["annotator_2"]["detection_rate"] == 0.5
    assert "by_blend_mode" in scored and "by_operation" in scored
    assert sum(v["n"] for v in scored["by_operation"].values()) == 4

    # Tampering with hidden key must fail verification.
    (audit_dir / ".blind_key.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        score_audit_sheets(audit_dir, hash_file)
