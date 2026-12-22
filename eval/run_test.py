"""Post-freeze ONE-SHOT TEST evaluation runner with strict lock enforcement."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from config.schema import enforce_real_run_clean_git, load_config, stamp_payload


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
        raise PermissionError(
            f"Test split locked: missing freeze manifest {freeze_p}."
        )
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


def run_test_once(
    cfg_path: str | Path = "config/full.yaml",
    protocol_path: str | Path = "docs/PROTOCOL.md",
    freeze_manifest_path: str | Path = "results/protocol_freeze.json",
    lock_path: str | Path = "results/test/test_ran.lock",
) -> dict[str, Any]:
    """Verify freeze + clean git + one-shot lock before running Stage B test evaluation."""
    proto_hash = verify_test_unlock(protocol_path, freeze_manifest_path, lock_path)
    cfg = load_config(cfg_path)
    git_hash = enforce_real_run_clean_git(cfg)

    # Acquire one-shot lock before evaluating any test sample.
    lock = Path(lock_path)
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(
        json.dumps({"protocol_sha256": proto_hash, "git_hash": git_hash}, indent=2),
        encoding="utf-8",
    )
    payload = stamp_payload(
        {
            "status": "READY_FOR_STAGE_B",
            "protocol_sha256": proto_hash,
            "note": "Stage B evaluation executes in notebooks/stageB_colab.ipynb after Phase 8 freeze.",
        },
        cfg,
        git_hash,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="One-shot locked TEST runner (post-Phase 8 freeze only).")
    parser.add_argument("--config", default="config/full.yaml")
    args = parser.parse_args()
    res = run_test_once(args.config)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
