"""Human-detectability & mask-plausibility blind audit exporter and scorer (H3).

Exports two separate 100-page DEV audit packages:
  1. `audit_sheets/detectability/`: 100 tampered pages with the mask HIDDEN,
     standalone `index.html` viewer, and `annotator_1.csv` / `annotator_2.csv`
     templates. The hidden answer key is SHA-256-committed to
     `results/audit/audit_key_hash.json` so scoring integrity is verifiable.
  2. `audit_sheets/plausibility/`: 100 side-by-side `(page | mask overlay)`
     sheets + `plausibility_check.csv` to verify mask alignment and realism.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.metrics import cohen_kappa_score

from config.schema import load_config
from data.splits import build_synthetic_split_manifest, render_split_documents
from data.tamper import DocumentSample, generate_dataset_split


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    union = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0) + max(0.0, bx1 - bx0) * max(0.0, by1 - by0) - inter
    return float(inter / union) if union > 0 else 0.0


def _write_html_gallery(folder: Path, title: str, filenames: list[str], instructions: str) -> None:
    cards = "\n".join(
        f'<div class="card"><div class="label">{name}</div><img src="{name}" alt="{name}" /></div>'
        for name in filenames
    )
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{title}</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 24px; background: #f6f7f9; color: #1d2430; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 16px; }}
  .card {{ background: #fff; border: 1px solid #d7dce4; border-radius: 8px; padding: 10px; }}
  .label {{ font-family: monospace; font-weight: 600; margin-bottom: 6px; }}
  img {{ width: 100%; height: auto; border: 1px solid #e5e8ed; }}
</style>
</head>
<body>
<h1>{title}</h1>
<p>{instructions}</p>
<div class="grid">{cards}</div>
</body>
</html>
"""
    (folder / "index.html").write_text(html, encoding="utf-8")


def export_audit_sheets(
    tampered_samples: list[DocumentSample],
    out_dir: str | Path = "audit_sheets",
    hash_out: str | Path = "results/audit/audit_key_hash.json",
    n_detect: int = 100,
    n_plausibility: int = 100,
    seed: int = 2026,
) -> dict[str, Any]:
    """Export blind detectability and mask-plausibility audit sheets from DEV."""
    if not tampered_samples:
        raise ValueError("tampered_samples must be non-empty")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(tampered_samples))
    det_indices = [int(order[i % len(order)]) for i in range(n_detect)]
    pl_indices = [int(order[i % len(order)]) for i in range(n_plausibility)]

    out_root = Path(out_dir)
    det_dir = out_root / "detectability"
    pl_dir = out_root / "plausibility"
    det_dir.mkdir(parents=True, exist_ok=True)
    pl_dir.mkdir(parents=True, exist_ok=True)

    key_entries: list[dict[str, Any]] = []
    det_files: list[str] = []
    for idx, si in enumerate(det_indices):
        s = tampered_samples[si]
        fname = f"blind_{idx:03d}.png"
        cv2.imwrite(str(det_dir / fname), cv2.cvtColor(s.image_rgb, cv2.COLOR_RGB2BGR))
        det_files.append(fname)
        key_entries.append(
            {
                "sheet_id": fname,
                "doc_id": s.meta.doc_id,
                "operation": s.meta.operation,
                "blend_mode": s.meta.blend_mode,
                "scale_factor": s.meta.scale_factor,
                "edit_bbox": list(s.meta.edit_bbox) if s.meta.edit_bbox else None,
                "image_hw": [int(s.image_rgb.shape[0]), int(s.image_rgb.shape[1])],
            }
        )

    for ann_name in ("annotator_1.csv", "annotator_2.csv"):
        with (det_dir / ann_name).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["sheet_id", "found_edit", "click_x", "click_y", "x0", "y0", "x1", "y1", "notes"])
            for fname in det_files:
                writer.writerow([fname, "", "", "", "", "", "", "", ""])

    _write_html_gallery(
        det_dir,
        "Blind Human Detectability Audit (100 Tampered Pages — Masks Hidden)",
        det_files,
        "Inspect each page WITHOUT opening the hidden key. Fill annotator_1.csv / annotator_2.csv "
        "with found_edit (0/1) and approximate click_x, click_y (or bbox x0,y0,x1,y1) in pixel coordinates.",
    )

    pl_files: list[str] = []
    for idx, si in enumerate(pl_indices):
        s = tampered_samples[si]
        overlay = s.image_rgb.copy()
        if s.gt_mask.any():
            overlay[s.gt_mask, 0] = np.clip(overlay[s.gt_mask, 0].astype(np.int32) + 110, 0, 255).astype(np.uint8)
        sep = np.full((s.image_rgb.shape[0], 6, 3), 80, dtype=np.uint8)
        panel = np.concatenate([s.image_rgb, sep, overlay], axis=1)
        fname = f"check_{idx:03d}_{s.meta.operation}_{s.meta.blend_mode}.png"
        cv2.imwrite(str(pl_dir / fname), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
        pl_files.append(fname)

    with (pl_dir / "plausibility_check.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sheet_id", "mask_matches_edit", "edit_looks_plausible", "notes"])
        for fname in pl_files:
            writer.writerow([fname, "", "", ""])

    _write_html_gallery(
        pl_dir,
        "Mask Alignment & Plausibility Verification (100 Pages)",
        pl_files,
        "Left = tampered page, Right = ground-truth mask overlay (red). Mark mask_matches_edit (0/1) and edit_looks_plausible (0/1).",
    )

    key_path = out_root / ".blind_key.json"
    key_payload = {"seed": seed, "n_detect": n_detect, "n_plausibility": n_plausibility, "entries": key_entries}
    key_path.write_text(json.dumps(key_payload, indent=2), encoding="utf-8")
    key_hash = _sha256_file(key_path)

    hash_path = Path(hash_out)
    hash_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "key_sha256": key_hash,
        "n_detect": n_detect,
        "n_plausibility": n_plausibility,
        "seed": seed,
    }
    hash_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def score_audit_sheets(
    audit_dir: str | Path = "audit_sheets",
    hash_file: str | Path = "results/audit/audit_key_hash.json",
    out_json: str | Path | None = None,
) -> dict[str, Any]:
    """Verify answer-key hash integrity and score two-annotator CSVs + plausibility CSV."""
    root = Path(audit_dir)
    key_path = root / ".blind_key.json"
    hash_rec = json.loads(Path(hash_file).read_text(encoding="utf-8"))
    actual_hash = _sha256_file(key_path)
    if actual_hash != hash_rec["key_sha256"]:
        raise RuntimeError(
            f"Audit key SHA-256 mismatch! expected={hash_rec['key_sha256']}, actual={actual_hash}"
        )

    key_data = json.loads(key_path.read_text(encoding="utf-8"))
    key_by_id = {e["sheet_id"]: e for e in key_data["entries"]}

    def _score_annotator(csv_path: Path) -> tuple[dict[str, int], dict[str, Any]]:
        hits: dict[str, int] = {}
        with csv_path.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                sid = row["sheet_id"].strip()
                if sid not in key_by_id:
                    continue
                found_raw = row.get("found_edit", "").strip()
                if found_raw not in {"1", "true", "True", "yes"}:
                    hits[sid] = 0
                    continue
                bbox = key_by_id[sid]["edit_bbox"]
                if bbox is None:
                    hits[sid] = 0
                    continue
                x0, y0, x1, y1 = [float(v) for v in bbox]
                pad = 12.0
                # Accept either click inside padded bbox OR bbox IoU >= 0.15.
                cx_s, cy_s = row.get("click_x", "").strip(), row.get("click_y", "").strip()
                bx0_s, by0_s, bx1_s, by1_s = (
                    row.get("x0", "").strip(),
                    row.get("y0", "").strip(),
                    row.get("x1", "").strip(),
                    row.get("y1", "").strip(),
                )
                matched = False
                if cx_s and cy_s:
                    cx, cy = float(cx_s), float(cy_s)
                    matched = (x0 - pad <= cx <= x1 + pad) and (y0 - pad <= cy <= y1 + pad)
                elif bx0_s and by0_s and bx1_s and by1_s:
                    pb = (float(bx0_s), float(by0_s), float(bx1_s), float(by1_s))
                    matched = _bbox_iou(pb, (x0, y0, x1, y1)) >= 0.15
                hits[sid] = int(matched)
        rate = float(np.mean(list(hits.values()))) if hits else 0.0
        return hits, {"n_scored": len(hits), "detection_rate": rate}

    h1, s1 = _score_annotator(root / "detectability" / "annotator_1.csv")
    h2, s2 = _score_annotator(root / "detectability" / "annotator_2.csv")
    shared = sorted(set(h1.keys()) & set(h2.keys()))
    if len(shared) >= 2 and (len(set(h1[k] for k in shared)) > 1 or len(set(h2[k] for k in shared)) > 1):
        kappa = float(cohen_kappa_score([h1[k] for k in shared], [h2[k] for k in shared]))
    else:
        kappa = 1.0 if shared and all(h1[k] == h2[k] for k in shared) else 0.0

    pl_csv = root / "plausibility" / "plausibility_check.csv"
    match_vals: list[int] = []
    plaus_vals: list[int] = []
    if pl_csv.exists():
        with pl_csv.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                m_raw = row.get("mask_matches_edit", "").strip()
                p_raw = row.get("edit_looks_plausible", "").strip()
                if m_raw != "":
                    match_vals.append(int(m_raw in {"1", "true", "True", "yes"}))
                if p_raw != "":
                    plaus_vals.append(int(p_raw in {"1", "true", "True", "yes"}))

    summary = {
        "key_sha256_verified": True,
        "annotator_1": s1,
        "annotator_2": s2,
        "mean_human_detection_rate": float(0.5 * (s1["detection_rate"] + s2["detection_rate"])),
        "cohen_kappa": kappa,
        "by_blend_mode": _stratified_detection_rates(key_by_id, h1, h2, "blend_mode"),
        "by_operation": _stratified_detection_rates(key_by_id, h1, h2, "operation"),
        "mask_match_rate": float(np.mean(match_vals)) if match_vals else None,
        "plausibility_rate": float(np.mean(plaus_vals)) if plaus_vals else None,
        "n_plausibility_scored": len(plaus_vals),
    }
    if out_json is not None:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _stratified_detection_rates(
    key_by_id: dict[str, dict[str, Any]],
    h1: dict[str, int],
    h2: dict[str, int],
    field: str,
) -> dict[str, dict[str, float]]:
    """Break down annotator-1, annotator-2, and mean detection rate by key field."""
    groups: dict[str, tuple[list[int], list[int]]] = {}
    for sid, entry in key_by_id.items():
        if sid not in h1 or sid not in h2:
            continue
        k = str(entry.get(field, "unknown"))
        a1, a2 = groups.setdefault(k, ([], []))
        a1.append(h1[sid])
        a2.append(h2[sid])
    out: dict[str, dict[str, float]] = {}
    for k in sorted(groups.keys()):
        a1, a2 = groups[k]
        r1 = float(np.mean(a1)) if a1 else 0.0
        r2 = float(np.mean(a2)) if a2 else 0.0
        out[k] = {
            "n": len(a1),
            "annotator_1_rate": r1,
            "annotator_2_rate": r2,
            "mean_rate": float(0.5 * (r1 + r2)),
        }
    return out


def run_interactive_annotate(
    audit_dir: str | Path = "audit_sheets",
    annotator: int = 1,
    mode: str = "detectability",
) -> None:
    """Resumable matplotlib click-to-annotate helper for H3 human audits.

    In `detectability` mode:
      - Left-click inside the tampered region -> `found_edit=1, click_x, click_y`
      - Right-click or press '0' -> `found_edit=0`
    In `plausibility` mode:
      - Left-click -> `mask_matches_edit=1, edit_looks_plausible=1`
      - Right-click -> `mask_matches_edit=1, edit_looks_plausible=0`
      - Key 'x' -> `mask_matches_edit=0, edit_looks_plausible=0`
    """
    import matplotlib.pyplot as plt

    root = Path(audit_dir)
    if mode == "detectability":
        folder = root / "detectability"
        csv_path = folder / f"annotator_{int(annotator)}.csv"
        fieldnames = ["sheet_id", "found_edit", "click_x", "click_y", "x0", "y0", "x1", "y1", "notes"]
        done_col = "found_edit"
    elif mode == "plausibility":
        folder = root / "plausibility"
        csv_path = folder / "plausibility_check.csv"
        fieldnames = ["sheet_id", "mask_matches_edit", "edit_looks_plausible", "notes"]
        done_col = "mask_matches_edit"
    else:
        raise ValueError(f"Unknown mode {mode!r}; expected 'detectability' or 'plausibility'")

    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    def _flush() -> None:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

    for idx, row in enumerate(rows):
        if row.get(done_col, "").strip() != "":
            continue
        img_path = folder / row["sheet_id"]
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(rgb)
        if mode == "detectability":
            ax.set_title(f"[{idx + 1}/{len(rows)}] {row['sheet_id']} — L-click=edit, R-click/0=none, q=quit")
        else:
            ax.set_title(f"[{idx + 1}/{len(rows)}] {row['sheet_id']} — L=ok/ok, R=ok/no, x=bad, q=quit")

        event_box: dict[str, Any] = {"done": False, "quit": False}

        def _on_click(ev: Any) -> None:
            if ev.inaxes != ax:
                return
            if mode == "detectability":
                if ev.button == 1 and ev.xdata is not None and ev.ydata is not None:
                    row["found_edit"] = "1"
                    row["click_x"] = f"{ev.xdata:.1f}"
                    row["click_y"] = f"{ev.ydata:.1f}"
                else:
                    row["found_edit"] = "0"
            else:
                if ev.button == 1:
                    row["mask_matches_edit"] = "1"
                    row["edit_looks_plausible"] = "1"
                else:
                    row["mask_matches_edit"] = "1"
                    row["edit_looks_plausible"] = "0"
            event_box["done"] = True
            plt.close(fig)

        def _on_key(ev: Any) -> None:
            if ev.key == "q":
                event_box["quit"] = True
                plt.close(fig)
            elif ev.key == "0" and mode == "detectability":
                row["found_edit"] = "0"
                event_box["done"] = True
                plt.close(fig)
            elif ev.key == "x" and mode == "plausibility":
                row["mask_matches_edit"] = "0"
                row["edit_looks_plausible"] = "0"
                event_box["done"] = True
                plt.close(fig)

        fig.canvas.mpl_connect("button_press_event", _on_click)
        fig.canvas.mpl_connect("key_press_event", _on_key)
        plt.show()
        if event_box["quit"]:
            _flush()
            print(f"Saved progress at row {idx}/{len(rows)} to {csv_path}")
            return
        if event_box["done"]:
            _flush()
    print(f"Finished all {len(rows)} rows in {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Human audit export, interactive annotate, & scoring tool (H3).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--config", default="config/full.yaml")
    p_exp.add_argument("--n-detect", type=int, default=100)
    p_exp.add_argument("--n-plausibility", type=int, default=100)
    p_exp.add_argument("--out-dir", default="audit_sheets")
    p_exp.add_argument("--hash-out", default="results/audit/audit_key_hash.json")
    p_exp.add_argument("--seed", type=int, default=2026)
    p_exp.add_argument("--use-synthetic-only", action="store_true")

    p_ann = sub.add_parser("annotate")
    p_ann.add_argument("--audit-dir", default="audit_sheets")
    p_ann.add_argument("--annotator", type=int, choices=[1, 2], default=1)
    p_ann.add_argument("--mode", choices=["detectability", "plausibility"], default="detectability")

    p_sc = sub.add_parser("score")
    p_sc.add_argument("--audit-dir", default="audit_sheets")
    p_sc.add_argument("--hash-file", default="results/audit/audit_key_hash.json")
    p_sc.add_argument("--out-json", default="results/audit/audit_summary.json")

    args = parser.parse_args()
    if args.cmd == "export":
        cfg = load_config(args.config)
        n_needed = max(cfg.n_dev_docs, max(args.n_detect, args.n_plausibility) * 2)
        manifest = build_synthetic_split_manifest(cfg.n_train_docs, n_needed, cfg.n_test_docs, seed=42)
        dev_docs = render_split_documents(manifest.dev, cfg.image_size, allow_test_access=False)
        dev_samples = generate_dataset_split(dev_docs, "dev", cfg, seed=142)
        tampered = [s for s in dev_samples if s.meta.is_tampered]
        rec = export_audit_sheets(
            tampered,
            out_dir=args.out_dir,
            hash_out=args.hash_out,
            n_detect=args.n_detect,
            n_plausibility=args.n_plausibility,
            seed=args.seed,
        )
        # Stamp exact resolution and source provenance into the committed hash record.
        rec["image_size_hw"] = list(cfg.image_size)
        rec["source_note"] = "synthetic_only" if (args.use_synthetic_only or "cord_v2" not in cfg.sources or not Path("datasets/cord_v2").exists()) else "synthetic+cord_v2"
        Path(args.hash_out).write_text(json.dumps(rec, indent=2), encoding="utf-8")
        print(json.dumps(rec, indent=2))
    elif args.cmd == "annotate":
        run_interactive_annotate(args.audit_dir, annotator=args.annotator, mode=args.mode)
    elif args.cmd == "score":
        res = score_audit_sheets(args.audit_dir, args.hash_file, args.out_json)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
