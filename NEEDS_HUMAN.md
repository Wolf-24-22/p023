# Human Action Needed — Phase 9 Stop (Trigger H2: One-Shot Stage B TEST)

## What Is Completed & Frozen (Phases 0–9)
- **Phases 0–7**: Complete codebase, 9 trained Stage A checkpoints (SHA-256 verified **12/12** in `results/dev/stageA_sha256sums.txt`, `git_hash=596e8fee273e`), real 160-page DEV shortcut controls passed (`global_auroc=0.500`, `border_auroc=0.541`, `too_easy_warning=false`).
- **H3 Human Audit (COMPLETED & VERIFIED)**: `results/audit/audit_summary.json` (`key_sha256_verified=true`):
  - Localized human detection rate: **`1%`** (`Annotator 1: 1/100` localized, `44/100` claimed; `Annotator 2: 1/100` localized, `20/100` claimed; `cohen_kappa=-0.0101`).
  - Side-by-side mask verification (`n=100`): **`mask_match_rate=0.78`**, **`plausibility_rate=0.73`**.
- **Phase 8 FREEZE (`b5f64709c548`)**: [PROTOCOL.md](docs/PROTOCOL.md) is **frozen** (`FROZEN: true`, LF line endings via `.gitattributes`) with SHA-256 committed at `results/protocol_freeze.json` (`2031f62a1ba95371da77886cc709f804e21df97cd04829b681e5cf0f4235db48`).
- **Phase 9**: Full one-shot `eval/run_test.py` (live `-u` progress printing, frozen DEV thresholds, `test` + `heldout_fonts` + `heldout_layouts` + paired bootstrap tests + D1 robustness + D3 5-op LOO + optional zero-shot + `failure_gallery.png` + offline `demo_samples.npz`) and validated `notebooks/stageB_colab.ipynb`.

**One-Shot Lock Status:** `results/test/test_ran.lock` does **NOT** exist yet — the `test` split has never been evaluated.

---

## H2 — Run One-Shot Stage B TEST on Google Colab T4

1. Open the Stage B notebook straight from GitHub:
   https://colab.research.google.com/github/Wolf-24-22/p023/blob/main/notebooks/stageB_colab.ipynb
2. Select **Runtime → Change runtime type → T4 GPU**.
3. *(Optional H1 external zero-shot sets)*: If you downloaded `Find-It-Again!` or `DocTamper`, upload them to your Google Drive at:
   - `MyDrive/p23_external_datasets/find_it_again/` (`images/` + `masks/` or `annotations.json`)
   - `MyDrive/p23_external_datasets/doctamper/` (`TestingSet/`, `FCD/`, `SCD/` each with `images/` + `masks/`)
   *(If skipped, Stage B transparently reports `NOT_AVAILABLE_H1`.)*
4. Run all cells (`1`–`5`):
   - Cell 1 mounts Drive and checks all **9 Stage A `.pt` checkpoints** in `MyDrive/p23_doc_forgery_stageA/weights/`.
   - Cell 2 clones the repo and verifies `protocol_sha256` unlocks cleanly.
   - Cell 3 downloads `cord_v2` (800 receipts) and symlinks any optional external zero-shot datasets.
   - Cell 4 runs `eval.run_test` **ONCE** with live progress output (no main-model retraining, so it finishes much faster than Stage A — ~12–18 min!).
   - Cell 5 prints the summary tables, writes `sha256sums.txt`, and packs **`stageB_return_bundle.zip`** (< 20 MB) in `MyDrive/p23_doc_forgery_stageB/`.
5. Download `stageB_return_bundle.zip` from Google Drive and drop it directly into `c:\Users\likith bharadwaj\OneDrive\Desktop\p23\stageB_return_bundle.zip`.
6. Disconnect the Colab runtime (**Runtime → Disconnect and delete runtime**) so no Pro units stay idle.

---

## Exact Resume Command / Prompt

Once `stageB_return_bundle.zip` is in your `p23\` folder, reply:

```text
resume Phase 10: stageB_return_bundle.zip is in p23/. Ingest and SHA-256 verify it, verify the protocol hash, and build notebooks/analysis.ipynb, demo/app.py, README.md, and FINAL_STATUS.md.
```
