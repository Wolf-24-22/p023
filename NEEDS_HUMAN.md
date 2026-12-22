# Human Action Needed — Phase 7 Stop (Triggers H2 + H3, Optional H1)

## What Is Completed (Phases 0–7)
- **Phases 0–1** (`d5117312d169`): Repository layout, Python 3.11 `.venv`, CUDA-friendly `requirements.txt`, `config/{schema.py,tiny.yaml,full.yaml}`, `docs/` stubs (including `RELATED_WORK.md` with TODO rows only), synthetic vector document renderer (`data/invoices.py`), source loaders with SROIE/Find-It-Again! leakage guard (`data/sources.py`), and group-disjoint locked splits (`data/splits.py`).
- **Phase 2** (`334e1594af75`): Scan simulator (`data/scan_sim.py`) with 6 distinct device noise kernels and symmetric `final_save_pipeline`.
- **Phase 3** (`c1b68c6d2689`): Cross-resolution tamper generator (`data/tamper.py`: 5 ops × hard/seamless) + `docs/LABELING_RULE.md`.
- **Phases 4–6** (`3cc0d0bac70a`):
  - Shortcut controls (`data/shortcuts.py`) caught & fixed a genuine modulo-2 device/layout parity confound (`DEC-006`, `global_auroc` dropped from `0.896` to `0.333`–`0.549`, `border_auroc=0.382`–`0.389` in smoke DEV).
  - Features, `NoiseNet`, rescale-robust Siamese loss (`+ no_aug` ablation), `SegUNet`, inconsistency heat map, D2 thresholding, all baselines, independent `eval/metrics.py` (AST-verified zero imports from `models/`, `forensics/`, `baselines/`), clustered bootstrap stats, D1 robustness sweep, D3 LOO matrix, zero-shot wrapper, blind human audit tool, resumable `eval/run_dev.py` (with `cord_v2` wiring), and locked one-shot `eval/run_test.py`.
  - Full test suite green: **77 passed**; smoke DEV suite verified in `results_smoke/dev/summary.json` (stamped `SMOKE - NOT RESULTS`).
- **Phase 7**: Validated `notebooks/stageA_colab.ipynb` and exported 200 full-resolution (`768×512`) DEV human audit sheets into `audit_sheets/` (gitignored) with SHA-256 answer-key commitment at `results/audit/audit_key_hash.json`.

**Locked Test Split Status:** Untouched (`docs/PROTOCOL.md` has `FROZEN: false`). Do NOT unlock or run `test` until Phase 8.

---

## H2 — Run GPU Stage A (Train & DEV on Colab / Kaggle T4)

**Option A — Direct Upload (no GitHub push needed, recommended if you already imported the notebook):**
1. Open **`notebooks/stageA_colab.ipynb`** in Google Colab (Runtime → Change runtime type → **T4 GPU**) or Kaggle (Accelerator → **GPU T4**).
2. In Cell 2, leave `REPO_URL = ""`. When you run Cell 2, it checks Google Drive for `p23_colab_repo.zip` first (so reconnects don't require re-uploading); otherwise it prompts you to upload **`p23_colab_repo.zip`** from the root of this project folder. It clones the embedded `p23_stageA.bundle` cleanly into `/content/p23` with the exact committed SHA and zero CRLF/dirty-tree drift.
   *(If you already imported the earlier notebook, either re-import the updated `notebooks/stageA_colab.ipynb` or paste the updated Cell 2 code into it.)*

**Option B — GitHub Remote (optional):**
1. Push this clean commit to a GitHub remote and paste its URL into `REPO_URL` in Cell 2.

3. Run all cells in order:
   - Cell 3 downloads CC-BY-4.0 `naver-clova-ix/cord-v2` (up to 800 receipts).
   - Cell 4 runs **full DEV shortcut & difficulty controls** and halts immediately if **H4** triggers (`global_auroc >= 0.60` or `border_auroc >= 0.60`).
   - Cell 5 runs resumable 3-seed training (`NoiseNet_Aug`, `NoiseNet_NoAug`, `UNet_RGB`) + full DEV evaluation (checkpointing directly to Drive so disconnects resume safely).
   - Cell 6 generates `sha256sums.txt` and packs **only small artifacts** (`weights/*.pt`, `results_dev/*.json`, `results_dev/*.png`) into `stageA_return_bundle.zip` (< 50 MB).
4. Download `stageA_return_bundle.zip` from Google Drive and unpack it locally at the root of `p23/`:
   ```powershell
   Expand-Archive -Path "$env:USERPROFILE\Downloads\stageA_return_bundle.zip" -DestinationPath "weights_and_dev_tmp" -Force
   Copy-Item "weights_and_dev_tmp\weights\*.pt" "weights\" -Force
   New-Item -ItemType Directory -Force -Path "results\dev" | Out-Null
   Copy-Item "weights_and_dev_tmp\results_dev\*" "results\dev\" -Force
   Copy-Item "weights_and_dev_tmp\sha256sums.txt" "results\dev\stageA_sha256sums.txt" -Force
   Remove-Item -Recurse -Force "weights_and_dev_tmp"
   ```
5. Verify SHA-256 checksums locally:
   ```powershell
   Get-Content results\dev\stageA_sha256sums.txt
   Get-ChildItem weights\*.pt, results\dev\* | Get-FileHash -Algorithm SHA256
   ```

---

## H3 — Complete the Two-Annotator Blind Human Audit (200 Pages)

Two separate packages are ready in `audit_sheets/` (already exported at `768×512`):

1. **Detectability (100 tampered pages, masks hidden)** — `audit_sheets/detectability/`
   - Do **NOT** open `audit_sheets/.blind_key.json`.
   - Two annotators independently score all 100 pages using either:
     - Interactive click tool:
       ```powershell
       $env:PYTHONUTF8 = "1"
       .\.venv\Scripts\python.exe -m eval.audit_tool annotate --annotator 1 --mode detectability
       .\.venv\Scripts\python.exe -m eval.audit_tool annotate --annotator 2 --mode detectability
       ```
       *(Left-click on edit = found; right-click or `0` = not found; `q` = save & quit anytime.)*
     - OR open `audit_sheets/detectability/index.html` and fill `annotator_1.csv` / `annotator_2.csv` (`found_edit` = 0/1, `click_x`, `click_y`).
2. **Mask Alignment & Plausibility (100 side-by-side pages)** — `audit_sheets/plausibility/`
   - Run:
     ```powershell
     $env:PYTHONUTF8 = "1"
     .\.venv\Scripts\python.exe -m eval.audit_tool annotate --mode plausibility
     ```
     *(Left-click = mask matches & plausible; right-click = matches & implausible; `x` = mask mismatch; `q` = save & quit.)*
   - OR open `audit_sheets/plausibility/index.html` and fill `plausibility_check.csv`.
3. Score the completed audit (verifies SHA-256 against `results/audit/audit_key_hash.json`):
   ```powershell
   $env:PYTHONUTF8 = "1"
   .\.venv\Scripts\python.exe -m eval.audit_tool score --audit-dir audit_sheets --hash-file results/audit/audit_key_hash.json --out-json results/audit/audit_summary.json
   ```

---

## H1 (Optional, in Parallel for Stage B Zero-Shot Evaluation)

None of these are required to run Stage A, but obtaining them lets Stage B evaluate real-world zero-shot generalization (D3):
- **Find-It-Again!** (ICDAR receipt forgery benchmark — Kaggle: *"Find it again! Dataset"*): extract into `datasets/find_it_again/images/` with `masks/` or `annotations.json`. *(Do NOT add SROIE to training — enforced by `check_sroie_finditagain_leakage()`.)*
- **DocTamper** (CVPR 2023, https://github.com/qcf-568/DocTamper — academic non-commercial approval/password): extract into `datasets/doctamper/<TestingSet|FCD|SCD>/{images,masks}/`.
- **FUNSD** (optional noisy forms, https://guillaumejaume.github.io/FUNSD/ — 18+ non-commercial license): extract into `datasets/funsd/`.
- **Optional external pretrained detector weights**: place any license-compatible checkpoint under `weights/external/`.

---

## Exact Resume Command / Prompt

Once `results/dev/summary.json`, `weights/*.pt`, and `results/audit/audit_summary.json` are in place, paste this back into the chat:

```text
RESUME Phase 8: Stage A artifacts are unpacked in weights/ and results/dev/ (SHA-256 verified) and the human audit is scored at results/audit/audit_summary.json. Proceed with Phase 8 DEV analysis and protocol freeze commit, then prepare Stage B (Phase 9).
```
