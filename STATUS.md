# Project Status Log

## 2026-12-23 — Phase 0: Setup (completed pending gate commit)
- Initialized git repository directly at workspace root (`p23/`) with local git identity.
- Created Python 3.11 `.venv` using `uv`.
- Installed CPU PyTorch/torchvision locally and all dependencies from `requirements.txt` (keeping `requirements.txt` CUDA-friendly for Colab T4).
- Created package layout, `config/schema.py`, `config/tiny.yaml`, `config/full.yaml`, `pytest.ini`, `.gitignore`, `README.md`, and `docs/` stubs (`RELATED_WORK.md`, `PROTOCOL.md`, `DESIGN_NOTES.md`, `DECISIONS.md`, `LABELING_RULE.md`).
- Next: Phase 1 — pristine sources (`data/invoices.py`, `data/sources.py`, `data/splits.py`).

## 2026-12-23 — Phase 1: Pristine Sources & Group Splits (PASSED)
- Implemented `data/invoices.py` (reportlab + pypdfium2 + Matplotlib bundled TTFs; disjoint `TRAIN_DEV_FONTS` vs `HELDOUT_TEST_FONTS` and `TRAIN_DEV_LAYOUTS` vs `HELDOUT_TEST_LAYOUTS`).
- Implemented `data/sources.py` (registry, CORD v2 CC-BY-4.0 loader/downloader, FUNSD H1 loader, SROIE loader with `check_sroie_finditagain_leakage()` guard).
- Implemented `data/splits.py` (group-disjoint manifest builder, `assert_no_leakage()`, and locked test split guard `allow_test_access=False`).
- Updated `docs/DESIGN_NOTES.md` with verified dataset URLs, licences, and leakage safeguards.
- Gate: `pytest -q` -> 16 passed; tiny offline render verified (`train=18, dev=24, shape=(256, 256, 3)`).
- Next: Phase 2 — scan simulator and identical final save pipeline (`data/scan_sim.py`).

## 2026-12-23 — Phase 2: Scan Simulator & Symmetric Save Pipeline (PASSED)
- Implemented `data/scan_sim.py` with 6 distinct named `DeviceProfile` parameter sets (150–600 DPI, blur, rotation, illumination gradient, paper fiber texture, halftone, gamma, orthogonal 3x3 FIR noise-coloring kernels, device JPEG).
- Enforced symmetric `final_save_pipeline()` using a `page_seed` independent of `is_tampered`, fixed 4:2:0 subsampling, stripped metadata, and optional post-tamper whole-page rescale/recompression ("hide-it" attack).
- Gate: `pytest -q` -> 21 passed (distinct CCD vs CIS residual correlations verified, byte parity verified).
- Next: Phase 3 — controlled cross-resolution tamper generator (`data/tamper.py` and `docs/LABELING_RULE.md`).

## 2026-12-23 — Phase 3: Cross-Resolution Tamper Generator (PASSED)
- Implemented `data/tamper.py` with all 5 seeded operations (`copy_move`, `cross_doc_splice`, `font_splice`, `amount_edit`, `erasure_refill`), `hard` & `seamless` blending, cross-resolution `scale_factor`, `resample_kernel`, `source_jpeg_q`, exact alpha-threshold masks, safe interior margin (`border_margin_px=16`), and shared `final_save_pipeline`.
- Completed `docs/LABELING_RULE.md` documenting exact alpha mask formulas and invariants.
- Gate: `pytest -q` -> 34 passed; offline smoke samples written to `results_smoke/smoke_samples` stamped `SMOKE - NOT RESULTS`.
- Next: Phase 4 — shortcut and difficulty controls on DEV (`data/shortcuts.py`).

## 2026-12-23 — Phase 4: Shortcut & Difficulty Controls (PASSED)
- Implemented `data/shortcuts.py` (global-stats CV classifier, border-only CV classifier, Sobel trivial-edge boundary control, ELA/noise-variance difficulty check).
- Real catch: initial run flagged a modulo-2 parity confound (`global_auroc=0.896`, `border_auroc=0.611`) because `idx % 2` aliased pristine vs tampered to even vs odd devices & layouts. Fixed root cause in `data/tamper.py` (seeded permutation + balanced per-class device cycling, logged as `DEC-006`).
- Re-run on `tiny.yaml` DEV: `global_auroc=0.549`, `border_auroc=0.382`, `shortcut_detected=false`, `border_shortcut_detected=false`, `hard_edge_ratio=2.04` vs `seamless_edge_ratio=1.13`, `ela_f1=0.161`, `noise_var_f1=0.148`, `too_easy_warning=false` (`SMOKE - NOT RESULTS`).

## 2026-12-23 — Phase 5: Features, Models, Forensics & Baselines (PASSED)
- Implemented `features/handcrafted.py` (ELA, DCT 8x8 grid anomaly, FFT resampling trace, SRM residuals/variance deviation).
- Implemented `models/noise_net.py` (SRM-initialized stride-1 FCN), `models/siamese.py` (multi-positive InfoNCE Siamese patch loss with D1 rescale/recompression augmentation + `no_aug` ablation), and `models/seg_unet.py` (3-stage RGB U-Net baseline).
- Implemented `forensics/postprocess.py`, `forensics/inconsistency.py` (robust trimmed centroid + pristine-calibrated single-page heat map), and `forensics/threshold.py` (D2: dev-fixed, dispersion-gated adaptive Otsu, oracle).
- Implemented `baselines/{ela,jpeg_grid,noise_variance,unet_rgb,pretrained}.py` (unified `.predict_heatmap()` interface; pretrained stub reports `NOT_AVAILABLE_H1` without downloading).
- Gate: 57/57 tests green across all 19 modules.

## 2026-12-23 — Phase 6: Evaluation Protocol & Runners (PASSED)
- Implemented `data/{doctamper,external}.py` (offline-testable loaders failing loudly with H1 instructions when absent).
- Implemented independent `eval/metrics.py` (AST-verified zero imports from `models/`, `forensics/`, or `baselines/`), `eval/stats.py` (clustered 95% bootstrap CIs, paired diffs, multi-seed aggregation), `eval/robustness.py` (D1 scale/JPEG/"hide-it" sweeps), `eval/loo_ops.py` (D3 leave-one-operation-out matrix), `eval/zero_shot.py` (D3 zero-shot wrapper).
- Implemented `eval/audit_tool.py` (blind 100-page export with SHA-256 committed key, interactive matplotlib `annotate` helper, hash-verified Cohen's kappa scorer).
- Implemented resumable `eval/run_dev.py` (with `sample_predictions.png` diagnostic export and `cord_v2` config wiring via `data/splits.py:load_split_documents_from_config`) and locked one-shot `eval/run_test.py`.
- Updated `config/schema.py:get_git_hash()` so untracked artifacts generated under `results/` during multi-cell Stage A runs do not falsely mark a clean code commit dirty.
- Gate: `pytest -q` -> 77 passed in 19.84s; `python -m eval.run_dev --config config/tiny.yaml --device cpu` wrote `results_smoke/dev/summary.json` and `sample_predictions.png` stamped `SMOKE - NOT RESULTS`.
- Next: Phase 7 — Stage A Colab notebook, blind human audit export, `NEEDS_HUMAN.md`, STOP (H2 + H3).

## 2026-12-23 — Phase 7: Stage A Colab Notebook & Human Audit Export — STOP (H2 + H3)
- Generated and `nbformat.validate`-verified `notebooks/stageA_colab.ipynb` (7 cells, resumable T4 GPU Stage A, downloads CC-BY-4.0 `cord_v2`, runs DEV shortcut controls with H4 abort, trains 3 seeds, evaluates DEV, packs `stageA_return_bundle.zip` < 50 MB).
- Exported 200 full-resolution (`768×512`, synthetic DEV) human audit sheets into `audit_sheets/` (gitignored): 100 blind detectability pages + `index.html` + `annotator_{1,2}.csv`, and 100 side-by-side mask/plausibility sheets + `index.html` + `plausibility_check.csv`.
- Committed answer-key SHA-256 (`c0ab0cd684832955a1cee0c3cacbc158fca0729fd80ad938699bc44e33ed2cb3`) at `results/audit/audit_key_hash.json`.
- Wrote `NEEDS_HUMAN.md` with exact instructions for H2 (Colab Stage A), H3 (two-annotator audit), optional H1 (DocTamper / Find-It-Again! / FUNSD / external weights for Stage B), and exact resume command.
- **STOP**: Awaiting H2 and H3 completion before Phase 8 (DEV analysis & protocol freeze).
- **2026-12-23 update**: Updated `notebooks/stageA_colab.ipynb` Cell 2 and `NEEDS_HUMAN.md` to support direct Colab upload via git-bundle zip (`p23_colab_repo.zip`, gitignored) without requiring a GitHub push.
- **2026-12-23 Colab Stage A update**: Real 160-page DEV shortcut controls PASSED on Colab (`cord_v2` 800 images + synthetic: `global_auroc=0.500`, `border_auroc=0.541`, `hard_edge_ratio=3.25`, `seamless_edge_ratio=0.989`, `ela_f1=0.165`, `noise_var_f1=0.277`, `too_easy_warning=false`, commit `f8f05f0ee7ff`). Cell 5 hit T4 CUDA OOM in `SegUNet` at `batch_size=16, 768×512`; fixed via micro-batch gradient accumulation (`micro_bs=4`) + CUDA FP16 AMP (`DEC-007`), vectorized `compute_resampling_map` FFT, cached deterministic baseline evals across seeds, freed CUDA cache between seeds/LOO ops, and updated notebook cells to `git pull --ff-only` and fail-fast `subprocess.run(..., check=True)`.

## 2026-12-23 — Stage A Return Bundle Ingested (H2 COMPLETE, awaiting H3)
- Unpacked `stageA_return_bundle.zip` (`29.85 MB`) into `weights/` (9 `.pt` checkpoints, gitignored) and `results/dev/` (`summary.json`, `shortcuts_dev.json`, `sample_predictions.png`, `stageA_sha256sums.txt`).
- SHA-256 integrity check: **12/12 files verified OK** (`git_hash=596e8fee273e`, `device=cuda`).
- Key real DEV findings (3 seeds):
  - Shortcut controls PASSED: `global_auroc=0.500`, `border_auroc=0.541`, `too_easy_warning=false`.
  - `UNet_RGB` (strong supervised baseline): `AUC=0.881`, `FixF1=0.428`, `AdpF1=0.405`, `OraF1=0.535`, `ImgAUC=0.724`, `FAR_adp=0.358`.
  - `NoiseVar_SRM`: `AUC=0.846`, `FixF1=0.198`, `AdpF1=0.148`, `OraF1=0.336`, `FAR_adp=0.613`.
  - `JPEG_Grid`: `AUC=0.786`, `FixF1=0.196`, `AdpF1=0.199`, `OraF1=0.271`, `FAR_adp=0.975`.
  - `ELA`: `AUC=0.490`, `FixF1=0.116`, `AdpF1=0.112`, `OraF1=0.179`, `FAR_adp=0.550`.
  - `NoiseNet_Aug` vs `NoiseNet_NoAug`: overall `AUC=0.611` vs `0.606`; outperforms `NoAug` on `0.50x` (`0.640` vs `0.608`), `0.75x` (`0.649` vs `0.575`), `1.50x` (`0.651` vs `0.630`), `2.00x` (`0.572` vs `0.486`), and `cross_doc_splice` (`0.669` vs `0.582`).
  - Note for Phase 8 analysis: `NoiseNet` `dev_fixed_threshold=0.05` while adaptive `min_floor=0.30` suppressed `AdpF1` to `0.001` (classic D2 calibration mismatch).
- **STOP**: H2 complete; awaiting **H3** (`audit_sheets/` currently 0/100 scored) before Phase 8 DEV analysis & protocol freeze.

## 2026-12-23 — Phase 8 FREEZE: DEV Analysis, H3 Human Audit & Protocol Freeze (PASSED)
- Scored H3 human audit (`results/audit/audit_summary.json`, `key_sha256_verified=true`):
  - `annotator_1`: `1/100` localized detection rate (`44/100` claimed, 43 off-target)
  - `annotator_2`: `1/100` localized detection rate (`20/100` claimed, 19 off-target)
  - `mean_human_detection_rate=0.010`, `cohen_kappa=-0.0101`
  - `mask_match_rate=0.78`, `plausibility_rate=0.73` (`n=100`)
- Generated `results/dev/dev_analysis.json` consolidating multi-seed DEV metrics, shortcut controls (`global=0.500`, `border=0.541`), D1 cross-resolution scale gains, D2 threshold gap, D3 DEV LOO matrix, and H3 audit.
- Added `.gitattributes` (`docs/PROTOCOL.md text eol=lf`) so LF SHA-256 matches identically on Windows and Linux Colab.
- Froze `docs/PROTOCOL.md` (`FROZEN: true`) and committed its SHA-256 hash in `results/protocol_freeze.json`.
- Test split remained untouched (`results/test/test_ran.lock` does not exist).
- Added `notebooks/*.pdf` to `.gitignore` so local user reference PDF stays untouched and untracked.
- Next: Phase 9 — full one-shot `eval/run_test.py` and `notebooks/stageB_colab.ipynb` (STOP for H2).

## 2026-12-23 — Phase 9: One-Shot Stage B TEST Runner & Notebook — STOP (H2)
- Implemented full post-freeze one-shot `eval/run_test.py` (uses frozen `dev_thresholds`, loads all 9 pre-trained Stage A weights, evaluates `test`, `test_heldout_fonts`, `test_heldout_layouts`, paired clustered bootstrap tests, D1 robustness sweeps, D3 5-op LOO, optional `DocTamper`/`Find-It-Again!` zero-shot, saves `failure_gallery.png` + offline `demo_samples.npz`, writes `test_ran.lock` strictly after success, streams live unbuffered progress).
- Generated and `nbformat.validate`-verified `notebooks/stageB_colab.ipynb` (5 cells, one-click GitHub link pre-configured).
- Did NOT alter frozen `docs/PROTOCOL.md` or `results/protocol_freeze.json` and did NOT execute `run_test_once()` locally.
- Updated `NEEDS_HUMAN.md` for H2 Stage B one-shot TEST execution.
- **STOP**: Awaiting `stageB_return_bundle.zip` from Colab T4 before Phase 10 (analysis notebook, Streamlit demo, README, `FINAL_STATUS.md`).

## 2026-12-23 — Phase 10: Final Analysis, Streamlit Demo & Docs — FINISHED
- Unpacked `stageB_return_bundle.zip` (`19.71 MB`) into `results/test/`; **4/4 SHA-256 verified** and **4/4 `protocol_sha256` verified** (`2031f62a1ba95371da77886cc709f804e21df97cd04829b681e5cf0f4235db48`). Confirmed one-shot lock (`results/test/test_ran.lock`) blocks any rerun.
- Built and executed `notebooks/analysis.ipynb` via `nbclient` (8 cells, 0 errors, reads strictly from `results/`), saving figures in `results/figures/` (`d1_robustness_curves.png`, `d2_threshold_gap.png`, `d3_loo_and_generalization.png`).
- Built offline Streamlit 1.69 prototype `demo/app.py` (uses `results/test/demo_samples.npz` cache + deterministic synthetic generator + optional upload; explicit research-prototype disclaimer; `alt=` on media/tables; zero deprecated `use_container_width`) and `tests/test_app.py` (`AppTest`).
- Finalized `README.md`, `FINAL_STATUS.md`, and `NEEDS_HUMAN.md`. Added `results/test/demo_samples.npz` to `.gitignore` so the 19.17 MB binary cache stays local while its SHA-256 is committed in `results/test/stageB_sha256sums.txt`.
- Remaining work is human-only (`docs/RELATED_WORK.md`, final report, viva prep).
