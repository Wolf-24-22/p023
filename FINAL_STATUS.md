# Final Project Status

**Project:** Cross-Resolution Forgery Localization in Scanned Financial Documents via Noiseprint Inconsistency  
**Status:** **FINISHED** (All automated phases 0–10 complete, verified, and frozen)  
**Date:** 2026-12-23

---

## 1. What Ran & Was Verified

- **Phases 0–3 (Data & Simulator):** Synthetic vector renderer (`reportlab` + `pypdfium2` + bundled Matplotlib TTFs), disjoint train/dev vs held-out font/layout splits, CORD v2 CC-BY-4.0 integration, SROIE/Find-It-Again! leakage guard, 6 orthogonal device noise profiles, symmetric `final_save_pipeline`, 5 controlled cross-resolution tamper ops × `hard`/`seamless` blending, and `docs/LABELING_RULE.md`.
- **Phase 4 (Shortcut & Difficulty Controls):** Caught and fixed a genuine modulo-2 device/layout parity confound (`DEC-006`). Final real 160-page DEV shortcut controls passed cleanly (`global_auroc = 0.5000`, `border_auroc = 0.5408`, `hard_edge_ratio = 3.25` vs `seamless_edge_ratio = 0.989`, `ela_f1 = 0.165`, `noise_var_f1 = 0.277`, `too_easy_warning = false`).
- **Phase 5–6 (Models, Baselines & Evaluation Suite):** `NoiseNet` + rescale-robust Siamese loss (`+ NoAug` ablation), calibrated single-page inconsistency heat map, D2 fixed/adaptive/oracle thresholding, `SegUNet` strong baseline (with `DEC-007` micro-batch gradient accumulation + CUDA FP16 AMP fix for T4 VRAM), handcrafted baselines (`ELA`, `JPEG_Grid`, `NoiseVar_SRM`), independent `eval/metrics.py` (AST-verified zero imports from `models/`, `forensics/`, `baselines/`), clustered 95% bootstrap CIs, paired clustered bootstrap tests, D1 robustness sweeps, and D3 5-op LOO matrix.
- **Stage A GPU (`H2`, commit `596e8fee273e`, Colab T4):** 3 seeds × 3 neural models (9 checkpoints in `weights/`), full DEV suite in `results/dev/` (**12/12 SHA-256 verified**).
- **Human Audit (`H3`, `results/audit/audit_summary.json`):** 100 blind detectability pages × 2 independent annotators + 100 side-by-side mask/plausibility pages (**SHA-256 key verified**).
  - Localized detection rate: **`1.0%`** (`A1: 1/100` localized, `44/100` claimed; `A2: 1/100` localized, `20/100` claimed; `hard=2.0%`, `seamless=0.0%`; `Cohen's κ = -0.0101`).
  - Mask alignment & plausibility (`n=100`): `mask_match_rate = 0.78`, `plausibility_rate = 0.73`.
- **Phase 8 Protocol Freeze (`b5f64709c548`):** `docs/PROTOCOL.md` frozen (`FROZEN: true`, LF enforced via `.gitattributes`) with SHA-256 `2031f62a1ba95371da77886cc709f804e21df97cd04829b681e5cf0f4235db48` in `results/protocol_freeze.json`.
- **Stage B One-Shot TEST (`H2`, commit `a4b65e4bcc1b`, Colab T4):** Executed **once** with frozen DEV thresholds and locked via `results/test/test_ran.lock` (**4/4 SHA-256 verified**, **4/4 `protocol_sha256` match verified**).
- **Phase 10 Deliverables:**
  - Executed `notebooks/analysis.ipynb` (8 cells, 0 errors, reading strictly from `results/`), generating publication-ready figures in `results/figures/` (`d1_robustness_curves.png`, `d2_threshold_gap.png`, `d3_loo_and_generalization.png`).
  - Offline Streamlit 1.69 research prototype `demo/app.py` (uses `results/test/demo_samples.npz` cache + synthetic generator + optional upload; tested with `AppTest` and headless server health check).
  - Full `pytest` suite green across **30/30 test modules** (1:1 parity with code modules).

---

## 2. Empirical Highlights (Real One-Shot TEST, `n=160` pages, 3 seeds)

1. **Main localization ranking:** Strong supervised baseline `UNet_RGB` achieved the highest overall localization (`AUC=0.883`, `FixF1=0.379`, `AdpF1=0.405`, `OraF1=0.543`, `ImgAUC=0.744`, `FAR_adp=0.383`). Paired bootstrap confirmed `UNet_RGB - NoiseNet_Aug = +0.239 AUC` (`95% CI [0.181, 0.303]`, `p < 0.001`).
2. **D1 (Cross-resolution & augmentation ablation):** On one-shot TEST, `NoiseNet_Aug` outperformed `NoiseNet_NoAug` overall (`+0.046 AUC`, `95% CI [-0.015, 0.102]`, `p = 0.132`, not statistically significant at `n=80` clusters), on `heldout_fonts` (`0.665` vs `0.636`), and strongly on unseen `amount_edit` (`0.726` vs `0.581`) and `font_splice` (`0.744` vs `0.657`) in 5-op LOO.
3. **D2 (Threshold gap):** Substantial gaps separate threshold-free `AUC` from deployable F1 across every method — e.g. `NoiseVar_SRM` (`AUC=0.854` vs `FixF1=0.209` / `AdpF1=0.166`, `FAR_adp=0.600`), `JPEG_Grid` (`AUC=0.789` vs `AdpF1=0.217`, `FAR_adp=0.988`), and `NoiseNet_Aug` (`AUC=0.572` vs `AdpF1=0.002`, `FAR_adp=0.092`).
4. **D3 (Out-of-distribution generalization):** `UNet_RGB` dropped sharply in F1 on unseen fonts (`0.379 → 0.205`) and unseen layouts (`0.379 → 0.212`), confirming supervised RGB overfitting risk, while `NoiseVar_SRM` retained `AUC=0.854 / 0.830` (at high `FAR_adp=0.60–0.75`).

---

## 3. What Did NOT Run (Transparently Logged)

- **External zero-shot datasets:** `DocTamper` (`TestingSet`, `FCD`, `SCD` — requires institutional request/password) and `Find-It-Again!` (Kaggle receipt forgery benchmark) were not downloaded/linked during Stage B; all four are honestly recorded as `NOT_AVAILABLE_H1` (`n=0`) in `results/test/summary.json`.
- **External pretrained detector weights:** No third-party pretrained forensic detector weights were placed in `weights/external/`; reported honestly as `NOT_AVAILABLE_H1` in `results/dev/summary.json`. No un-run comparison is claimed anywhere.
- **Optional `FUNSD` pristine dataset:** Not downloaded (18+ non-commercial terms); Stage A/B used `synthetic` + `cord_v2` (800 real receipts).

---

## 4. Key Technical Limitations

1. **Coarse patch descriptor pooling (`48×48`, stride `16`):** Smooths out small digit/font edits, capping `NoiseNet` pixel AUC (`0.572` overall on test) relative to pixel-level `SegUNet` (`0.883`) and local `NoiseVar_SRM` (`0.854`).
2. **Adaptive threshold floor mismatch:** Freezing `min_floor = 0.30` while `NoiseNet` optimal `dev_fixed_threshold = 0.05` kept `FAR_adp` low (`0.092`) at the cost of collapsing `NoiseNet_Aug` `AdpF1` to `0.002` (paired diff `adaptive - fixed = -0.087`, `p < 0.001`). A calibrated per-detector floor is the clearest follow-up improvement.
3. **Human audit false-positive clicking:** Annotators claimed edits on 44% / 20% of tampered pages yet hit the true edited box on only 1% each — demonstrating high visual subtlety (and suggesting future audits should include pristine distractors to measure human specificity).
4. **Simulated vs real printer/scanner physics:** Device noise profiles are synthetic 3×3 FIR filters; real flatbed/smartphone scans have richer demosaicing, lens distortion, and PRNU traces.

---

## 5. Human-Only Remaining Tasks (Academic Completion)

1. **Read papers & fill `docs/RELATED_WORK.md`:** Currently a clean `TODO` stub with zero fabricated citations or novelty claims.
2. **Write the final-year report/thesis:** Pull tables and figures directly from `notebooks/analysis.ipynb` and `results/figures/`, accurately citing limitations and the negative/nuanced results (e.g., `UNet_RGB` outperforming `NoiseNet`, `min_floor` suppression, and non-significant `Aug vs NoAug` paired test on overall test).
3. **Prepare viva walkthrough:** Review the inline viva-ready comments in:
   - `data/scan_sim.py` (symmetric `final_save_pipeline` shortcut rule)
   - `models/siamese.py` (multi-positive InfoNCE Siamese patch loss)
   - `forensics/inconsistency.py` (trimmed centroid + pristine-calibrated heat map)
   - `forensics/threshold.py` (D2 dispersion-gated Otsu adaptive threshold)
