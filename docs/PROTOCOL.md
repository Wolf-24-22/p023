# Experimental Protocol (FROZEN)

FROZEN: true

> **ONE-SHOT TEST RULE:** Once frozen and committed, `docs/PROTOCOL.md` and `results/protocol_freeze.json` MUST NOT be altered. The `test`, `test_heldout_fonts`, `test_heldout_layouts`, and any external zero-shot datasets are evaluated **EXACTLY ONCE** in Stage B (`notebooks/stageB_colab.ipynb`). Never tune thresholds or rerun test with changed settings.

## 1. Datasets & Leakage Safeguards
- **Synthetic financial documents**: Generated deterministically via `reportlab` + `pypdfium2` + bundled Matplotlib TrueType fonts (`data/invoices.py`).
- **Real receipts (`cord_v2`)**: `naver-clova-ix/cord-v2` (CC-BY-4.0), 800 images from the `train` split partitioned deterministically **70% / 15% / 15%** (`train` / `dev` / `test`) by receipt stem (`seed=202601`).
- **Excluded source (`sroie`)**: Excluded from train/dev to prevent leakage with external benchmark `Find-It-Again!` (which reuses SROIE receipts; enforced by `check_sroie_finditagain_leakage()`).
- **Optional external zero-shot sets (Stage B, H1)**: `DocTamper` (`TestingSet`, `FCD`, `SCD`) and `Find-It-Again!` evaluated zero-shot only if obtained; otherwise reported honestly as `NOT_AVAILABLE_H1`.

## 2. Splits (`seed=42`, Group-Disjoint)
- `train`: `600` pages (`TRAIN_DEV_FONTS`, `TRAIN_DEV_LAYOUTS`)
- `dev`: `160` pages (`TRAIN_DEV_FONTS`, `TRAIN_DEV_LAYOUTS`)
- `test`: `160` pages (`TRAIN_DEV_FONTS`, `TRAIN_DEV_LAYOUTS`)
- `test_heldout_fonts`: `80` pages (`STIXGeneral`, `STIXGeneral-Bold`, `cmr10`, `cmss10`, `cmtt10`)
- `test_heldout_layouts`: `80` pages (`inv_sidebar`, `tax_form`)

## 3. Tamper Operations & Symmetric Save Pipeline
- Operations: `copy_move`, `cross_doc_splice`, `font_splice`, `amount_edit`, `erasure_refill`
- Blend modes: `hard` (`alpha >= 0.5`) and `seamless` (`alpha >= 0.05`, feathered + local 75th-percentile tone matching)
- Cross-resolution controls: `scale_factor` in `{0.5, 0.75, 1.0, 1.25, 1.5, 2.0}`, `resample_kernel` in `{nearest, bilinear, bicubic, lanczos}`, `source_jpeg_q` in `{50, 70, 85, 95}`
- Symmetric `final_save_pipeline`: identical JPEG encode (`4:2:0`, metadata stripped, `Q in [75, 96]` from `page_seed` independent of `is_tampered`)
- Safe interior margin: `border_margin_px = 16`
- Image canvas (`config/full.yaml`): `768 x 512` (H x W)

## 4. Training & Evaluation Seeds
- Seeds: `[42, 1337, 2026]`
- Stage A verified checkpoint git hash: `596e8fee273e` (`device=cuda`)
- Baseline methods: `NoiseNet_Aug` (main, D1 rescale/recompression aug), `NoiseNet_NoAug` (no-aug ablation), `UNet_RGB` (strong supervised RGB baseline), `ELA`, `JPEG_Grid`, `NoiseVar_SRM`

## 5. Frozen DEV-Chosen Thresholds (NO Tuning on Test)
Global fixed thresholds selected strictly on DEV (`results/dev/summary.json`):

| Detector | Frozen `dev_fixed_threshold` |
|----------|------------------------------|
| `NoiseNet_Aug` | `0.05` |
| `NoiseNet_NoAug` | `0.05` |
| `UNet_RGB` | `0.09090909090909091` |
| `ELA` | `0.27499999999999997` |
| `JPEG_Grid` | `0.27499999999999997` |
| `NoiseVar_SRM` | `0.09090909090909091` |

Adaptive per-document threshold rule (`forensics/threshold.py`, frozen unchanged):
- `flat_delta = 0.12`, `min_floor = 0.30`, `min_area_ratio = 0.001` (dispersion-gated Otsu + connected-component filter)
- *Known DEV diagnostic note:* On `NoiseNet_Aug`, `dev_fixed_threshold = 0.05` while `min_floor = 0.30` suppressed `AdpF1` to `0.001` (while reducing `FAR_adp` to `0.113`). Per protocol discipline, this threshold rule is NOT re-tuned after viewing test; it is reported transparently as part of D2.

## 6. Metrics & Statistical Tests
- Pixel-level: ROC-AUC, F1, IoU at (i) frozen dev-fixed threshold, (ii) adaptive per-document threshold, (iii) oracle per-image threshold (upper bound only)
- Image-level: Detection AUROC and pristine False Alarm Rate (FAR, `min_alarm_pixels = 20`)
- Uncertainty: Document-clustered bootstrap 95% CIs (`n_bootstrap = 1000`), paired clustered bootstrap differences, 3-seed mean/std
- D1 robustness: `scale_factor`, `source_jpeg_q`, and post-tamper whole-page `post_rescale` / `post_jpeg` ("hide-it") sweeps
- D3 generalization: 5-op leave-one-operation-out (`UNet_LOO` vs self-supervised `NoiseNet`), held-out fonts, held-out layouts, external zero-shot sets (if available)

## 7. Pre-Freeze Gate Records
- DEV shortcut controls (`results/dev/shortcuts_dev.json`): `global_auroc=0.5000`, `border_auroc=0.5408`, `too_easy_warning=False`
- H3 human audit (`results/audit/audit_summary.json`, `key_sha256_verified=true`): `mean_human_detection_rate=0.010` (`A1=0.010`, `A2=0.010`), `cohen_kappa=-0.0101`, `mask_match_rate=0.78`, `plausibility_rate=0.73`
