# Design Notes

## Overview
This project studies cross-resolution copy-paste, splice, font-splicing, amount-edit, and erasure tampering in scanned financial documents using self-supervised residual fingerprints (`NoiseNet`), single-page self-consistency heat maps, and per-document adaptive thresholding.

## Pristine Datasets & Licences

| Dataset | Role | URL | Licence / Terms | Status / Action |
|---------|------|-----|-----------------|-----------------|
| Synthetic invoices/receipts/certificates | Primary controlled train/dev/test | `data/invoices.py` | MIT (project-generated) | Offline, ready (`reportlab` + `pypdfium2` + bundled Matplotlib TTFs) |
| CORD v2 (`naver-clova-ix/cord-v2`) | Real receipt pristine source (Stage A `full.yaml`) | https://huggingface.co/datasets/naver-clova-ix/cord-v2 | CC-BY-4.0 | Public download via `python -m data.sources --download cord_v2` in Colab |
| FUNSD | Optional noisy scanned forms | https://guillaumejaume.github.io/FUNSD/ | Non-commercial research/education only (18+, RVL-CDIP derived) | H1: requires accepting terms before download |
| SROIE (ICDAR 2019) | Documented only — **EXCLUDED from train/dev** | https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE | Non-commercial research (mirrors vary) | Excluded whenever Find-It-Again! is a zero-shot test set (Find-It-Again! reuses SROIE receipts) |

## External Zero-Shot Forgery Benchmarks (Stage B, H1)
- **DocTamper** (CVPR 2023, `qcf-568/DocTamper`): Academic non-commercial only; requires institutional application/password (H1).
- **Find-It-Again!** (ICDAR 2023, L3i / Kaggle): Derived from 988 SROIE receipts (163 forged). Non-commercial research use; enforced disjoint from training by `check_sroie_finditagain_leakage()`.

## Architecture Invariants
- Save-pipeline symmetry invariant: pristine and tampered pages pass through the exact same `final_save_pipeline` using a `page_seed` independent of `is_tampered`.
- Evaluation independence invariant: `eval/metrics.py` must not import from `models/`, `forensics/`, or `baselines/`.
- Test-split lock: `render_split_documents(..., allow_test_access=False)` blocks `test`, `test_heldout_fonts`, and `test_heldout_layouts` until the Phase 8 freeze commit and H3 resume.
