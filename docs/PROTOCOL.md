# Experimental Protocol (DRAFT)

FROZEN: false

> This file is a draft stub. It will be finalized and SHA-256 frozen in Phase 8 after DEV analysis and the human audit (H3). **Do not access or evaluate the `test` split while `FROZEN: false`.**

## Planned Scope
- **Datasets**: TODO (finalize from `docs/DESIGN_NOTES.md` in Phase 8)
- **Splits**: Group-disjoint `train`, `dev`, `test`, `test_heldout_fonts`, `test_heldout_layouts`
- **Tamper Operations**: `copy_move`, `cross_doc_splice`, `font_splice`, `amount_edit`, `erasure_refill` (`hard` and `seamless` variants)
- **Seeds**: `[42, 1337, 2026]`
- **Dev-Chosen Thresholds**: TODO (record exact numbers in Phase 8)
- **Metrics**: Pixel AUC, Fixed-F1, Adaptive-F1, Oracle-F1, IoU, Image AUROC, Pristine FAR, 95% clustered bootstrap CIs
- **One-Shot Test Rule**: Test split evaluated once after freeze commit.
