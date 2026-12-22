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
