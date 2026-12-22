# Cross-Resolution Forgery Localization in Scanned Financial Documents via Noiseprint Inconsistency

Final-year research project investigating:

- **D1**: Controlled cross-resolution tampering (source resolution / resampling mismatch and post-tamper rescale/recompression) with a self-supervised residual fingerprint extractor trained for rescale robustness.
- **D2**: The threshold gap — reporting threshold-free pixel AUC, dev-fixed global-threshold F1, adaptive per-document threshold F1, and oracle per-image F1.
- **D3**: Generalization — leave-one-tamper-operation-out, held-out fonts/layouts, and zero-shot evaluation on public document-forgery datasets when obtainable.

> **Status**: Scaffolded and verified locally on CPU smoke configs. Real GPU training and evaluation run on Google Colab / Kaggle T4 via `notebooks/stageA_colab.ipynb` and `notebooks/stageB_colab.ipynb`.

## Quickstart (Windows PowerShell, Python 3.11)

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m data.shortcuts --config config/tiny.yaml
.\.venv\Scripts\python.exe -m eval.run_dev --config config/tiny.yaml
```

All smoke outputs are written strictly to `results_smoke/` (gitignored) and stamped `"SMOKE - NOT RESULTS"`.

## Repository Layout

- `config/` — `schema.py`, `tiny.yaml`, `full.yaml`
- `data/` — synthetic invoice renderer, public dataset loaders, group splits, scan simulator, tamper generator, shortcut controls, external/DocTamper loaders
- `features/` — handcrafted forensic features (ELA, DCT grid, resampling, SRM residuals)
- `models/` — `NoiseNet`, Siamese rescale-robust patch loss, `SegUNet`
- `forensics/` — single-page inconsistency heat map, adaptive/fixed/oracle thresholding, postprocessing
- `baselines/` — ELA, JPEG grid, noise variance, supervised RGB U-Net, optional external pretrained wrapper
- `eval/` — independent metrics, clustered bootstrap stats, robustness sweep, leave-one-op-out, zero-shot, human audit tool, dev/test runners
- `docs/` — protocol, design notes, decisions, labeling rule, related work stub
- `notebooks/` — Colab/Kaggle Stage A, Stage B, and final analysis notebooks
- `demo/` — Streamlit research prototype UI
- `tests/` — one offline test module per code module

## Research Prototype Notice

This project uses only synthetic and publicly licensed document datasets. Do not upload or process real personal or financial documents. Outputs are research prototypes, not legal evidence.
