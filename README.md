# Cross-Resolution Forgery Localization in Scanned Financial Documents via Noiseprint Inconsistency

Final-year research project investigating three focused contributions:

- **D1 — Controlled cross-resolution analysis:** Synthetic and real-receipt tampering whose pasted content varies in resolution (`scale_factor ∈ {0.5, 0.75, 1.0, 1.25, 1.5, 2.0}`), resampling kernel, source JPEG quality, and post-tamper whole-page rescale/recompression ("hide-it" attack), paired with a self-supervised residual fingerprint network (`NoiseNet`) trained with rescale/recompression augmentation.
- **D2 — The threshold gap:** Reporting threshold-free Pixel AUC, frozen dev-chosen fixed-threshold F1, adaptive per-document threshold F1, oracle per-image F1, and pristine false-alarm rate (FAR) side by side.
- **D3 — Generalization:** 5-operation leave-one-operation-out (`UNet_LOO` vs self-supervised `NoiseNet`), held-out fonts, held-out layouts, and zero-shot hooks for public forged-document datasets (`DocTamper`, `Find-It-Again!`).

> **Research prototype disclaimer:** This software uses only synthetic and publicly licensed document datasets. Do **not** upload or process real personal or financial documents. Outputs are research prototypes, **not legal or forensic evidence**.

---

## Key Verified Results Snapshot (One-Shot TEST, `n=160` pages, 3 seeds)

All figures and tables are reproducible strictly from `results/` via [notebooks/analysis.ipynb](notebooks/analysis.ipynb) (protocol frozen at commit `b5f64709c548`, SHA-256 `2031f62a1ba95371da77886cc709f804e21df97cd04829b681e5cf0f4235db48`).

| Detector | Pixel AUC | Fixed-F1 (dev `t`) | Adaptive-F1 | Oracle-F1 | Img AUROC | Pristine FAR (adp) |
|----------|-----------|--------------------|-------------|-----------|-----------|--------------------|
| `UNet_RGB` (strong supervised baseline) | `0.883` | `0.379` | `0.405` | `0.543` | `0.744` | `0.383` |
| `NoiseVar_SRM` | `0.854` | `0.209` | `0.166` | `0.362` | `0.570` | `0.600` |
| `JPEG_Grid` | `0.789` | `0.206` | `0.217` | `0.269` | `0.680` | `0.988` |
| `NoiseNet_Aug` (self-supervised, D1) | `0.572` | `0.057` | `0.002` | `0.155` | `0.513` | `0.092` |
| `NoiseNet_NoAug` (ablation) | `0.566` | `0.049` | `0.025` | `0.137` | `0.528` | `0.112` |
| `ELA` | `0.505` | `0.088` | `0.072` | `0.149` | `0.543` | `0.500` |

- **Shortcut controls (DEV, `n=160`):** `global_auroc = 0.500`, `border_auroc = 0.541`, `too_easy_warning = False`.
- **H3 blind human audit (DEV, `key_sha256_verified = True`):** `1.0%` localized detection rate (`A1=1%`, `A2=1%`, `κ = -0.0101`), `mask_match_rate = 0.78`, `plausibility_rate = 0.73`.
- **External zero-shot datasets (`DocTamper`, `Find-It-Again!`):** Reported transparently as `NOT_AVAILABLE_H1` (access/download not obtained during this run).

---

## Exact Reproduction Commands (Windows PowerShell, Python 3.11)

```powershell
# 1. Create Python 3.11 virtual environment and install dependencies
uv venv .venv --python 3.11
uv pip install --python .\.venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt

# 2. Run full offline unit test suite (30 test modules)
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m pytest -q

# 3. Run CPU smoke pipeline (writes ONLY to results_smoke/ stamped "SMOKE - NOT RESULTS")
.\.venv\Scripts\python.exe -m data.shortcuts --config config/tiny.yaml
.\.venv\Scripts\python.exe -m eval.run_dev --config config/tiny.yaml --device cpu

# 4. Real GPU Stage A (Train & DEV, Colab T4):
#    Open notebooks/stageA_colab.ipynb on Colab T4, download stageA_return_bundle.zip.

# 5. Human audit export & scoring (H3)
.\.venv\Scripts\python.exe -m eval.audit_tool export --config config/full.yaml --n-detect 100 --n-plausibility 100 --seed 2026 --use-synthetic-only
.\.venv\Scripts\python.exe -m eval.audit_tool annotate --annotator 1 --mode detectability
.\.venv\Scripts\python.exe -m eval.audit_tool annotate --annotator 2 --mode detectability
.\.venv\Scripts\python.exe -m eval.audit_tool annotate --mode plausibility
.\.venv\Scripts\python.exe -m eval.audit_tool score --audit-dir audit_sheets --hash-file results/audit/audit_key_hash.json --out-json results/audit/audit_summary.json

# 6. Real GPU Stage B (One-Shot TEST after Phase 8 freeze, Colab T4):
#    Open notebooks/stageB_colab.ipynb on Colab T4, download stageB_return_bundle.zip.

# 7. Launch offline Streamlit research prototype
.\.venv\Scripts\streamlit.exe run demo/app.py
```

---

## Repository Structure

```text
config/      schema.py, tiny.yaml, full.yaml
data/        invoices.py, sources.py, splits.py, scan_sim.py, tamper.py,
             shortcuts.py, doctamper.py, external.py
features/    handcrafted.py (ELA, DCT grid, resampling FFT, SRM residuals)
models/      noise_net.py, siamese.py, seg_unet.py
forensics/   inconsistency.py, threshold.py, postprocess.py
baselines/   ela.py, jpeg_grid.py, noise_variance.py, unet_rgb.py, pretrained.py
eval/        metrics.py (independent checker), stats.py, robustness.py,
             loo_ops.py, zero_shot.py, audit_tool.py, run_dev.py, run_test.py
demo/        app.py (offline Streamlit 1.69 UI)
notebooks/   stageA_colab.ipynb, stageB_colab.ipynb, analysis.ipynb (executed)
docs/        PROTOCOL.md (FROZEN), DESIGN_NOTES.md, DECISIONS.md,
             LABELING_RULE.md, RELATED_WORK.md (TODO stub for human review)
results/     protocol_freeze.json, dev/, audit/, test/, figures/
tests/       30 offline test modules (1:1 parity with code modules)
```

See [FINAL_STATUS.md](FINAL_STATUS.md) for verified artifact status, limitations, and remaining human-only academic tasks.
