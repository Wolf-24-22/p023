# Engineering & Research Decisions Log

Low-stakes, reversible decisions recorded during autonomous execution:

| Date | ID | Decision | Rationale |
|------|----|----------|-----------|
| 2026-12-23 | DEC-001 | Place repository contents directly at workspace root `p23/` rather than a nested `p23-doc-forgery/` folder. | Keeps `.venv`, `pytest`, and IDE workspace root aligned without redundant nesting. |
| 2026-12-23 | DEC-002 | Configure repo-local git identity (`Likith Bharadwaj` / `likith@p23-research.local`). | Global git `user.name` and `user.email` were unset on this Windows machine. |
| 2026-12-23 | DEC-003 | Install CPU-only PyTorch wheels locally into `.venv`, keeping `requirements.txt` free of CPU index URLs. | Local machine has no GPU; Colab T4 keeps CUDA PyTorch when running `pip install -r requirements.txt`. |
| 2026-12-23 | DEC-004 | Use `reportlab` + `pypdfium2` + Matplotlib bundled TrueType fonts for synthetic document rendering. | Pure-wheel cross-platform stack (no GTK/Cairo system dependency needed on Windows) with identical fonts on Windows and Colab Linux and exact native-DPI rasterization. |
| 2026-12-23 | DEC-005 | Use `opencv-python-headless` instead of `opencv-python`. | Avoids GUI library issues on headless Linux / Colab while providing full image-processing functionality. |
| 2026-12-23 | DEC-006 | Fix modulo-2 device/layout parity confound caught by Phase 4 shortcut control (`global_auroc=0.896` → `0.549`, `border_auroc=0.611` → `0.382`). | Original `idx % 2` assignment aliased pristine pages to even devices/layouts `{0,2,4}` and tampered pages to odd `{1,3,5}`. Replaced with seeded permutation and balanced per-class device cycling in `data/tamper.py`. |
| 2026-12-23 | DEC-007 | Use micro-batch gradient accumulation (`micro_bs=4` when `H*W > 131072`) + CUDA FP16 AMP in `SegUNet` training (`baselines/unet_rgb.py`), preserving effective `batch_size=16`. | Colab T4 hit `CUDA out of memory` at `dec1` (13.83 / 14.56 GiB) during FP32 `batch_size=16` at `768×512`. Also vectorized `compute_resampling_map` FFT, cached deterministic handcrafted evals across seeds, freed GPU memory between seeds/LOO ops, and switched notebook cells to fail-fast `subprocess.run(..., check=True)`. |
