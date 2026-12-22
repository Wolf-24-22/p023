# Engineering & Research Decisions Log

Low-stakes, reversible decisions recorded during autonomous execution:

| Date | ID | Decision | Rationale |
|------|----|----------|-----------|
| 2026-12-23 | DEC-001 | Place repository contents directly at workspace root `p23/` rather than a nested `p23-doc-forgery/` folder. | Keeps `.venv`, `pytest`, and IDE workspace root aligned without redundant nesting. |
| 2026-12-23 | DEC-002 | Configure repo-local git identity (`Likith Bharadwaj` / `likith@p23-research.local`). | Global git `user.name` and `user.email` were unset on this Windows machine. |
| 2026-12-23 | DEC-003 | Install CPU-only PyTorch wheels locally into `.venv`, keeping `requirements.txt` free of CPU index URLs. | Local machine has no GPU; Colab T4 keeps CUDA PyTorch when running `pip install -r requirements.txt`. |
| 2026-12-23 | DEC-004 | Use `reportlab` + `pypdfium2` + Matplotlib bundled TrueType fonts for synthetic document rendering. | Pure-wheel cross-platform stack (no GTK/Cairo system dependency needed on Windows) with identical fonts on Windows and Colab Linux and exact native-DPI rasterization. |
| 2026-12-23 | DEC-005 | Use `opencv-python-headless` instead of `opencv-python`. | Avoids GUI library issues on headless Linux / Colab while providing full image-processing functionality. |
