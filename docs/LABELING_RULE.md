# Ground-Truth Labeling Rule

All synthetic tampering labels and pixel masks are generated deterministically by `data/tamper.py` with exact provenance metadata (`TamperMetadata`).

## 1. Pristine Pages
- `is_tampered = False`
- `operation = "pristine"`, `blend_mode = "none"`
- `gt_mask = zeros(H, W, dtype=bool)` (all `False`)
- Passed through the exact same `final_save_pipeline(img, page_seed, quality_range)` as tampered pages.

## 2. Tamper Operations
Every operation accepts controlled cross-resolution parameters:
- `scale_factor` ∈ `{0.5, 0.75, 1.0, 1.25, 1.5, 2.0}` (resampling factor applied before pasting)
- `resample_kernel` ∈ `{"nearest", "bilinear", "bicubic", "lanczos"}`
- `source_jpeg_q` ∈ `{50, 70, 85, 95}` (optional pre-paste JPEG compression quality)
- `blend_mode` ∈ `{"hard", "seamless"}`

| Operation | Source | Description |
|-----------|--------|-------------|
| `copy_move` | Same acquired page | Copies a region (`amount`, `stamp`, `logo`, or `date`), applies cross-resolution resampling + optional JPEG, pastes into a non-overlapping interior slot. |
| `cross_doc_splice` | Donor doc in **same split**, different simulated device & DPI | Splices a region from another scanned page into a host slot after controlled cross-resolution resampling + optional JPEG. |
| `font_splice` | Re-rendered text patch with a different font (train/dev fonts only during train/dev) | Renders identical text in a mismatched font at `scale_factor * host_dpi`, adds light sensor noise, resamples, and composites. |
| `amount_edit` | Altered numeric digits in an `amount` region | Replaces digits (e.g., `$1,250.00` → `$7,850.00`), renders at `scale_factor * host_dpi`, adds light sensor noise, resamples, and composites. |
| `erasure_refill` | Smooth paper-tone fill | Overwrites an interior region with flat paper fill + light white noise, erasing original ink and device-colored noise. |

## 3. Exact Alpha-Threshold Mask Definition
Let $\alpha(y, x) \in [0, 1]$ be the compositing alpha map for `edit_bbox = (x0, y0, x1, y1)`:
- **`hard` variant**: $\alpha = 1$ inside `edit_bbox`, $0$ outside.
  $$\text{gt\_mask}(y, x) = (\alpha(y, x) \ge 0.5)$$
  Mask area equals exact box area `(x1 - x0) * (y1 - y0)`.
- **`seamless` variant**: $\alpha$ is formed by a $9\times 9$ Gaussian blur ($\sigma = 2.0$) of the box indicator with the interior core clamped to $1.0$, plus local 75th-percentile background paper tone matching.
  $$\text{gt\_mask}(y, x) = (\alpha(y, x) \ge 0.05)$$

## 4. Interior Safe Margin Invariant
Every `edit_bbox` is clamped strictly inside `[border_margin_px, W - border_margin_px] × [border_margin_px, H - border_margin_px]` (`border_margin_px = 16`). Outer border strips are therefore guaranteed edit-free for the Phase 4 border-patch shortcut control.

## 5. Symmetric Save Pipeline Invariant
Compositing happens **before** `final_save_pipeline(...)`. Both pristine and tampered pages are JPEG-encoded **once** at the end with stripped metadata, fixed 4:2:0 chroma subsampling, and a `final_jpeg_q` drawn strictly from `page_seed` (independent of `is_tampered`).
