"""Handcrafted forensic feature maps (ELA, DCT 8x8 grid, resampling, SRM residuals)."""

from __future__ import annotations

import cv2
import numpy as np

from data.scan_sim import jpeg_recompress

# Three classic SRM-style 3x3 / 5x5 high-pass residual filters (normalized).
SRM_KERNELS: tuple[np.ndarray, ...] = (
    np.array([[0, 0, 0], [1, -2, 1], [0, 0, 0]], dtype=np.float32) / 2.0,
    np.array([[0, 1, 0], [0, -2, 0], [0, 1, 0]], dtype=np.float32) / 2.0,
    np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float32) / 4.0,
)


def _to_gray_f32(img_rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)


def compute_ela_map(img_rgb: np.ndarray, quality: int = 90, smooth_sigma: float = 1.5) -> np.ndarray:
    """Compute Error Level Analysis (ELA) map as mean absolute RGB residual."""
    recomp = jpeg_recompress(img_rgb, quality=quality)
    diff = np.abs(img_rgb.astype(np.float32) - recomp.astype(np.float32)).mean(axis=2)
    if smooth_sigma > 0:
        diff = cv2.GaussianBlur(diff, (0, 0), sigmaX=smooth_sigma, sigmaY=smooth_sigma)
    return diff.astype(np.float32)


def compute_dct_grid_map(img_rgb: np.ndarray, window: int = 32, stride: int = 16) -> np.ndarray:
    """Estimate local 8x8 JPEG block-grid strength anomaly relative to page median.

    Authentic single-compressed JPEG pages have uniform 8x8 boundary-to-interior
    gradient ratios across the page. Spliced or resampled regions disrupt either
    the phase or amplitude of this periodicity.
    """
    gray = _to_gray_f32(img_rgb)
    h, w = gray.shape
    dx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    dy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))

    bound_x = np.zeros(w, dtype=bool)
    bound_x[8::8] = True
    bound_y = np.zeros(h, dtype=bool)
    bound_y[8::8] = True

    ratios = np.zeros((h, w), dtype=np.float32)
    counts = np.zeros((h, w), dtype=np.float32)

    ys = list(range(0, max(1, h - window + 1), stride))
    xs = list(range(0, max(1, w - window + 1), stride))
    if ys[-1] != max(0, h - window):
        ys.append(max(0, h - window))
    if xs[-1] != max(0, w - window):
        xs.append(max(0, w - window))

    for y in ys:
        y1 = min(h, y + window)
        by = bound_y[y:y1]
        for x in xs:
            x1 = min(w, x + window)
            bx = bound_x[x:x1]
            patch_dx = dx[y:y1, x:x1]
            patch_dy = dy[y:y1, x:x1]
            b_mean = float(
                0.5
                * (
                    patch_dx[:, bx].mean() if bx.any() else 0.0
                    + (patch_dy[by, :].mean() if by.any() else 0.0)
                )
            )
            i_mean = float(
                0.5
                * (
                    patch_dx[:, ~bx].mean() if (~bx).any() else 1e-4
                    + (patch_dy[~by, :].mean() if (~by).any() else 1e-4)
                )
            )
            val = b_mean / (i_mean + 1e-3)
            ratios[y:y1, x:x1] += val
            counts[y:y1, x:x1] += 1.0

    grid = ratios / np.maximum(counts, 1.0)
    anomaly = np.abs(grid - float(np.median(grid)))
    return anomaly.astype(np.float32)


def compute_resampling_map(img_rgb: np.ndarray, window: int = 32, stride: int = 16) -> np.ndarray:
    """Detect local resampling traces via FFT peak-to-median ratio on linear-predictor residuals."""
    gray = _to_gray_f32(img_rgb)
    # 3x3 cross predictor residual (sensitive to periodic interpolation weights).
    pred_kernel = np.array([[0, 0.25, 0], [0.25, -1.0, 0.25], [0, 0.25, 0]], dtype=np.float32)
    resid = cv2.filter2D(gray, ddepth=cv2.CV_32F, kernel=pred_kernel, borderType=cv2.BORDER_REFLECT)

    h, w = gray.shape
    score = np.zeros((h, w), dtype=np.float32)
    counts = np.zeros((h, w), dtype=np.float32)
    win2d = np.outer(np.hanning(window), np.hanning(window)).astype(np.float32)

    ys = list(range(0, max(1, h - window + 1), stride))
    xs = list(range(0, max(1, w - window + 1), stride))
    if ys[-1] != max(0, h - window):
        ys.append(max(0, h - window))
    if xs[-1] != max(0, w - window):
        xs.append(max(0, w - window))

    cy, cx = window // 2, window // 2
    yy, xx = np.ogrid[:window, :window]
    dc_mask = ((yy - cy) ** 2 + (xx - cx) ** 2) <= 9

    coords: list[tuple[int, int, int, int]] = []
    patches: list[np.ndarray] = []
    for y in ys:
        y1 = min(h, y + window)
        for x in xs:
            x1 = min(w, x + window)
            patch = resid[y:y1, x:x1]
            if patch.shape != (window, window):
                continue
            coords.append((y, y1, x, x1))
            patches.append(patch)

    if patches:
        batch = np.stack(patches, axis=0) * win2d[None, :, :]
        specs = np.abs(np.fft.fftshift(np.fft.fft2(batch, axes=(-2, -1)), axes=(-2, -1)))
        non_dc = specs[:, ~dc_mask]
        if non_dc.shape[1] > 0:
            peak_ratios = non_dc.max(axis=1) / (np.median(non_dc, axis=1) + 1e-6)
        else:
            peak_ratios = np.zeros(len(coords), dtype=np.float32)
        for (y, y1, x, x1), pr in zip(coords, peak_ratios):
            score[y:y1, x:x1] += float(pr)
            counts[y:y1, x:x1] += 1.0

    raw = score / np.maximum(counts, 1.0)
    anomaly = np.abs(raw - float(np.median(raw)))
    return anomaly.astype(np.float32)


def compute_srm_residual_maps(img_rgb: np.ndarray, var_window: int = 15) -> tuple[np.ndarray, np.ndarray]:
    """Return (3-channel SRM residuals, local residual variance deviation map)."""
    gray = _to_gray_f32(img_rgb)
    res_list = [
        cv2.filter2D(gray, ddepth=cv2.CV_32F, kernel=k, borderType=cv2.BORDER_REFLECT)
        for k in SRM_KERNELS
    ]
    stack = np.stack(res_list, axis=2)  # (H, W, 3)
    energy = (stack * stack).mean(axis=2)
    k = max(3, int(var_window) | 1)
    loc_var = cv2.boxFilter(energy, ddepth=cv2.CV_32F, ksize=(k, k))
    log_var = np.log1p(np.maximum(loc_var, 0.0))
    # Robust deviation from page median residual variance.
    med = float(np.median(log_var))
    mad = float(np.median(np.abs(log_var - med))) + 1e-3
    dev = np.abs(log_var - med) / (1.4826 * mad)
    return stack.astype(np.float32), dev.astype(np.float32)
