"""Postprocessing utilities for tamper heat maps and binary masks."""

from __future__ import annotations

import cv2
import numpy as np


def smooth_heatmap(heatmap: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """Smooth a heat map with a Gaussian kernel while preserving [0, 1] bounds."""
    hm = np.asarray(heatmap, dtype=np.float32)
    if sigma > 0.05:
        hm = cv2.GaussianBlur(hm, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return np.clip(hm, 0.0, 1.0).astype(np.float32)


def remove_small_regions(mask: np.ndarray, min_area_px: int = 32) -> np.ndarray:
    """Drop connected components strictly smaller than `min_area_px`."""
    m_u8 = (np.asarray(mask) > 0).astype(np.uint8)
    if min_area_px <= 1 or m_u8.sum() == 0:
        return m_u8.astype(bool)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(m_u8, connectivity=8)
    keep = np.zeros_like(m_u8, dtype=bool)
    for lbl in range(1, num_labels):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_area_px:
            keep |= labels == lbl
    return keep


def morphological_close(mask: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Fill tiny pinholes inside predicted tamper regions."""
    k = max(3, int(kernel_size) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx((np.asarray(mask) > 0).astype(np.uint8), cv2.MORPH_CLOSE, se)
    return closed.astype(bool)
