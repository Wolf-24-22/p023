"""Clustered bootstrap CIs, paired differences, and multi-seed aggregation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class BootstrapCI:
    mean: float
    ci_low: float
    ci_high: float
    n_clusters: int
    n_bootstrap: int


@dataclass(frozen=True)
class PairedBootstrapDiff:
    mean_diff: float
    ci_low: float
    ci_high: float
    p_value_two_sided: float
    n_clusters: int


def _cluster_means(values: np.ndarray, cluster_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate sample-level metric values by cluster (document source group)."""
    groups: dict[str, list[float]] = {}
    for v, cid in zip(values, cluster_ids):
        if np.isfinite(v):
            groups.setdefault(str(cid), []).append(float(v))
    keys = sorted(groups.keys())
    sums = np.array([sum(groups[k]) for k in keys], dtype=np.float64)
    counts = np.array([len(groups[k]) for k in keys], dtype=np.float64)
    return sums, counts


def clustered_bootstrap_ci(
    values: Sequence[float],
    cluster_ids: Sequence[str],
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapCI:
    """Compute clustered bootstrap 95% CI resampling entire document groups."""
    vals = np.asarray(values, dtype=np.float64)
    sums, counts = _cluster_means(vals, list(cluster_ids))
    n_clusters = len(sums)
    if n_clusters == 0:
        return BootstrapCI(mean=0.0, ci_low=0.0, ci_high=0.0, n_clusters=0, n_bootstrap=0)
    point = float(sums.sum() / counts.sum())
    if n_clusters == 1 or n_bootstrap <= 0:
        return BootstrapCI(mean=point, ci_low=point, ci_high=point, n_clusters=n_clusters, n_bootstrap=0)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(n_bootstrap, n_clusters))
    boot_means = sums[idx].sum(axis=1) / np.maximum(counts[idx].sum(axis=1), 1.0)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return BootstrapCI(mean=point, ci_low=lo, ci_high=hi, n_clusters=n_clusters, n_bootstrap=n_bootstrap)


def paired_clustered_bootstrap_diff(
    values_a: Sequence[float],
    values_b: Sequence[float],
    cluster_ids: Sequence[str],
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> PairedBootstrapDiff:
    """Paired clustered bootstrap for (method A - method B) on identical documents."""
    diffs = np.asarray(values_a, dtype=np.float64) - np.asarray(values_b, dtype=np.float64)
    sums, counts = _cluster_means(diffs, list(cluster_ids))
    n_clusters = len(sums)
    if n_clusters == 0:
        return PairedBootstrapDiff(0.0, 0.0, 0.0, 1.0, 0)
    point = float(sums.sum() / counts.sum())
    if n_clusters == 1 or n_bootstrap <= 0:
        return PairedBootstrapDiff(point, point, point, 1.0, n_clusters)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(n_bootstrap, n_clusters))
    boot_diffs = sums[idx].sum(axis=1) / np.maximum(counts[idx].sum(axis=1), 1.0)
    lo = float(np.quantile(boot_diffs, alpha / 2.0))
    hi = float(np.quantile(boot_diffs, 1.0 - alpha / 2.0))
    p_pos = float(np.mean(boot_diffs >= 0.0))
    p_neg = float(np.mean(boot_diffs <= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return PairedBootstrapDiff(mean_diff=point, ci_low=lo, ci_high=hi, p_value_two_sided=p_two, n_clusters=n_clusters)


def aggregate_across_seeds(seed_dicts: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Aggregate scalar metric dictionaries across multiple training seeds (mean/std)."""
    if not seed_dicts:
        return {}
    keys = sorted({k for d in seed_dicts for k in d.keys()})
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [float(d[k]) for d in seed_dicts if k in d and np.isfinite(d[k])]
        if vals:
            out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n_seeds": len(vals)}
    return out
