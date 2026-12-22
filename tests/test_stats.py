"""Tests for eval/stats.py."""

from __future__ import annotations

import numpy as np

from eval.stats import (
    aggregate_across_seeds,
    clustered_bootstrap_ci,
    paired_clustered_bootstrap_diff,
)


def test_clustered_bootstrap_ci_bounds() -> None:
    vals = [0.2, 0.25, 0.7, 0.75, 0.5, 0.55, 0.8, 0.82]
    cids = ["a", "a", "b", "b", "c", "c", "d", "d"]
    ci = clustered_bootstrap_ci(vals, cids, n_bootstrap=200, seed=42)
    assert ci.n_clusters == 4
    assert ci.ci_low <= ci.mean <= ci.ci_high


def test_paired_clustered_bootstrap_detects_clear_gain() -> None:
    a = [0.85, 0.82, 0.88, 0.84, 0.90, 0.87]
    b = [0.35, 0.30, 0.32, 0.38, 0.31, 0.34]
    cids = ["c1", "c2", "c3", "c4", "c5", "c6"]
    diff = paired_clustered_bootstrap_diff(a, b, cids, n_bootstrap=300, seed=1)
    assert diff.mean_diff > 0.45
    assert diff.ci_low > 0.40
    assert diff.p_value_two_sided < 0.05


def test_aggregate_across_seeds() -> None:
    agg = aggregate_across_seeds([{"f1": 0.4}, {"f1": 0.6}, {"f1": 0.5}])
    assert np.isclose(agg["f1"]["mean"], 0.5)
    assert agg["f1"]["n_seeds"] == 3
