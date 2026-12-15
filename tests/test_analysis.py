"""Unit tests for Milestone 9 statistical helpers and RQ1-RQ4 analysis routines."""

from __future__ import annotations

import numpy as np

from gnss_adsb.analyze.study_analysis import (
    bootstrap_mean_ci,
    classify_corridor,
    cliffs_delta,
    compare_two_groups,
)


def test_cliffs_delta_and_group_comparison() -> None:
    """Cliff's delta and Mann-Whitney U detect clear separation with valid bounds."""
    high = np.array([10.0, 12.0, 14.0, 15.0, 18.0])
    low = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    assert cliffs_delta(high, low) == 1.0
    assert cliffs_delta(low, high) == -1.0
    assert cliffs_delta(low, low) == 0.0

    comp = compare_two_groups(high, low, seed=42)
    assert comp["cliffs_delta"] == 1.0
    assert comp["p_value"] < 0.02
    assert comp["mean_ratio_a_over_b"] > 4.0


def test_bootstrap_mean_ci_brackets_sample_mean() -> None:
    """Bootstrap 95% CI brackets the empirical sample mean."""
    vals = np.array([0.02, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12])
    res = bootstrap_mean_ci(vals, n_resamples=500, seed=42)
    assert res["n"] == 7
    lo, hi = res["ci95"]
    assert lo <= res["mean"] <= hi


def test_classify_corridor_regions() -> None:
    """Major South Asian corridors classify deterministically by WGS84 coordinates."""
    assert classify_corridor(31.52, 74.40) == "punjab_border"  # Lahore
    assert classify_corridor(28.56, 77.10) == "delhi_hub"  # Delhi
    assert classify_corridor(24.91, 67.16) == "karachi_sindh"  # Karachi
    assert classify_corridor(34.55, 69.20) == "afg_w_balochistan"  # Kabul
