"""Unit tests for Milestone 8 unsupervised ML detectors and evaluation metrics."""

from __future__ import annotations

import numpy as np
import polars as pl

from gnss_adsb.detect.ml_detectors import (
    ALL_FEATURE_NAMES,
    bootstrap_binary_metrics,
    extract_event_features,
    fit_unsupervised_detectors,
    score_unsupervised_detectors,
)


def _make_synthetic_track(*, anomalous: bool, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n = 24
    t_rel = np.linspace(-10.0, 10.0, n)
    nic = np.full(n, 8.0)
    nac_p = np.full(n, 9.0)
    gs_kmh = rng.normal(820.0, 15.0, size=n)
    implied_kmh = gs_kmh + rng.normal(0.0, 12.0, size=n)
    step_km = np.abs(implied_kmh * (50.0 / 3600.0))
    dt_sec = np.full(n, 50.0)
    alt_res = rng.normal(0.0, 40.0, size=n)

    if anomalous:
        nic[8:16] = 0.0
        nac_p[8:16] = 0.0
        implied_kmh[10] = 5400.0
        step_km[10] = 75.0
        alt_res[9:15] = 4200.0

    return pl.DataFrame(
        {
            "track_role": ["target"] * n,
            "track_idx": [0] * n,
            "t_rel_min": t_rel,
            "nic": nic,
            "nac_p": nac_p,
            "gs_kmh": gs_kmh,
            "implied_kmh": implied_kmh,
            "step_dist_km": step_km,
            "dt_prev_sec": dt_sec,
            "alt_res_ft": alt_res,
        }
    )


def test_extract_event_features_separates_clean_and_anomalous() -> None:
    """Feature extraction produces finite vectors with no identifiers and clear separation."""
    f_clean, s_clean = extract_event_features(
        _make_synthetic_track(anomalous=False, seed=1), sequence_bins=16
    )
    f_anom, s_anom = extract_event_features(
        _make_synthetic_track(anomalous=True, seed=2), sequence_bins=16
    )

    assert set(f_clean.keys()) == set(ALL_FEATURE_NAMES)
    assert s_clean.shape == (16 * 6,)
    assert np.all(np.isfinite(s_clean)) and np.all(np.isfinite(s_anom))
    assert f_clean["frac_dual_low"] == 0.0
    assert f_anom["frac_dual_low"] > 0.2
    assert f_anom["max_implied_kmh"] > 4000.0
    assert f_anom["max_alt_res_ft"] > 3500.0


def test_unsupervised_detectors_rank_anomalies_above_clean() -> None:
    """IF, LOF, Sequence AE, and Ensemble score synthetic spoofing above clean tracks."""
    x_tab_tr, x_seq_tr = [], []
    for i in range(80):
        fd, sv = extract_event_features(_make_synthetic_track(anomalous=False, seed=100 + i))
        x_tab_tr.append([fd[k] for k in ALL_FEATURE_NAMES])
        x_seq_tr.append(sv)

    x_tab_ev, x_seq_ev = [], []
    y_ev = []
    for i in range(20):
        fd, sv = extract_event_features(_make_synthetic_track(anomalous=False, seed=500 + i))
        x_tab_ev.append([fd[k] for k in ALL_FEATURE_NAMES])
        x_seq_ev.append(sv)
        y_ev.append(0)
    for i in range(20):
        fd, sv = extract_event_features(_make_synthetic_track(anomalous=True, seed=900 + i))
        x_tab_ev.append([fd[k] for k in ALL_FEATURE_NAMES])
        x_seq_ev.append(sv)
        y_ev.append(1)

    tr_tab = np.asarray(x_tab_tr, dtype=np.float64)
    tr_seq = np.asarray(x_seq_tr, dtype=np.float64)
    ev_tab = np.asarray(x_tab_ev, dtype=np.float64)
    ev_seq = np.asarray(x_seq_ev, dtype=np.float64)
    y_arr = np.asarray(y_ev, dtype=int)

    models = fit_unsupervised_detectors(
        tr_tab,
        tr_seq,
        seed=42,
        if_n_estimators=50,
        lof_n_neighbors=15,
        ae_hidden_layers=(24, 8, 24),
        ae_max_iter=80,
    )
    scores = score_unsupervised_detectors(models, ev_tab, ev_seq, ref_tab=tr_tab, ref_seq=tr_seq)

    for name in ("ML_IF", "ML_LOF", "ML_SEQ_AE", "ML_ENSEMBLE"):
        s = scores[name]
        assert float(np.mean(s[y_arr == 1])) > float(np.mean(s[y_arr == 0])), (
            f"{name} failed to rank anomalies above clean tracks"
        )


def test_bootstrap_binary_metrics_bounds_and_exact_values() -> None:
    """Stratified bootstrap metrics compute exact confusion counts and valid 95% CIs."""
    y_true = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    y_pred = np.array([1, 1, 1, 1, 0, 1, 0, 0, 0, 0])
    y_score = np.array([0.9, 0.85, 0.8, 0.75, 0.4, 0.6, 0.3, 0.2, 0.1, 0.05])

    res = bootstrap_binary_metrics(y_true, y_pred, y_score=y_score, n_resamples=200, seed=42)
    assert res["tp"] == 4 and res["fp"] == 1 and res["fn"] == 1 and res["tn"] == 4
    assert res["precision"] == 0.8
    assert res["recall"] == 0.8
    assert res["f1"] == 0.8
    assert res["roc_auc"] is not None and res["roc_auc"] > 0.9
    lo, hi = res["f1_ci95"]
    assert 0.0 <= lo <= res["f1"] <= hi <= 1.0
