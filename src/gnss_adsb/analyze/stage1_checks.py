"""Stage 1 Revision Analysis Checks (Checks 1-7).

Computes strictly verified, identifier-free diagnostics for paper revision:
  1. Constant-footprint 60-month ADS-B Exchange trend (dual-low, NIC<5, NACp<8) + 95% CIs.
  2. Multi-detector candidate events normalized per 1,000 civil flight-hours by year (+ 95% CIs).
  3. Mid-2024 step-change vs. linear trend & interrupted time-series tests (Pettitt + BIC/AIC).
  4. Crisis window: raw dual-low pass counts, fixed pre-crisis cell weights, circular block
     permutation test (autocorrelation-robust), and exact geography of the 163 constant cells.
  5. Airports: yearly pass counts (2022-2026) + 2026 column, PEW small-sample Wilson CIs,
     50 km altitude split (<10k ft vs >=10k ft overflights), and LHE/ATQ 100 km overlap counts.
  6. Detectors: TP/FP/FN/TN counts, paired bootstrap tests (LOF vs NIC<5; SEQ_AE vs MULTI_DET_GE2),
     pre-crisis calibrated rules vs. ML + uncalibrated side-by-side, ablation delta CIs, and
     Cohen's kappa 95% bootstrap CIs.
  7. Exact row accounting (4,788 rows) and altitude-phase flight-hour accounting (1.9 FH).
"""

from __future__ import annotations

import math
import time
from datetime import UTC, datetime
from typing import Any

import h3
import numpy as np
import polars as pl
from scipy.stats import mannwhitneyu
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler

from gnss_adsb.analyze.study_analysis import (
    CRISIS_END,
    CRISIS_PRE_END,
    MAJOR_AIRPORTS,
    classify_corridor,
    cliffs_delta,
)
from gnss_adsb.clean.privacy import audit_processed_directory, write_safe_json
from gnss_adsb.config import StudyConfig, load_config
from gnss_adsb.detect.ml_detectors import (
    ALL_FEATURE_NAMES,
    ANY_INTERFERENCE_LABELS,
    FEATURE_GROUPS,
    SPOOFING_LABELS,
    build_rule_predictions,
    extract_event_features,
    fit_unsupervised_detectors,
    sample_clean_background_windows,
    score_unsupervised_detectors,
)
from gnss_adsb.detect.mlat_check import haversine_km


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _bootstrap_month_ratio_ci(
    num: np.ndarray,
    den: np.ndarray,
    *,
    scale: float = 100.0,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Bootstrap over sampled months for a weighted ratio sum(num)/sum(den) * scale."""
    n = num.size
    point = float(scale * np.sum(num) / max(1e-12, float(np.sum(den))))
    unweighted = float(scale * np.mean(num / np.maximum(den, 1e-12)))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    b_vals = scale * np.sum(num[idx], axis=1) / np.maximum(np.sum(den[idx], axis=1), 1e-12)
    lo, hi = np.percentile(b_vals, [2.5, 97.5])
    return {
        "n_months": int(n),
        "weighted_val": round(point, 4),
        "weighted_ci95": [round(float(lo), 4), round(float(hi), 4)],
        "unweighted_month_mean": round(unweighted, 4),
    }


def check1_constant_footprint_trend(
    jam_daily: pl.DataFrame,
    *,
    seed: int = 42,
) -> tuple[dict[str, Any], set[str], pl.DataFrame]:
    """Check 1: Constant-footprint 60-month ADS-B Exchange trend with month-bootstrap CIs."""
    adsbx = jam_daily.filter(
        (pl.col("source") == "adsbx_readsb_hist") & pl.col("meets_min_aircraft")
    ).with_columns(pl.col("date").str.slice(0, 4).alias("year"))

    years = ["2022", "2023", "2024", "2025", "2026"]
    # Count active months per cell per year
    cell_yr = adsbx.group_by(["h3_cell", "year"]).len().rename({"len": "mo_count"})
    # Pivot / check cells active >= min_mo in EVERY year
    rules_summary: dict[str, Any] = {}
    primary_cells: set[str] = set()
    primary_monthly: pl.DataFrame = pl.DataFrame()

    for min_mo_per_yr in (9, 10, 12):
        ok_per_yr = cell_yr.filter(pl.col("mo_count") >= min_mo_per_yr)
        cells_all_5 = (
            ok_per_yr.group_by("h3_cell")
            .agg(pl.col("year").n_unique().alias("n_yr"))
            .filter(pl.col("n_yr") == len(years))
        )
        cset = set(cells_all_5["h3_cell"].to_list())
        sub = adsbx.filter(pl.col("h3_cell").is_in(list(cset)))

        monthly = (
            sub.group_by(["date", "year"])
            .agg(
                pl.len().alias("active_cells"),
                pl.col("n_aircraft").sum().alias("passes"),
                pl.col("n_dual_low_aircraft").sum().alias("dual_passes"),
                pl.col("n_low_nic_aircraft").sum().alias("nic_passes"),
                pl.col("n_low_nacp_aircraft").sum().alias("nacp_passes"),
            )
            .with_columns(
                (100.0 * pl.col("dual_passes") / pl.col("passes")).alias("dual_pct"),
                (100.0 * pl.col("nic_passes") / pl.col("passes")).alias("nic_pct"),
                (100.0 * pl.col("nacp_passes") / pl.col("passes")).alias("nacp_pct"),
            )
            .sort("date")
        )

        # Corridor composition of constant-footprint cells
        corr_counts: dict[str, int] = {}
        for c in cset:
            corr = classify_corridor(*h3.cell_to_latlng(c))
            corr_counts[corr] = corr_counts.get(corr, 0) + 1

        by_year: dict[str, Any] = {}
        for i_y, yr in enumerate(years):
            my = monthly.filter(pl.col("year") == yr)
            p_arr = my["passes"].to_numpy().astype(np.float64)
            by_year[yr] = {
                "mean_active_cells": round(float(my["active_cells"].mean()), 1),
                "total_passes": int(my["passes"].sum()),
                "dual_low_pct": _bootstrap_month_ratio_ci(
                    my["dual_passes"].to_numpy().astype(np.float64),
                    p_arr,
                    seed=seed + i_y * 10,
                ),
                "nic_lt5_pct": _bootstrap_month_ratio_ci(
                    my["nic_passes"].to_numpy().astype(np.float64),
                    p_arr,
                    seed=seed + i_y * 10 + 1,
                ),
                "nacp_lt8_pct": _bootstrap_month_ratio_ci(
                    my["nacp_passes"].to_numpy().astype(np.float64),
                    p_arr,
                    seed=seed + i_y * 10 + 2,
                ),
            }

        ratio_dual_26_22 = round(
            by_year["2026"]["dual_low_pct"]["weighted_val"]
            / max(1e-9, by_year["2022"]["dual_low_pct"]["weighted_val"]),
            2,
        )
        ratio_nic_26_22 = round(
            by_year["2026"]["nic_lt5_pct"]["weighted_val"]
            / max(1e-9, by_year["2022"]["nic_lt5_pct"]["weighted_val"]),
            2,
        )
        ratio_nacp_26_22 = round(
            by_year["2026"]["nacp_lt8_pct"]["weighted_val"]
            / max(1e-9, by_year["2022"]["nacp_lt8_pct"]["weighted_val"]),
            2,
        )

        # Also compare with raw all-cells for reference
        key = f"ge_{min_mo_per_yr}_of_12_every_year"
        rules_summary[key] = {
            "rule_description": (
                f"H3-5 cells with >=10 civil adsb_icao aircraft/day in >= {min_mo_per_yr} of 12 "
                "sampled months in every year 2022-2026"
            ),
            "n_cells": len(cset),
            "corridor_counts": corr_counts,
            "by_year": by_year,
            "ratio_2026_over_2022": {
                "dual_low": ratio_dual_26_22,
                "nic_lt5": ratio_nic_26_22,
                "nacp_lt8": ratio_nacp_26_22,
            },
        }
        if min_mo_per_yr == 9:
            primary_cells = cset
            primary_monthly = monthly

    # Also compute raw all-cells with month-bootstrap CIs for direct side-by-side comparison
    raw_monthly = (
        adsbx.group_by(["date", "year"])
        .agg(
            pl.len().alias("active_cells"),
            pl.col("n_aircraft").sum().alias("passes"),
            pl.col("n_dual_low_aircraft").sum().alias("dual_passes"),
            pl.col("n_low_nic_aircraft").sum().alias("nic_passes"),
            pl.col("n_low_nacp_aircraft").sum().alias("nacp_passes"),
        )
        .sort("date")
    )
    raw_by_yr: dict[str, Any] = {}
    for i_y, yr in enumerate(years):
        my = raw_monthly.filter(pl.col("year") == yr)
        p_arr = my["passes"].to_numpy().astype(np.float64)
        raw_by_yr[yr] = {
            "mean_active_cells": round(float(my["active_cells"].mean()), 1),
            "dual_low_pct": _bootstrap_month_ratio_ci(
                my["dual_passes"].to_numpy().astype(np.float64), p_arr, seed=seed + 100 + i_y
            ),
            "nic_lt5_pct": _bootstrap_month_ratio_ci(
                my["nic_passes"].to_numpy().astype(np.float64), p_arr, seed=seed + 200 + i_y
            ),
            "nacp_lt8_pct": _bootstrap_month_ratio_ci(
                my["nacp_passes"].to_numpy().astype(np.float64), p_arr, seed=seed + 300 + i_y
            ),
        }

    return (
        {
            "primary_rule": "ge_9_of_12_every_year",
            "constant_footprint_rules": rules_summary,
            "raw_all_cells_by_year": raw_by_yr,
            "raw_ratio_2026_over_2022_dual_low": round(
                raw_by_yr["2026"]["dual_low_pct"]["weighted_val"]
                / max(1e-9, raw_by_yr["2022"]["dual_low_pct"]["weighted_val"]),
                2,
            ),
            "primary_monthly_series": [
                {
                    "date": r["date"],
                    "year": r["year"],
                    "active_cells": int(r["active_cells"]),
                    "passes": int(r["passes"]),
                    "dual_pct": round(float(r["dual_pct"]), 4),
                    "nic_pct": round(float(r["nic_pct"]), 4),
                    "nacp_pct": round(float(r["nacp_pct"]), 4),
                }
                for r in primary_monthly.iter_rows(named=True)
            ],
        },
        primary_cells,
        primary_monthly,
    )


def check2_events_per_1k_fh(
    cfg: StudyConfig,
    events: pl.DataFrame,
    const_cells: set[str],
    *,
    seed: int = 42,
) -> tuple[dict[str, Any], pl.DataFrame]:
    """Check 2: Multi-detector candidate events normalized per 1,000 civil flight-hours."""
    trig_root = cfg.paths.interim_dir / "spoofing_triggers"
    parts = sorted(trig_root.glob("date=*/adsbx_readsb_hist.parquet"))
    const_list = list(const_cells)

    fh_rows: list[dict[str, Any]] = []
    for p in parts:
        d_str = p.parent.name.split("=", 1)[1]
        df = pl.read_parquet(p, columns=["is_genuine_adsb", "h3_cell", "dt_prev_sec"]).filter(
            pl.col("is_genuine_adsb")
        )
        dt_h = df["dt_prev_sec"].fill_null(0.0).clip(0.0, 600.0) / 3600.0
        fh_all = float(dt_h.sum())
        df_c = df.filter(pl.col("h3_cell").is_in(const_list))
        fh_const = float((df_c["dt_prev_sec"].fill_null(0.0).clip(0.0, 600.0) / 3600.0).sum())
        fh_rows.append({"date": d_str, "year": d_str[:4], "fh_all": fh_all, "fh_const": fh_const})

    fh_df = pl.DataFrame(fh_rows)

    ev_adsbx = events.filter(
        (pl.col("source") == "adsbx_readsb_hist") & (pl.col("n_detectors_triggered") >= 2)
    )
    ev_all_day = ev_adsbx.group_by("date").len().rename({"len": "n_multi_all"})
    ev_const_day = (
        ev_adsbx.filter(pl.col("primary_h3_cell").is_in(const_list))
        .group_by("date")
        .len()
        .rename({"len": "n_multi_const"})
    )

    daily = (
        fh_df.join(ev_all_day, on="date", how="left")
        .join(ev_const_day, on="date", how="left")
        .with_columns(
            pl.col("n_multi_all").fill_null(0).cast(pl.Float64),
            pl.col("n_multi_const").fill_null(0).cast(pl.Float64),
        )
        .with_columns(
            (1000.0 * pl.col("n_multi_all") / pl.col("fh_all")).alias("rate_all_per_1k_fh"),
            (1000.0 * pl.col("n_multi_const") / pl.col("fh_const").clip(lower_bound=1e-6)).alias(
                "rate_const_per_1k_fh"
            ),
        )
        .sort("date")
    )

    by_year: dict[str, Any] = {}
    for i_y, yr in enumerate(["2022", "2023", "2024", "2025", "2026"]):
        sub = daily.filter(pl.col("year") == yr)
        by_year[yr] = {
            "total_multi_events_all": int(sub["n_multi_all"].sum()),
            "total_fh_all": round(float(sub["fh_all"].sum()), 1),
            "events_per_1k_fh_all": _bootstrap_month_ratio_ci(
                sub["n_multi_all"].to_numpy(),
                sub["fh_all"].to_numpy(),
                scale=1000.0,
                seed=seed + i_y * 7,
            ),
            "total_multi_events_const": int(sub["n_multi_const"].sum()),
            "total_fh_const": round(float(sub["fh_const"].sum()), 1),
            "events_per_1k_fh_const": _bootstrap_month_ratio_ci(
                sub["n_multi_const"].to_numpy(),
                sub["fh_const"].to_numpy(),
                scale=1000.0,
                seed=seed + 50 + i_y * 7,
            ),
        }

    r_all = round(
        by_year["2026"]["events_per_1k_fh_all"]["weighted_val"]
        / max(1e-9, by_year["2022"]["events_per_1k_fh_all"]["weighted_val"]),
        2,
    )
    r_const = round(
        by_year["2026"]["events_per_1k_fh_const"]["weighted_val"]
        / max(1e-9, by_year["2022"]["events_per_1k_fh_const"]["weighted_val"]),
        2,
    )
    return (
        {
            "by_year": by_year,
            "ratio_2026_over_2022_per_1k_fh_all": r_all,
            "ratio_2026_over_2022_per_1k_fh_const": r_const,
        },
        daily,
    )


def _pettitt_test(y: np.ndarray) -> dict[str, Any]:
    """Non-parametric Pettitt change-point test on a 1D time series."""
    n = y.size
    u = np.zeros(n - 1, dtype=np.float64)
    for t in range(1, n):
        # sum_{i=0..t-1} sum_{j=t..n-1} sgn(y[i] - y[j])
        diff = y[:t, None] - y[None, t:]
        u[t - 1] = float(np.sum(np.sign(diff)))
    abs_u = np.abs(u)
    k_idx = int(np.argmax(abs_u))  # change between k_idx and k_idx+1 -> split starts at k_idx+1
    k_stat = float(abs_u[k_idx])
    p_approx = float(min(1.0, 2.0 * math.exp((-6.0 * k_stat * k_stat) / (n**3 + n**2))))
    return {
        "split_start_index": k_idx + 1,
        "pettitt_K": round(k_stat, 1),
        "p_approx": float(f"{p_approx:.4e}"),
    }


def _fit_ols_info(x_mat: np.ndarray, y: np.ndarray) -> dict[str, float]:
    n, k = x_mat.shape
    beta, _, _, _ = np.linalg.lstsq(x_mat, y, rcond=None)
    yhat = x_mat @ beta
    rss = float(np.sum((y - yhat) ** 2))
    tss = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - rss / max(tss, 1e-12)
    sigma2 = max(rss / n, 1e-12)
    aic = float(n * math.log(sigma2) + 2 * k)
    bic = float(n * math.log(sigma2) + k * math.log(n))
    return {
        "r2": round(r2, 4),
        "rss": round(rss, 4),
        "aic": round(aic, 2),
        "bic": round(bic, 2),
        "beta": [round(float(b), 5) for b in beta],
    }


def check3_step_change_mid2024(
    primary_monthly: pl.DataFrame,
    daily_ev_fh: pl.DataFrame,
) -> dict[str, Any]:
    """Check 3: Test for a mid-2024 structural step change vs. linear trend."""
    merged = primary_monthly.join(
        daily_ev_fh.select(["date", "rate_all_per_1k_fh", "rate_const_per_1k_fh"]),
        on="date",
        how="inner",
    ).sort("date")
    dates = merged["date"].to_list()
    t = np.arange(len(dates), dtype=np.float64)

    out: dict[str, Any] = {}
    for sname, col in (
        ("const_footprint_dual_pct", "dual_pct"),
        ("const_footprint_nic_pct", "nic_pct"),
        ("const_footprint_nacp_pct", "nacp_pct"),
        ("multi_events_per_1k_fh_all", "rate_all_per_1k_fh"),
        ("multi_events_per_1k_fh_const", "rate_const_per_1k_fh"),
    ):
        y = merged[col].to_numpy().astype(np.float64)
        pet = _pettitt_test(y)
        pet_date = dates[pet["split_start_index"]]

        # Model 1: Linear trend y = b0 + b1*t
        m_lin = _fit_ols_info(np.column_stack([np.ones_like(t), t]), y)

        # Grid search best step-change date tau in [2023-01 .. 2025-12]
        best_step_bic = float("inf")
        best_tau_idx = 28  # 2024-05-01
        best_step_fit: dict[str, Any] = {}
        best_its_fit: dict[str, Any] = {}
        for tau in range(12, 48):
            step = (t >= tau).astype(np.float64)
            f_step = _fit_ols_info(np.column_stack([np.ones_like(t), step]), y)
            if f_step["bic"] < best_step_bic:
                best_step_bic = f_step["bic"]
                best_tau_idx = tau
                best_step_fit = f_step
                # Also fit interrupted time series at this tau: 1, t, step, (t - tau)+
                f_its = _fit_ols_info(
                    np.column_stack([np.ones_like(t), t, step, np.maximum(0.0, t - tau)]), y
                )
                best_its_fit = f_its

        # Explicit mid-2024 test (2024-05-01 vs <2024-05-01, matching Lo et al. May 2024 onset)
        idx_may24 = dates.index("2024-05-01")
        step_m24 = (t >= idx_may24).astype(np.float64)
        m_step_may24 = _fit_ols_info(np.column_stack([np.ones_like(t), step_m24]), y)
        m_its_may24 = _fit_ols_info(
            np.column_stack([np.ones_like(t), t, step_m24, np.maximum(0.0, t - idx_may24)]), y
        )
        # Also test slope BEFORE and AFTER 2024-05-01 separately!
        pre_y, post_y = y[:idx_may24], y[idx_may24:]
        u_res = mannwhitneyu(post_y, pre_y, alternative="two-sided")
        t_pre = np.arange(pre_y.size, dtype=np.float64)
        t_post = np.arange(post_y.size, dtype=np.float64)
        slope_pre = float(np.polyfit(t_pre, pre_y, 1)[0]) * 12.0  # per year
        slope_post = float(np.polyfit(t_post, post_y, 1)[0]) * 12.0  # per year

        out[sname] = {
            "pettitt": {**pet, "change_date": pet_date},
            "linear_model": m_lin,
            "best_step_date": dates[best_tau_idx],
            "best_step_model": best_step_fit,
            "best_its_model": best_its_fit,
            "may2024_step_model": m_step_may24,
            "may2024_its_model": m_its_may24,
            "pre_may2024_mean": round(float(np.mean(pre_y)), 4),
            "post_may2024_mean": round(float(np.mean(post_y)), 4),
            "post_over_pre_ratio": round(float(np.mean(post_y) / max(1e-9, np.mean(pre_y))), 2),
            "may2024_mw_p": float(f"{float(u_res.pvalue):.4e}"),
            "may2024_cliffs_delta": round(cliffs_delta(post_y, pre_y), 4),
            "annualized_slope_pre_may2024": round(slope_pre, 4),
            "annualized_slope_post_may2024": round(slope_post, 4),
        }
    return out


def _circular_block_permutation_test(
    series: np.ndarray,
    group_a_mask: np.ndarray,
    group_b_mask: np.ndarray,
    *,
    block_len: int = 3,
    n_perm: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Moving-block permutation test preserving local daily autocorrelation."""
    obs_diff = float(np.mean(series[group_a_mask]) - np.mean(series[group_b_mask]))
    n = series.size
    rng = np.random.default_rng(seed)

    # Circularly pad series to sample contiguous blocks of length block_len
    n_blocks = math.ceil(n / block_len)
    padded = np.concatenate([series, series[:block_len]])
    # Pre-extract all n possible contiguous circular blocks
    blocks = np.array([padded[i : i + block_len] for i in range(n)])

    exceed = 0
    for _ in range(n_perm):
        chosen = rng.integers(0, n, size=n_blocks)
        perm_series = blocks[chosen].reshape(-1)[:n]
        diff = float(np.mean(perm_series[group_a_mask]) - np.mean(perm_series[group_b_mask]))
        if abs(diff) >= abs(obs_diff):
            exceed += 1
    p_val = (exceed + 1) / (n_perm + 1)
    return {
        "block_len_days": block_len,
        "n_perm": n_perm,
        "obs_diff": round(obs_diff, 6),
        "p_two_sided": round(float(p_val), 5),
    }


def check4_crisis_window(
    jam_daily: pl.DataFrame,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Check 4: Crisis dual-low counts, fixed pre-crisis weights, block permutation, geography."""
    lol = jam_daily.filter((pl.col("source") == "adsblol_trace") & pl.col("meets_min_aircraft"))
    pre_counts = (
        lol.filter(pl.col("date") <= CRISIS_PRE_END)
        .group_by("h3_cell")
        .agg(
            pl.len().alias("n_pre_days"),
            pl.col("n_aircraft").mean().alias("pre_mean_ac"),
        )
        .filter(pl.col("n_pre_days") >= 15)
    )
    const_cells = pre_counts["h3_cell"].to_list()
    weights_map = {
        str(r["h3_cell"]): float(r["pre_mean_ac"]) for r in pre_counts.iter_rows(named=True)
    }

    # Geography of the 163 constant-footprint cells
    corr_counts: dict[str, int] = {}
    lats, lons, d_del, d_lhe = [], [], [], []
    for c in const_cells:
        lat, lon = h3.cell_to_latlng(c)
        lats.append(lat)
        lons.append(lon)
        corr = classify_corridor(lat, lon)
        corr_counts[corr] = corr_counts.get(corr, 0) + 1
        d_del.append(float(haversine_km(lat, lon, 28.5562, 77.1000)))
        d_lhe.append(float(haversine_km(lat, lon, 31.5216, 74.4036)))

    geo_summary = {
        "n_cells": len(const_cells),
        "corridor_counts": corr_counts,
        "lat_range": [round(min(lats), 2), round(max(lats), 2)],
        "lon_range": [round(min(lons), 2), round(max(lons), 2)],
        "cells_within_250km_delhi": int(sum(d <= 250.0 for d in d_del)),
        "cells_within_250km_lahore": int(sum(d <= 250.0 for d in d_lhe)),
        "cells_west_of_66E_oman_edge": int(sum(x < 66.0 for x in lons)),
    }

    lol_c = lol.filter(pl.col("h3_cell").is_in(const_cells))
    w_df = pl.DataFrame(
        {"h3_cell": list(weights_map.keys()), "pre_weight": list(weights_map.values())}
    )
    lol_cw = lol_c.join(w_df, on="h3_cell", how="left")

    daily = (
        lol_cw.group_by("date")
        .agg(
            pl.len().alias("active_cells"),
            pl.col("n_aircraft").sum().alias("passes"),
            pl.col("n_dual_low_aircraft").sum().alias("dual_passes"),
            pl.col("n_low_nic_aircraft").sum().alias("nic_passes"),
            (
                (pl.col("dual_low_aircraft_share") * pl.col("pre_weight")).sum()
                / pl.col("pre_weight").sum()
            ).alias("fixed_weight_dual_share"),
            pl.col("dual_low_aircraft_share").mean().alias("unweighted_dual_share"),
        )
        .with_columns(
            (pl.col("dual_passes") / pl.col("passes")).alias("dynamic_weight_dual_share"),
            pl.when(pl.col("date") <= CRISIS_PRE_END)
            .then(pl.lit("pre_crisis"))
            .when((pl.col("date") >= "2025-05-06") & (pl.col("date") <= "2025-05-11"))
            .then(pl.lit("acute_may06_11"))
            .when(pl.col("date") <= CRISIS_END)
            .then(pl.lit("other_crisis"))
            .otherwise(pl.lit("post_crisis"))
            .alias("subphase"),
        )
        .sort("date")
    )

    # Lag-1 autocorrelation of daily series
    def _lag1(arr: np.ndarray) -> float:
        if arr.size < 3:
            return 0.0
        return round(float(np.corrcoef(arr[:-1], arr[1:])[0, 1]), 4)

    dates_arr = np.array(daily["date"].to_list())
    dyn_arr = daily["dynamic_weight_dual_share"].to_numpy()
    fix_arr = daily["fixed_weight_dual_share"].to_numpy()
    cnt_arr = daily["dual_passes"].to_numpy().astype(np.float64)
    pas_arr = daily["passes"].to_numpy().astype(np.float64)

    m_pre = dates_arr <= CRISIS_PRE_END
    m_acute = (dates_arr >= "2025-05-06") & (dates_arr <= "2025-05-11")
    m_crisis = (dates_arr >= "2025-04-22") & (dates_arr <= CRISIS_END)
    m_post = dates_arr > CRISIS_END

    def _phase_stats(mask: np.ndarray) -> dict[str, Any]:
        return {
            "n_days": int(np.sum(mask)),
            "mean_total_passes_per_day": round(float(np.mean(pas_arr[mask])), 1),
            "mean_dual_passes_per_day": round(float(np.mean(cnt_arr[mask])), 2),
            "median_dual_passes_per_day": round(float(np.median(cnt_arr[mask])), 1),
            "total_dual_passes": int(np.sum(cnt_arr[mask])),
            "mean_dynamic_dual_pct": round(100.0 * float(np.mean(dyn_arr[mask])), 3),
            "mean_fixed_weight_dual_pct": round(100.0 * float(np.mean(fix_arr[mask])), 3),
        }

    # Block permutation tests (L=3 and L=6 days) on pre+crisis+post series
    tests: dict[str, Any] = {}
    for metric_name, arr in (
        ("dynamic_dual_share", dyn_arr),
        ("fixed_weight_dual_share", fix_arr),
        ("dual_low_pass_count", cnt_arr),
        ("total_civil_passes", pas_arr),
    ):
        mw_p = float(mannwhitneyu(arr[m_acute], arr[m_pre], alternative="two-sided").pvalue)
        tests[f"acute_may06_11_vs_pre_{metric_name}"] = {
            "acute_mean": round(float(np.mean(arr[m_acute])), 5),
            "pre_mean": round(float(np.mean(arr[m_pre])), 5),
            "ratio_acute_over_pre": round(
                float(np.mean(arr[m_acute]) / max(1e-9, float(np.mean(arr[m_pre])))), 3
            ),
            "mw_p": float(f"{mw_p:.4e}"),
            "cliffs_delta": round(cliffs_delta(arr[m_acute], arr[m_pre]), 4),
            "block_perm_L3": _circular_block_permutation_test(
                arr, m_acute, m_pre, block_len=3, n_perm=10000, seed=seed
            ),
            "block_perm_L6": _circular_block_permutation_test(
                arr, m_acute, m_pre, block_len=6, n_perm=10000, seed=seed + 1
            ),
        }

    return {
        "constant_cells_geography": geo_summary,
        "lag1_autocorrelation": {
            "dynamic_dual_share": _lag1(dyn_arr),
            "fixed_weight_dual_share": _lag1(fix_arr),
            "dual_low_pass_count": _lag1(cnt_arr),
            "total_civil_passes": _lag1(pas_arr),
        },
        "phase_summaries": {
            "pre_crisis_apr01_21": _phase_stats(m_pre),
            "acute_may06_11": _phase_stats(m_acute),
            "full_crisis_apr22_may19": _phase_stats(m_crisis),
            "post_crisis_may20_27": _phase_stats(m_post),
        },
        "acute_vs_pre_tests": tests,
    }


def check5_airports_detailed(cfg: StudyConfig) -> dict[str, Any]:
    """Check 5: Yearly n & 2026 column, PEW CIs, 50km altitude split, LHE/ATQ overlap."""
    trig_root = cfg.paths.interim_dir / "spoofing_triggers"
    parts = sorted(trig_root.glob("date=*/adsbx_readsb_hist.parquet"))
    years = ["2022", "2023", "2024", "2025", "2026"]

    ap_map = {ap["iata"]: ap for ap in MAJOR_AIRPORTS}
    stats: dict[str, Any] = {}
    for ap in MAJOR_AIRPORTS:
        iata = ap["iata"]
        stats[iata] = {
            "iata": iata,
            "name": ap["name"],
            "country": ap["country"],
            "by_year_100km": {yr: {"n": 0, "dual": 0, "multi_spoof": 0} for yr in years},
            "alt_split_50km": {
                "low_lt10k": {"n": 0, "dual": 0, "multi_spoof": 0},
                "overflight_ge10k": {"n": 0, "dual": 0, "multi_spoof": 0},
                "cruise_ge25k": {"n": 0, "dual": 0, "multi_spoof": 0},
                "alt_null": {"n": 0, "dual": 0},
            },
        }

    # Exact LHE <-> ATQ pass overlap tracking
    lhe_atq_100 = {"lhe_only": 0, "atq_only": 0, "both": 0}
    lhe_atq_50 = {"lhe_only": 0, "atq_only": 0, "both": 0}

    for p in parts:
        yr = p.parent.name.split("=", 1)[1][:4]
        df = pl.read_parquet(
            p,
            columns=[
                "aircraft_key",
                "lat",
                "lon",
                "alt_baro",
                "nic",
                "nac_p",
                "is_genuine_adsb",
                "d1_kinematic",
                "d2_convergence",
                "d3_altitude",
                "d4_mlat",
                "d5_integrity_seq",
            ],
        ).filter(pl.col("is_genuine_adsb"))
        if df.height == 0:
            continue

        df = df.with_columns(
            ((pl.col("nic") < cfg.jamming.nic_threshold) & (pl.col("nac_p") < 8))
            .fill_null(False)
            .alias("_dl"),
            (
                pl.col("d1_kinematic").cast(pl.Int8)
                + pl.col("d2_convergence").cast(pl.Int8)
                + pl.col("d3_altitude").cast(pl.Int8)
                + pl.col("d4_mlat").cast(pl.Int8)
                + pl.col("d5_integrity_seq").cast(pl.Int8)
                >= 2
            ).alias("_ms"),
        )
        lat_np = df["lat"].to_numpy()
        lon_np = df["lon"].to_numpy()

        day_sets_100: dict[str, set[str]] = {}
        day_sets_50: dict[str, set[str]] = {}

        for ap in MAJOR_AIRPORTS:
            iata = ap["iata"]
            ap_lat, ap_lon = ap["lat"], ap["lon"]
            box = (np.abs(lat_np - ap_lat) <= 1.05) & (np.abs(lon_np - ap_lon) <= 1.25)
            if not np.any(box):
                day_sets_100[iata] = set()
                day_sets_50[iata] = set()
                continue
            sub = df.filter(pl.Series(box))
            d_km = haversine_km(
                sub["lat"].to_numpy(),
                sub["lon"].to_numpy(),
                np.full(sub.height, ap_lat),
                np.full(sub.height, ap_lon),
            )
            sub = sub.with_columns(pl.Series("_dkm", d_km))

            # 100 km yearly
            in100 = sub.filter(pl.col("_dkm") <= 100.0)
            if in100.height > 0:
                per_ac100 = in100.group_by("aircraft_key").agg(
                    pl.col("_dl").any().alias("dl"),
                    pl.col("_ms").any().alias("ms"),
                )
                yrec = stats[iata]["by_year_100km"][yr]
                yrec["n"] += int(per_ac100.height)
                yrec["dual"] += int(per_ac100["dl"].sum())
                yrec["multi_spoof"] += int(per_ac100["ms"].sum())
                day_sets_100[iata] = set(per_ac100["aircraft_key"].to_list())
            else:
                day_sets_100[iata] = set()

            # 50 km altitude split (classify each aircraft pass by its min baro alt inside 50 km)
            in50 = sub.filter(pl.col("_dkm") <= 50.0)
            if in50.height > 0:
                per_ac50 = in50.group_by("aircraft_key").agg(
                    pl.col("alt_baro").min().alias("min_alt"),
                    pl.col("_dl").any().alias("dl"),
                    pl.col("_ms").any().alias("ms"),
                )
                day_sets_50[iata] = set(per_ac50["aircraft_key"].to_list())
                alt_s = stats[iata]["alt_split_50km"]

                low = per_ac50.filter(pl.col("min_alt").is_not_null() & (pl.col("min_alt") < 10000))
                alt_s["low_lt10k"]["n"] += int(low.height)
                alt_s["low_lt10k"]["dual"] += int(low["dl"].sum())
                alt_s["low_lt10k"]["multi_spoof"] += int(low["ms"].sum())

                ovf = per_ac50.filter(
                    pl.col("min_alt").is_not_null() & (pl.col("min_alt") >= 10000)
                )
                alt_s["overflight_ge10k"]["n"] += int(ovf.height)
                alt_s["overflight_ge10k"]["dual"] += int(ovf["dl"].sum())
                alt_s["overflight_ge10k"]["multi_spoof"] += int(ovf["ms"].sum())

                crz = per_ac50.filter(
                    pl.col("min_alt").is_not_null() & (pl.col("min_alt") >= 25000)
                )
                alt_s["cruise_ge25k"]["n"] += int(crz.height)
                alt_s["cruise_ge25k"]["dual"] += int(crz["dl"].sum())
                alt_s["cruise_ge25k"]["multi_spoof"] += int(crz["ms"].sum())

                nul = per_ac50.filter(pl.col("min_alt").is_null())
                alt_s["alt_null"]["n"] += int(nul.height)
                alt_s["alt_null"]["dual"] += int(nul["dl"].sum())
            else:
                day_sets_50[iata] = set()

        # Track LHE/ATQ double-counting
        s_lhe100, s_atq100 = day_sets_100["LHE"], day_sets_100["ATQ"]
        both100 = s_lhe100 & s_atq100
        lhe_atq_100["both"] += len(both100)
        lhe_atq_100["lhe_only"] += len(s_lhe100 - both100)
        lhe_atq_100["atq_only"] += len(s_atq100 - both100)

        s_lhe50, s_atq50 = day_sets_50["LHE"], day_sets_50["ATQ"]
        both50 = s_lhe50 & s_atq50
        lhe_atq_50["both"] += len(both50)
        lhe_atq_50["lhe_only"] += len(s_lhe50 - both50)
        lhe_atq_50["atq_only"] += len(s_atq50 - both50)

    # Finalize percentages and Wilson CIs
    for rec in stats.values():
        for yr in years:
            y = rec["by_year_100km"][yr]
            n = y["n"]
            k = y["dual"]
            lo, hi = _wilson_ci(k, n)
            y["dual_pct"] = round(100.0 * k / max(1, n), 2)
            y["dual_ci95_pct"] = [round(100.0 * lo, 2), round(100.0 * hi, 2)]
        for b in rec["alt_split_50km"].values():
            n = b["n"]
            k = b["dual"]
            b["dual_pct"] = round(100.0 * k / max(1, n), 2)

    # Geometric distance & circle overlap between LHE and ATQ
    dist_lhe_atq = float(
        haversine_km(
            ap_map["LHE"]["lat"],
            ap_map["LHE"]["lon"],
            ap_map["ATQ"]["lat"],
            ap_map["ATQ"]["lon"],
        )
    )

    def _circle_overlap_pct(d: float, r: float) -> float:
        if d >= 2 * r:
            return 0.0
        area = 2.0 * r * r * math.acos(d / (2.0 * r)) - 0.5 * d * math.sqrt(
            max(0.0, 4.0 * r * r - d * d)
        )
        return round(100.0 * area / (math.pi * r * r), 1)

    tot_lhe100 = lhe_atq_100["both"] + lhe_atq_100["lhe_only"]
    tot_atq100 = lhe_atq_100["both"] + lhe_atq_100["atq_only"]
    tot_lhe50 = lhe_atq_50["both"] + lhe_atq_50["lhe_only"]
    tot_atq50 = lhe_atq_50["both"] + lhe_atq_50["atq_only"]

    return {
        "airports": stats,
        "lhe_atq_overlap": {
            "great_circle_distance_km": round(dist_lhe_atq, 1),
            "geometric_area_overlap_100km_pct": _circle_overlap_pct(dist_lhe_atq, 100.0),
            "geometric_area_overlap_50km_pct": _circle_overlap_pct(dist_lhe_atq, 50.0),
            "passes_100km_counts": lhe_atq_100,
            "pct_of_lhe_100km_also_in_atq": round(
                100.0 * lhe_atq_100["both"] / max(1, tot_lhe100), 1
            ),
            "pct_of_atq_100km_also_in_lhe": round(
                100.0 * lhe_atq_100["both"] / max(1, tot_atq100), 1
            ),
            "passes_50km_counts": lhe_atq_50,
            "pct_of_lhe_50km_also_in_atq": round(100.0 * lhe_atq_50["both"] / max(1, tot_lhe50), 1),
            "pct_of_atq_50km_also_in_lhe": round(100.0 * lhe_atq_50["both"] / max(1, tot_atq50), 1),
        },
    }


def _paired_bootstrap_f1_diff(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    score_a: np.ndarray | None = None,
    score_b: np.ndarray | None = None,
    n_resamples: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired stratified bootstrap comparing model A minus model B on exact same resamples."""
    f1_a = float(f1_score(y_true, pred_a, zero_division=0))
    f1_b = float(f1_score(y_true, pred_b, zero_division=0))
    obs_df1 = f1_a - f1_b

    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    s_pos = rng.choice(pos_idx, size=(n_resamples, pos_idx.size), replace=True)
    s_neg = rng.choice(neg_idx, size=(n_resamples, neg_idx.size), replace=True)
    idx_mat = np.concatenate([s_pos, s_neg], axis=1)

    yt = y_true[idx_mat]
    pa = pred_a[idx_mat]
    pb = pred_b[idx_mat]

    def _batch_f1(y_m: np.ndarray, p_m: np.ndarray) -> np.ndarray:
        tp = np.sum((y_m == 1) & (p_m == 1), axis=1).astype(np.float64)
        fp = np.sum((y_m == 0) & (p_m == 1), axis=1).astype(np.float64)
        fn = np.sum((y_m == 1) & (p_m == 0), axis=1).astype(np.float64)
        denom = 2.0 * tp + fp + fn
        return np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0)

    df1_boot = _batch_f1(yt, pa) - _batch_f1(yt, pb)
    lo, hi = np.percentile(df1_boot, [2.5, 97.5])
    # Two-sided paired bootstrap p-value (proportion crossing zero * 2)
    p_pos = float(np.mean(df1_boot <= 0.0))
    p_neg = float(np.mean(df1_boot >= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))

    out: dict[str, Any] = {
        "f1_a": round(f1_a, 4),
        "f1_b": round(f1_b, 4),
        "delta_f1_a_minus_b": round(obs_df1, 4),
        "delta_f1_ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_two_sided_f1": round(p_two, 4),
    }

    if score_a is not None and score_b is not None:
        pr_a = float(average_precision_score(y_true, score_a))
        pr_b = float(average_precision_score(y_true, score_b))
        roc_a = float(roc_auc_score(y_true, score_a))
        roc_b = float(roc_auc_score(y_true, score_b))
        dpr_list, droc_list = [], []
        # 2000 resamples for exact sklearn AUC difference
        for row_idx in idx_mat[:2000]:
            yb = y_true[row_idx]
            dpr_list.append(
                float(average_precision_score(yb, score_a[row_idx]))
                - float(average_precision_score(yb, score_b[row_idx]))
            )
            droc_list.append(
                float(roc_auc_score(yb, score_a[row_idx]))
                - float(roc_auc_score(yb, score_b[row_idx]))
            )
        lo_pr, hi_pr = np.percentile(dpr_list, [2.5, 97.5])
        lo_rc, hi_rc = np.percentile(droc_list, [2.5, 97.5])
        out["delta_pr_auc"] = round(pr_a - pr_b, 4)
        out["delta_pr_auc_ci95"] = [round(float(lo_pr), 4), round(float(hi_pr), 4)]
        out["delta_roc_auc"] = round(roc_a - roc_b, 4)
        out["delta_roc_auc_ci95"] = [round(float(lo_rc), 4), round(float(hi_rc), 4)]
    return out


def check6_detectors_and_kappa(cfg: StudyConfig) -> dict[str, Any]:
    """Check 6: TP/FP/FN, paired bootstrap tests, calibrated rules, ablation CIs, kappa CIs."""
    seed = cfg.reproducibility.random_seed
    manifest = pl.read_csv(cfg.paths.gold_dir / "sample_manifest.csv")
    labels = pl.read_csv(cfg.paths.gold_dir / "labels_round1.csv")
    joined = manifest.join(labels, on="sample_id", how="inner").sort("sample_id")
    cache_dir = cfg.paths.interim_dir / "gold_viz_cache"

    feat_dicts: list[dict[str, float]] = []
    seq_list: list[np.ndarray] = []
    excl: set[tuple[str, str]] = set()
    for r in joined.iter_rows(named=True):
        excl.add((str(r["date"]), str(r["primary_h3_cell"])))
        df_c = pl.read_parquet(cache_dir / f"{r['sample_id']}.parquet")
        fd, sv = extract_event_features(
            df_c,
            nic_threshold=cfg.jamming.nic_threshold,
            max_implied_speed_kmh=cfg.spoofing.max_implied_speed_kmh,
            sequence_bins=cfg.ml.sequence_bins,
        )
        feat_dicts.append(fd)
        seq_list.append(sv)

    x_tab_all = np.asarray(
        [[f[k] for k in ALL_FEATURE_NAMES] for f in feat_dicts], dtype=np.float64
    )
    x_seq_all = np.asarray(seq_list, dtype=np.float64)
    rule_preds_all = build_rule_predictions(joined, feat_dicts)

    split_str = cfg.ml.temporal_split_date.isoformat()
    x_tab_tr, x_seq_tr, _ = sample_clean_background_windows(
        cfg,
        split_date=split_str,
        n_windows=cfg.ml.background_train_windows,
        exclude_dates_cells=excl,
    )
    models = fit_unsupervised_detectors(
        x_tab_tr,
        x_seq_tr,
        seed=seed,
        if_n_estimators=cfg.ml.if_n_estimators,
        lof_n_neighbors=cfg.ml.lof_n_neighbors,
        ae_hidden_layers=tuple(cfg.ml.ae_hidden_layers),
        ae_max_iter=cfg.ml.ae_max_iter,
    )
    tr_scores = score_unsupervised_detectors(
        models, x_tab_tr, x_seq_tr, ref_tab=x_tab_tr, ref_seq=x_seq_tr
    )
    all_scores = score_unsupervised_detectors(
        models, x_tab_all, x_seq_all, ref_tab=x_tab_tr, ref_seq=x_seq_tr
    )

    lbl_arr = np.array(joined["label"].to_list())
    date_arr = np.array(joined["date"].to_list())
    dec = lbl_arr != "uncertain"
    lbl_d = lbl_arr[dec]
    date_d = date_arr[dec]
    y_any = np.isin(lbl_d, list(ANY_INTERFERENCE_LABELS)).astype(int)
    y_spf = np.isin(lbl_d, list(SPOOFING_LABELS)).astype(int)
    is_val = date_d < split_str
    is_test = date_d >= split_str

    r_dec = {k: v[dec] for k, v in rule_preds_all.items()}
    m_dec = {k: v[dec] for k, v in all_scores.items()}
    f_dec = [feat_dicts[i] for i in range(len(feat_dicts)) if dec[i]]

    def _best_thr(yt: np.ndarray, ys: np.ndarray) -> float:
        uniq = np.unique(ys[np.isfinite(ys)])
        best_t, best_f = float(uniq[0]), -1.0
        for thr in uniq:
            f = float(f1_score(yt, (ys >= thr).astype(int), zero_division=0))
            if f > best_f:
                best_f, best_t = f, float(thr)
        return best_t

    # 1. Calibrate interpretable rule families on the EXACT same pre-crisis val split (< 2025-04-22)
    # Candidate rule score for Task A (integrity + detector count) and Task B (spoofing rules)
    n_core_det = r_dec["R_D1_kinematic"] + r_dec["R_D3_altitude"] + r_dec["R_D5_integrity_seq"]
    n_all_det = n_core_det + r_dec["R_D2_convergence"] + r_dec["R_D4_mlat"]
    frac_nic_lt5 = np.array([f["frac_nic_lt5"] for f in f_dec])
    min_nic = np.array([f["min_nic"] for f in f_dec])
    max_imp = np.array([f["max_implied_kmh"] for f in f_dec])
    max_alt = np.array([f["max_alt_res_ft"] for f in f_dec])

    # Discrete rule grid calibrated on val (< 2025-04-22) for Task A & Task B
    rule_candidates_any = {
        "nic_lt5": (min_nic < 5).astype(int),
        "nic_lt6": (min_nic < 6).astype(int),
        "nic_lt7": (min_nic < 7).astype(int),
        "dual_int": r_dec["R_DUAL_INT"],
        "nic_lt5_or_multi": ((min_nic < 5) | (n_all_det >= 2)).astype(int),
        "nic_lt5_or_core": ((min_nic < 5) | (n_core_det >= 1)).astype(int),
        "frac_nic_ge10pct": (frac_nic_lt5 >= 0.10).astype(int),
    }
    best_r_any_name = max(
        rule_candidates_any,
        key=lambda k: float(
            f1_score(y_any[is_val], rule_candidates_any[k][is_val], zero_division=0)
        ),
    )
    best_r_any_pred = rule_candidates_any[best_r_any_name]

    rule_candidates_spf = {
        "multi_all_ge2": (n_all_det >= 2).astype(int),
        "multi_core_ge2": (n_core_det >= 2).astype(int),
        "d1_and_dual": ((r_dec["R_D1_kinematic"] == 1) & (r_dec["R_DUAL_INT"] == 1)).astype(int),
        "core_ge1_and_dual": ((n_core_det >= 1) & (r_dec["R_DUAL_INT"] == 1)).astype(int),
        "imp_gt1500_or_alt_gt2500": ((max_imp > 1500.0) | (max_alt > 2500.0)).astype(int),
        "imp_gt2000_and_nic_lt5": ((max_imp > 2000.0) & (min_nic < 5)).astype(int),
        "imp_gt1200_and_alt_gt2500": ((max_imp > 1200.0) & (max_alt > 2500.0)).astype(int),
    }
    best_r_spf_name = max(
        rule_candidates_spf,
        key=lambda k: float(
            f1_score(y_spf[is_val], rule_candidates_spf[k][is_val], zero_division=0)
        ),
    )
    best_r_spf_pred = rule_candidates_spf[best_r_spf_name]

    def _conf(yt: np.ndarray, yp: np.ndarray) -> dict[str, Any]:
        tp = int(np.sum((yt == 1) & (yp == 1)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        tn = int(np.sum((yt == 0) & (yp == 0)))
        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
            "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
            "f1": round(float(f1_score(yt, yp, zero_division=0)), 4),
        }

    # Build confusion tables for uncalibrated (q95) AND pre-crisis calibrated on held-out test
    ml_q95_preds = {
        k: (m_dec[k] >= float(np.quantile(tr_scores[k], cfg.ml.unsupervised_quantile))).astype(int)
        for k in ("ML_IF", "ML_LOF", "ML_SEQ_AE", "ML_ENSEMBLE")
    }
    ml_cal_any = {
        k: (m_dec[k] >= _best_thr(y_any[is_val], m_dec[k][is_val])).astype(int)
        for k in ("ML_IF", "ML_LOF", "ML_SEQ_AE", "ML_ENSEMBLE")
    }
    ml_cal_spf = {
        k: (m_dec[k] >= _best_thr(y_spf[is_val], m_dec[k][is_val])).astype(int)
        for k in ("ML_IF", "ML_LOF", "ML_SEQ_AE", "ML_ENSEMBLE")
    }

    # Paired bootstrap tests requested in Check 6
    paired_tests = {
        "task_any_test_ML_LOF_cal_vs_R_NIC_LT5": _paired_bootstrap_f1_diff(
            y_any[is_test],
            ml_cal_any["ML_LOF"][is_test],
            r_dec["R_NIC_LT5"][is_test],
            score_a=m_dec["ML_LOF"][is_test],
            score_b=r_dec["R_NIC_LT5"][is_test].astype(float),
            seed=seed,
        ),
        "task_any_test_ML_LOF_q95_vs_R_NIC_LT5": _paired_bootstrap_f1_diff(
            y_any[is_test],
            ml_q95_preds["ML_LOF"][is_test],
            r_dec["R_NIC_LT5"][is_test],
            seed=seed + 1,
        ),
        "task_any_full_ML_LOF_q95_vs_R_NIC_LT5": _paired_bootstrap_f1_diff(
            y_any,
            ml_q95_preds["ML_LOF"],
            r_dec["R_NIC_LT5"],
            seed=seed + 2,
        ),
        "task_spoof_test_ML_SEQ_AE_cal_vs_R_MULTI_DET_GE2": _paired_bootstrap_f1_diff(
            y_spf[is_test],
            ml_cal_spf["ML_SEQ_AE"][is_test],
            r_dec["R_MULTI_DET_GE2"][is_test],
            score_a=m_dec["ML_SEQ_AE"][is_test],
            score_b=r_dec["R_MULTI_DET_GE2"][is_test].astype(float),
            seed=seed + 3,
        ),
        "task_spoof_test_ML_SEQ_AE_cal_vs_best_cal_rule": _paired_bootstrap_f1_diff(
            y_spf[is_test],
            ml_cal_spf["ML_SEQ_AE"][is_test],
            best_r_spf_pred[is_test],
            seed=seed + 4,
        ),
        "task_spoof_test_ML_SEQ_AE_q95_vs_R_MULTI_DET_GE2": _paired_bootstrap_f1_diff(
            y_spf[is_test],
            ml_q95_preds["ML_SEQ_AE"][is_test],
            r_dec["R_MULTI_DET_GE2"][is_test],
            seed=seed + 5,
        ),
        "task_spoof_full_ML_SEQ_AE_q95_vs_R_MULTI_DET_GE2": _paired_bootstrap_f1_diff(
            y_spf,
            ml_q95_preds["ML_SEQ_AE"],
            r_dec["R_MULTI_DET_GE2"],
            seed=seed + 6,
        ),
    }

    # Pre-crisis calibrated rules evaluation
    calibrated_rules = {
        "task_any_best_val_rule": {
            "selected_on_val": best_r_any_name,
            "val_metrics": _conf(y_any[is_val], best_r_any_pred[is_val]),
            "test_metrics": _conf(y_any[is_test], best_r_any_pred[is_test]),
            "all_val_candidates_f1": {
                k: round(float(f1_score(y_any[is_val], v[is_val], zero_division=0)), 4)
                for k, v in rule_candidates_any.items()
            },
        },
        "task_spoof_best_val_rule": {
            "selected_on_val": best_r_spf_name,
            "val_metrics": _conf(y_spf[is_val], best_r_spf_pred[is_val]),
            "test_metrics": _conf(y_spf[is_test], best_r_spf_pred[is_test]),
            "all_val_candidates_f1": {
                k: round(float(f1_score(y_spf[is_val], v[is_val], zero_division=0)), 4)
                for k, v in rule_candidates_spf.items()
            },
        },
    }

    # TP/FP/FN/TN confusion summary for Table II (uncalibrated AND calibrated clearly separated)
    conf_tables = {
        "task_any_test_n62": {
            "R_NIC_LT5": _conf(y_any[is_test], r_dec["R_NIC_LT5"][is_test]),
            "R_DUAL_INT": _conf(y_any[is_test], r_dec["R_DUAL_INT"][is_test]),
            "R_MULTI_DET_GE2": _conf(y_any[is_test], r_dec["R_MULTI_DET_GE2"][is_test]),
            f"R_CAL ({best_r_any_name})": _conf(y_any[is_test], best_r_any_pred[is_test]),
            "ML_IF_q95": _conf(y_any[is_test], ml_q95_preds["ML_IF"][is_test]),
            "ML_LOF_q95": _conf(y_any[is_test], ml_q95_preds["ML_LOF"][is_test]),
            "ML_SEQ_AE_q95": _conf(y_any[is_test], ml_q95_preds["ML_SEQ_AE"][is_test]),
            "ML_ENSEMBLE_q95": _conf(y_any[is_test], ml_q95_preds["ML_ENSEMBLE"][is_test]),
            "ML_IF_cal": _conf(y_any[is_test], ml_cal_any["ML_IF"][is_test]),
            "ML_LOF_cal": _conf(y_any[is_test], ml_cal_any["ML_LOF"][is_test]),
            "ML_SEQ_AE_cal": _conf(y_any[is_test], ml_cal_any["ML_SEQ_AE"][is_test]),
            "ML_ENSEMBLE_cal": _conf(y_any[is_test], ml_cal_any["ML_ENSEMBLE"][is_test]),
        },
        "task_spoof_test_n62": {
            "R_D1_kinematic": _conf(y_spf[is_test], r_dec["R_D1_kinematic"][is_test]),
            "R_D2_convergence": _conf(y_spf[is_test], r_dec["R_D2_convergence"][is_test]),
            "R_D3_altitude": _conf(y_spf[is_test], r_dec["R_D3_altitude"][is_test]),
            "R_D5_integrity_seq": _conf(y_spf[is_test], r_dec["R_D5_integrity_seq"][is_test]),
            "R_MULTI_DET_GE2": _conf(y_spf[is_test], r_dec["R_MULTI_DET_GE2"][is_test]),
            f"R_CAL ({best_r_spf_name})": _conf(y_spf[is_test], best_r_spf_pred[is_test]),
            "ML_IF_q95": _conf(y_spf[is_test], ml_q95_preds["ML_IF"][is_test]),
            "ML_LOF_q95": _conf(y_spf[is_test], ml_q95_preds["ML_LOF"][is_test]),
            "ML_SEQ_AE_q95": _conf(y_spf[is_test], ml_q95_preds["ML_SEQ_AE"][is_test]),
            "ML_ENSEMBLE_q95": _conf(y_spf[is_test], ml_q95_preds["ML_ENSEMBLE"][is_test]),
            "ML_IF_cal": _conf(y_spf[is_test], ml_cal_spf["ML_IF"][is_test]),
            "ML_LOF_cal": _conf(y_spf[is_test], ml_cal_spf["ML_LOF"][is_test]),
            "ML_SEQ_AE_cal": _conf(y_spf[is_test], ml_cal_spf["ML_SEQ_AE"][is_test]),
            "ML_ENSEMBLE_cal": _conf(y_spf[is_test], ml_cal_spf["ML_ENSEMBLE"][is_test]),
        },
    }

    # Paired bootstrap CIs for feature-group ablation differences (relative to full_all_19)
    col_to_idx = {c: i for i, c in enumerate(ALL_FEATURE_NAMES)}
    x_ev_d = x_tab_all[dec]

    def _fit_scores_subset(cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
        idx = [col_to_idx[c] for c in cols]
        sc = RobustScaler()
        tr_s = np.clip(sc.fit_transform(x_tab_tr[:, idx]), -10.0, 10.0)
        ev_s = np.clip(sc.transform(x_ev_d[:, idx]), -10.0, 10.0)
        s_if = (
            -IsolationForest(
                n_estimators=cfg.ml.if_n_estimators,
                contamination="auto",
                random_state=seed,
                n_jobs=1,
            )
            .fit(tr_s)
            .decision_function(ev_s)
        )
        s_lof = (
            -LocalOutlierFactor(
                n_neighbors=min(cfg.ml.lof_n_neighbors, max(5, tr_s.shape[0] - 1)), novelty=True
            )
            .fit(tr_s)
            .decision_function(ev_s)
        )
        return s_if, s_lof

    full_if, full_lof = _fit_scores_subset(ALL_FEATURE_NAMES)
    rng_ab = np.random.default_rng(seed)
    pos_a, neg_a = np.where(y_any == 1)[0], np.where(y_any == 0)[0]
    pos_s, neg_s = np.where(y_spf == 1)[0], np.where(y_spf == 0)[0]
    n_b_ab = 1000
    idx_a = np.concatenate(
        [
            rng_ab.choice(pos_a, size=(n_b_ab, pos_a.size), replace=True),
            rng_ab.choice(neg_a, size=(n_b_ab, neg_a.size), replace=True),
        ],
        axis=1,
    )
    idx_s = np.concatenate(
        [
            rng_ab.choice(pos_s, size=(n_b_ab, pos_s.size), replace=True),
            rng_ab.choice(neg_s, size=(n_b_ab, neg_s.size), replace=True),
        ],
        axis=1,
    )

    ablation_diff_cis: dict[str, Any] = {}
    for drop_g in FEATURE_GROUPS:
        keep = [c for g, cs in FEATURE_GROUPS.items() if g != drop_g for c in cs]
        sub_if, sub_lof = _fit_scores_subset(keep)

        def _delta_ci(
            y_t: np.ndarray, s_sub: np.ndarray, s_full: np.ndarray, idx_m: np.ndarray
        ) -> dict[str, Any]:
            obs_pr = float(
                average_precision_score(y_t, s_sub) - average_precision_score(y_t, s_full)
            )
            obs_rc = float(roc_auc_score(y_t, s_sub) - roc_auc_score(y_t, s_full))
            b_pr, b_rc = [], []
            for r_i in idx_m:
                yb = y_t[r_i]
                b_pr.append(
                    float(
                        average_precision_score(yb, s_sub[r_i])
                        - average_precision_score(yb, s_full[r_i])
                    )
                )
                b_rc.append(float(roc_auc_score(yb, s_sub[r_i]) - roc_auc_score(yb, s_full[r_i])))
            lo_p, hi_p = np.percentile(b_pr, [2.5, 97.5])
            lo_r, hi_r = np.percentile(b_rc, [2.5, 97.5])
            return {
                "delta_pr_auc": round(obs_pr, 4),
                "delta_pr_auc_ci95": [round(float(lo_p), 4), round(float(hi_p), 4)],
                "delta_roc_auc": round(obs_rc, 4),
                "delta_roc_auc_ci95": [round(float(lo_r), 4), round(float(hi_r), 4)],
            }

        ablation_diff_cis[f"minus_{drop_g}"] = {
            "IF_any": _delta_ci(y_any, sub_if, full_if, idx_a),
            "IF_spoof": _delta_ci(y_spf, sub_if, full_if, idx_s),
            "LOF_any": _delta_ci(y_any, sub_lof, full_lof, idx_a),
            "LOF_spoof": _delta_ci(y_spf, sub_lof, full_lof, idx_s),
        }

    # Bootstrap 95% CIs for Round-2 Cohen's kappa (multiclass + binary)
    r1 = pl.read_csv(cfg.paths.gold_dir / "labels_round1.csv")
    r2 = pl.read_csv(cfg.paths.gold_dir / "labels_round2.csv")
    j_k = r1.join(r2, on="sample_id", suffix="_r2").sort("sample_id")
    l1 = np.array(j_k["label"].to_list())
    l2 = np.array(j_k["label_r2"].to_list())
    b1 = np.isin(l1, list(ANY_INTERFERENCE_LABELS)).astype(int)
    b2 = np.isin(l2, list(ANY_INTERFERENCE_LABELS)).astype(int)

    k_multi = float(cohen_kappa_score(l1, l2))
    k_bin = float(cohen_kappa_score(b1, b2))
    rng_k = np.random.default_rng(seed)
    n_k = l1.size
    bk_m, bk_b = [], []
    for _ in range(5000):
        idx = rng_k.integers(0, n_k, size=n_k)
        km = cohen_kappa_score(l1[idx], l2[idx])
        kb = cohen_kappa_score(b1[idx], b2[idx])
        if np.isfinite(km):
            bk_m.append(float(km))
        if np.isfinite(kb):
            bk_b.append(float(kb))
    lo_m, hi_m = np.percentile(bk_m, [2.5, 97.5])
    lo_b, hi_b = np.percentile(bk_b, [2.5, 97.5])

    kappa_cis = {
        "n_shared": int(n_k),
        "kappa_multiclass": round(k_multi, 4),
        "kappa_multiclass_ci95": [round(float(lo_m), 4), round(float(hi_m), 4)],
        "kappa_binary_interference": round(k_bin, 4),
        "kappa_binary_ci95": [round(float(lo_b), 4), round(float(hi_b), 4)],
    }

    return {
        "confusion_tables_test_n62": conf_tables,
        "paired_bootstrap_tests": paired_tests,
        "calibrated_rules_comparison": calibrated_rules,
        "ablation_delta_ci95": ablation_diff_cis,
        "kappa_bootstrap_ci95": kappa_cis,
    }


def check7_row_and_fh_accounting(cfg: StudyConfig) -> dict[str, Any]:
    """Check 7: Exact accounting for the 4,788 civil rows and 1.9 dual-low flight-hours."""
    clean_root = cfg.paths.interim_dir / "clean"
    all_clean_parts = sorted(clean_root.rglob("*.parquet"))

    total_rows = 0
    msg_type_counts: dict[str, int] = {}
    cross_counts: dict[str, int] = {}
    genuine_adsb = 0
    other_type = 0
    mlat_rows = 0
    mlat_and_genuine = 0
    mlat_and_other = 0

    for p in all_clean_parts:
        df = pl.read_parquet(p, columns=["source_msg_type", "is_genuine_adsb", "is_mlat"])
        total_rows += df.height
        genuine_adsb += int(df["is_genuine_adsb"].sum())
        other_type += int((df["source_msg_type"] == "other").fill_null(False).sum())
        mlat_rows += int(df["is_mlat"].sum())
        mlat_and_genuine += int((df["is_mlat"] & df["is_genuine_adsb"]).sum())
        mlat_and_other += int(
            (df["is_mlat"] & (df["source_msg_type"] == "other").fill_null(False)).sum()
        )
        for r in (
            df.with_columns(pl.col("source_msg_type").fill_null("<NULL>"))
            .group_by("source_msg_type")
            .len()
            .iter_rows(named=True)
        ):
            k = str(r["source_msg_type"])
            msg_type_counts[k] = msg_type_counts.get(k, 0) + int(r["len"])
        for r in (
            df.with_columns(pl.col("source_msg_type").fill_null("<NULL>"))
            .group_by(["source_msg_type", "is_mlat"])
            .len()
            .iter_rows(named=True)
        ):
            ck = f"{r['source_msg_type']}|mlat={r['is_mlat']}"
            cross_counts[ck] = cross_counts.get(ck, 0) + int(r["len"])

    # Altitude-phase flight-hour accounting across 60 ADSBX partitions
    trig_root = cfg.paths.interim_dir / "spoofing_triggers"
    adsbx_parts = sorted(trig_root.glob("date=*/adsbx_readsb_hist.parquet"))
    fh_tot = 0.0
    fh_dl_tot = 0.0
    fh_alt_null = 0.0
    fh_dl_alt_null = 0.0
    obs_alt_null = 0
    obs_dl_alt_null = 0
    fh_dl_by_band = {"lt10k": 0.0, "10k_25k": 0.0, "ge25k": 0.0}
    for p in adsbx_parts:
        df = pl.read_parquet(
            p, columns=["is_genuine_adsb", "alt_baro", "nic", "nac_p", "dt_prev_sec"]
        ).filter(pl.col("is_genuine_adsb"))
        df = df.with_columns(
            ((pl.col("nic") < cfg.jamming.nic_threshold) & (pl.col("nac_p") < 8))
            .fill_null(False)
            .alias("_dl"),
            (pl.col("dt_prev_sec").fill_null(0.0).clip(0.0, 600.0) / 3600.0).alias("_fh"),
        )
        fh_tot += float(df["_fh"].sum())
        fh_dl_tot += float(df.filter(pl.col("_dl"))["_fh"].sum())
        null_df = df.filter(pl.col("alt_baro").is_null())
        obs_alt_null += null_df.height
        fh_alt_null += float(null_df["_fh"].sum())
        null_dl = null_df.filter(pl.col("_dl"))
        obs_dl_alt_null += null_dl.height
        fh_dl_alt_null += float(null_dl["_fh"].sum())

        fh_dl_by_band["lt10k"] += float(
            df.filter(pl.col("_dl") & (pl.col("alt_baro") < 10000.0))["_fh"].sum()
        )
        fh_dl_by_band["10k_25k"] += float(
            df.filter(
                pl.col("_dl") & (pl.col("alt_baro") >= 10000.0) & (pl.col("alt_baro") < 25000.0)
            )["_fh"].sum()
        )
        fh_dl_by_band["ge25k"] += float(
            df.filter(pl.col("_dl") & (pl.col("alt_baro") >= 25000.0))["_fh"].sum()
        )

    return {
        "row_accounting": {
            "total_civil_airborne_rows": total_rows,
            "is_genuine_adsb_count": genuine_adsb,
            "source_msg_type_other_count": other_type,
            "is_mlat_count": mlat_rows,
            "mlat_and_genuine_overlap": mlat_and_genuine,
            "mlat_and_other_overlap": mlat_and_other,
            "sum_three_reported": genuine_adsb + other_type + mlat_rows,
            "difference_total_minus_sum3": total_rows - (genuine_adsb + other_type + mlat_rows),
            "by_source_msg_type": dict(
                sorted(msg_type_counts.items(), key=lambda kv: kv[1], reverse=True)
            ),
            "by_msg_type_and_mlat": dict(
                sorted(cross_counts.items(), key=lambda kv: kv[1], reverse=True)
            ),
        },
        "flight_hour_accounting": {
            "total_fh_all_genuine_adsb": round(fh_tot, 2),
            "total_fh_alt_baro_null": round(fh_alt_null, 2),
            "obs_alt_baro_null": obs_alt_null,
            "total_dual_low_fh": round(fh_dl_tot, 2),
            "dual_low_fh_by_band": {k: round(v, 2) for k, v in fh_dl_by_band.items()},
            "sum_dual_low_fh_bands": round(sum(fh_dl_by_band.values()), 2),
            "dual_low_fh_alt_baro_null": round(fh_dl_alt_null, 2),
            "obs_dual_low_alt_baro_null": obs_dl_alt_null,
            "residual_after_null_accounted": round(
                fh_dl_tot - (sum(fh_dl_by_band.values()) + fh_dl_alt_null), 4
            ),
        },
    }


def run_stage1_checks(cfg: StudyConfig) -> dict[str, Any]:
    """Execute all Stage 1 revision checks (1-7) and save privacy-audited JSON."""
    t0 = time.perf_counter()
    proc = cfg.paths.processed_dir
    jam_daily = pl.read_parquet(proc / "jamming_daily_h3_res5.parquet")
    events = pl.read_parquet(proc / "spoofing_events.parquet")

    c1, const_cells, primary_monthly = check1_constant_footprint_trend(
        jam_daily, seed=cfg.reproducibility.random_seed
    )
    c2, daily_ev_fh = check2_events_per_1k_fh(
        cfg, events, const_cells, seed=cfg.reproducibility.random_seed
    )
    c3 = check3_step_change_mid2024(primary_monthly, daily_ev_fh)
    c4 = check4_crisis_window(jam_daily, seed=cfg.reproducibility.random_seed)
    c5 = check5_airports_detailed(cfg)
    c6 = check6_detectors_and_kappa(cfg)
    c7 = check7_row_and_fh_accounting(cfg)

    out = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "check1_constant_footprint_trend": c1,
        "check2_events_per_1k_fh": c2,
        "check3_step_change_mid2024": c3,
        "check4_crisis_window": c4,
        "check5_airports": c5,
        "check6_detectors_and_kappa": c6,
        "check7_accounting": c7,
    }
    write_safe_json(out, proc / "stage1_revision_checks.json")
    audit_processed_directory(proc)
    return out


def main() -> None:
    cfg = load_config()
    res = run_stage1_checks(cfg)
    print(
        f"Stage 1 checks complete in {res['elapsed_sec']} s -> "
        "data/processed/stage1_revision_checks.json"
    )


if __name__ == "__main__":
    main()
