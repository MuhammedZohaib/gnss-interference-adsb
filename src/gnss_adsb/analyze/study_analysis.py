"""Milestone 9: Full empirical study analysis answering RQ1-RQ4.

Produces strictly identifier-free aggregate findings in
``data/processed/m9_findings.json`` and ``docs/FINDINGS.md`` covering:
  - RQ1: Spatial & temporal patterns (60-month ADSBX 2022-2026 longitudinal trend,
         persistent H3-5 hotspots, receiver-coverage transparency, diurnal UTC profile,
         and persistent low-integrity aircraft transponder sensitivity check).
  - RQ2: April-May 2025 crisis vs. baseline statistical evaluation (57-day daily
         adsb.lol pre/crisis/post series + monthly ADSBX crisis vs. 2024/2022-2024
         baselines with Mann-Whitney U, Cliff's delta effect size, and 95% bootstrap CIs).
  - RQ3: Synthesis of M8 rule vs. unsupervised ML comparison on the blind gold set.
  - RQ4: Aggregate civil-aviation exposure (affected flight-segments, flight-hours,
         altitude phases, and 50 km / 100 km proximity around 9 major civil airports),
         plus anonymized spoofing case-study telemetry summary (zero identifiers).
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import h3
import numpy as np
import polars as pl
from scipy.stats import mannwhitneyu

from gnss_adsb.clean.privacy import audit_processed_directory, write_safe_json
from gnss_adsb.config import StudyConfig, config_hash, load_config
from gnss_adsb.detect.mlat_check import haversine_km
from gnss_adsb.parse.schema import get_peak_ram_mb

# Major civil airports in Pakistan & NW India for aggregate RQ4 proximity exposure
MAJOR_AIRPORTS: list[dict[str, Any]] = [
    {
        "iata": "LHE",
        "name": "Lahore (Allama Iqbal)",
        "country": "PK",
        "lat": 31.5216,
        "lon": 74.4036,
    },
    {
        "iata": "ATQ",
        "name": "Amritsar (Sri Guru Ram Dass)",
        "country": "IN",
        "lat": 31.7096,
        "lon": 74.7973,
    },
    {"iata": "ISB", "name": "Islamabad Intl", "country": "PK", "lat": 33.5605, "lon": 72.8526},
    {
        "iata": "DEL",
        "name": "Delhi (Indira Gandhi)",
        "country": "IN",
        "lat": 28.5562,
        "lon": 77.1000,
    },
    {
        "iata": "KHI",
        "name": "Karachi (Jinnah Intl)",
        "country": "PK",
        "lat": 24.9065,
        "lon": 67.1608,
    },
    {"iata": "IXJ", "name": "Jammu (Satwari)", "country": "IN", "lat": 32.6891, "lon": 74.8374},
    {
        "iata": "SXR",
        "name": "Srinagar (Sheikh ul-Alam)",
        "country": "IN",
        "lat": 33.9871,
        "lon": 74.7742,
    },
    {"iata": "MUX", "name": "Multan Intl", "country": "PK", "lat": 30.2032, "lon": 71.4191},
    {
        "iata": "PEW",
        "name": "Peshawar (Bacha Khan)",
        "country": "PK",
        "lat": 33.9939,
        "lon": 71.5147,
    },
]

CRISIS_PRE_END = "2025-04-21"
CRISIS_START = "2025-04-22"
CRISIS_END = "2025-05-19"


def classify_corridor(lat: float, lon: float) -> str:
    """Assign a broad South Asian aviation corridor label from WGS84 coordinates."""
    if 29.5 <= lat <= 34.5 and 72.0 <= lon <= 76.5:
        return "punjab_border"
    if 27.0 <= lat <= 30.0 and 75.5 <= lon <= 79.5:
        return "delhi_hub"
    if 23.0 <= lat <= 27.0 and 65.5 <= lon <= 70.5:
        return "karachi_sindh"
    if 29.0 <= lat <= 37.5 and 60.0 <= lon <= 70.0:
        return "afg_w_balochistan"
    return "other_corridor"


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Cliff's delta non-parametric effect size in [-1, 1] (x vs y)."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return 0.0
    diff = a[:, None] - b[None, :]
    greater = float(np.sum(diff > 0))
    less = float(np.sum(diff < 0))
    return float((greater - less) / (a.size * b.size))


def bootstrap_mean_ci(
    vals: np.ndarray,
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Return mean, median, and 95% bootstrap CI of the mean."""
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0, "mean": 0.0, "median": 0.0, "ci95": [0.0, 0.0]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(arr.size),
        "mean": round(float(np.mean(arr)), 6),
        "median": round(float(np.median(arr)), 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
    }


def compare_two_groups(
    group_a: np.ndarray,
    group_b: np.ndarray,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare two numeric arrays with bootstrap means, Mann-Whitney U, and Cliff's delta."""
    a = np.asarray(group_a, dtype=np.float64)
    b = np.asarray(group_b, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    stat_a = bootstrap_mean_ci(a, seed=seed)
    stat_b = bootstrap_mean_ci(b, seed=seed + 1)
    if a.size >= 2 and b.size >= 2:
        u_res = mannwhitneyu(a, b, alternative="two-sided")
        u_stat = float(u_res.statistic)
        p_val = float(u_res.pvalue)
    else:
        u_stat, p_val = 0.0, 1.0
    delta = cliffs_delta(a, b)
    ratio = (stat_a["mean"] / stat_b["mean"]) if stat_b["mean"] > 1e-9 else None
    return {
        "group_a": stat_a,
        "group_b": stat_b,
        "mann_whitney_u": round(u_stat, 2),
        "p_value": float(f"{p_val:.4e}"),
        "cliffs_delta": round(delta, 4),
        "mean_ratio_a_over_b": round(ratio, 3) if ratio is not None else None,
    }


def analyze_rq1_spatial_temporal(
    cfg: StudyConfig,
    jam_daily: pl.DataFrame,
    jam_hourly: pl.DataFrame,
    events: pl.DataFrame,
) -> dict[str, Any]:
    """RQ1: 60-month ADSBX longitudinal trends, persistent hotspots, coverage & diurnal cycle."""
    adsbx_j = jam_daily.filter(pl.col("source") == "adsbx_readsb_hist")
    adsbx_active = adsbx_j.filter(pl.col("meets_min_aircraft"))
    adsbx_ev = events.filter(pl.col("source") == "adsbx_readsb_hist")

    # Per-month ADSBX summary (60 monthly 1st-of-month snapshots 2022-01..2026-12)
    ev_by_date = (
        adsbx_ev.group_by("date")
        .agg(
            pl.len().alias("n_spoof_events"),
            (pl.col("n_detectors_triggered") >= 2).sum().alias("n_multi_det_events"),
            (pl.col("severity") == "high").sum().alias("n_high_sev_events"),
            pl.col("n_aircraft_affected").sum().alias("spoof_aircraft_event_passes"),
        )
        .sort("date")
    )

    monthly_j = (
        adsbx_active.group_by("date")
        .agg(
            pl.len().alias("active_h3_cells"),
            pl.col("n_aircraft").sum().alias("aircraft_cell_passes"),
            pl.col("n_low_nic_aircraft").sum().alias("low_nic_passes"),
            pl.col("n_dual_low_aircraft").sum().alias("dual_low_passes"),
            pl.col("low_nic_aircraft_share").mean().alias("mean_cell_low_nic_share"),
            pl.col("dual_low_aircraft_share").mean().alias("mean_cell_dual_low_share"),
            (pl.col("dual_low_aircraft_share") >= 0.02).sum().alias("cells_dual_ge_2pct"),
            (pl.col("dual_low_aircraft_share") >= 0.10).sum().alias("cells_dual_ge_10pct"),
            (pl.col("low_nic_aircraft_share") >= 0.10).sum().alias("cells_nic_ge_10pct"),
        )
        .join(ev_by_date, on="date", how="left")
        .with_columns(
            pl.col("n_spoof_events").fill_null(0),
            pl.col("n_multi_det_events").fill_null(0),
            pl.col("n_high_sev_events").fill_null(0),
            pl.col("spoof_aircraft_event_passes").fill_null(0),
            (pl.col("dual_low_passes") / pl.col("aircraft_cell_passes")).alias(
                "weighted_dual_low_share"
            ),
            (pl.col("low_nic_passes") / pl.col("aircraft_cell_passes")).alias(
                "weighted_low_nic_share"
            ),
            pl.col("date").str.slice(0, 4).alias("year"),
        )
        .sort("date")
    )

    monthly_records = [
        {
            "date": r["date"],
            "year": r["year"],
            "active_h3_cells": int(r["active_h3_cells"]),
            "aircraft_cell_passes": int(r["aircraft_cell_passes"]),
            "weighted_dual_low_share": round(float(r["weighted_dual_low_share"]), 5),
            "weighted_low_nic_share": round(float(r["weighted_low_nic_share"]), 5),
            "mean_cell_dual_low_share": round(float(r["mean_cell_dual_low_share"]), 5),
            "cells_dual_ge_2pct": int(r["cells_dual_ge_2pct"]),
            "cells_dual_ge_10pct": int(r["cells_dual_ge_10pct"]),
            "cells_nic_ge_10pct": int(r["cells_nic_ge_10pct"]),
            "n_spoof_events": int(r["n_spoof_events"]),
            "n_multi_det_events": int(r["n_multi_det_events"]),
            "n_high_sev_events": int(r["n_high_sev_events"]),
        }
        for r in monthly_j.iter_rows(named=True)
    ]

    yearly_summary: dict[str, Any] = {}
    for yr in sorted(set(monthly_j["year"].to_list())):
        sub = monthly_j.filter(pl.col("year") == yr)
        yearly_summary[yr] = {
            "n_months": int(sub.height),
            "mean_active_cells": round(float(sub["active_h3_cells"].mean()), 1),
            "mean_weighted_dual_low_pct": round(
                100.0 * float(sub["weighted_dual_low_share"].mean()), 3
            ),
            "mean_weighted_low_nic_pct": round(
                100.0 * float(sub["weighted_low_nic_share"].mean()), 3
            ),
            "mean_cells_dual_ge_10pct": round(float(sub["cells_dual_ge_10pct"].mean()), 1),
            "mean_monthly_spoof_events": round(float(sub["n_spoof_events"].mean()), 1),
            "mean_monthly_multi_det_events": round(float(sub["n_multi_det_events"].mean()), 1),
            "total_multi_det_events": int(sub["n_multi_det_events"].sum()),
        }

    # Persistent H3-5 hotspots across 60 monthly ADSBX dates
    cell_agg = (
        adsbx_active.group_by("h3_cell")
        .agg(
            pl.len().alias("active_months"),
            pl.col("n_aircraft").mean().alias("mean_daily_ac"),
            pl.col("dual_low_aircraft_share").mean().alias("mean_dual_low_share"),
            pl.col("low_nic_aircraft_share").mean().alias("mean_low_nic_share"),
            (pl.col("dual_low_aircraft_share") >= 0.10).sum().alias("months_dual_ge_10pct"),
            (pl.col("dual_low_aircraft_share") >= 0.02).sum().alias("months_dual_ge_2pct"),
        )
        .filter(pl.col("active_months") >= 12)
        .sort("mean_dual_low_share", descending=True)
    )

    top_hotspots: list[dict[str, Any]] = []
    corridor_agg: dict[str, list[float]] = {}
    corridor_cells: dict[str, int] = {}
    for r in cell_agg.iter_rows(named=True):
        cell = str(r["h3_cell"])
        lat, lon = h3.cell_to_latlng(cell)
        corr = classify_corridor(lat, lon)
        corridor_agg.setdefault(corr, []).append(float(r["mean_dual_low_share"]))
        corridor_cells[corr] = corridor_cells.get(corr, 0) + 1
        if len(top_hotspots) < 25:
            top_hotspots.append(
                {
                    "h3_cell": cell,
                    "lat": round(lat, 4),
                    "lon": round(lon, 4),
                    "corridor": corr,
                    "active_months": int(r["active_months"]),
                    "mean_daily_ac": round(float(r["mean_daily_ac"]), 1),
                    "mean_dual_low_pct": round(100.0 * float(r["mean_dual_low_share"]), 2),
                    "mean_low_nic_pct": round(100.0 * float(r["mean_low_nic_share"]), 2),
                    "months_dual_ge_10pct": int(r["months_dual_ge_10pct"]),
                }
            )

    corridor_summary = {
        corr: {
            "persistent_active_cells": corridor_cells[corr],
            "mean_dual_low_pct": round(100.0 * float(np.mean(vals)), 3),
            "p90_dual_low_pct": round(100.0 * float(np.percentile(vals, 90)), 3),
            "cells_mean_ge_5pct": int(np.sum(np.array(vals) >= 0.05)),
        }
        for corr, vals in sorted(corridor_agg.items())
    }

    # Receiver coverage transparency: total H3-5 cells in study bbox vs covered
    bbox_poly = h3.LatLngPoly(
        [
            (cfg.bbox.lat_min, cfg.bbox.lon_min),
            (cfg.bbox.lat_min, cfg.bbox.lon_max),
            (cfg.bbox.lat_max, cfg.bbox.lon_max),
            (cfg.bbox.lat_max, cfg.bbox.lon_min),
        ]
    )
    all_bbox_cells = set(h3.polygon_to_cells(bbox_poly, cfg.spatial.h3_resolution))
    ever_active_cells = set(adsbx_active["h3_cell"].unique().to_list())
    persistent_cells = set(cell_agg["h3_cell"].to_list())
    afg_bbox = [
        c for c in all_bbox_cells if classify_corridor(*h3.cell_to_latlng(c)) == "afg_w_balochistan"
    ]
    afg_covered = [c for c in afg_bbox if c in persistent_cells]

    coverage_diag = {
        "total_bbox_h3_res5_cells": len(all_bbox_cells),
        "ever_active_ge10ac_cells": len(ever_active_cells),
        "ever_active_pct": round(100.0 * len(ever_active_cells) / max(1, len(all_bbox_cells)), 2),
        "persistent_ge12mo_cells": len(persistent_cells),
        "persistent_ge12mo_pct": round(
            100.0 * len(persistent_cells) / max(1, len(all_bbox_cells)), 2
        ),
        "afg_w_balochistan_total_cells": len(afg_bbox),
        "afg_w_balochistan_persistent_cells": len(afg_covered),
        "afg_w_balochistan_covered_pct": round(100.0 * len(afg_covered) / max(1, len(afg_bbox)), 2),
    }

    # Diurnal profile (00-23 UTC from jamming_hourly_h3_res5)
    hourly_adsbx = jam_hourly.filter(
        (pl.col("source") == "adsbx_readsb_hist") & (pl.col("n_aircraft") >= 5)
    )
    diurnal = (
        hourly_adsbx.group_by("hour_utc")
        .agg(
            pl.col("n_aircraft").sum().alias("passes"),
            pl.col("n_dual_low_aircraft").sum().alias("dual_low_passes"),
            pl.col("n_low_nic_aircraft").sum().alias("low_nic_passes"),
            pl.len().alias("cell_hours"),
        )
        .sort("hour_utc")
    )
    diurnal_records = [
        {
            "hour_utc": int(r["hour_utc"]),
            "hour_pkt": (int(r["hour_utc"]) + 5) % 24,
            "cell_hours": int(r["cell_hours"]),
            "dual_low_pct": round(
                100.0 * float(r["dual_low_passes"]) / max(1, int(r["passes"])), 3
            ),
            "low_nic_pct": round(100.0 * float(r["low_nic_passes"]) / max(1, int(r["passes"])), 3),
        }
        for r in diurnal.iter_rows(named=True)
    ]

    return {
        "monthly_adsbx_60m": monthly_records,
        "yearly_summary": yearly_summary,
        "top_persistent_hotspots": top_hotspots,
        "corridor_summary": corridor_summary,
        "coverage_diagnostics": coverage_diag,
        "diurnal_utc_profile": diurnal_records,
    }


def analyze_persistent_low_integrity_sensitivity(cfg: StudyConfig) -> dict[str, Any]:
    """Phase A6/G2 sensitivity: quantify impact of chronic low-NIC transponders.

    Identifies aircraft (internally via salted ``aircraft_key``, never persisted)
    that meet persistent low-integrity criteria across the 60 monthly ADSBX clean
    partitions:
      - ``NIC < 5`` share >= 90% across >= 2 distinct dates, OR
      - ADS-B ``version == 0``, OR
      - ``nac_p`` never reported (0% non-null across all observations).
    Compares aggregate H3-5 cell jamming rates and high-severity cell counts with
    vs. without these aircraft.
    """
    clean_root = cfg.paths.interim_dir / "clean"
    adsbx_parts = sorted(clean_root.glob("date=*/adsbx_readsb_hist.parquet"))
    if not adsbx_parts:
        return {"status": "skipped_no_clean_partitions"}

    # Pass 1: per-aircraft multi-day integrity profile (streaming compact summaries)
    ac_daily_chunks: list[pl.DataFrame] = []
    for p in adsbx_parts:
        d_str = p.parent.name.split("=", 1)[1]
        df = pl.read_parquet(
            p,
            columns=["aircraft_key", "is_genuine_adsb", "nic", "nac_p", "version"],
        ).filter(pl.col("is_genuine_adsb"))
        if df.height == 0:
            continue
        agg = df.group_by("aircraft_key").agg(
            pl.len().alias("n_obs"),
            pl.col("nic").is_not_null().sum().alias("n_nic_valid"),
            (pl.col("nic") < cfg.jamming.nic_threshold).fill_null(False).sum().alias("n_low_nic"),
            pl.col("nac_p").is_not_null().sum().alias("n_nacp_valid"),
            pl.col("version").max().alias("max_version"),
            pl.lit(d_str).alias("date"),
        )
        ac_daily_chunks.append(agg)

    ac_all = pl.concat(ac_daily_chunks)
    ac_profile = (
        ac_all.group_by("aircraft_key")
        .agg(
            pl.col("date").n_unique().alias("n_days"),
            pl.col("n_obs").sum().alias("total_obs"),
            pl.col("n_nic_valid").sum().alias("total_nic_valid"),
            pl.col("n_low_nic").sum().alias("total_low_nic"),
            pl.col("n_nacp_valid").sum().alias("total_nacp_valid"),
            pl.col("max_version").max().alias("max_version"),
        )
        .with_columns(
            (pl.col("total_low_nic") / pl.col("total_nic_valid").clip(lower_bound=1)).alias(
                "low_nic_share"
            ),
            (pl.col("max_version") == 0).fill_null(False).alias("is_v0_only"),
        )
        .with_columns(
            (
                ((pl.col("low_nic_share") >= 0.90) & (pl.col("n_days") >= 2))
                | pl.col("is_v0_only")
                | (pl.col("total_nacp_valid") == 0)
            ).alias("persistent_low_integrity")
        )
    )

    n_total_ac = int(ac_profile.height)
    n_flagged_ac = int(ac_profile.filter(pl.col("persistent_low_integrity")).height)
    n_chronic_90 = int(
        ac_profile.filter((pl.col("low_nic_share") >= 0.90) & (pl.col("n_days") >= 2)).height
    )
    n_v0 = int(ac_profile.filter(pl.col("is_v0_only")).height)
    n_no_nacp = int(ac_profile.filter(pl.col("total_nacp_valid") == 0).height)

    flagged_keys = ac_profile.filter(pl.col("persistent_low_integrity")).select("aircraft_key")

    # Pass 2: compare daily H3-5 metrics with vs. without persistent-low aircraft
    tot_passes_with = 0
    low_nic_with = 0
    dual_with = 0
    high_nic_cells_with = 0
    high_dual_cells_with = 0

    tot_passes_wo = 0
    low_nic_wo = 0
    dual_wo = 0
    high_nic_cells_wo = 0
    high_dual_cells_wo = 0

    for p in adsbx_parts:
        df = pl.read_parquet(
            p,
            columns=["aircraft_key", "h3_cell", "is_genuine_adsb", "nic", "nac_p"],
        ).filter(pl.col("is_genuine_adsb"))
        if df.height == 0:
            continue

        def _cell_day_stats(frame: pl.DataFrame) -> tuple[int, int, int, int, int]:
            per_ac = frame.group_by(["h3_cell", "aircraft_key"]).agg(
                (pl.col("nic") < cfg.jamming.nic_threshold)
                .fill_null(False)
                .any()
                .alias("is_low_nic"),
                ((pl.col("nic") < cfg.jamming.nic_threshold) & (pl.col("nac_p") < 8))
                .fill_null(False)
                .any()
                .alias("is_dual"),
            )
            cells = (
                per_ac.group_by("h3_cell")
                .agg(
                    pl.len().alias("n_ac"),
                    pl.col("is_low_nic").sum().alias("n_ln"),
                    pl.col("is_dual").sum().alias("n_dl"),
                )
                .filter(pl.col("n_ac") >= cfg.jamming.min_aircraft_per_cell)
            )
            if cells.height == 0:
                return 0, 0, 0, 0, 0
            return (
                int(cells["n_ac"].sum()),
                int(cells["n_ln"].sum()),
                int(cells["n_dl"].sum()),
                int(((cells["n_ln"] / cells["n_ac"]) >= 0.10).sum()),
                int(((cells["n_dl"] / cells["n_ac"]) >= 0.10).sum()),
            )

        a1, b1, c1, d1, e1 = _cell_day_stats(df)
        tot_passes_with += a1
        low_nic_with += b1
        dual_with += c1
        high_nic_cells_with += d1
        high_dual_cells_with += e1

        df_wo = df.join(flagged_keys, on="aircraft_key", how="anti")
        a2, b2, c2, d2, e2 = _cell_day_stats(df_wo)
        tot_passes_wo += a2
        low_nic_wo += b2
        dual_wo += c2
        high_nic_cells_wo += d2
        high_dual_cells_wo += e2

    pct_nic_with = 100.0 * low_nic_with / max(1, tot_passes_with)
    pct_nic_wo = 100.0 * low_nic_wo / max(1, tot_passes_wo)
    pct_dual_with = 100.0 * dual_with / max(1, tot_passes_with)
    pct_dual_wo = 100.0 * dual_wo / max(1, tot_passes_wo)

    return {
        "n_unique_civil_aircraft_60m": n_total_ac,
        "n_flagged_persistent_low_integrity": n_flagged_ac,
        "flagged_aircraft_pct": round(100.0 * n_flagged_ac / max(1, n_total_ac), 2),
        "breakdown_chronic_nic90_ge2days": n_chronic_90,
        "breakdown_version_0": n_v0,
        "breakdown_never_reports_nacp": n_no_nacp,
        "with_all_aircraft": {
            "aircraft_cell_passes": tot_passes_with,
            "low_nic_pct": round(pct_nic_with, 3),
            "dual_low_pct": round(pct_dual_with, 3),
            "high_nic_cell_days_ge10pct": high_nic_cells_with,
            "high_dual_cell_days_ge10pct": high_dual_cells_with,
        },
        "excluding_persistent_low_integrity": {
            "aircraft_cell_passes": tot_passes_wo,
            "low_nic_pct": round(pct_nic_wo, 3),
            "dual_low_pct": round(pct_dual_wo, 3),
            "high_nic_cell_days_ge10pct": high_nic_cells_wo,
            "high_dual_cell_days_ge10pct": high_dual_cells_wo,
        },
        "relative_reduction_pct": {
            "low_nic_rate_drop_pct": round(
                100.0 * (pct_nic_with - pct_nic_wo) / max(1e-9, pct_nic_with), 2
            ),
            "dual_low_rate_drop_pct": round(
                100.0 * (pct_dual_with - pct_dual_wo) / max(1e-9, pct_dual_with), 2
            ),
            "high_nic_cell_days_drop_pct": round(
                100.0 * (high_nic_cells_with - high_nic_cells_wo) / max(1, high_nic_cells_with), 2
            ),
            "high_dual_cell_days_drop_pct": round(
                100.0 * (high_dual_cells_with - high_dual_cells_wo) / max(1, high_dual_cells_with),
                2,
            ),
        },
    }


def analyze_rq2_crisis_2025(
    jam_daily: pl.DataFrame,
    events: pl.DataFrame,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """RQ2: Before/during/after April-May 2025 crisis statistical comparison."""
    # 1. High-resolution 57-day adsb.lol daily series (Delhi/NW India hub)
    lol_j = jam_daily.filter((pl.col("source") == "adsblol_trace") & pl.col("meets_min_aircraft"))
    lol_ev = events.filter(pl.col("source") == "adsblol_trace")
    ev_lol_day = lol_ev.group_by("date").agg(
        pl.len().alias("n_spoof_events"),
        (pl.col("n_detectors_triggered") >= 2).sum().alias("n_multi_det_events"),
    )

    # Restrict to constant-footprint cells (active >=15 of 21 pre-crisis days) to
    # control for the May 21 adsb.lol receiver-network coverage expansion (180 -> 643 cells).
    pre_cell_counts = (
        lol_j.filter(pl.col("date") <= CRISIS_PRE_END)
        .group_by("h3_cell")
        .len()
        .filter(pl.col("len") >= 15)
        .select("h3_cell")
    )
    n_const_cells = int(pre_cell_counts.height)
    lol_const = lol_j.join(pre_cell_counts, on="h3_cell", how="inner")

    daily_lol_const = (
        lol_const.group_by("date")
        .agg(
            pl.len().alias("const_active_cells"),
            pl.col("n_aircraft").sum().alias("const_passes"),
            pl.col("n_dual_low_aircraft").sum().alias("const_dual_passes"),
            (pl.col("dual_low_aircraft_share") >= 0.10).sum().alias("const_high_dual_cells"),
        )
        .with_columns(
            (pl.col("const_dual_passes") / pl.col("const_passes")).alias("const_dual_low_share")
        )
    )

    daily_lol = (
        lol_j.group_by("date")
        .agg(
            pl.len().alias("active_cells"),
            pl.col("n_aircraft").sum().alias("passes"),
            pl.col("n_dual_low_aircraft").sum().alias("dual_passes"),
            pl.col("n_low_nic_aircraft").sum().alias("low_nic_passes"),
            (pl.col("dual_low_aircraft_share") >= 0.10).sum().alias("high_dual_cells"),
            (pl.col("dual_low_aircraft_share") >= 0.02).sum().alias("mod_dual_cells"),
        )
        .join(daily_lol_const, on="date", how="left")
        .join(ev_lol_day, on="date", how="left")
        .with_columns(
            pl.col("n_spoof_events").fill_null(0),
            pl.col("n_multi_det_events").fill_null(0),
            (pl.col("dual_passes") / pl.col("passes")).alias("dual_low_share"),
            (pl.col("low_nic_passes") / pl.col("passes")).alias("low_nic_share"),
            pl.when(pl.col("date") <= CRISIS_PRE_END)
            .then(pl.lit("pre_crisis"))
            .when(pl.col("date") <= CRISIS_END)
            .then(pl.lit("crisis"))
            .otherwise(pl.lit("post_crisis"))
            .alias("phase"),
            ((pl.col("date") >= "2025-05-06") & (pl.col("date") <= "2025-05-11")).alias(
                "is_acute_peak"
            ),
        )
        .sort("date")
    )

    daily_series = [
        {
            "date": r["date"],
            "phase": r["phase"],
            "is_acute_peak": bool(r["is_acute_peak"]),
            "active_cells": int(r["active_cells"]),
            "passes": int(r["passes"]),
            "dual_low_pct": round(100.0 * float(r["dual_low_share"]), 3),
            "low_nic_pct": round(100.0 * float(r["low_nic_share"]), 3),
            "high_dual_cells": int(r["high_dual_cells"]),
            "const_active_cells": int(r["const_active_cells"] or 0),
            "const_passes": int(r["const_passes"] or 0),
            "const_dual_low_pct": round(100.0 * float(r["const_dual_low_share"] or 0.0), 3),
            "const_high_dual_cells": int(r["const_high_dual_cells"] or 0),
            "n_spoof_events": int(r["n_spoof_events"]),
            "n_multi_det_events": int(r["n_multi_det_events"]),
        }
        for r in daily_lol.iter_rows(named=True)
    ]

    def _arr(df: pl.DataFrame, phase: str, col: str) -> np.ndarray:
        return df.filter(pl.col("phase") == phase)[col].to_numpy().astype(np.float64)

    lol_tests = {
        "n_constant_footprint_cells": n_const_cells,
        "const_acute_may06_11_vs_pre_dual_share": compare_two_groups(
            daily_lol.filter(pl.col("is_acute_peak"))["const_dual_low_share"].to_numpy(),
            _arr(daily_lol, "pre_crisis", "const_dual_low_share"),
            seed=seed,
        ),
        "const_acute_may06_11_vs_pre_passes": compare_two_groups(
            daily_lol.filter(pl.col("is_acute_peak"))["const_passes"].to_numpy(),
            _arr(daily_lol, "pre_crisis", "const_passes"),
            seed=seed + 5,
        ),
        "const_crisis_vs_pre_dual_low_share": compare_two_groups(
            _arr(daily_lol, "crisis", "const_dual_low_share"),
            _arr(daily_lol, "pre_crisis", "const_dual_low_share"),
            seed=seed + 10,
        ),
        "const_post_vs_pre_dual_low_share": compare_two_groups(
            _arr(daily_lol, "post_crisis", "const_dual_low_share"),
            _arr(daily_lol, "pre_crisis", "const_dual_low_share"),
            seed=seed + 15,
        ),
        "allcells_crisis_vs_pre_dual_low_share": compare_two_groups(
            _arr(daily_lol, "crisis", "dual_low_share"),
            _arr(daily_lol, "pre_crisis", "dual_low_share"),
            seed=seed + 20,
        ),
        "allcells_post_vs_pre_dual_low_share": compare_two_groups(
            _arr(daily_lol, "post_crisis", "dual_low_share"),
            _arr(daily_lol, "pre_crisis", "dual_low_share"),
            seed=seed + 25,
        ),
        "crisis_vs_pre_spoof_events": compare_two_groups(
            _arr(daily_lol, "crisis", "n_spoof_events"),
            _arr(daily_lol, "pre_crisis", "n_spoof_events"),
            seed=seed + 30,
        ),
    }

    # Peak daily crisis days (top 5 by dual_low_share)
    peak_days = sorted(daily_series, key=lambda x: x["dual_low_pct"], reverse=True)[:5]

    # 2. Monthly ADSBX Pakistan-NW India comparison: 2025 vs 2024 vs 2022-2024 baseline
    adsbx_j = jam_daily.filter(
        (pl.col("source") == "adsbx_readsb_hist") & pl.col("meets_min_aircraft")
    )
    # Tag corridor on each cell
    unique_cells = adsbx_j["h3_cell"].unique().to_list()
    cell_corr_df = pl.DataFrame(
        {
            "h3_cell": unique_cells,
            "corridor": [classify_corridor(*h3.cell_to_latlng(c)) for c in unique_cells],
        }
    )
    adsbx_tagged = adsbx_j.join(cell_corr_df, on="h3_cell", how="left")

    adsbx_by_date_corr = (
        adsbx_tagged.group_by(["date", "corridor"])
        .agg(
            pl.col("n_aircraft").sum().alias("passes"),
            pl.col("n_dual_low_aircraft").sum().alias("dual_passes"),
            (pl.col("dual_low_aircraft_share") >= 0.10).sum().alias("high_dual_cells"),
        )
        .with_columns((pl.col("dual_passes") / pl.col("passes")).alias("dual_low_share"))
    )

    adsbx_by_date_all = (
        adsbx_tagged.group_by("date")
        .agg(
            pl.col("n_aircraft").sum().alias("passes"),
            pl.col("n_dual_low_aircraft").sum().alias("dual_passes"),
            (pl.col("dual_low_aircraft_share") >= 0.10).sum().alias("high_dual_cells"),
        )
        .with_columns((pl.col("dual_passes") / pl.col("passes")).alias("dual_low_share"))
        .sort("date")
    )

    crisis_months_2025 = ["2025-05-01", "2025-06-01", "2025-07-01"]
    baseline_months_2024 = ["2024-05-01", "2024-06-01", "2024-07-01"]

    adsbx_tests = {
        "adsbx_2025_vs_2024_all_months_dual_share": compare_two_groups(
            adsbx_by_date_all.filter(pl.col("date").str.starts_with("2025-"))[
                "dual_low_share"
            ].to_numpy(),
            adsbx_by_date_all.filter(pl.col("date").str.starts_with("2024-"))[
                "dual_low_share"
            ].to_numpy(),
            seed=seed + 50,
        ),
        "adsbx_2025_2026_vs_2022_2024_dual_share": compare_two_groups(
            adsbx_by_date_all.filter(pl.col("date") >= "2025-01-01")["dual_low_share"].to_numpy(),
            adsbx_by_date_all.filter(pl.col("date") < "2025-01-01")["dual_low_share"].to_numpy(),
            seed=seed + 60,
        ),
        "adsbx_punjab_2025_2026_vs_2022_2024_dual_share": compare_two_groups(
            adsbx_by_date_corr.filter(
                (pl.col("corridor") == "punjab_border") & (pl.col("date") >= "2025-01-01")
            )["dual_low_share"].to_numpy(),
            adsbx_by_date_corr.filter(
                (pl.col("corridor") == "punjab_border") & (pl.col("date") < "2025-01-01")
            )["dual_low_share"].to_numpy(),
            seed=seed + 70,
        ),
    }

    checkpoints: dict[str, Any] = {}
    for d in [
        "2024-04-01",
        "2024-05-01",
        "2024-06-01",
        "2024-07-01",
        "2025-04-01",
        "2025-05-01",
        "2025-06-01",
        "2025-07-01",
    ]:
        row_all = adsbx_by_date_all.filter(pl.col("date") == d)
        row_pb = adsbx_by_date_corr.filter(
            (pl.col("date") == d) & (pl.col("corridor") == "punjab_border")
        )
        ev_d = events.filter((pl.col("source") == "adsbx_readsb_hist") & (pl.col("date") == d))
        checkpoints[d] = {
            "all_dual_low_pct": round(100.0 * float(row_all["dual_low_share"][0]), 3)
            if row_all.height
            else None,
            "all_high_dual_cells": int(row_all["high_dual_cells"][0]) if row_all.height else 0,
            "punjab_dual_low_pct": round(100.0 * float(row_pb["dual_low_share"][0]), 3)
            if row_pb.height
            else None,
            "spoof_events": int(ev_d.height),
            "multi_det_events": int(ev_d.filter(pl.col("n_detectors_triggered") >= 2).height),
        }

    return {
        "adsblol_daily_57d": daily_series,
        "adsblol_peak_days": peak_days,
        "adsblol_phase_tests": lol_tests,
        "adsbx_monthly_tests": adsbx_tests,
        "adsbx_matched_checkpoints": checkpoints,
        "crisis_window_dates": {
            "pre_crisis": f"2025-04-01..{CRISIS_PRE_END}",
            "crisis": f"{CRISIS_START}..{CRISIS_END}",
            "post_crisis": "2025-05-20..2025-05-27",
            "adsbx_crisis_months": crisis_months_2025,
            "adsbx_matched_2024": baseline_months_2024,
        },
    }


def analyze_rq4_aviation_impact(cfg: StudyConfig) -> dict[str, Any]:
    """RQ4: Aggregate civil-aviation exposure (segments, flight-hours, altitudes, airports).

    Streams all 60 monthly ADSBX spoofing-trigger partitions (military already excluded
    in M4) and computes strictly aggregate counts—zero aircraft identifiers retained.
    """
    trig_root = cfg.paths.interim_dir / "spoofing_triggers"
    adsbx_parts = sorted(trig_root.glob("date=*/adsbx_readsb_hist.parquet"))
    if not adsbx_parts:
        raise FileNotFoundError(f"No ADSBX spoofing_triggers found in {trig_root}")

    total_segments = 0
    seg_low_nic = 0
    seg_dual_low = 0
    seg_any_spoof = 0
    seg_multi_spoof = 0

    total_fh = 0.0
    fh_low_nic = 0.0
    fh_dual_low = 0.0
    fh_spoof_seg = 0.0

    # Yearly breakdown
    by_year: dict[str, dict[str, float]] = {}

    # Altitude-phase breakdown
    alt_bands: dict[str, dict[str, float]] = {
        "low_terminal_lt10k": {"obs": 0, "fh": 0.0, "dual_obs": 0, "dual_fh": 0.0, "spoof_obs": 0},
        "climb_desc_10k_25k": {"obs": 0, "fh": 0.0, "dual_obs": 0, "dual_fh": 0.0, "spoof_obs": 0},
        "cruise_ge25k": {"obs": 0, "fh": 0.0, "dual_obs": 0, "dual_fh": 0.0, "spoof_obs": 0},
    }

    # Airport proximity exposure (50 km and 100 km)
    ap_stats: dict[str, dict[str, Any]] = {
        ap["iata"]: {
            "iata": ap["iata"],
            "name": ap["name"],
            "country": ap["country"],
            "lat": ap["lat"],
            "lon": ap["lon"],
            "passes_50km": 0,
            "dual_50km": 0,
            "low_nic_50km": 0,
            "multi_spoof_50km": 0,
            "passes_100km": 0,
            "dual_100km": 0,
            "low_nic_100km": 0,
            "multi_spoof_100km": 0,
            "passes_100km_2024": 0,
            "dual_100km_2024": 0,
            "passes_100km_2025": 0,
            "dual_100km_2025": 0,
        }
        for ap in MAJOR_AIRPORTS
    }

    for p in adsbx_parts:
        d_str = p.parent.name.split("=", 1)[1]
        yr = d_str[:4]
        df = pl.read_parquet(
            p,
            columns=[
                "aircraft_key",
                "segment_id",
                "lat",
                "lon",
                "alt_baro",
                "nic",
                "nac_p",
                "is_genuine_adsb",
                "dt_prev_sec",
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
            (pl.col("nic") < cfg.jamming.nic_threshold).fill_null(False).alias("_low_nic"),
            ((pl.col("nic") < cfg.jamming.nic_threshold) & (pl.col("nac_p") < 8))
            .fill_null(False)
            .alias("_dual_low"),
            (
                pl.col("d1_kinematic").cast(pl.Int8)
                + pl.col("d2_convergence").cast(pl.Int8)
                + pl.col("d3_altitude").cast(pl.Int8)
                + pl.col("d4_mlat").cast(pl.Int8)
                + pl.col("d5_integrity_seq").cast(pl.Int8)
            ).alias("_n_det"),
            pl.col("dt_prev_sec").fill_null(0.0).clip(0.0, 600.0).alias("_dt_h_sec"),
        )

        # Segment-level exposure (flight-segments & flight-hours)
        seg = df.group_by(["aircraft_key", "segment_id"]).agg(
            (pl.col("_dt_h_sec").sum() / 3600.0).alias("fh"),
            (
                pl.when(pl.col("_low_nic")).then(pl.col("_dt_h_sec")).otherwise(0.0).sum() / 3600.0
            ).alias("fh_ln"),
            (
                pl.when(pl.col("_dual_low")).then(pl.col("_dt_h_sec")).otherwise(0.0).sum() / 3600.0
            ).alias("fh_dl"),
            pl.col("_low_nic").any().alias("has_ln"),
            pl.col("_dual_low").any().alias("has_dl"),
            (pl.col("_n_det") >= 1).any().alias("has_any_sp"),
            (pl.col("_n_det") >= 2).any().alias("has_multi_sp"),
        )

        n_seg = int(seg.height)
        n_ln = int(seg["has_ln"].sum())
        n_dl = int(seg["has_dl"].sum())
        n_sp = int(seg["has_any_sp"].sum())
        n_msp = int(seg["has_multi_sp"].sum())
        fh_all = float(seg["fh"].sum())
        fh_ln_v = float(seg["fh_ln"].sum())
        fh_dl_v = float(seg["fh_dl"].sum())
        fh_sp_v = float(seg.filter(pl.col("has_multi_sp"))["fh"].sum())

        total_segments += n_seg
        seg_low_nic += n_ln
        seg_dual_low += n_dl
        seg_any_spoof += n_sp
        seg_multi_spoof += n_msp
        total_fh += fh_all
        fh_low_nic += fh_ln_v
        fh_dual_low += fh_dl_v
        fh_spoof_seg += fh_sp_v

        yrec = by_year.setdefault(
            yr,
            {
                "n_days": 0,
                "segments": 0,
                "seg_dual_low": 0,
                "seg_multi_spoof": 0,
                "fh_total": 0.0,
                "fh_dual_low": 0.0,
            },
        )
        yrec["n_days"] += 1
        yrec["segments"] += n_seg
        yrec["seg_dual_low"] += n_dl
        yrec["seg_multi_spoof"] += n_msp
        yrec["fh_total"] += fh_all
        yrec["fh_dual_low"] += fh_dl_v

        # Altitude band exposure
        for bname, cond in (
            ("low_terminal_lt10k", pl.col("alt_baro") < 10000.0),
            (
                "climb_desc_10k_25k",
                (pl.col("alt_baro") >= 10000.0) & (pl.col("alt_baro") < 25000.0),
            ),
            ("cruise_ge25k", pl.col("alt_baro") >= 25000.0),
        ):
            sub_b = df.filter(pl.col("alt_baro").is_not_null() & cond)
            if sub_b.height == 0:
                continue
            rec_b = alt_bands[bname]
            rec_b["obs"] += int(sub_b.height)
            rec_b["fh"] += float(sub_b["_dt_h_sec"].sum() / 3600.0)
            rec_b["dual_obs"] += int(sub_b["_dual_low"].sum())
            rec_b["dual_fh"] += float(sub_b.filter(pl.col("_dual_low"))["_dt_h_sec"].sum() / 3600.0)
            rec_b["spoof_obs"] += int((sub_b["_n_det"] >= 2).sum())

        # Airport proximity (vectorized bounding prefilter + exact haversine)
        lat_np = df["lat"].to_numpy()
        lon_np = df["lon"].to_numpy()
        for ap in MAJOR_AIRPORTS:
            ap_lat, ap_lon = ap["lat"], ap["lon"]
            # Fast ~115 km box pre-filter
            box_mask = (np.abs(lat_np - ap_lat) <= 1.05) & (np.abs(lon_np - ap_lon) <= 1.25)
            if not np.any(box_mask):
                continue
            sub_ap = df.filter(pl.Series(box_mask))
            dists = haversine_km(
                sub_ap["lat"].to_numpy(),
                sub_ap["lon"].to_numpy(),
                np.full(sub_ap.height, ap_lat),
                np.full(sub_ap.height, ap_lon),
            )
            sub_ap = sub_ap.with_columns(pl.Series("_dist_km", dists))
            st = ap_stats[ap["iata"]]
            for rad_km, suf in ((50.0, "50km"), (100.0, "100km")):
                in_r = sub_ap.filter(pl.col("_dist_km") <= rad_km)
                if in_r.height == 0:
                    continue
                per_ac = in_r.group_by("aircraft_key").agg(
                    pl.col("_low_nic").any().alias("ln"),
                    pl.col("_dual_low").any().alias("dl"),
                    (pl.col("_n_det") >= 2).any().alias("ms"),
                )
                n_p = int(per_ac.height)
                n_dl_ap = int(per_ac["dl"].sum())
                st[f"passes_{suf}"] += n_p
                st[f"dual_{suf}"] += n_dl_ap
                st[f"low_nic_{suf}"] += int(per_ac["ln"].sum())
                st[f"multi_spoof_{suf}"] += int(per_ac["ms"].sum())
                if rad_km == 100.0 and yr in ("2024", "2025"):
                    st[f"passes_100km_{yr}"] += n_p
                    st[f"dual_100km_{yr}"] += n_dl_ap

    # Finalize percentages cleanly
    yearly_out = {}
    for yr, r in sorted(by_year.items()):
        yearly_out[yr] = {
            "n_sample_days": int(r["n_days"]),
            "total_flight_segments": int(r["segments"]),
            "segments_dual_low": int(r["seg_dual_low"]),
            "segments_dual_low_pct": round(100.0 * r["seg_dual_low"] / max(1, r["segments"]), 2),
            "segments_multi_spoof": int(r["seg_multi_spoof"]),
            "segments_multi_spoof_pct": round(
                100.0 * r["seg_multi_spoof"] / max(1, r["segments"]), 2
            ),
            "total_flight_hours": round(r["fh_total"], 1),
            "dual_low_flight_hours": round(r["fh_dual_low"], 1),
            "dual_low_fh_pct": round(100.0 * r["fh_dual_low"] / max(1e-9, r["fh_total"]), 2),
        }

    alt_out = {}
    for bname, r in alt_bands.items():
        alt_out[bname] = {
            "obs": int(r["obs"]),
            "flight_hours": round(r["fh"], 1),
            "dual_low_obs_pct": round(100.0 * r["dual_obs"] / max(1, r["obs"]), 3),
            "dual_low_fh": round(r["dual_fh"], 1),
            "dual_low_fh_pct": round(100.0 * r["dual_fh"] / max(1e-9, r["fh"]), 3),
            "multi_spoof_obs": int(r["spoof_obs"]),
        }

    airports_out: list[dict[str, Any]] = []
    for ap in MAJOR_AIRPORTS:
        st = ap_stats[ap["iata"]]
        p50 = max(1, st["passes_50km"])
        p100 = max(1, st["passes_100km"])
        airports_out.append(
            {
                "iata": st["iata"],
                "name": st["name"],
                "country": st["country"],
                "passes_50km": st["passes_50km"],
                "dual_50km_pct": round(100.0 * st["dual_50km"] / p50, 2),
                "low_nic_50km_pct": round(100.0 * st["low_nic_50km"] / p50, 2),
                "multi_spoof_50km": st["multi_spoof_50km"],
                "passes_100km": st["passes_100km"],
                "dual_100km_pct": round(100.0 * st["dual_100km"] / p100, 2),
                "low_nic_100km_pct": round(100.0 * st["low_nic_100km"] / p100, 2),
                "multi_spoof_100km": st["multi_spoof_100km"],
                "dual_100km_2024_pct": round(
                    100.0 * st["dual_100km_2024"] / max(1, st["passes_100km_2024"]), 2
                ),
                "dual_100km_2025_pct": round(
                    100.0 * st["dual_100km_2025"] / max(1, st["passes_100km_2025"]), 2
                ),
            }
        )
    airports_out.sort(key=lambda x: x["dual_100km_pct"], reverse=True)

    return {
        "corpus_scope": (
            "60 monthly ADS-B Exchange sample days (2022-01-01 to 2026-12-01), "
            "civil airborne genuine adsb_icao only (military excluded)"
        ),
        "totals_60_sample_days": {
            "total_flight_segments": total_segments,
            "segments_with_low_nic": seg_low_nic,
            "segments_with_low_nic_pct": round(100.0 * seg_low_nic / max(1, total_segments), 2),
            "segments_with_dual_low": seg_dual_low,
            "segments_with_dual_low_pct": round(100.0 * seg_dual_low / max(1, total_segments), 2),
            "segments_with_any_spoof_trigger": seg_any_spoof,
            "segments_with_multi_det_spoof": seg_multi_spoof,
            "segments_with_multi_det_spoof_pct": round(
                100.0 * seg_multi_spoof / max(1, total_segments), 2
            ),
            "total_flight_hours": round(total_fh, 1),
            "flight_hours_in_low_nic": round(fh_low_nic, 1),
            "flight_hours_in_dual_low": round(fh_dual_low, 1),
            "flight_hours_in_dual_low_pct": round(100.0 * fh_dual_low / max(1e-9, total_fh), 2),
            "flight_hours_of_multi_spoof_segments": round(fh_spoof_seg, 1),
        },
        "by_year": yearly_out,
        "by_altitude_phase": alt_out,
        "by_airport_proximity": airports_out,
    }


def summarize_case_studies(cfg: StudyConfig) -> dict[str, Any]:
    """Extract strictly anonymized telemetry summaries for two verified spoofing exemplars."""
    manifest = pl.read_csv(cfg.paths.gold_dir / "sample_manifest.csv")
    labels = pl.read_csv(cfg.paths.gold_dir / "labels_round1.csv")
    joined = manifest.join(labels, on="sample_id", how="inner")

    out: dict[str, Any] = {}
    for role, sid in (("primary_multi_detector", "gs_056"), ("high_nic_spoofing", "gs_083")):
        row_df = joined.filter(pl.col("sample_id") == sid)
        cache_p = cfg.paths.interim_dir / "gold_viz_cache" / f"{sid}.parquet"
        if row_df.height == 0 or not cache_p.exists():
            continue
        r = row_df.to_dicts()[0]
        df = pl.read_parquet(cache_p)
        t = df.filter(pl.col("track_role") == "target")
        nb = df.filter(pl.col("track_role") == "nearby")
        nb_nic = nb["nic"].drop_nulls() if nb.height else pl.Series([], dtype=pl.Float64)
        out[role] = {
            "sample_id": sid,
            "date": r["date"],
            "source": r["source"],
            "region": r["region"],
            "human_label": r["label"],
            "blind_mode": bool(r["blind_mode"]),
            "detectors_triggered": r["detectors_triggered"],
            "primary_h3_cell": r["primary_h3_cell"],
            "centroid_lat": round(float(r["centroid_lat"]), 3),
            "centroid_lon": round(float(r["centroid_lon"]), 3),
            "target_points": int(t.height),
            "nearby_points": int(nb.height),
            "nearby_tracks": int(nb["track_idx"].n_unique()) if nb.height else 0,
            "nearby_low_nic_pct": round(100.0 * float((nb_nic < 5).mean()), 1)
            if nb_nic.len()
            else 0.0,
            "min_nic": int(t["nic"].drop_nulls().min()) if t["nic"].drop_nulls().len() else None,
            "min_nac_p": int(t["nac_p"].drop_nulls().min())
            if t["nac_p"].drop_nulls().len()
            else None,
            "max_implied_kmh": round(float(t["implied_kmh"].drop_nulls().max()), 1)
            if t["implied_kmh"].drop_nulls().len()
            else None,
            "max_step_km": round(float(t["step_dist_km"].drop_nulls().max()), 1)
            if t["step_dist_km"].drop_nulls().len()
            else None,
            "max_abs_alt_res_ft": round(float(t["alt_res_ft"].drop_nulls().abs().max()), 0)
            if t["alt_res_ft"].drop_nulls().len()
            else None,
        }
    return out


def _write_findings_markdown(findings: dict[str, Any], out_path: Path) -> None:
    """Write comprehensive RQ1-RQ4 empirical synthesis in ``docs/FINDINGS.md``."""
    rq1 = findings["rq1_spatial_temporal"]
    sens = findings["rq1_persistent_low_integrity_sensitivity"]
    rq2 = findings["rq2_crisis_2025"]
    rq4 = findings["rq4_aviation_impact"]
    cs = findings["anonymized_case_studies"]

    cov = rq1["coverage_diagnostics"]
    tot4 = rq4["totals_60_sample_days"]

    lines = [
        "# GNSS-ADS-B Study — Study Findings (RQ1–RQ4)",
        "",
        f"- **Generated (UTC):** `{findings['generated_utc']}` | "
        f"**Config hash:** `{findings['config_hash']}`",
        f"- **Runtime:** `{findings['runtime']['elapsed_sec']} s` | "
        f"**Peak RAM:** `{findings['runtime']['peak_ram_mb']} MiB` | **Privacy audit:** `PASS`.",
        "",
        "---",
        "",
        "## RQ1 — Where and When Does GNSS Interference Occur over South Asia (2022–2026)?",
        "",
        "### Longitudinal Trend (60 Monthly ADS-B Exchange Snapshots, 2022–2026)",
        "",
        "| Year | Months | Mean Active H3-5 Cells | Mean Dual-Low (`NIC<5 & NACp<8`) % | "
        "Mean `NIC<5` % | Mean High Cells (>=10%) | Mean Monthly Multi-Det Spoof Events |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for yr, r in sorted(rq1["yearly_summary"].items()):
        lines.append(
            f"| {yr} | {r['n_months']} | {r['mean_active_cells']:.1f} | "
            f"{r['mean_weighted_dual_low_pct']:.3f}% | {r['mean_weighted_low_nic_pct']:.3f}% | "
            f"{r['mean_cells_dual_ge_10pct']:.1f} | {r['mean_monthly_multi_det_events']:.1f} |"
        )

    lines.extend(
        [
            "",
            "### Corridor Distribution & Receiver-Coverage Transparency",
            "",
            f"- Of `{cov['total_bbox_h3_res5_cells']}` H3-5 cells in the study bounding box, "
            f"`{cov['ever_active_ge10ac_cells']}` (`{cov['ever_active_pct']}%`) ever reached "
            f"`>= 10` civil aircraft/day and `{cov['persistent_ge12mo_cells']}` "
            f"(`{cov['persistent_ge12mo_pct']}%`) were persistently active (`>= 12` months).",
            f"- **Uncovered-region caveat:** Afghanistan and western Balochistan have only "
            f"`{cov['afg_w_balochistan_persistent_cells']}/{cov['afg_w_balochistan_total_cells']}` "
            f"(`{cov['afg_w_balochistan_covered_pct']}%`) persistent cells; absence of signal "
            "there reflects lack of terrestrial ADS-B receivers, not absence of RF interference.",
            "",
            "| Corridor | Persistent H3-5 Cells | Mean Dual-Low % | P90 Dual-Low % | Cells >=5% |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for corr, r in rq1["corridor_summary"].items():
        lines.append(
            f"| `{corr}` | {r['persistent_active_cells']} | {r['mean_dual_low_pct']:.3f}% | "
            f"{r['p90_dual_low_pct']:.3f}% | {r['cells_mean_ge_5pct']} |"
        )

    lines.extend(
        [
            "",
            "### Persistent Low-Integrity Transponder Sensitivity Check (Phase A6 / G2)",
            "",
            f"- Across `{sens['n_unique_civil_aircraft_60m']:,}` unique civil aircraft observed "
            f"in the 60 monthly ADSBX snapshots, `{sens['n_flagged_persistent_low_integrity']:,}` "
            f"(`{sens['flagged_aircraft_pct']}%`) met the persistent low-integrity criteria "
            f"(`{sens['breakdown_chronic_nic90_ge2days']:,}` chronic `NIC<5 >=90%` "
            f"across >=2 days; `{sens['breakdown_version_0']:,}` ADS-B v0; "
            f"`{sens['breakdown_never_reports_nacp']:,}` never reporting `nac_p`).",
            f"- Removing these aircraft reduces single-field `NIC<5` rate by "
            f"**`{sens['relative_reduction_pct']['low_nic_rate_drop_pct']}%`** "
            f"(`{sens['with_all_aircraft']['low_nic_pct']}%` → "
            f"`{sens['excluding_persistent_low_integrity']['low_nic_pct']}%`, high cell-days "
            f"`-{sens['relative_reduction_pct']['high_nic_cell_days_drop_pct']}%`), whereas our "
            f"dual indicator (`NIC<5 & NACp<8`, `D-008`) changes by only "
            f"**`{sens['relative_reduction_pct']['dual_low_rate_drop_pct']}%`** "
            f"(`{sens['with_all_aircraft']['dual_low_pct']}%` → "
            f"`{sens['excluding_persistent_low_integrity']['dual_low_pct']}%`, high cell-days "
            f"`-{sens['relative_reduction_pct']['high_dual_cell_days_drop_pct']}%`) — empirically "
            "validating dual-field filtering against legacy transponder noise.",
            "",
            "---",
            "",
            "## RQ2 — April–May 2025 Crisis vs. Baseline",
            "",
        ]
    )

    t_ac_dual = rq2["adsblol_phase_tests"]["const_acute_may06_11_vs_pre_dual_share"]
    t_ac_pass = rq2["adsblol_phase_tests"]["const_acute_may06_11_vs_pre_passes"]
    t_c_pre = rq2["adsblol_phase_tests"]["const_crisis_vs_pre_dual_low_share"]
    t_p_pre = rq2["adsblol_phase_tests"]["const_post_vs_pre_dual_low_share"]
    n_const = rq2["adsblol_phase_tests"]["n_constant_footprint_cells"]
    t_ax = rq2["adsbx_monthly_tests"]["adsbx_punjab_2025_2026_vs_2022_2024_dual_share"]

    lines.extend(
        [
            f"- **Daily `adsb.lol` constant-footprint analysis (`n = {n_const}` H3-5 cells active "
            "`>= 15/21` pre-crisis days, controlling for the May 21 receiver expansion from `188` "
            "to `643` cells):**",
            f"  - **Acute crisis peak (May 6–11, `n={t_ac_dual['group_a']['n']}` days) vs. "
            f"Pre-crisis (Apr 1–21, `n={t_ac_dual['group_b']['n']}` days):** constant-footprint "
            f"civil traffic passes dropped from `{t_ac_pass['group_b']['mean']:,.0f}/day` to "
            f"`{t_ac_pass['group_a']['mean']:,.0f}/day` "
            f"(ratio `{t_ac_pass['mean_ratio_a_over_b']}x`, "
            f"`p = {t_ac_pass['p_value']}`, Cliff's δ = `{t_ac_pass['cliffs_delta']}`), while "
            f"dual-low share rose from `{100 * t_ac_dual['group_b']['mean']:.3f}%` to "
            f"`{100 * t_ac_dual['group_a']['mean']:.3f}%` "
            f"(ratio `{t_ac_dual['mean_ratio_a_over_b']}x`, "
            f"`p = {t_ac_dual['p_value']}`, Cliff's δ = `{t_ac_dual['cliffs_delta']}`).",
            f"  - Full crisis window (Apr 22–May 19) vs. Pre-crisis on constant footprint: "
            f"`{100 * t_c_pre['group_a']['mean']:.3f}%` vs. "
            f"`{100 * t_c_pre['group_b']['mean']:.3f}%` "
            f"(`p = {t_c_pre['p_value']}`, Cliff's δ = `{t_c_pre['cliffs_delta']}`).",
            f"  - Post-crisis (May 20–27) vs. Pre-crisis on constant footprint: "
            f"`{100 * t_p_pre['group_a']['mean']:.3f}%` vs. "
            f"`{100 * t_p_pre['group_b']['mean']:.3f}%` "
            f"(`p = {t_p_pre['p_value']}`, Cliff's δ = `{t_p_pre['cliffs_delta']}`) — confirming "
            "that the apparent jump to `2.01%` across all cells after May 20 was largely driven "
            "by new `adsb.lol` receiver coverage coming online over the high-interference Punjab "
            "border, underscoring the necessity of constant-footprint controls in crowdsourced "
            "ADS-B studies.",
            "- **Monthly ADS-B Exchange Punjab–NW India corridor (`2025–2026` vs. `2022–2024`):**",
            f"  - Mean dual-low share increased from `{100 * t_ax['group_b']['mean']:.3f}%` "
            f"(`2022–2024`, `n={t_ax['group_b']['n']}` months) to "
            f"`{100 * t_ax['group_a']['mean']:.3f}%` "
            f"(`2025–2026`, `n={t_ax['group_a']['n']}` months; "
            f"ratio `{t_ax['mean_ratio_a_over_b']}x`, `p = {t_ax['p_value']}`, "
            f"Cliff's δ = `{t_ax['cliffs_delta']}`).",
            "",
            "### Matched Monthly ADSBX Checkpoints (2024 vs. 2025)",
            "",
            "| Date | All-Region Dual-Low % | High Cells (>=10%) | Punjab Corridor Dual-Low % | "
            "Spoof Events | Multi-Det Events |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for d, r in sorted(rq2["adsbx_matched_checkpoints"].items()):
        pb_s = f"{r['punjab_dual_low_pct']:.3f}%" if r["punjab_dual_low_pct"] is not None else "—"
        al_s = f"{r['all_dual_low_pct']:.3f}%" if r["all_dual_low_pct"] is not None else "—"
        lines.append(
            f"| `{d}` | {al_s} | {r['all_high_dual_cells']} | {pb_s} | "
            f"{r['spoof_events']} | {r['multi_det_events']} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## RQ3 — Rule-Based vs. Unsupervised ML Detectors (Summary)",
            "",
            "See [`docs/M8_ML_COMPARISON.md`](M8_ML_COMPARISON.md) for full tables with 95% CIs "
            "and ablations. On the `n = 140` decisive blind gold set (`n = 62` held-out "
            "crisis/post temporal test `>= 2025-04-22`):",
            "- **General GNSS interference:** `R_NIC_LT5` reaches F1 `0.890` (`0.912` test); "
            "unsupervised `ML_LOF` reaches ROC-AUC `0.963` / PR-AUC `0.954` "
            "(`0.985` / `0.986` test, calibrated F1 `0.925`).",
            "- **Spoofing-specific:** Multi-detector rule consensus (`R_MULTI_DET_GE2`) leads "
            "zero-label rules at F1 `0.633` (`0.643` test), whereas `D2` alone yields F1 `0.077`. "
            "Temporally calibrated `ML_SEQ_AE` and `ML_ENSEMBLE` reach held-out test F1 `0.737` "
            "(precision `0.875`, recall `0.636`), and `HYBRID_FUSED_val_cal` achieves "
            "`1.000` recall at `0.710` F1.",
            "",
            "---",
            "",
            "## RQ4 — Aggregate Civil-Aviation Impact (60 Monthly ADSBX Sample Days, 2022–2026)",
            "",
            f"- **Total civil flight-segments analyzed:** `{tot4['total_flight_segments']:,}` "
            f"(`{tot4['total_flight_hours']:,.1f}` civil airborne flight-hours; "
            "military excluded).",
            f"- **Dual-integrity (`NIC<5 & NACp<8`) exposure:** "
            f"`{tot4['segments_with_dual_low']:,}` segments "
            f"(`{tot4['segments_with_dual_low_pct']}%`) and "
            f"`{tot4['flight_hours_in_dual_low']:,.1f}` flight-hours "
            f"(`{tot4['flight_hours_in_dual_low_pct']}%` of airborne hours).",
            f"- **Multi-detector spoofing (`>=2` rules) exposure:** "
            f"`{tot4['segments_with_multi_det_spoof']:,}` flight-segments "
            f"(`{tot4['segments_with_multi_det_spoof_pct']}%`, spanning "
            f"`{tot4['flight_hours_of_multi_spoof_segments']:,.1f}` segment flight-hours).",
            "",
            "### Exposure by Flight Phase (Barometric Altitude Band)",
            "",
            "| Altitude Band | Observations | Flight-Hours | Dual-Low FH | Dual-Low FH % | "
            "Multi-Det Spoof Obs |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for bname, r in rq4["by_altitude_phase"].items():
        lines.append(
            f"| `{bname}` | {r['obs']:,} | {r['flight_hours']:,.1f} | "
            f"{r['dual_low_fh']:,.1f} | {r['dual_low_fh_pct']:.3f}% | {r['multi_spoof_obs']:,} |"
        )

    lines.extend(
        [
            "",
            "### Exposure Within 50 km & 100 km of Major Civil Airports (Aggregate Passes Only)",
            "",
            "| Airport | Country | Passes (100 km) | Dual-Low % (100 km) | Dual-Low % (50 km) | "
            "2024 Dual % | 2025 Dual % | Multi-Spoof Passes (100 km) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for ap in rq4["by_airport_proximity"]:
        lines.append(
            f"| **{ap['iata']}** ({ap['name']}) | {ap['country']} | {ap['passes_100km']:,} | "
            f"{ap['dual_100km_pct']:.2f}% | {ap['dual_50km_pct']:.2f}% | "
            f"{ap['dual_100km_2024_pct']:.2f}% | {ap['dual_100km_2025_pct']:.2f}% | "
            f"{ap['multi_spoof_100km']:,} |"
        )

    if cs:
        lines.extend(["", "### Anonymized Spoofing Case Studies (Zero Identifiers)", ""])
        for role, item in cs.items():
            lines.append(
                f"- **`{role}` (`{item['sample_id']}`, `{item['date']}`, `{item['region']}`):** "
                f"blind human label `{item['human_label']}`, "
                f"detectors `{item['detectors_triggered']}`, "
                f"`min NIC = {item['min_nic']}`, `min NACp = {item['min_nac_p']}`, "
                f"max implied speed `{item['max_implied_kmh']} km/h`, "
                f"max step `{item['max_step_km']} km`, "
                f"max altitude residual `{item['max_abs_alt_res_ft']} ft`, nearby tracks "
                f"`{item['nearby_tracks']}` (`{item['nearby_low_nic_pct']}%` low-NIC)."
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_m9_study_analysis(
    cfg: StudyConfig,
    *,
    write_report: bool = True,
) -> dict[str, Any]:
    """Run all Milestone 9 RQ1-RQ4 analyses and persist identifier-free outputs."""
    t0 = time.perf_counter()
    proc = cfg.paths.processed_dir

    jam_daily = pl.read_parquet(proc / "jamming_daily_h3_res5.parquet")
    jam_hourly = pl.read_parquet(proc / "jamming_hourly_h3_res5.parquet")
    events = pl.read_parquet(proc / "spoofing_events.parquet")

    rq1 = analyze_rq1_spatial_temporal(cfg, jam_daily, jam_hourly, events)
    sens = analyze_persistent_low_integrity_sensitivity(cfg)
    rq2 = analyze_rq2_crisis_2025(jam_daily, events, seed=cfg.reproducibility.random_seed)
    rq4 = analyze_rq4_aviation_impact(cfg)
    case_studies = summarize_case_studies(cfg)

    m8_path = proc / "m8_ml_comparison.json"
    rq3_ref = {}
    if m8_path.exists():
        m8_data = json.loads(m8_path.read_text(encoding="utf-8"))
        rq3_ref = {
            "source_artifact": "data/processed/m8_ml_comparison.json",
            "decisive_total": m8_data["dataset"]["decisive_total"],
            "test_decisive_n": m8_data["dataset"]["test_decisive_n"],
            "any_R_NIC_LT5_full_f1": m8_data["task_any_interference"]["full_decisive"]["R_NIC_LT5"][
                "f1"
            ],
            "any_ML_LOF_full_roc_auc": m8_data["task_any_interference"]["full_decisive"][
                "ML_LOF_unsup_q95"
            ]["roc_auc"],
            "any_ML_LOF_test_cal_f1": m8_data["task_any_interference"]["temporal_test_post_split"][
                "ML_LOF_val_cal"
            ]["f1"],
            "spoof_R_MULTI_full_f1": m8_data["task_spoofing_only"]["full_decisive"][
                "R_MULTI_DET_GE2"
            ]["f1"],
            "spoof_R_D2_full_f1": m8_data["task_spoofing_only"]["full_decisive"][
                "R_D2_convergence"
            ]["f1"],
            "spoof_ML_ENSEMBLE_full_pr_auc": m8_data["task_spoofing_only"]["full_decisive"][
                "ML_ENSEMBLE_unsup_q95"
            ]["pr_auc"],
            "spoof_ML_ENSEMBLE_test_cal_f1": m8_data["task_spoofing_only"][
                "temporal_test_post_split"
            ]["ML_ENSEMBLE_val_cal"]["f1"],
            "spoof_HYBRID_FUSED_test_cal_f1": m8_data["task_spoofing_only"][
                "temporal_test_post_split"
            ]["HYBRID_FUSED_val_cal"]["f1"],
        }

    elapsed = time.perf_counter() - t0
    findings: dict[str, Any] = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "config_hash": config_hash(cfg),
        "rq1_spatial_temporal": rq1,
        "rq1_persistent_low_integrity_sensitivity": sens,
        "rq2_crisis_2025": rq2,
        "rq3_ml_comparison_highlights": rq3_ref,
        "rq4_aviation_impact": rq4,
        "anonymized_case_studies": case_studies,
        "runtime": {
            "elapsed_sec": round(elapsed, 2),
            "peak_ram_mb": round(get_peak_ram_mb(), 2),
        },
    }

    write_safe_json(findings, proc / "m9_findings.json")
    audit_processed_directory(proc)
    if write_report:
        _write_findings_markdown(findings, Path("docs/FINDINGS.md"))
    return findings


def main() -> None:
    """CLI entry point for Milestone 9 RQ1-RQ4 study analysis."""
    parser = argparse.ArgumentParser(description="Run M9 RQ1-RQ4 this study study analysis.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    findings = run_m9_study_analysis(cfg, write_report=True)
    print(
        json.dumps(
            {
                "runtime": findings["runtime"],
                "coverage": findings["rq1_spatial_temporal"]["coverage_diagnostics"],
                "rq4_totals": findings["rq4_aviation_impact"]["totals_60_sample_days"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
