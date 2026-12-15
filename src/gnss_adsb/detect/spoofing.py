"""Milestone 6 spoofing detectors (D1-D5) and identifier-free event aggregation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import h3
import numpy as np
import polars as pl
from sklearn.cluster import DBSCAN

from gnss_adsb.clean.privacy import audit_processed_directory, write_safe_json, write_safe_parquet
from gnss_adsb.config import SpoofingConfig, StudyConfig, config_hash, load_config
from gnss_adsb.detect.mlat_check import EARTH_RADIUS_KM, detect_mlat_disagreement, haversine_km
from gnss_adsb.parse.schema import get_peak_ram_mb

KNOTS_TO_KMH = 1.852
EVENT_GROUP_WINDOW_SEC = 900.0  # 15-minute spatiotemporal event grouping window


def detect_d1_kinematic(
    df_clean: pl.DataFrame,
    *,
    max_implied_speed_kmh: float = 1200.0,
    speed_mismatch_kmh: float = 250.0,
    min_dt_sec: float = 2.0,
    teleport_dist_km: float = 25.0,
    teleport_max_dt_sec: float = 60.0,
) -> pl.DataFrame:
    """D1: Flag physically impossible implied speeds, teleport jumps, or speed mismatches.

    Operates strictly within ``(aircraft_key, segment_id)`` so track gaps never induce
    spurious velocity spikes. Ignores sub-2-second receiver timestamp jitter unless a
    massive instantaneous position jump (>= ``teleport_dist_km``) occurs.
    """
    if df_clean.height == 0:
        return df_clean.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("step_dist_km"),
            pl.lit(None, dtype=pl.Float64).alias("implied_speed_kmh"),
            pl.lit(None, dtype=pl.Float64).alias("speed_mismatch_kmh"),
            pl.lit(False).alias("d1_kinematic"),
        )

    ordered = df_clean.sort(["aircraft_key", "segment_id", "timestamp_utc"]).with_columns(
        pl.col("lat").shift(1).over(["aircraft_key", "segment_id"]).alias("_prev_lat"),
        pl.col("lon").shift(1).over(["aircraft_key", "segment_id"]).alias("_prev_lon"),
        (
            pl.col("timestamp_utc")
            .diff()
            .over(["aircraft_key", "segment_id"])
            .dt.total_milliseconds()
            .cast(pl.Float64)
            / 1000.0
        ).alias("_seg_dt_sec"),
    )

    lat = ordered["lat"].to_numpy()
    lon = ordered["lon"].to_numpy()
    prev_lat = ordered["_prev_lat"].to_numpy()
    prev_lon = ordered["_prev_lon"].to_numpy()
    dt = ordered["_seg_dt_sec"].to_numpy()
    gs_kt = ordered["gs"].to_numpy()

    valid = (~np.isnan(prev_lat)) & (~np.isnan(prev_lon)) & (~np.isnan(dt)) & (dt > 0.0)
    dist_km = np.full(ordered.height, np.nan, dtype=np.float64)
    dist_km[valid] = haversine_km(prev_lat[valid], prev_lon[valid], lat[valid], lon[valid])

    implied_kmh = np.full(ordered.height, np.nan, dtype=np.float64)
    ok_dt = valid & (dt >= min_dt_sec)
    implied_kmh[ok_dt] = 3600.0 * dist_km[ok_dt] / dt[ok_dt]

    rep_kmh = gs_kt * KNOTS_TO_KMH
    mismatch_kmh = np.full(ordered.height, np.nan, dtype=np.float64)
    ok_mis = ok_dt & (~np.isnan(rep_kmh)) & (dt >= 5.0) & (dt <= 300.0) & (dist_km >= 3.0)
    mismatch_kmh[ok_mis] = np.abs(implied_kmh[ok_mis] - rep_kmh[ok_mis])

    flag_speed = ok_dt & (implied_kmh > max_implied_speed_kmh)
    flag_teleport = valid & (dt <= teleport_max_dt_sec) & (dist_km >= teleport_dist_km)
    flag_mismatch = ok_mis & (mismatch_kmh > speed_mismatch_kmh)
    d1_flag = flag_speed | flag_teleport | flag_mismatch

    return ordered.drop(["_prev_lat", "_prev_lon", "_seg_dt_sec"]).with_columns(
        pl.Series("step_dist_km", dist_km, dtype=pl.Float64).fill_nan(None),
        pl.Series("implied_speed_kmh", implied_kmh, dtype=pl.Float64).fill_nan(None),
        pl.Series("speed_mismatch_kmh", mismatch_kmh, dtype=pl.Float64).fill_nan(None),
        pl.Series("d1_kinematic", d1_flag, dtype=pl.Boolean),
    )


def detect_d3_altitude(
    df_clean: pl.DataFrame,
    *,
    alt_divergence_ft: float = 2500.0,
    min_alt_baro_ft: float = 5000.0,
) -> pl.DataFrame:
    """D3: Flag geometric vs. barometric altitude divergence after ISA band detrending.

    Subtracts the per-5,000-ft barometric altitude-band median of ``alt_geom - alt_baro``
    (Decision ``D-009``) so seasonal South Asian summer atmospheric offsets (~2,000 ft)
    do not cause widespread false alarms while true GNSS vertical spoofing stands out.
    """
    if df_clean.height == 0:
        return df_clean.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("alt_residual_ft"),
            pl.lit(False).alias("d3_altitude"),
        )

    valid_expr = (
        pl.col("is_genuine_adsb")
        & pl.col("alt_baro").is_not_null()
        & pl.col("alt_geom").is_not_null()
        & (pl.col("alt_baro") >= min_alt_baro_ft)
    )
    with_diff = df_clean.with_columns(
        pl.when(valid_expr).then(pl.col("alt_geom") - pl.col("alt_baro")).alias("_alt_diff"),
        ((pl.col("alt_baro") / 5000.0).floor() * 5000.0).alias("_alt_band"),
    )

    valid_diffs = with_diff.filter(pl.col("_alt_diff").is_not_null())
    if valid_diffs.height == 0:
        return df_clean.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("alt_residual_ft"),
            pl.lit(False).alias("d3_altitude"),
        )

    global_med = float(valid_diffs["_alt_diff"].median() or 0.0)
    band_stats = (
        valid_diffs.group_by("_alt_band")
        .agg(
            pl.col("_alt_diff").median().alias("_band_med"),
            pl.len().alias("_band_n"),
        )
        .with_columns(
            pl.when(pl.col("_band_n") >= 20)
            .then(pl.col("_band_med"))
            .otherwise(pl.lit(global_med))
            .alias("_ref_med")
        )
        .select(["_alt_band", "_ref_med"])
    )

    joined = with_diff.join(band_stats, on="_alt_band", how="left").with_columns(
        pl.when(pl.col("_alt_diff").is_not_null())
        .then((pl.col("_alt_diff") - pl.col("_ref_med").fill_null(global_med)).abs())
        .alias("alt_residual_ft")
    )
    return joined.drop(["_alt_diff", "_alt_band", "_ref_med"]).with_columns(
        (pl.col("alt_residual_ft").is_not_null() & (pl.col("alt_residual_ft") > alt_divergence_ft))
        .fill_null(False)
        .alias("d3_altitude")
    )


def _circular_track_dispersion_deg(tracks_deg: np.ndarray) -> float:
    """Return angular dispersion proxy in degrees (0 = identical headings, 180 = opposing)."""
    valid = tracks_deg[~np.isnan(tracks_deg)]
    if valid.size < 2:
        return 0.0
    rad = np.radians(valid)
    r_bar = math.hypot(float(np.mean(np.cos(rad))), float(np.mean(np.sin(rad))))
    # Convert resultant length r_bar in [0, 1] to approximate angular spread in degrees
    return math.degrees(math.acos(max(-1.0, min(1.0, r_bar)))) * 2.0


def detect_d2_convergence(
    df_with_flags: pl.DataFrame,
    *,
    cluster_radius_km: float = 15.0,
    cluster_time_window_sec: int = 120,
    cluster_min_aircraft: int = 3,
    min_cruise_alt_ft: float = 10_000.0,
    tight_collapse_km: float = 5.0,
) -> pl.DataFrame:
    """D2: Flag spatiotemporal DBSCAN convergence clusters of unrelated aircraft.

    Runs DBSCAN (Haversine metric) across overlapping time windows to identify groups of
    >= ``cluster_min_aircraft`` distinct aircraft converging on the same false location
    while exhibiting inconsistent flight parameters (heading/altitude/speed divergence
    at tight range or co-occurring NIC/D1/D3 anomalies), avoiding routine low-altitude
    airport approach congestion.
    """
    n = df_with_flags.height
    if n == 0:
        return df_with_flags.with_columns(pl.lit(False).alias("d2_convergence"))

    flagged = np.zeros(n, dtype=bool)
    indexed = df_with_flags.with_row_index("_row_idx")
    # Candidate pool: genuine ADS-B either at cruise altitude or already showing anomaly/low-NIC
    cand = indexed.filter(
        pl.col("is_genuine_adsb")
        & pl.col("aircraft_key").is_not_null()
        & (
            (pl.col("alt_baro").fill_null(0.0) >= min_cruise_alt_ft)
            | (pl.col("nic").fill_null(8) < 5)
            | pl.col("d1_kinematic")
            | pl.col("d3_altitude")
        )
    )
    if cand.height < cluster_min_aircraft:
        return df_with_flags.with_columns(pl.Series("d2_convergence", flagged, dtype=pl.Boolean))

    eps_rad = cluster_radius_km / EARTH_RADIUS_KM
    win_ms = int(cluster_time_window_sec * 1000)
    half_ms = win_ms // 2
    ts_ms_all = cand["timestamp_utc"].cast(pl.Int64).to_numpy()

    for offset_ms in (0, half_ms):
        bin_ids = (ts_ms_all + offset_ms) // win_ms
        cand_binned = cand.with_columns(pl.Series("_tbin", bin_ids, dtype=pl.Int64))
        for part in cand_binned.partition_by("_tbin", maintain_order=False):
            if part.height < cluster_min_aircraft:
                continue
            if part["aircraft_key"].n_unique() < cluster_min_aircraft:
                continue

            # Reduce to one point per aircraft in this time window (latest ping)
            per_ac = part.sort("timestamp_utc").unique(subset=["aircraft_key"], keep="last")
            if per_ac.height < cluster_min_aircraft:
                continue

            coords_rad = np.radians(per_ac.select(["lat", "lon"]).to_numpy())
            labels = DBSCAN(
                eps=eps_rad, min_samples=cluster_min_aircraft, metric="haversine"
            ).fit_predict(coords_rad)

            for lbl in set(labels):
                if lbl < 0:
                    continue
                mask = labels == lbl
                cluster_ac = per_ac.filter(pl.Series(mask))
                if cluster_ac.height < cluster_min_aircraft:
                    continue

                lats = cluster_ac["lat"].to_numpy()
                lons = cluster_ac["lon"].to_numpy()
                c_lat, c_lon = float(np.mean(lats)), float(np.mean(lons))
                max_rad_km = float(np.max(haversine_km(c_lat, c_lon, lats, lons)))

                tracks = cluster_ac["track"].cast(pl.Float64).fill_null(np.nan).to_numpy()
                track_disp = _circular_track_dispersion_deg(tracks)
                alts = cluster_ac["alt_baro"].drop_nulls().to_numpy()
                alt_spread = float(np.max(alts) - np.min(alts)) if alts.size >= 2 else 0.0
                gs_vals = cluster_ac["gs"].drop_nulls().to_numpy()
                gs_spread = float(np.max(gs_vals) - np.min(gs_vals)) if gs_vals.size >= 2 else 0.0

                n_anom_ac = int(
                    cluster_ac.filter(
                        (pl.col("nic").fill_null(8) < 5)
                        | pl.col("d1_kinematic")
                        | pl.col("d3_altitude")
                    ).height
                )

                # Inconsistent parameters criterion distinguishing spoofing from normal airways
                tight_inconsistent = (max_rad_km <= tight_collapse_km) and (
                    track_disp >= 45.0 or alt_spread >= 3000.0 or gs_spread >= 100.0
                )
                anomaly_backed = n_anom_ac >= 2 and (
                    track_disp >= 30.0 or alt_spread >= 2000.0 or max_rad_km <= tight_collapse_km
                )

                if tight_inconsistent or anomaly_backed:
                    ac_keys = set(cluster_ac["aircraft_key"].to_list())
                    hit_indices = part.filter(pl.col("aircraft_key").is_in(ac_keys))[
                        "_row_idx"
                    ].to_numpy()
                    flagged[hit_indices] = True

    return df_with_flags.with_columns(pl.Series("d2_convergence", flagged, dtype=pl.Boolean))


def _dead_reckon_latlon(
    lat_deg: float, lon_deg: float, gs_kt: float, track_deg: float, dt_sec: float
) -> tuple[float, float]:
    """Project position forward along a great-circle rhumb approximation."""
    dist_km = (gs_kt * KNOTS_TO_KMH) * (dt_sec / 3600.0)
    ang_dist = dist_km / EARTH_RADIUS_KM
    lat1 = math.radians(lat_deg)
    lon1 = math.radians(lon_deg)
    brng = math.radians(track_deg)
    lat2 = math.asin(
        math.sin(lat1) * math.cos(ang_dist) + math.cos(lat1) * math.sin(ang_dist) * math.cos(brng)
    )
    lon2 = lon1 + math.atan2(
        math.sin(brng) * math.sin(ang_dist) * math.cos(lat1),
        math.cos(ang_dist) - math.sin(lat1) * math.sin(lat2),
    )
    return math.degrees(lat2), math.degrees(lon2)


def detect_d5_integrity_sequence(
    df_clean: pl.DataFrame,
    *,
    nic_low_threshold: int = 5,
    nic_recovery_threshold: int = 7,
    recovery_offset_km: float = 10.0,
    max_implied_speed_kmh: float = 1200.0,
    max_sequence_duration_sec: float = 1800.0,
) -> pl.DataFrame:
    """D5: Flag integrity-drop followed by recovery with an anomalous position offset.

    Tracks each ``(aircraft_key, segment_id)`` from a healthy state (``nic >= 7``),
    through a degraded state (``nic < 5`` or ``nac_p < 8`` or ``gps_ok_before`` present),
    to a recovered state (``nic >= 7``). Flags recovery when the actual position deviates
    from the dead-reckoned pre-drop projection by more than ``recovery_offset_km`` (or
    exceeds ``max_implied_speed_kmh``).
    """
    n = df_clean.height
    if n == 0:
        return df_clean.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("recovery_offset_km"),
            pl.lit(False).alias("d5_integrity_seq"),
        )

    indexed = df_clean.with_row_index("_row_idx")
    offsets = np.full(n, np.nan, dtype=np.float64)
    flags = np.zeros(n, dtype=bool)

    genuine = indexed.filter(pl.col("is_genuine_adsb") & pl.col("aircraft_key").is_not_null())
    if genuine.height == 0:
        return df_clean.with_columns(
            pl.Series("recovery_offset_km", offsets, dtype=pl.Float64).fill_nan(None),
            pl.Series("d5_integrity_seq", flags, dtype=pl.Boolean),
        )

    ordered = genuine.sort(["aircraft_key", "segment_id", "timestamp_utc"])
    cols = ordered.select(
        [
            "_row_idx",
            "aircraft_key",
            "segment_id",
            pl.col("timestamp_utc").cast(pl.Int64).alias("ts_ms"),
            "lat",
            "lon",
            "gs",
            "track",
            "nic",
            "nac_p",
            "gps_ok_before",
        ]
    )

    prev_key: tuple[str, int] | None = None
    last_healthy: tuple[int, float, float, float | None, float | None] | None = None
    in_drop = False
    drop_indices: list[int] = []

    for row in cols.iter_rows():
        r_idx, ac_key, seg_id, ts_ms, lat, lon, gs, track, nic, nac_p, gps_ok = row
        cur_key = (ac_key, seg_id)
        if cur_key != prev_key:
            prev_key = cur_key
            last_healthy = None
            in_drop = False
            drop_indices = []

        is_low = (
            (nic is not None and nic < nic_low_threshold)
            or (nac_p is not None and nac_p < 8)
            or (gps_ok is not None)
        )
        is_healthy = (nic is not None and nic >= nic_recovery_threshold) and not is_low

        if is_healthy:
            if in_drop and last_healthy is not None:
                t0_ms, lat0, lon0, gs0, trk0 = last_healthy
                dt_sec = (ts_ms - t0_ms) / 1000.0
                if 2.0 <= dt_sec <= max_sequence_duration_sec:
                    direct_km = float(haversine_km(lat0, lon0, lat, lon))
                    implied_kmh = 3600.0 * direct_km / dt_sec
                    if gs0 is not None and trk0 is not None and gs0 > 50.0:
                        exp_lat, exp_lon = _dead_reckon_latlon(lat0, lon0, gs0, trk0, dt_sec)
                        offset = float(haversine_km(exp_lat, exp_lon, lat, lon))
                    else:
                        offset = direct_km
                    if offset > recovery_offset_km or implied_kmh > max_implied_speed_kmh:
                        offsets[r_idx] = offset
                        flags[r_idx] = True
                        for d_i in drop_indices:
                            flags[d_i] = True
            last_healthy = (ts_ms, lat, lon, gs, track)
            in_drop = False
            drop_indices = []
        elif is_low and last_healthy is not None:
            in_drop = True
            drop_indices.append(r_idx)

    return df_clean.with_columns(
        pl.Series("recovery_offset_km", offsets, dtype=pl.Float64).fill_nan(None),
        pl.Series("d5_integrity_seq", flags, dtype=pl.Boolean),
    )


def run_detectors_on_partition(
    df_clean: pl.DataFrame,
    spoof_cfg: SpoofingConfig,
    nic_threshold: int = 5,
) -> pl.DataFrame:
    """Run all five detectors (D1-D5) on one cleaned partition and return flagged DataFrame."""
    df = detect_d1_kinematic(
        df_clean,
        max_implied_speed_kmh=spoof_cfg.max_implied_speed_kmh,
        speed_mismatch_kmh=spoof_cfg.speed_mismatch_kmh,
        min_dt_sec=spoof_cfg.d1_min_dt_sec,
        teleport_dist_km=spoof_cfg.teleport_dist_km,
        teleport_max_dt_sec=spoof_cfg.teleport_max_dt_sec,
    )
    df = detect_d3_altitude(
        df,
        alt_divergence_ft=spoof_cfg.alt_divergence_ft,
        min_alt_baro_ft=spoof_cfg.alt_min_baro_ft,
    )
    df = detect_d2_convergence(
        df,
        cluster_radius_km=spoof_cfg.cluster_radius_km,
        cluster_time_window_sec=spoof_cfg.cluster_time_window_sec,
        cluster_min_aircraft=spoof_cfg.cluster_min_aircraft,
    )
    d4_df = detect_mlat_disagreement(
        df,
        disagreement_km=spoof_cfg.mlat_disagreement_km,
        max_time_diff_sec=spoof_cfg.mlat_max_time_diff_sec,
    )
    if d4_df.height > 0:
        df = df.join(
            d4_df.unique(subset=["aircraft_key", "timestamp_utc"], keep="first"),
            on=["aircraft_key", "timestamp_utc"],
            how="left",
        ).with_columns(pl.col("d4_mlat").fill_null(False))
    else:
        df = df.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("mlat_dist_km"),
            pl.lit(False).alias("d4_mlat"),
        )

    df = detect_d5_integrity_sequence(
        df,
        nic_low_threshold=nic_threshold,
        nic_recovery_threshold=spoof_cfg.d5_nic_recovery_threshold,
        recovery_offset_km=spoof_cfg.d5_recovery_offset_km,
        max_implied_speed_kmh=spoof_cfg.max_implied_speed_kmh,
        max_sequence_duration_sec=spoof_cfg.d5_max_sequence_duration_sec,
    )
    return df.with_columns(
        (
            pl.col("d1_kinematic")
            | pl.col("d2_convergence")
            | pl.col("d3_altitude")
            | pl.col("d4_mlat")
            | pl.col("d5_integrity_seq")
        ).alias("any_spoof_flag")
    )


def aggregate_spoofing_events(
    df_flagged: pl.DataFrame,
    date_iso: str,
    source_name: str,
    *,
    time_window_sec: float = EVENT_GROUP_WINDOW_SEC,
) -> pl.DataFrame:
    """Group point-level triggers into identifier-free spatiotemporal spoofing events.

    Triggers within the same or k-ring=1 adjacent H3 res-5 cells and within
    ``time_window_sec`` are merged into one event. Output contains ZERO aircraft
    identifiers (strictly counts and spatial/detector summaries).
    """
    event_schema: dict[str, pl.DataType] = {
        "event_id": pl.Utf8,
        "date": pl.Utf8,
        "source": pl.Utf8,
        "start_utc": pl.Datetime("ms", "UTC"),
        "end_utc": pl.Datetime("ms", "UTC"),
        "duration_sec": pl.Float64,
        "primary_h3_cell": pl.Utf8,
        "h3_cells": pl.Utf8,
        "n_h3_cells": pl.Int32,
        "centroid_lat": pl.Float64,
        "centroid_lon": pl.Float64,
        "d1_kinematic": pl.Boolean,
        "d2_convergence": pl.Boolean,
        "d3_altitude": pl.Boolean,
        "d4_mlat": pl.Boolean,
        "d5_integrity_seq": pl.Boolean,
        "n_detectors_triggered": pl.Int8,
        "severity": pl.Utf8,
        "n_aircraft_affected": pl.Int32,
        "trigger_points": pl.Int32,
        "max_implied_speed_kmh": pl.Float64,
        "max_alt_residual_ft": pl.Float64,
        "max_mlat_dist_km": pl.Float64,
        "max_recovery_offset_km": pl.Float64,
        "min_nic": pl.Int16,
    }

    hits = df_flagged.filter(pl.col("any_spoof_flag")).sort("timestamp_utc")
    if hits.height == 0:
        return pl.DataFrame(schema=event_schema)

    win_ms = int(time_window_sec * 1000)
    # Lightweight union-find across spatiotemporal neighbors (k-ring=1 H3 cells within win_ms)
    records = hits.select(
        [
            pl.col("timestamp_utc").cast(pl.Int64).alias("ts_ms"),
            "aircraft_key",
            "h3_cell",
            "lat",
            "lon",
            "d1_kinematic",
            "d2_convergence",
            "d3_altitude",
            "d4_mlat",
            "d5_integrity_seq",
            "implied_speed_kmh",
            "alt_residual_ft",
            "mlat_dist_km",
            "recovery_offset_km",
            "nic",
        ]
    ).to_dicts()

    n_hits = len(records)
    parent = list(range(n_hits))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    # Index recent hit indices by H3 cell for O(N) merging
    last_by_cell: dict[str, tuple[int, int]] = {}
    for idx, rec in enumerate(records):
        cell = str(rec["h3_cell"])
        ts_ms = int(rec["ts_ms"])
        for nbr in h3.grid_disk(cell, 1):
            prev = last_by_cell.get(nbr)
            if prev is not None and (ts_ms - prev[0]) <= win_ms:
                _union(prev[1], idx)
        last_by_cell[cell] = (ts_ms, idx)

    clusters: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for idx, rec in enumerate(records):
        clusters[_find(idx)].append(rec)

    event_rows: list[dict[str, Any]] = []
    for members in clusters.values():
        start_ms = min(int(m["ts_ms"]) for m in members)
        end_ms = max(int(m["ts_ms"]) for m in members)
        cell_counts: dict[str, int] = defaultdict(int)
        for m in members:
            cell_counts[str(m["h3_cell"])] += 1
        primary_cell = max(cell_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
        sorted_cells = sorted(cell_counts.keys())

        d1 = any(bool(m["d1_kinematic"]) for m in members)
        d2 = any(bool(m["d2_convergence"]) for m in members)
        d3 = any(bool(m["d3_altitude"]) for m in members)
        d4 = any(bool(m["d4_mlat"]) for m in members)
        d5 = any(bool(m["d5_integrity_seq"]) for m in members)
        n_det = int(d1) + int(d2) + int(d3) + int(d4) + int(d5)
        n_ac = len({m["aircraft_key"] for m in members if m["aircraft_key"] is not None})

        if n_det >= 3 or (d2 and (d1 or d3 or d4 or d5)) or d4:
            severity = "high"
        elif n_det == 2 or n_ac >= 3:
            severity = "medium"
        else:
            severity = "low"

        def _safe_max(items: list[dict[str, Any]], key: str) -> float | None:
            vals = [float(m[key]) for m in items if m[key] is not None]
            return round(max(vals), 2) if vals else None

        nics = [int(m["nic"]) for m in members if m["nic"] is not None]
        ev_hash = hashlib.sha256(
            f"{date_iso}|{source_name}|{start_ms}|{primary_cell}".encode()
        ).hexdigest()[:16]

        event_rows.append(
            {
                "event_id": f"evt_{ev_hash}",
                "date": date_iso,
                "source": source_name,
                "start_utc": start_ms,
                "end_utc": end_ms,
                "duration_sec": round((end_ms - start_ms) / 1000.0, 2),
                "primary_h3_cell": primary_cell,
                "h3_cells": ",".join(sorted_cells),
                "n_h3_cells": len(sorted_cells),
                "centroid_lat": round(sum(float(m["lat"]) for m in members) / len(members), 4),
                "centroid_lon": round(sum(float(m["lon"]) for m in members) / len(members), 4),
                "d1_kinematic": d1,
                "d2_convergence": d2,
                "d3_altitude": d3,
                "d4_mlat": d4,
                "d5_integrity_seq": d5,
                "n_detectors_triggered": n_det,
                "severity": severity,
                "n_aircraft_affected": n_ac,
                "trigger_points": len(members),
                "max_implied_speed_kmh": _safe_max(members, "implied_speed_kmh"),
                "max_alt_residual_ft": _safe_max(members, "alt_residual_ft"),
                "max_mlat_dist_km": _safe_max(members, "mlat_dist_km"),
                "max_recovery_offset_km": _safe_max(members, "recovery_offset_km"),
                "min_nic": min(nics) if nics else None,
            }
        )

    cols = {k: [r[k] for r in event_rows] for k in event_schema}
    series_list = [
        pl.Series(k, cols[k], dtype=pl.Int64).cast(dt)
        if k in ("start_utc", "end_utc")
        else pl.Series(k, cols[k], dtype=dt)
        for k, dt in event_schema.items()
    ]
    return pl.DataFrame(series_list).sort(["date", "start_utc", "event_id"])


def render_m6_report(summary: dict[str, Any], out_md: Path) -> Path:
    """Render ``docs/M6_SPOOFING_REPORT.md`` with event counts and anonymized examples."""
    lines: list[str] = [
        "# GNSS-ADS-B Study — Milestone 6 Spoofing Detection Report (D1–D5)",
        "",
        f"- **Generated (UTC):** `{summary['generated_at_utc']}`",
        f"- **Config hash:** `{summary['config_hash']}`",
        f"- **Peak RAM:** `{summary['peak_ram_mb']} MiB`",
        f"- **Total identifier-free events:** `{summary['total_events']:,}`",
        "- **Output (`data/processed/`, privacy-audited):** `spoofing_events.parquet`, "
        "`m6_spoofing_summary.json`.",
        "",
        "## 1. Per-Partition Detector & Event Counts",
        "",
        (
            "| Date | Source | Rows Scanned | D1 (Kin) pts | D2 (Conv) pts | D3 (Alt) pts "
            "| D4 (MLAT) pts | D5 (Seq) pts | Events Total | High | Med | Low |"
        ),
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p in summary["partitions"]:
        lines.append(
            f"| {p['date']} | `{p['source']}` | {p['rows_scanned']:,} | "
            f"{p['d1_points']:,} | {p['d2_points']:,} | {p['d3_points']:,} | "
            f"{p['d4_points']:,} | {p['d5_points']:,} | {p['events_total']:,} | "
            f"{p['events_high']:,} | {p['events_medium']:,} | {p['events_low']:,} |"
        )

    lines.extend(
        [
            "",
            "## 2. Detector Trigger Breakdown (Event-Level)",
            "",
            "| Detector | Events Triggered |",
            "| --- | ---: |",
        ]
    )
    for det, cnt in summary["events_by_detector"].items():
        lines.append(f"| `{det}` | {cnt:,} |")

    lines.extend(
        [
            "",
            "## 3. Top Anonymized Candidate Spoofing Events (Zero Identifiers)",
            "",
            (
                "| Event ID | Date | Source | Primary H3 | Centroid (lat, lon) | Severity "
                "| Detectors | Aircraft | Trigger Pts | Max Speed (km/h) | Max Alt Res (ft) "
                "| Max Offset (km) |"
            ),
            "| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for ex in summary["top_examples"]:
        spd = (
            f"{ex['max_implied_speed_kmh']:.0f}" if ex["max_implied_speed_kmh"] is not None else "—"
        )
        alt = f"{ex['max_alt_residual_ft']:.0f}" if ex["max_alt_residual_ft"] is not None else "—"
        off = (
            f"{ex['max_recovery_offset_km']:.1f}"
            if ex["max_recovery_offset_km"] is not None
            else "—"
        )
        lines.append(
            f"| `{ex['event_id']}` | {ex['date']} | `{ex['source']}` | `{ex['primary_h3_cell']}` | "
            f"({ex['centroid_lat']:.2f}, {ex['centroid_lon']:.2f}) | **{ex['severity']}** | "
            f"{ex['detectors']} | {ex['n_aircraft_affected']} | {ex['trigger_points']} | "
            f"{spd} | {alt} | {off} |"
        )

    lines.append("")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out_md


def run_spoofing_pipeline(
    cfg: StudyConfig | None = None,
    report_path: Path | None = Path("docs/M6_SPOOFING_REPORT.md"),
) -> dict[str, Any]:
    """Run detectors D1-D5 across all cleaned partitions and save identifier-free events."""
    cfg = cfg if cfg is not None else load_config()
    clean_root = cfg.paths.interim_dir / "clean"
    triggers_root = cfg.paths.interim_dir / "spoofing_triggers"
    parquet_files = sorted(clean_root.glob("date=*/*.parquet"))

    event_frames: list[pl.DataFrame] = []
    part_logs: list[dict[str, Any]] = []

    for pq in parquet_files:
        t0 = time.perf_counter()
        date_iso = pq.parent.name.removeprefix("date=")
        source_name = pq.stem
        df_clean = pl.read_parquet(pq)
        df_flagged = run_detectors_on_partition(
            df_clean,
            spoof_cfg=cfg.spoofing,
            nic_threshold=cfg.jamming.nic_threshold,
        )

        # Save internal point-level triggers (gitignored, used internally by M7/M8)
        trig_out = triggers_root / f"date={date_iso}" / f"{source_name}.parquet"
        trig_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_trig = trig_out.with_suffix(".tmp.parquet")
        df_flagged.write_parquet(tmp_trig, compression="zstd")
        tmp_trig.replace(trig_out)

        events = aggregate_spoofing_events(
            df_flagged,
            date_iso=date_iso,
            source_name=source_name,
            time_window_sec=cfg.spoofing.event_group_window_sec,
        )
        event_frames.append(events)

        part_logs.append(
            {
                "date": date_iso,
                "source": source_name,
                "rows_scanned": df_clean.height,
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                "d1_points": int(df_flagged["d1_kinematic"].sum()),
                "d2_points": int(df_flagged["d2_convergence"].sum()),
                "d3_points": int(df_flagged["d3_altitude"].sum()),
                "d4_points": int(df_flagged["d4_mlat"].sum()),
                "d5_points": int(df_flagged["d5_integrity_seq"].sum()),
                "events_total": events.height,
                "events_high": int(events.filter(pl.col("severity") == "high").height),
                "events_medium": int(events.filter(pl.col("severity") == "medium").height),
                "events_low": int(events.filter(pl.col("severity") == "low").height),
            }
        )

    all_events = (
        pl.concat(event_frames, how="vertical")
        if event_frames
        else aggregate_spoofing_events(pl.DataFrame(), "1970-01-01", "none")
    )
    out_events = cfg.paths.processed_dir / "spoofing_events.parquet"
    write_safe_parquet(all_events, out_events)

    events_by_detector = {
        "d1_kinematic": int(all_events["d1_kinematic"].sum()) if all_events.height else 0,
        "d2_convergence": int(all_events["d2_convergence"].sum()) if all_events.height else 0,
        "d3_altitude": int(all_events["d3_altitude"].sum()) if all_events.height else 0,
        "d4_mlat": int(all_events["d4_mlat"].sum()) if all_events.height else 0,
        "d5_integrity_seq": int(all_events["d5_integrity_seq"].sum()) if all_events.height else 0,
    }

    top_df = all_events.sort(
        ["n_detectors_triggered", "n_aircraft_affected", "trigger_points"],
        descending=[True, True, True],
    ).head(10)
    top_examples: list[dict[str, Any]] = []
    for row in top_df.to_dicts():
        active = [
            tag
            for tag, col in [
                ("D1", "d1_kinematic"),
                ("D2", "d2_convergence"),
                ("D3", "d3_altitude"),
                ("D4", "d4_mlat"),
                ("D5", "d5_integrity_seq"),
            ]
            if row[col]
        ]
        top_examples.append(
            {
                "event_id": row["event_id"],
                "date": row["date"],
                "source": row["source"],
                "primary_h3_cell": row["primary_h3_cell"],
                "centroid_lat": row["centroid_lat"],
                "centroid_lon": row["centroid_lon"],
                "severity": row["severity"],
                "detectors": "+".join(active),
                "n_aircraft_affected": row["n_aircraft_affected"],
                "trigger_points": row["trigger_points"],
                "max_implied_speed_kmh": row["max_implied_speed_kmh"],
                "max_alt_residual_ft": row["max_alt_residual_ft"],
                "max_recovery_offset_km": row["max_recovery_offset_km"],
            }
        )

    summary = {
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "config_hash": config_hash(cfg),
        "partitions_scanned": len(part_logs),
        "total_events": all_events.height,
        "events_by_detector": events_by_detector,
        "peak_ram_mb": get_peak_ram_mb(),
        "partitions": part_logs,
        "top_examples": top_examples,
        "outputs": {
            "events_parquet": str(out_events),
        },
    }
    write_safe_json(summary, cfg.paths.processed_dir / "m6_spoofing_summary.json")
    audit_processed_directory(cfg.paths.processed_dir)

    if report_path is not None:
        render_m6_report(summary, report_path)

    return summary


def main() -> None:
    """CLI entry point for M6 spoofing detection."""
    parser = argparse.ArgumentParser(description="this study M6 spoofing detectors (D1-D5)")
    parser.parse_args()
    summary = run_spoofing_pipeline()
    print(json.dumps({k: v for k, v in summary.items() if k != "top_examples"}, indent=2))


if __name__ == "__main__":
    main()
