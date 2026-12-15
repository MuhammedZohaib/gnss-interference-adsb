"""Stratified gold-set sampler, Parquet event cache builder, and Cohen's kappa calculator."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.metrics import cohen_kappa_score

from gnss_adsb.clean.privacy import assert_no_identifiers_df, write_safe_json
from gnss_adsb.config import StudyConfig, config_hash, load_config

VALID_LABELS: tuple[str, ...] = (
    "real-jamming",
    "real-spoofing",
    "false-alarm-coverage",
    "false-alarm-data-error",
    "uncertain",
    "clean-normal",
)

EVENT_CACHE_SCHEMA: dict[str, pl.DataType] = {
    "track_role": pl.Utf8,
    "track_idx": pl.Int16,
    "t_rel_min": pl.Float64,
    "lat": pl.Float64,
    "lon": pl.Float64,
    "alt_baro": pl.Float64,
    "alt_geom": pl.Float64,
    "alt_res_ft": pl.Float64,
    "gs_kmh": pl.Float64,
    "implied_kmh": pl.Float64,
    "step_dist_km": pl.Float64,
    "dt_prev_sec": pl.Float64,
    "nic": pl.Int16,
    "nac_p": pl.Int16,
    "is_mlat": pl.Boolean,
}


def classify_period(date_iso: str) -> str:
    """Map an ISO date string into one of four study periods."""
    if date_iso < "2025-01-01":
        return "baseline_2022_2024"
    if date_iso < "2025-04-22":
        return "pre_crisis_2025"
    if date_iso <= "2025-05-19":
        return "crisis_2025"
    return "post_crisis_2025_2026"


def classify_region(lat: float, lon: float) -> str:
    """Assign a coarse geographic corridor label (neutral cartographic zones)."""
    if 29.5 <= lat <= 34.5 and 72.0 <= lon <= 76.5:
        return "punjab_border"
    if 27.5 <= lat <= 29.6 and 76.0 <= lon <= 79.0:
        return "delhi_hub"
    if 23.0 <= lat <= 27.5 and 65.0 <= lon <= 72.0:
        return "karachi_sindh"
    return "other_corridor"


def _assign_event_stratum(row: dict[str, Any]) -> str:
    """Assign a primary detector stratum for balanced sampling."""
    if int(row.get("n_detectors_triggered", 0)) >= 2:
        return "multi_detector"
    if row.get("d2_convergence"):
        return "d2_convergence"
    if row.get("d3_altitude"):
        return "d3_altitude"
    if row.get("d5_integrity_seq"):
        return "d5_integrity_seq"
    return "d1_kinematic"


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle Haversine distance in kilometers between two WGS84 coordinates."""
    r_earth = 6371.0088
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r_earth * math.asin(min(1.0, math.sqrt(a)))


def _haversine_km_expr(center_lat: float, center_lon: float) -> pl.Expr:
    """Vectorized Polars great-circle distance (km) to ``(center_lat, center_lon)``."""
    p1 = math.radians(center_lat)
    p2 = pl.col("lat").radians()
    dp = (pl.col("lat") - center_lat).radians()
    dl = (pl.col("lon") - center_lon).radians()
    a = (dp / 2.0).sin().pow(2) + math.cos(p1) * p2.cos() * (dl / 2.0).sin().pow(2)
    return 2.0 * 6371.0088 * a.clip(0.0, 1.0).sqrt().arcsin()


def _stratified_pick(
    df: pl.DataFrame,
    target_n: int,
    group_cols: list[str],
    rng: np.random.Generator,
) -> pl.DataFrame:
    """Select up to ``target_n`` rows evenly across ``group_cols`` without replacement."""
    if df.height <= target_n or target_n <= 0:
        return df

    indexed = df.with_row_index("_idx")
    groups: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    for row in indexed.select(["_idx", *group_cols]).iter_rows():
        idx = int(row[0])
        key = tuple(row[1:])
        groups[key].append(idx)

    keys = sorted(groups.keys())
    for k in keys:
        rng.shuffle(groups[k])

    selected: list[int] = []
    pos: dict[tuple[Any, ...], int] = {k: 0 for k in keys}
    while len(selected) < target_n:
        progressed = False
        for k in keys:
            if len(selected) >= target_n:
                break
            p = pos[k]
            if p < len(groups[k]):
                selected.append(groups[k][p])
                pos[k] = p + 1
                progressed = True
        if not progressed:
            break

    return indexed.filter(pl.col("_idx").is_in(selected)).drop("_idx")


def build_event_cache_df(
    df_trig: pl.DataFrame,
    *,
    sample_id: str,
    center_lat: float,
    center_lon: float,
    start_ms: int,
    end_ms: int,
    target_ac_key: str | None = None,
    prefer_mode: str = "flagged",
    target_pad_min: float = 15.0,
    nearby_pad_min: float = 10.0,
    nearby_radius_km: float = 150.0,
) -> pl.DataFrame:
    """Build an identifier-free Parquet-ready DataFrame for instant Dash/Plotly switching.

    Target track covers ``[-target_pad_min, duration + target_pad_min]`` without spatial
    cropping so distant teleports and long cruise segments remain intact. Nearby aircraft
    and MLAT overlays are strictly filtered to ``±nearby_pad_min`` (default ±10 min) and
    ``<= nearby_radius_km`` (default 150 km) of the event centroid.
    """
    t0 = start_ms - int(target_pad_min * 60_000)
    t1 = end_ms + int(target_pad_min * 60_000)
    nb_t0 = start_ms - int(nearby_pad_min * 60_000)
    nb_t1 = end_ms + int(nearby_pad_min * 60_000)
    ts_col = pl.col("timestamp_utc").cast(pl.Int64)

    time_sub = df_trig.filter((ts_col >= t0) & (ts_col <= t1)).sort("timestamp_utc")
    if time_sub.height == 0:
        return pl.DataFrame(schema=EVENT_CACHE_SCHEMA)

    in_win_all = time_sub.filter((ts_col >= start_ms) & (ts_col <= end_ms))
    spatial_sub = time_sub.filter(_haversine_km_expr(center_lat, center_lon) <= nearby_radius_km)

    # Identify primary target aircraft accurately by stratum mode
    if target_ac_key is None:
        in_win_spatial = spatial_sub.filter((ts_col >= start_ms) & (ts_col <= end_ms))
        if prefer_mode == "flagged" and "any_spoof_flag" in spatial_sub.columns:
            flagged_win = in_win_spatial.filter(pl.col("any_spoof_flag"))
        else:
            flagged_win = pl.DataFrame()

        if flagged_win.height > 0:
            top_ac = (
                flagged_win.group_by("aircraft_key")
                .agg(
                    pl.len().alias("n"),
                    (
                        (pl.col("lat").median() - center_lat).pow(2)
                        + (pl.col("lon").median() - center_lon).pow(2)
                    ).alias("dist2"),
                )
                .sort(["n", "dist2", "aircraft_key"], descending=[True, False, False])
                .head(1)
            )
            target_ac_key = str(top_ac["aircraft_key"].item())
        else:
            pick_pool = in_win_all if in_win_all.height > 0 else time_sub
            per_ac = pick_pool.group_by("aircraft_key").agg(
                (
                    (pl.col("lat").median() - center_lat).pow(2)
                    + (pl.col("lon").median() - center_lon).pow(2)
                ).alias("dist2"),
                ((ts_col.min() - start_ms).abs() + (ts_col.max() - end_ms).abs()).alias("time_err"),
                (
                    (pl.col("nic").is_not_null() & (pl.col("nic") < 5))
                    & (pl.col("nac_p").is_not_null() & (pl.col("nac_p") < 8))
                )
                .sum()
                .alias("n_dual"),
                (pl.col("nic").is_not_null() & (pl.col("nic") < 5)).any().alias("has_low"),
                pl.len().alias("n"),
            )
            if prefer_mode == "pure_jamming":
                cand = per_ac.filter(pl.col("n_dual") >= 2)
                if cand.height > 0:
                    per_ac = cand
            elif prefer_mode == "control":
                cand = per_ac.filter(~pl.col("has_low"))
                if cand.height > 0:
                    per_ac = cand
            top_ac = per_ac.sort(
                ["dist2", "time_err", "n", "aircraft_key"],
                descending=[False, False, True, False],
            ).head(1)
            if top_ac.height > 0:
                target_ac_key = str(top_ac["aircraft_key"].item())

    avail = set(time_sub.columns)

    def _normalize_frame(frame: pl.DataFrame, role: str, idx: int, max_pts: int) -> pl.DataFrame:
        if frame.height == 0:
            return pl.DataFrame(schema=EVENT_CACHE_SCHEMA)
        if frame.height > max_pts:
            step = max(1, frame.height // max_pts)
            frame = frame.gather_every(step)

        def _opt(col: str, dtype: pl.DataType, scale: float = 1.0) -> pl.Expr:
            if col not in avail:
                return pl.lit(None, dtype=dtype)
            expr = pl.col(col).cast(dtype)
            return expr * scale if scale != 1.0 else expr

        return frame.select(
            pl.lit(role, dtype=pl.Utf8).alias("track_role"),
            pl.lit(idx, dtype=pl.Int16).alias("track_idx"),
            ((pl.col("timestamp_utc").cast(pl.Int64) - start_ms) / 60_000.0)
            .round(3)
            .alias("t_rel_min"),
            pl.col("lat").cast(pl.Float64).round(5).alias("lat"),
            pl.col("lon").cast(pl.Float64).round(5).alias("lon"),
            _opt("alt_baro", pl.Float64).alias("alt_baro"),
            _opt("alt_geom", pl.Float64).alias("alt_geom"),
            _opt("alt_residual_ft", pl.Float64).alias("alt_res_ft"),
            _opt("gs", pl.Float64, 1.852).round(1).alias("gs_kmh"),
            _opt("implied_speed_kmh", pl.Float64).round(1).alias("implied_kmh"),
            _opt("step_dist_km", pl.Float64).round(2).alias("step_dist_km"),
            _opt("dt_prev_sec", pl.Float64).round(1).alias("dt_prev_sec"),
            _opt("nic", pl.Int16).alias("nic"),
            _opt("nac_p", pl.Int16).alias("nac_p"),
            (
                pl.col("is_mlat").cast(pl.Boolean).fill_null(False)
                if "is_mlat" in avail
                else pl.lit(False, dtype=pl.Boolean)
            ).alias("is_mlat"),
        )

    parts: list[pl.DataFrame] = []
    if target_ac_key is not None:
        t_df = time_sub.filter(pl.col("aircraft_key") == target_ac_key)
        parts.append(_normalize_frame(t_df, "target", 0, max_pts=2000))

    # Nearby aircraft strictly filtered to ±10 min AND <= 150 km from centroid
    nb_pool = spatial_sub.filter(
        (ts_col >= nb_t0)
        & (ts_col <= nb_t1)
        & ((pl.col("aircraft_key") != target_ac_key) if target_ac_key is not None else pl.lit(True))
    )
    if nb_pool.height > 0:
        nb_keys = (
            nb_pool.group_by("aircraft_key")
            .agg(
                (pl.col("nic").is_not_null() & (pl.col("nic") < 5)).any().alias("has_low"),
                _haversine_km_expr(center_lat, center_lon).min().alias("min_km"),
                pl.len().alias("n"),
            )
            .filter(pl.col("n") >= 2)
            .sort(["has_low", "min_km"], descending=[True, False])
            .head(20)["aircraft_key"]
            .to_list()
        )
        for idx, o_key in enumerate(nb_keys, 1):
            o_df = nb_pool.filter(pl.col("aircraft_key") == o_key)
            parts.append(_normalize_frame(o_df, "nearby", idx, max_pts=100))

    if "is_mlat" in avail:
        mlat_df = spatial_sub.filter(
            (ts_col >= nb_t0) & (ts_col <= nb_t1) & pl.col("is_mlat").fill_null(False)
        )
        if mlat_df.height > 0:
            parts.append(_normalize_frame(mlat_df, "mlat", 0, max_pts=80))

    out = pl.concat(parts, how="vertical") if parts else pl.DataFrame(schema=EVENT_CACHE_SCHEMA)
    assert_no_identifiers_df(out, context=f"event_cache:{sample_id}")
    return out


def build_gold_sample(
    cfg: StudyConfig | None = None,
    *,
    target_total: int = 280,
    n_controls: int = 60,
    n_pure_jamming: int = 40,
    intra_rater_fraction: float = 0.20,
) -> dict[str, Any]:
    """Generate a stratified 250-300 gold-set sample, Parquet event caches, and 20% subset."""
    cfg = cfg if cfg is not None else load_config()
    rng = np.random.default_rng(cfg.reproducibility.random_seed)

    events_path = cfg.paths.processed_dir / "spoofing_events.parquet"
    if not events_path.exists():
        raise FileNotFoundError(f"Missing {events_path}; run M6 spoofing detection first.")

    df_events = pl.read_parquet(events_path)
    if df_events.height == 0:
        raise RuntimeError("No spoofing events available to sample.")

    periods = [classify_period(str(d)) for d in df_events["date"].to_list()]
    regions = [
        classify_region(float(la), float(lo))
        for la, lo in zip(
            df_events["centroid_lat"].to_list(), df_events["centroid_lon"].to_list(), strict=True
        )
    ]
    strata = [
        _assign_event_stratum(r)
        for r in df_events.select(
            [
                "n_detectors_triggered",
                "d2_convergence",
                "d3_altitude",
                "d5_integrity_seq",
            ]
        ).to_dicts()
    ]
    df_enr = df_events.with_columns(
        pl.Series("period", periods, dtype=pl.Utf8),
        pl.Series("region", regions, dtype=pl.Utf8),
        pl.Series("stratum", strata, dtype=pl.Utf8),
    )

    target_spoof = max(1, target_total - n_controls - n_pure_jamming)
    stratum_quotas = {
        "multi_detector": int(round(target_spoof * 0.35)),
        "d1_kinematic": int(round(target_spoof * 0.22)),
        "d2_convergence": int(round(target_spoof * 0.16)),
        "d3_altitude": int(round(target_spoof * 0.12)),
        "d5_integrity_seq": target_spoof
        - int(round(target_spoof * 0.35))
        - int(round(target_spoof * 0.22))
        - int(round(target_spoof * 0.16))
        - int(round(target_spoof * 0.12)),
    }

    picked_frames: list[pl.DataFrame] = []
    used_event_ids: set[str] = set()
    for strat, quota in stratum_quotas.items():
        sub = df_enr.filter(pl.col("stratum") == strat)
        chosen = _stratified_pick(sub, quota, ["period", "region"], rng)
        if chosen.height > 0:
            picked_frames.append(chosen)
            used_event_ids.update(chosen["event_id"].to_list())

    picked_so_far = sum(f.height for f in picked_frames)
    if picked_so_far < target_spoof:
        remaining = df_enr.filter(~pl.col("event_id").is_in(list(used_event_ids)))
        top_up = _stratified_pick(
            remaining, target_spoof - picked_so_far, ["stratum", "period", "region"], rng
        )
        if top_up.height > 0:
            picked_frames.append(top_up)

    df_spoof_sample = pl.concat(picked_frames, how="vertical") if picked_frames else pl.DataFrame()

    triggers_root = cfg.paths.interim_dir / "spoofing_triggers"
    trig_files = sorted(triggers_root.glob("date=*/*.parquet"))
    trig_map: dict[tuple[str, str], Path] = {
        (p.parent.name.removeprefix("date="), p.stem): p for p in trig_files
    }

    jam_candidates: list[dict[str, Any]] = []
    ctrl_candidates: list[dict[str, Any]] = []
    scan_order = list(trig_files)
    rng.shuffle(scan_order)
    for pq in scan_order:
        date_iso = pq.parent.name.removeprefix("date=")
        source_name = pq.stem
        period = classify_period(date_iso)
        df_t = pl.read_parquet(
            pq,
            columns=[
                "timestamp_utc",
                "aircraft_key",
                "segment_id",
                "lat",
                "lon",
                "nic",
                "nac_p",
                "h3_cell",
                "is_genuine_adsb",
                "any_spoof_flag",
            ],
        ).filter(pl.col("is_genuine_adsb") & pl.col("aircraft_key").is_not_null())
        if df_t.height == 0:
            continue

        seg_summary = df_t.group_by(["aircraft_key", "segment_id"]).agg(
            pl.len().alias("n_pts"),
            pl.col("timestamp_utc").cast(pl.Int64).min().alias("start_ms"),
            pl.col("timestamp_utc").cast(pl.Int64).max().alias("end_ms"),
            pl.col("lat").median().alias("clat"),
            pl.col("lon").median().alias("clon"),
            pl.col("h3_cell").first().alias("primary_h3"),
            pl.col("any_spoof_flag").any().alias("has_spoof"),
            (
                (pl.col("nic").is_not_null() & (pl.col("nic") < cfg.jamming.nic_threshold))
                & (pl.col("nac_p").is_not_null() & (pl.col("nac_p") < 8))
            )
            .sum()
            .alias("n_dual_jam"),
            (pl.col("nic").is_not_null() & (pl.col("nic") < cfg.jamming.nic_threshold))
            .any()
            .alias("has_any_low_nic"),
        )

        pure_jam = seg_summary.filter(
            (~pl.col("has_spoof")) & (pl.col("n_dual_jam") >= 2) & (pl.col("n_pts") >= 4)
        )
        if pure_jam.height > 0:
            take = pure_jam.sample(n=min(4, pure_jam.height), seed=int(rng.integers(0, 1_000_000)))
            for r in take.to_dicts():
                jam_candidates.append(
                    {
                        "date": date_iso,
                        "source": source_name,
                        "period": period,
                        "region": classify_region(float(r["clat"]), float(r["clon"])),
                        "stratum": "pure_jamming",
                        "primary_h3_cell": str(r["primary_h3"]),
                        "centroid_lat": float(r["clat"]),
                        "centroid_lon": float(r["clon"]),
                        "start_ms": int(r["start_ms"]),
                        "end_ms": int(r["end_ms"]),
                        "target_ac_key": str(r["aircraft_key"]),
                        "is_flagged_candidate": True,
                        "detectors_triggered": "JAMMING_ONLY",
                        "source_event_id": "",
                    }
                )

        clean_ctrl = seg_summary.filter(
            (~pl.col("has_spoof")) & (~pl.col("has_any_low_nic")) & (pl.col("n_pts") >= 5)
        )
        if clean_ctrl.height > 0:
            take = clean_ctrl.sample(
                n=min(4, clean_ctrl.height), seed=int(rng.integers(0, 1_000_000))
            )
            for r in take.to_dicts():
                ctrl_candidates.append(
                    {
                        "date": date_iso,
                        "source": source_name,
                        "period": period,
                        "region": classify_region(float(r["clat"]), float(r["clon"])),
                        "stratum": "unflagged_control",
                        "primary_h3_cell": str(r["primary_h3"]),
                        "centroid_lat": float(r["clat"]),
                        "centroid_lon": float(r["clon"]),
                        "start_ms": int(r["start_ms"]),
                        "end_ms": int(r["end_ms"]),
                        "target_ac_key": str(r["aircraft_key"]),
                        "is_flagged_candidate": False,
                        "detectors_triggered": "NONE",
                        "source_event_id": "",
                    }
                )

    picked_jam = (
        _stratified_pick(
            pl.DataFrame(jam_candidates), n_pure_jamming, ["period", "region"], rng
        ).to_dicts()
        if jam_candidates
        else []
    )
    picked_ctrl = (
        _stratified_pick(
            pl.DataFrame(ctrl_candidates), n_controls, ["period", "region"], rng
        ).to_dicts()
        if ctrl_candidates
        else []
    )

    combined_items: list[dict[str, Any]] = []
    for r in df_spoof_sample.to_dicts():
        active_dets = [
            tag
            for tag, col in [
                ("D1", "d1_kinematic"),
                ("D2", "d2_convergence"),
                ("D3", "d3_altitude"),
                ("D4", "d4_mlat"),
                ("D5", "d5_integrity_seq"),
            ]
            if r[col]
        ]
        start_val = r["start_utc"]
        end_val = r["end_utc"]
        start_ms = (
            int(start_val.timestamp() * 1000) if hasattr(start_val, "timestamp") else int(start_val)
        )
        end_ms = int(end_val.timestamp() * 1000) if hasattr(end_val, "timestamp") else int(end_val)
        combined_items.append(
            {
                "date": str(r["date"]),
                "source": str(r["source"]),
                "period": str(r["period"]),
                "region": str(r["region"]),
                "stratum": str(r["stratum"]),
                "primary_h3_cell": str(r["primary_h3_cell"]),
                "centroid_lat": round(float(r["centroid_lat"]), 4),
                "centroid_lon": round(float(r["centroid_lon"]), 4),
                "start_ms": start_ms,
                "end_ms": end_ms,
                "target_ac_key": None,
                "is_flagged_candidate": True,
                "detectors_triggered": "+".join(active_dets),
                "source_event_id": str(r["event_id"]),
            }
        )
    combined_items.extend(picked_jam)
    combined_items.extend(picked_ctrl)
    rng.shuffle(combined_items)

    gold_dir = cfg.paths.gold_dir
    gold_dir.mkdir(parents=True, exist_ok=True)
    viz_cache_dir = cfg.paths.interim_dir / "gold_viz_cache"
    viz_cache_dir.mkdir(parents=True, exist_ok=True)

    by_part: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    manifest_rows: list[dict[str, Any]] = []
    for idx, item in enumerate(combined_items, 1):
        sid = f"gs_{idx:03d}"
        by_part[(item["date"], item["source"])].append((sid, item))
        manifest_rows.append(
            {
                "sample_id": sid,
                "date": item["date"],
                "source": item["source"],
                "period": item["period"],
                "region": item["region"],
                "stratum": item["stratum"],
                "is_flagged_candidate": bool(item["is_flagged_candidate"]),
                "detectors_triggered": item["detectors_triggered"],
                "source_event_id": item["source_event_id"],
                "primary_h3_cell": item["primary_h3_cell"],
                "centroid_lat": round(float(item["centroid_lat"]), 4),
                "centroid_lon": round(float(item["centroid_lon"]), 4),
                "start_ms": int(item["start_ms"]),
                "end_ms": int(item["end_ms"]),
            }
        )

    for (dt, src), part_items in sorted(by_part.items()):
        pq_path = trig_map.get((dt, src))
        if pq_path is None or not pq_path.exists():
            continue
        df_trig = pl.read_parquet(pq_path)
        for sid, item in part_items:
            strat = str(item["stratum"])
            mode = (
                "pure_jamming"
                if strat == "pure_jamming"
                else ("control" if strat == "unflagged_control" else "flagged")
            )
            ev_df = build_event_cache_df(
                df_trig,
                sample_id=sid,
                center_lat=float(item["centroid_lat"]),
                center_lon=float(item["centroid_lon"]),
                start_ms=int(item["start_ms"]),
                end_ms=int(item["end_ms"]),
                target_ac_key=item.get("target_ac_key"),
                prefer_mode=mode,
            )
            ev_df.write_parquet(viz_cache_dir / f"{sid}.parquet", compression="zstd")

    manifest_df = pl.DataFrame(manifest_rows)
    assert_no_identifiers_df(manifest_df, context="gold_sample_manifest")
    manifest_csv = gold_dir / "sample_manifest.csv"
    manifest_df.write_csv(manifest_csv)

    n_relabel = max(1, int(round(manifest_df.height * intra_rater_fraction)))
    relabel_df = _stratified_pick(manifest_df, n_relabel, ["stratum"], rng)
    relabel_ids = relabel_df["sample_id"].to_list()
    rng.shuffle(relabel_ids)
    intra_df = pl.DataFrame(
        {"relabel_order": list(range(1, len(relabel_ids) + 1)), "sample_id": relabel_ids}
    )
    intra_csv = gold_dir / "intra_rater_subset.csv"
    intra_df.write_csv(intra_csv)

    summary = {
        "config_hash": config_hash(cfg),
        "random_seed": cfg.reproducibility.random_seed,
        "total_sampled": manifest_df.height,
        "intra_rater_subset_size": intra_df.height,
        "by_stratum": dict(Counter(manifest_df["stratum"].to_list())),
        "by_period": dict(Counter(manifest_df["period"].to_list())),
        "by_region": dict(Counter(manifest_df["region"].to_list())),
        "by_source": dict(Counter(manifest_df["source"].to_list())),
        "manifest_sha256": hashlib.sha256(manifest_csv.read_bytes()).hexdigest()[:16],
        "outputs": {
            "manifest_csv": str(manifest_csv),
            "intra_rater_csv": str(intra_csv),
            "viz_cache_dir": str(viz_cache_dir),
        },
    }
    write_safe_json(summary, cfg.paths.processed_dir / "m7_sample_summary.json")
    return summary


def refresh_viz_cache(cfg: StudyConfig | None = None) -> dict[str, Any]:
    """Pre-cache every event in ``sample_manifest.csv`` to Parquet for instant switching."""
    cfg = cfg if cfg is not None else load_config()
    manifest_csv = cfg.paths.gold_dir / "sample_manifest.csv"
    if not manifest_csv.exists():
        raise FileNotFoundError(f"Missing {manifest_csv}; run sampler without --refresh-viz first.")

    triggers_root = cfg.paths.interim_dir / "spoofing_triggers"
    trig_map: dict[tuple[str, str], Path] = {
        (p.parent.name.removeprefix("date="), p.stem): p
        for p in sorted(triggers_root.glob("date=*/*.parquet"))
    }
    viz_cache_dir = cfg.paths.interim_dir / "gold_viz_cache"
    viz_cache_dir.mkdir(parents=True, exist_ok=True)

    # Remove legacy JSON cache files so only clean Parquet caches remain
    removed_legacy = 0
    for old_json in viz_cache_dir.glob("*.json"):
        old_json.unlink()
        removed_legacy += 1

    by_part: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    total = 0
    with manifest_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            total += 1
            by_part[(row["date"], row["source"])].append(row)

    rebuilt = 0
    empty_targets = 0
    for (dt, src), rows in sorted(by_part.items()):
        pq_path = trig_map.get((dt, src))
        if pq_path is None or not pq_path.exists():
            continue
        df_trig = pl.read_parquet(pq_path)

        # If any event on this date has a ±15 min window crossing UTC midnight and the adjacent
        # day exists for the same source (e.g., daily adsblol_trace), stitch those boundary rows.
        cur_day = date.fromisoformat(dt)
        day_start_ms = int(
            datetime(cur_day.year, cur_day.month, cur_day.day, tzinfo=UTC).timestamp() * 1000
        )
        day_end_ms = day_start_ms + 86_400_000
        pad_ms = 15 * 60_000
        need_prev = any(int(r["start_ms"]) - pad_ms < day_start_ms for r in rows)
        need_next = any(int(r["end_ms"]) + pad_ms > day_end_ms for r in rows)
        extra_frames: list[pl.DataFrame] = [df_trig]
        if need_prev:
            prev_pq = trig_map.get(((cur_day - timedelta(days=1)).isoformat(), src))
            if prev_pq is not None and prev_pq.exists():
                prev_df = pl.read_parquet(prev_pq).filter(
                    pl.col("timestamp_utc").cast(pl.Int64) >= day_start_ms - pad_ms
                )
                if prev_df.height > 0:
                    extra_frames.append(prev_df)
        if need_next:
            next_pq = trig_map.get(((cur_day + timedelta(days=1)).isoformat(), src))
            if next_pq is not None and next_pq.exists():
                next_df = pl.read_parquet(next_pq).filter(
                    pl.col("timestamp_utc").cast(pl.Int64) <= day_end_ms + pad_ms
                )
                if next_df.height > 0:
                    extra_frames.append(next_df)
        df_trig_full = pl.concat(extra_frames, how="vertical") if len(extra_frames) > 1 else df_trig

        for row in rows:
            sid = row["sample_id"]
            strat = row.get("stratum", "")
            mode = (
                "pure_jamming"
                if strat == "pure_jamming"
                else ("control" if strat == "unflagged_control" else "flagged")
            )
            ev_df = build_event_cache_df(
                df_trig_full,
                sample_id=sid,
                center_lat=float(row["centroid_lat"]),
                center_lon=float(row["centroid_lon"]),
                start_ms=int(row["start_ms"]),
                end_ms=int(row["end_ms"]),
                target_ac_key=None,
                prefer_mode=mode,
            )
            if ev_df.filter(pl.col("track_role") == "target").height == 0:
                empty_targets += 1
            ev_df.write_parquet(viz_cache_dir / f"{sid}.parquet", compression="zstd")
            rebuilt += 1

    return {
        "manifest_items": total,
        "parquet_cached": rebuilt,
        "empty_target_tracks": empty_targets,
        "legacy_json_removed": removed_legacy,
        "viz_cache_dir": str(viz_cache_dir),
    }


def compute_intra_rater_kappa(round1_csv: Path, round2_csv: Path) -> dict[str, Any]:
    """Compute multi-class and binary Cohen's kappa between Round 1 and delayed Round 2 labels."""

    def _load_labels(path: Path) -> dict[str, str]:
        out: dict[str, str] = {}
        with path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                sid = row.get("sample_id", "").strip()
                lbl = row.get("label", "").strip()
                if sid and lbl in VALID_LABELS:
                    out[sid] = lbl
        return out

    r1 = _load_labels(round1_csv)
    r2 = _load_labels(round2_csv)
    shared = sorted(set(r1.keys()) & set(r2.keys()))
    if len(shared) < 2:
        raise ValueError(f"Need at least 2 shared labelled items for kappa, found {len(shared)}")

    y1 = [r1[k] for k in shared]
    y2 = [r2[k] for k in shared]
    kappa_multi = round(float(cohen_kappa_score(y1, y2)), 4)

    pos_labels = {"real-jamming", "real-spoofing"}
    b1 = [1 if lbl in pos_labels else 0 for lbl in y1]
    b2 = [1 if lbl in pos_labels else 0 for lbl in y2]
    kappa_binary = round(float(cohen_kappa_score(b1, b2)), 4)

    agreements = sum(1 for a, b in zip(y1, y2, strict=True) if a == b)
    disagreements = [
        {"sample_id": k, "round1": r1[k], "round2": r2[k]} for k in shared if r1[k] != r2[k]
    ]
    return {
        "n_shared": len(shared),
        "raw_agreement_rate": round(agreements / len(shared), 4),
        "kappa_multiclass": kappa_multi,
        "kappa_binary_interference": kappa_binary,
        "meets_threshold_0_6": kappa_multi >= 0.6 or kappa_binary >= 0.6,
        "n_disagreements": len(disagreements),
        "disagreements": disagreements,
    }


def summarize_gold_labels(
    cfg: StudyConfig | None = None,
    *,
    write_report: bool = True,
) -> dict[str, Any]:
    """Summarize human-annotated gold labels, stratum cross-tabs, and kappa status."""
    cfg = cfg if cfg is not None else load_config()
    manifest_csv = cfg.paths.gold_dir / "sample_manifest.csv"
    round1_csv = cfg.paths.gold_dir / "labels_round1.csv"
    round2_csv = cfg.paths.gold_dir / "labels_round2.csv"

    if not manifest_csv.exists():
        raise FileNotFoundError(f"Missing {manifest_csv}")
    if not round1_csv.exists():
        raise FileNotFoundError(f"Missing {round1_csv}")

    df_manifest = pl.read_csv(manifest_csv)
    df_r1 = pl.read_csv(round1_csv)
    assert_no_identifiers_df(df_manifest, context="gold_manifest")
    assert_no_identifiers_df(df_r1, context="gold_labels_round1")

    joined = df_r1.join(df_manifest, on="sample_id", how="inner")
    n_labeled = joined.height
    n_manifest = df_manifest.height

    by_label = dict(Counter(joined["label"].to_list()))
    blind_col = (
        [str(x).strip().lower() != "false" for x in joined["blind_mode"].to_list()]
        if "blind_mode" in joined.columns
        else [True] * n_labeled
    )
    n_blind = sum(blind_col)

    decisive = joined.filter(pl.col("label") != "uncertain")
    n_decisive = decisive.height
    n_uncertain = by_label.get("uncertain", 0)
    n_any_pos = by_label.get("real-jamming", 0) + by_label.get("real-spoofing", 0)
    n_any_neg = n_decisive - n_any_pos
    n_spoof_pos = by_label.get("real-spoofing", 0)
    n_spoof_neg = n_decisive - n_spoof_pos

    def _crosstab(col: str) -> dict[str, dict[str, int]]:
        table: dict[str, dict[str, int]] = defaultdict(lambda: {lbl: 0 for lbl in VALID_LABELS})
        for row in joined.select([col, "label"]).iter_rows():
            table[str(row[0])][str(row[1])] += 1
        return {k: dict(v) for k, v in sorted(table.items())}

    kappa_info: dict[str, Any]
    if round2_csv.exists():
        kappa_info = compute_intra_rater_kappa(round1_csv, round2_csv)
        kappa_info["status"] = "computed"
    else:
        kappa_info = {
            "status": "deferred_not_yet_collected",
            "note": (
                "Round 2 delayed intra-rater relabelling (labels_round2.csv) was not "
                "collected prior to M8 evaluation; recorded transparently as TODO-VERIFY."
            ),
        }

    summary: dict[str, Any] = {
        "config_hash": config_hash(cfg),
        "manifest_total": n_manifest,
        "human_labeled_total": n_labeled,
        "unlabeled_remaining": n_manifest - n_labeled,
        "blind_mode_count": n_blind,
        "blind_mode_pct": round(100.0 * n_blind / max(1, n_labeled), 2),
        "decisive_total": n_decisive,
        "uncertain_total": n_uncertain,
        "binary_any_interference": {"positive": n_any_pos, "negative": n_any_neg},
        "binary_spoofing_only": {"positive": n_spoof_pos, "negative": n_spoof_neg},
        "by_label": {lbl: by_label.get(lbl, 0) for lbl in VALID_LABELS},
        "by_stratum": _crosstab("stratum"),
        "by_period": _crosstab("period"),
        "by_region": _crosstab("region"),
        "by_source": _crosstab("source"),
        "intra_rater_kappa": kappa_info,
    }
    write_safe_json(summary, cfg.paths.processed_dir / "m7_gold_summary.json")

    if write_report:
        if kappa_info.get("status") == "computed":
            kappa_str = (
                f"`computed` (`n = {kappa_info['n_shared']}` shared blind items; "
                f"6-class κ = `{kappa_info['kappa_multiclass']}`, "
                f"binary interference κ = `{kappa_info['kappa_binary_interference']}`, "
                f"raw agreement `{100.0 * kappa_info['raw_agreement_rate']:.1f}%`, "
                f"meets `>= 0.60`: `{kappa_info['meets_threshold_0_6']}`)"
            )
        else:
            kappa_str = f"`{kappa_info['status']}`"
        lines = [
            "# GNSS-ADS-B Study — Milestone 7 Gold-Set Summary Report",
            "",
            f"- **Human-labelled items:** `{n_labeled}` of `{n_manifest}` stratified candidates "
            f"(`{n_decisive}` decisive + `{n_uncertain}` `uncertain`; `{n_manifest - n_labeled}` "
            "unlabelled items left strictly unlabelled — zero fabricated labels).",
            f"- **Blinding audit (`D-010`):** `{n_blind}/{n_labeled}` "
            f"(`{summary['blind_mode_pct']}%`) labelled with Blind Mode ON.",
            f"- **Binary targets (decisive `n = {n_decisive}`):** "
            f"Any GNSS interference = `{n_any_pos}` positive / `{n_any_neg}` negative; "
            f"Spoofing-specific = `{n_spoof_pos}` positive / `{n_spoof_neg}` negative.",
            f"- **Intra-rater reliability (Cohen's κ):** {kappa_str}.",
            "",
            "## Label Distribution",
            "",
            "| Label | Count | Share of Labelled (%) |",
            "| --- | ---: | ---: |",
        ]
        for lbl in VALID_LABELS:
            cnt = summary["by_label"][lbl]
            lines.append(f"| `{lbl}` | {cnt} | {100.0 * cnt / max(1, n_labeled):.1f}% |")

        lines.extend(
            [
                "",
                "## Stratum × Human Label Cross-Tabulation",
                "",
                "| Sampling Stratum | `real-jamming` | `real-spoofing` | `false-alarm-coverage` | "
                "`false-alarm-data-error` | `uncertain` | `clean-normal` | Total |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for strat, counts in summary["by_stratum"].items():
            tot = sum(counts.values())
            lines.append(
                f"| `{strat}` | {counts['real-jamming']} | {counts['real-spoofing']} | "
                f"{counts['false-alarm-coverage']} | {counts['false-alarm-data-error']} | "
                f"{counts['uncertain']} | {counts['clean-normal']} | {tot} |"
            )

        lines.extend(
            [
                "",
                "## Source × Human Label Cross-Tabulation",
                "",
                "| Source | `real-jamming` | `real-spoofing` | `false-alarm-coverage` | "
                "`false-alarm-data-error` | `uncertain` | `clean-normal` | Total |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for src, counts in summary["by_source"].items():
            tot = sum(counts.values())
            lines.append(
                f"| `{src}` | {counts['real-jamming']} | {counts['real-spoofing']} | "
                f"{counts['false-alarm-coverage']} | {counts['false-alarm-data-error']} | "
                f"{counts['uncertain']} | {counts['clean-normal']} | {tot} |"
            )

        lines.append("")
        (Path("docs") / "M7_GOLD_REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    return summary


def main() -> None:
    """CLI entry point for gold-set sampling, Parquet event caching, and Cohen's kappa."""
    parser = argparse.ArgumentParser(description="this study M7 gold-set sampler & kappa evaluator")
    parser.add_argument("--target", type=int, default=280, help="Total gold-set sample size")
    parser.add_argument("--kappa", action="store_true", help="Compute intra-rater Cohen's kappa")
    parser.add_argument(
        "--refresh-viz",
        action="store_true",
        help="Pre-cache all sample_manifest.csv events to Parquet without changing sample IDs",
    )
    parser.add_argument(
        "--summarize",
        action="store_true",
        help="Summarize completed human labels and write docs/M7_GOLD_REPORT.md",
    )
    args = parser.parse_args()

    cfg = load_config()
    if args.kappa:
        res = compute_intra_rater_kappa(
            cfg.paths.gold_dir / "labels_round1.csv",
            cfg.paths.gold_dir / "labels_round2.csv",
        )
        write_safe_json(res, cfg.paths.processed_dir / "m7_kappa_summary.json")
        print(json.dumps(res, indent=2))
    elif args.refresh_viz:
        res = refresh_viz_cache(cfg)
        print(json.dumps(res, indent=2))
    elif args.summarize:
        res = summarize_gold_labels(cfg, write_report=True)
        print(json.dumps(res, indent=2))
    else:
        summary = build_gold_sample(cfg, target_total=args.target)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
