"""Streaming parser for adsb.lol globe_history per-aircraft traces into unified Parquet."""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path
from typing import Any

import h3
import polars as pl

from gnss_adsb.config import BBoxConfig
from gnss_adsb.parse.schema import (
    UNIFIED_SCHEMA,
    build_unified_dataframe,
    coerce_float,
    coerce_int,
    get_peak_ram_mb,
    hash_aircraft_id,
    parse_alt_baro_and_ground,
    resolve_hash_salt,
    write_partition_atomic,
)

SOURCE_NAME = "adsblol_trace"
DEFAULT_CARRY_FORWARD_SEC = 30.0
INTEGRITY_FIELDS: tuple[str, ...] = ("nic", "nac_p", "rc", "sil", "version")


def parse_readsb_trace_object(
    trace_obj: dict[str, Any],
    bbox: BBoxConfig,
    h3_resolution: int,
    salt: str,
    *,
    carry_forward_sec: float = DEFAULT_CARRY_FORWARD_SEC,
) -> list[dict[str, Any]]:
    """Parse one adsb.lol per-aircraft trace object into bbox-filtered unified rows.

    Uses the 14-element point schema verified in M2 (``docs/DATA_CARD.md``):
    ``[0]=dt_sec, [1]=lat, [2]=lon, [3]=alt_baro|"ground", [4]=gs, [5]=track,
    [6]=flags, [7]=baro_rate, [8]=nested_state_dict|None, [9]=msg_type,
    [10]=alt_geom, [11]=geom_rate, [12]=ias, [13]=roll``.

    In readsb trace files, integrity fields (``nic``, ``nac_p``, ``rc``, ``sil``,
    ``version``) are emitted only on a subset of points (~25%, in ``pt[8]``).
    Absent fields are **never** defaulted to ``0``: each field is carried forward
    independently from its last observed non-null value only when the elapsed time
    is within ``carry_forward_sec`` (default ``<= 30.0 s``), and remains ``None``
    otherwise.
    """
    base_ts = coerce_float(trace_obj.get("timestamp"))
    if base_ts is None:
        return []

    aircraft_key = hash_aircraft_id(trace_obj.get("icao"), salt)
    db_flags = coerce_int(trace_obj.get("dbFlags"))

    raw_pts = [
        pt
        for pt in trace_obj.get("trace", [])
        if isinstance(pt, list) and len(pt) >= 3 and coerce_float(pt[0]) is not None
    ]
    raw_pts.sort(key=lambda pt: float(coerce_float(pt[0]) or 0.0))

    # Track last observed (value, dt_sec) independently per integrity field across the full trace
    last_seen: dict[str, tuple[int | float, float]] = {}
    rows: list[dict[str, Any]] = []

    for pt in raw_pts:
        dt_sec = coerce_float(pt[0])
        lat = coerce_float(pt[1])
        lon = coerce_float(pt[2])
        if dt_sec is None:
            continue

        nested = pt[8] if (len(pt) > 8 and isinstance(pt[8], dict)) else {}

        # Resolve integrity fields on EVERY trace point (even outside bbox) so an aircraft
        # entering the bbox shortly after a pt[8] snapshot keeps its <=30s known integrity.
        resolved: dict[str, int | float | None] = {}
        for field in INTEGRITY_FIELDS:
            raw_val: int | float | None = (
                coerce_float(nested.get(field)) if field == "rc" else coerce_int(nested.get(field))
            )
            if raw_val is not None:
                last_seen[field] = (raw_val, dt_sec)
                resolved[field] = raw_val
            elif carry_forward_sec > 0.0 and field in last_seen:
                prev_val, prev_dt = last_seen[field]
                age = dt_sec - prev_dt
                resolved[field] = prev_val if 0.0 <= age <= carry_forward_sec else None
            else:
                resolved[field] = None

        if lat is None or lon is None:
            continue
        if not (bbox.lat_min <= lat <= bbox.lat_max and bbox.lon_min <= lon <= bbox.lon_max):
            continue

        ts_ms = int(round((base_ts + dt_sec) * 1000.0))
        alt_baro, on_ground = parse_alt_baro_and_ground(pt[3] if len(pt) > 3 else None)
        gs = coerce_float(pt[4] if len(pt) > 4 else None)
        track = coerce_float(pt[5] if len(pt) > 5 else None)
        msg_type_raw = pt[9] if len(pt) > 9 else nested.get("type")
        msg_type = str(msg_type_raw) if msg_type_raw is not None else None
        alt_geom = coerce_float(pt[10] if len(pt) > 10 else nested.get("alt_geom"))
        if alt_geom is None and "alt_geom" in nested:
            alt_geom = coerce_float(nested.get("alt_geom"))

        is_mlat = (msg_type is not None and "mlat" in msg_type.lower()) or bool(nested.get("mlat"))

        rows.append(
            {
                "timestamp_utc": ts_ms,
                "source": SOURCE_NAME,
                "aircraft_key": aircraft_key,
                "lat": lat,
                "lon": lon,
                "alt_baro": alt_baro,
                "alt_geom": alt_geom,
                "on_ground": on_ground,
                "gs": gs,
                "track": track,
                "nic": resolved["nic"],
                "nac_p": resolved["nac_p"],
                "rc": resolved["rc"],
                "sil": resolved["sil"],
                "version": resolved["version"],
                "is_mlat": is_mlat,
                "db_flags": db_flags,
                "source_msg_type": msg_type,
                "gps_ok_before": coerce_float(nested.get("gpsOkBefore")),
                "rssi": coerce_float(nested.get("rssi")),
                "h3_cell": h3.latlng_to_cell(lat, lon, h3_resolution),
            }
        )

    return rows


def apply_short_window_carry_forward(
    df: pl.DataFrame,
    *,
    max_age_sec: float = DEFAULT_CARRY_FORWARD_SEC,
) -> pl.DataFrame:
    """Apply bounded per-aircraft forward-fill (``<= max_age_sec``) to integrity fields.

    Used to bring previously ingested ``adsblol_trace`` unified Parquet partitions into
    exact parity with ``parse_readsb_trace_object(..., carry_forward_sec=max_age_sec)``
    while guaranteeing absent values outside ``max_age_sec`` stay strictly ``null``.
    """
    if df.height == 0 or max_age_sec <= 0.0:
        return df

    max_age_ms = int(round(max_age_sec * 1000.0))
    ordered = df.sort(["aircraft_key", "timestamp_utc"]).with_columns(
        pl.col("timestamp_utc").cast(pl.Int64).alias("_ts_ms")
    )

    exprs: list[pl.Expr] = []
    for col in INTEGRITY_FIELDS:
        if col not in ordered.columns:
            continue
        obs_ts = (
            pl.when(pl.col(col).is_not_null())
            .then(pl.col("_ts_ms"))
            .otherwise(None)
            .forward_fill()
            .over("aircraft_key")
        )
        filled = pl.col(col).forward_fill().over("aircraft_key")
        exprs.append(
            pl.when(
                pl.col(col).is_null()
                & filled.is_not_null()
                & ((pl.col("_ts_ms") - obs_ts) >= 0)
                & ((pl.col("_ts_ms") - obs_ts) <= max_age_ms)
            )
            .then(filled)
            .otherwise(pl.col(col))
            .alias(col)
        )

    return ordered.with_columns(exprs).drop("_ts_ms")


def parse_readsb_trace_jsonl(
    jsonl_gz_path: Path,
    out_path: Path,
    bbox: BBoxConfig,
    h3_resolution: int = 5,
    salt: str | None = None,
    chunk_size_rows: int = 100_000,
    overwrite: bool = False,
    carry_forward_sec: float = DEFAULT_CARRY_FORWARD_SEC,
) -> dict[str, Any]:
    """Stream an extracted ``bbox_traces.jsonl.gz`` file into one unified Parquet partition."""
    t0 = time.perf_counter()
    if out_path.exists() and not overwrite:
        existing_rows = pl.scan_parquet(out_path).select(pl.len()).collect().item()
        return {
            "source": SOURCE_NAME,
            "input_path": str(jsonl_gz_path),
            "output_path": str(out_path),
            "status": "skipped_cached",
            "rows_written": int(existing_rows),
            "traces_read": 0,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "peak_ram_mb": get_peak_ram_mb(),
        }

    resolved_salt = salt if salt is not None else resolve_hash_salt()
    frames: list[pl.DataFrame] = []
    buffer: list[dict[str, Any]] = []
    traces_read = 0

    with gzip.open(jsonl_gz_path, mode="rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            traces_read += 1
            trace_obj = json.loads(line)
            buffer.extend(
                parse_readsb_trace_object(
                    trace_obj=trace_obj,
                    bbox=bbox,
                    h3_resolution=h3_resolution,
                    salt=resolved_salt,
                    carry_forward_sec=carry_forward_sec,
                )
            )
            if len(buffer) >= chunk_size_rows:
                frames.append(build_unified_dataframe(buffer))
                buffer.clear()

    if buffer:
        frames.append(build_unified_dataframe(buffer))
        buffer.clear()

    combined = pl.concat(frames, how="vertical") if frames else pl.DataFrame(schema=UNIFIED_SCHEMA)
    write_partition_atomic(combined, out_path)

    return {
        "source": SOURCE_NAME,
        "input_path": str(jsonl_gz_path),
        "output_path": str(out_path),
        "status": "parsed",
        "rows_written": combined.height,
        "traces_read": traces_read,
        "output_bytes": out_path.stat().st_size,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "peak_ram_mb": get_peak_ram_mb(),
    }
