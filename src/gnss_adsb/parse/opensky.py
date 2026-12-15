"""Parser for OpenSky Network Trino state-vector Parquet files into unified Parquet."""

from __future__ import annotations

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
    get_peak_ram_mb,
    hash_aircraft_id,
    resolve_hash_salt,
    write_partition_atomic,
)

SOURCE_NAME = "opensky_trino"
METERS_TO_FEET = 3.280839895013123
MPS_TO_KNOTS = 1.9438444924406048


def parse_opensky_parquet(
    input_path: Path,
    out_path: Path,
    bbox: BBoxConfig,
    h3_resolution: int = 5,
    salt: str | None = None,
    chunk_size_rows: int = 100_000,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Parse an OpenSky Trino state-vector Parquet file into the unified schema.

    Filters to ``bbox`` lazily at scan time via Polars, converts OpenSky SI units
    (altitude meters -> feet; velocity m/s -> knots) for consistency with readsb,
    and hashes ``icao24`` into ``aircraft_key``.
    """
    t0 = time.perf_counter()
    if out_path.exists() and not overwrite:
        existing_rows = pl.scan_parquet(out_path).select(pl.len()).collect().item()
        return {
            "source": SOURCE_NAME,
            "input_path": str(input_path),
            "output_path": str(out_path),
            "status": "skipped_cached",
            "rows_written": int(existing_rows),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "peak_ram_mb": get_peak_ram_mb(),
        }

    resolved_salt = salt if salt is not None else resolve_hash_salt()
    lf = pl.scan_parquet(input_path).filter(
        pl.col("lat").is_not_null()
        & pl.col("lon").is_not_null()
        & (pl.col("lat") >= bbox.lat_min)
        & (pl.col("lat") <= bbox.lat_max)
        & (pl.col("lon") >= bbox.lon_min)
        & (pl.col("lon") <= bbox.lon_max)
    )
    df_in = lf.collect()
    if df_in.height == 0:
        empty = pl.DataFrame(schema=UNIFIED_SCHEMA)
        write_partition_atomic(empty, out_path)
        return {
            "source": SOURCE_NAME,
            "input_path": str(input_path),
            "output_path": str(out_path),
            "status": "parsed",
            "rows_written": 0,
            "output_bytes": out_path.stat().st_size,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "peak_ram_mb": get_peak_ram_mb(),
        }

    frames: list[pl.DataFrame] = []
    buffer: list[dict[str, Any]] = []
    for rec in df_in.iter_rows(named=True):
        ts_val = rec.get("time")
        if ts_val is None:
            continue
        ts_ms = (
            int(round(ts_val.timestamp() * 1000.0))
            if hasattr(ts_val, "timestamp")
            else int(round(float(ts_val) * 1000.0))
        )
        lat = float(rec["lat"])
        lon = float(rec["lon"])
        alt_baro_m = coerce_float(rec.get("baroaltitude"))
        alt_geom_m = coerce_float(rec.get("geoaltitude"))
        vel_mps = coerce_float(rec.get("velocity"))
        on_ground = rec.get("onground")
        on_ground_bool = bool(on_ground) if on_ground is not None else None

        buffer.append(
            {
                "timestamp_utc": ts_ms,
                "source": SOURCE_NAME,
                "aircraft_key": hash_aircraft_id(rec.get("icao24"), resolved_salt),
                "lat": lat,
                "lon": lon,
                "alt_baro": (alt_baro_m * METERS_TO_FEET) if alt_baro_m is not None else None,
                "alt_geom": (alt_geom_m * METERS_TO_FEET) if alt_geom_m is not None else None,
                "on_ground": on_ground_bool,
                "gs": (vel_mps * MPS_TO_KNOTS) if vel_mps is not None else None,
                "track": coerce_float(rec.get("heading")),
                "nic": None,
                "nac_p": None,
                "rc": None,
                "sil": None,
                "version": None,
                "is_mlat": False,
                "db_flags": None,
                "source_msg_type": "opensky_state",
                "gps_ok_before": None,
                "rssi": None,
                "h3_cell": h3.latlng_to_cell(lat, lon, h3_resolution),
            }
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
        "input_path": str(input_path),
        "output_path": str(out_path),
        "status": "parsed",
        "rows_written": combined.height,
        "output_bytes": out_path.stat().st_size,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "peak_ram_mb": get_peak_ram_mb(),
    }
