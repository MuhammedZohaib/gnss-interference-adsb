"""Streaming parser for ADS-B Exchange readsb-hist snapshots into unified Parquet."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import h3
import polars as pl

from gnss_adsb.config import BBoxConfig
from gnss_adsb.download.adsbx_samples import decode_json_payload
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

SOURCE_NAME = "adsbx_readsb_hist"


def _row_is_mlat(row: dict[str, Any]) -> bool:
    """Return True if a readsb-hist aircraft record's position is MLAT-derived."""
    msg_type = str(row.get("type", "")).strip().lower()
    if msg_type == "mlat":
        return True
    mlat_fields = row.get("mlat")
    return isinstance(mlat_fields, list) and ("lat" in mlat_fields or "lon" in mlat_fields)


def parse_readsb_hist_snapshot(
    snapshot: dict[str, Any],
    bbox: BBoxConfig,
    h3_resolution: int,
    salt: str,
) -> list[dict[str, Any]]:
    """Parse one decoded readsb-hist snapshot into bbox-filtered unified row dicts.

    Applies ``bbox`` filtering immediately and hashes ``hex`` into ``aircraft_key``.
    """
    now_raw = coerce_float(snapshot.get("now"))
    if now_raw is None:
        return []

    rows: list[dict[str, Any]] = []
    for rec in snapshot.get("aircraft", []):
        if not isinstance(rec, dict):
            continue
        lat = coerce_float(rec.get("lat"))
        lon = coerce_float(rec.get("lon"))
        if lat is None or lon is None:
            continue
        if not (bbox.lat_min <= lat <= bbox.lat_max and bbox.lon_min <= lon <= bbox.lon_max):
            continue

        seen_pos = coerce_float(rec.get("seen_pos"))
        ts_sec = (
            now_raw - seen_pos if (seen_pos is not None and 0.0 <= seen_pos <= 3600.0) else now_raw
        )
        ts_ms = int(round(ts_sec * 1000.0))

        alt_baro, on_ground = parse_alt_baro_and_ground(rec.get("alt_baro"))
        msg_type_raw = rec.get("type")
        msg_type = str(msg_type_raw) if msg_type_raw is not None else None

        rows.append(
            {
                "timestamp_utc": ts_ms,
                "source": SOURCE_NAME,
                "aircraft_key": hash_aircraft_id(rec.get("hex"), salt),
                "lat": lat,
                "lon": lon,
                "alt_baro": alt_baro,
                "alt_geom": coerce_float(rec.get("alt_geom")),
                "on_ground": on_ground,
                "gs": coerce_float(rec.get("gs")),
                "track": coerce_float(rec.get("track")),
                "nic": coerce_int(rec.get("nic")),
                "nac_p": coerce_int(rec.get("nac_p")),
                "rc": coerce_float(rec.get("rc")),
                "sil": coerce_int(rec.get("sil")),
                "version": coerce_int(rec.get("version")),
                "is_mlat": _row_is_mlat(rec),
                "db_flags": coerce_int(rec.get("dbFlags")),
                "source_msg_type": msg_type,
                "gps_ok_before": coerce_float(rec.get("gpsOkBefore")),
                "rssi": coerce_float(rec.get("rssi")),
                "h3_cell": h3.latlng_to_cell(lat, lon, h3_resolution),
            }
        )
    return rows


def parse_readsb_hist_day(
    day_dir: Path,
    out_path: Path,
    bbox: BBoxConfig,
    h3_resolution: int = 5,
    salt: str | None = None,
    chunk_size_rows: int = 100_000,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Parse all readsb-hist snapshot files in ``day_dir`` to one unified Parquet file.

    Idempotent: skips parsing if ``out_path`` already exists and ``overwrite=False``.
    """
    t0 = time.perf_counter()
    if out_path.exists() and not overwrite:
        existing_rows = pl.scan_parquet(out_path).select(pl.len()).collect().item()
        return {
            "source": SOURCE_NAME,
            "input_path": str(day_dir),
            "output_path": str(out_path),
            "status": "skipped_cached",
            "rows_written": int(existing_rows),
            "files_read": 0,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "peak_ram_mb": get_peak_ram_mb(),
        }

    resolved_salt = salt if salt is not None else resolve_hash_salt()
    snapshot_files = sorted(day_dir.glob("*Z.json.gz"))
    frames: list[pl.DataFrame] = []
    buffer: list[dict[str, Any]] = []

    for snap_path in snapshot_files:
        snapshot = decode_json_payload(snap_path.read_bytes())
        buffer.extend(
            parse_readsb_hist_snapshot(
                snapshot=snapshot,
                bbox=bbox,
                h3_resolution=h3_resolution,
                salt=resolved_salt,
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
        "input_path": str(day_dir),
        "output_path": str(out_path),
        "status": "parsed",
        "rows_written": combined.height,
        "files_read": len(snapshot_files),
        "output_bytes": out_path.stat().st_size,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "peak_ram_mb": get_peak_ram_mb(),
    }
