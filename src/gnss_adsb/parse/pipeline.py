"""Idempotent ingestion orchestrator writing date-partitioned unified Parquet files."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gnss_adsb.config import StudyConfig, config_hash, load_config
from gnss_adsb.parse.opensky import parse_opensky_parquet
from gnss_adsb.parse.readsb_hist import parse_readsb_hist_day
from gnss_adsb.parse.readsb_trace import parse_readsb_trace_jsonl
from gnss_adsb.parse.schema import get_peak_ram_mb, resolve_hash_salt


def discover_adsbx_days(raw_root: Path) -> list[tuple[str, Path]]:
    """Find all cached readsb-hist day directories under ``raw_root / adsbx_samples``."""
    base = raw_root / "adsbx_samples"
    if not base.exists():
        return []
    found: list[tuple[str, Path]] = []
    for manifest in sorted(base.glob("*/*/*/manifest.json")):
        day_dir = manifest.parent
        dd = day_dir.name
        mm = day_dir.parent.name
        yyyy = day_dir.parent.parent.name
        found.append((f"{yyyy}-{mm}-{dd}", day_dir))
    return found


def discover_adsblol_days(raw_root: Path) -> list[tuple[str, Path]]:
    """Find all extracted ``bbox_traces.jsonl.gz`` files under ``raw_root / adsblol``."""
    base = raw_root / "adsblol"
    if not base.exists():
        return []
    found: list[tuple[str, Path]] = []
    for trace_file in sorted(base.glob("*/bbox_traces.jsonl.gz")):
        found.append((trace_file.parent.name, trace_file))
    return found


def discover_opensky_days(raw_root: Path) -> list[tuple[str, Path]]:
    """Find any OpenSky Trino Parquet files under ``raw_root / opensky``."""
    base = raw_root / "opensky"
    if not base.exists():
        return []
    found: list[tuple[str, Path]] = []
    for pq in sorted(base.glob("*.parquet")):
        found.append((pq.stem, pq))
    return found


def run_ingestion(
    cfg: StudyConfig | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Ingest all discovered raw source days into date-partitioned unified Parquet.

    Output layout: ``<interim_dir>/unified/date=YYYY-MM-DD/<source>.parquet``.
    Logs per-source/per-day row counts, wall-clock duration, and peak RAM MiB.
    """
    cfg = cfg if cfg is not None else load_config()
    salt = resolve_hash_salt(cfg.privacy.salt_env_var)
    unified_root = cfg.paths.interim_dir / "unified"
    runs: list[dict[str, Any]] = []

    for date_iso, day_dir in discover_adsbx_days(cfg.paths.raw_data_dir):
        out_path = unified_root / f"date={date_iso}" / "adsbx_readsb_hist.parquet"
        stats = parse_readsb_hist_day(
            day_dir=day_dir,
            out_path=out_path,
            bbox=cfg.bbox,
            h3_resolution=cfg.spatial.h3_resolution,
            salt=salt,
            chunk_size_rows=cfg.compute.chunk_size_rows,
            overwrite=overwrite,
        )
        stats["date"] = date_iso
        runs.append(stats)

    for date_iso, trace_file in discover_adsblol_days(cfg.paths.raw_data_dir):
        out_path = unified_root / f"date={date_iso}" / "adsblol_trace.parquet"
        stats = parse_readsb_trace_jsonl(
            jsonl_gz_path=trace_file,
            out_path=out_path,
            bbox=cfg.bbox,
            h3_resolution=cfg.spatial.h3_resolution,
            salt=salt,
            chunk_size_rows=cfg.compute.chunk_size_rows,
            overwrite=overwrite,
            carry_forward_sec=cfg.parsing.trace_integrity_carry_forward_sec,
        )
        stats["date"] = date_iso
        runs.append(stats)

    for date_iso, pq_file in discover_opensky_days(cfg.paths.raw_data_dir):
        out_path = unified_root / f"date={date_iso}" / "opensky_trino.parquet"
        stats = parse_opensky_parquet(
            input_path=pq_file,
            out_path=out_path,
            bbox=cfg.bbox,
            h3_resolution=cfg.spatial.h3_resolution,
            salt=salt,
            chunk_size_rows=cfg.compute.chunk_size_rows,
            overwrite=overwrite,
        )
        stats["date"] = date_iso
        runs.append(stats)

    summary = {
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "config_hash": config_hash(cfg),
        "overwrite": overwrite,
        "partitions_processed": len(runs),
        "total_rows": sum(int(r["rows_written"]) for r in runs),
        "overall_peak_ram_mb": get_peak_ram_mb(),
        "runs": runs,
    }
    log_path = cfg.paths.processed_dir / "m3_ingest_log.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    """CLI entry point for ``make process`` (ingestion stage)."""
    parser = argparse.ArgumentParser(description="this study M3 unified ingestion pipeline")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-parse and overwrite existing unified Parquet partitions",
    )
    args = parser.parse_args()
    summary = run_ingestion(overwrite=args.overwrite)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
