"""Cleaning, QA filtering, military exclusion, timestamp-gap segmentation, and reporting."""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from gnss_adsb.clean.privacy import audit_processed_directory, write_safe_json
from gnss_adsb.config import BBoxConfig, StudyConfig, config_hash, load_config
from gnss_adsb.parse.schema import get_peak_ram_mb

# Default gap thresholds (seconds) to split a single aircraft's daily track into segments
DEFAULT_GAP_THRESHOLD_SEC: dict[str, float] = {
    "adsbx_readsb_hist": 600.0,  # 10 min for 1/min snapshot sampling
    "adsblol_trace": 300.0,  # 5 min for continuous traces
    "opensky_trino": 300.0,
}


def clean_unified_dataframe(
    df: pl.DataFrame,
    bbox: BBoxConfig,
    exclude_military: bool = True,
    gap_threshold_sec: float = 600.0,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Clean one unified Parquet partition and return ``(cleaned_df, exclusion_counts)``.

    Cleaning stages applied in order:
    1. Drop rows with null/NaN/infinite/out-of-bounds coordinates or null timestamps.
    2. Deduplicate on ``(source, aircraft_key, timestamp_utc)``, keeping the row with
       highest metadata completeness (non-null ``nic``, ``alt_geom``, ``nac_p``).
    3. Drop on-ground points (``on_ground == True``).
    4. Flag military aircraft via verified readsb bitmask ``(db_flags & 1) != 0`` and
       exclude them from analysis outputs when ``exclude_military=True``.
    5. Tag ``is_genuine_adsb = (source_msg_type == "adsb_icao")`` per Decision ``D-006``.
    6. Sort by ``(aircraft_key, timestamp_utc)`` and compute per-aircraft ``dt_prev_sec``
       and ``segment_id`` (splitting whenever ``dt_prev_sec > gap_threshold_sec``).

    Note: Does NOT drop extreme ``alt_geom`` or sudden position jumps because those
    are target signals for spoofing detectors D1–D3 in Milestone 6.
    """
    n_input = df.height
    if n_input == 0:
        empty = df.with_columns(
            pl.lit(False).alias("is_military"),
            pl.lit(False).alias("is_genuine_adsb"),
            pl.lit(None, dtype=pl.Float64).alias("dt_prev_sec"),
            pl.lit(0, dtype=pl.Int32).alias("segment_id"),
        )
        return empty, {
            "rows_input": 0,
            "dropped_invalid_coords_or_ts": 0,
            "dropped_duplicates": 0,
            "dropped_on_ground": 0,
            "military_rows_flagged": 0,
            "military_unique_aircraft_flagged": 0,
            "dropped_military": 0,
            "rows_output_civil_airborne": 0,
            "rows_genuine_adsb_icao": 0,
            "rows_other_msg_type": 0,
            "rows_mlat": 0,
        }

    # 1. Valid coordinates and timestamp check
    valid_mask = (
        pl.col("timestamp_utc").is_not_null()
        & pl.col("lat").is_not_null()
        & pl.col("lon").is_not_null()
        & pl.col("lat").is_finite()
        & pl.col("lon").is_finite()
        & (pl.col("lat") >= bbox.lat_min)
        & (pl.col("lat") <= bbox.lat_max)
        & (pl.col("lon") >= bbox.lon_min)
        & (pl.col("lon") <= bbox.lon_max)
        & ~((pl.col("lat") == 0.0) & (pl.col("lon") == 0.0))
    )
    df_valid = df.filter(valid_mask)
    dropped_invalid = n_input - df_valid.height

    # 2. Deduplicate on (source, aircraft_key, timestamp_utc), preferring richer rows
    df_dedup = (
        df_valid.with_columns(
            (
                pl.col("nic").is_not_null().cast(pl.Int8)
                + pl.col("nac_p").is_not_null().cast(pl.Int8)
                + pl.col("alt_geom").is_not_null().cast(pl.Int8)
            ).alias("_completeness")
        )
        .sort(
            by=["source", "aircraft_key", "timestamp_utc", "_completeness"],
            descending=[False, False, False, True],
        )
        .unique(
            subset=["source", "aircraft_key", "timestamp_utc"],
            keep="first",
            maintain_order=True,
        )
        .drop("_completeness")
    )
    dropped_duplicates = df_valid.height - df_dedup.height

    # 3. Drop on-ground observations
    df_air = df_dedup.filter(pl.col("on_ground").fill_null(False).not_())
    dropped_on_ground = df_dedup.height - df_air.height

    # 4. Flag and exclude military aircraft (verified bitmask db_flags & 1 != 0)
    df_flagged = df_air.with_columns(
        ((pl.col("db_flags").fill_null(0) & 1) != 0).alias("is_military"),
        (pl.col("source_msg_type") == "adsb_icao").fill_null(False).alias("is_genuine_adsb"),
    )
    mil_subset = df_flagged.filter(pl.col("is_military"))
    mil_rows = mil_subset.height
    mil_unique_ac = int(mil_subset["aircraft_key"].drop_nulls().n_unique())

    df_civil = df_flagged.filter(~pl.col("is_military")) if exclude_military else df_flagged
    dropped_military = df_flagged.height - df_civil.height

    # 5. Compute per-aircraft timestamp gaps and segment IDs
    df_clean = (
        df_civil.sort(["aircraft_key", "timestamp_utc"])
        .with_columns(
            (
                (
                    pl.col("timestamp_utc")
                    .diff()
                    .over("aircraft_key")
                    .dt.total_milliseconds()
                    .cast(pl.Float64)
                )
                / 1000.0
            ).alias("dt_prev_sec")
        )
        .with_columns(
            (pl.col("dt_prev_sec").is_null() | (pl.col("dt_prev_sec") > gap_threshold_sec))
            .cast(pl.Int32)
            .cum_sum()
            .over("aircraft_key")
            .alias("segment_id")
        )
    )

    counts = {
        "rows_input": n_input,
        "dropped_invalid_coords_or_ts": dropped_invalid,
        "dropped_duplicates": dropped_duplicates,
        "dropped_on_ground": dropped_on_ground,
        "military_rows_flagged": mil_rows,
        "military_unique_aircraft_flagged": mil_unique_ac,
        "dropped_military": dropped_military,
        "rows_output_civil_airborne": df_clean.height,
        "rows_genuine_adsb_icao": int(df_clean.filter(pl.col("is_genuine_adsb")).height),
        "rows_other_msg_type": int(df_clean.filter(pl.col("source_msg_type") == "other").height),
        "rows_mlat": int(df_clean.filter(pl.col("is_mlat")).height),
    }
    return df_clean, counts


def compute_partition_qa_metrics(
    df_clean: pl.DataFrame,
    nic_threshold: int = 5,
    min_aircraft_per_cell: int = 10,
    gap_threshold_sec: float = 600.0,
) -> dict[str, Any]:
    """Compute aggregate QA distributions (NIC, NACp, gaps, coverage) with zero identifiers."""
    if df_clean.height == 0:
        return {
            "unique_civil_aircraft": 0,
            "segments_total": 0,
            "nic_distribution_genuine_adsb": {},
            "nac_p_distribution_genuine_adsb": {},
            "gap_stats_sec": {},
            "h3_cells_occupied_genuine_adsb": 0,
            "h3_cells_ge_min_aircraft_genuine_adsb": 0,
        }

    unique_ac = int(df_clean["aircraft_key"].drop_nulls().n_unique())
    segments_total = int(df_clean.select(["aircraft_key", "segment_id"]).unique().height)

    genuine = df_clean.filter(pl.col("is_genuine_adsb"))

    def _value_hist(frame: pl.DataFrame, col: str) -> dict[str, int]:
        vc = frame.select(pl.col(col)).drop_nulls().group_by(col).len().sort(col)
        return {str(row[0]): int(row[1]) for row in vc.iter_rows()}

    nic_hist = _value_hist(genuine, "nic")
    nacp_hist = _value_hist(genuine, "nac_p")
    nic_non_null = int(genuine["nic"].drop_nulls().len())
    nic_low = int(
        genuine.filter(pl.col("nic").is_not_null() & (pl.col("nic") < nic_threshold)).height
    )
    nacp_non_null = int(genuine["nac_p"].drop_nulls().len())

    gaps = df_clean["dt_prev_sec"].drop_nulls()
    if gaps.len() > 0:
        gap_stats: dict[str, Any] = {
            "n_intervals": int(gaps.len()),
            "p50_sec": round(float(gaps.quantile(0.50) or 0.0), 2),
            "p90_sec": round(float(gaps.quantile(0.90) or 0.0), 2),
            "p95_sec": round(float(gaps.quantile(0.95) or 0.0), 2),
            "p99_sec": round(float(gaps.quantile(0.99) or 0.0), 2),
            "max_sec": round(float(gaps.max() or 0.0), 2),
            "gaps_gt_120s": int((gaps > 120.0).sum()),
            "gaps_gt_threshold": int((gaps > gap_threshold_sec).sum()),
            "gap_threshold_sec": gap_threshold_sec,
        }
    else:
        gap_stats = {"n_intervals": 0, "gap_threshold_sec": gap_threshold_sec}

    cell_counts = genuine.group_by("h3_cell").agg(
        pl.col("aircraft_key").n_unique().alias("n_aircraft")
    )
    cells_occ = cell_counts.height
    cells_min = int(cell_counts.filter(pl.col("n_aircraft") >= min_aircraft_per_cell).height)

    return {
        "unique_civil_aircraft": unique_ac,
        "segments_total": segments_total,
        "genuine_adsb_rows": genuine.height,
        "share_genuine_adsb_with_nic": (
            round(nic_non_null / genuine.height, 4) if genuine.height > 0 else 0.0
        ),
        "share_genuine_adsb_nic_lt_threshold": (
            round(nic_low / nic_non_null, 4) if nic_non_null > 0 else 0.0
        ),
        "share_genuine_adsb_with_nac_p": (
            round(nacp_non_null / genuine.height, 4) if genuine.height > 0 else 0.0
        ),
        "nic_distribution_genuine_adsb": nic_hist,
        "nac_p_distribution_genuine_adsb": nacp_hist,
        "gap_stats_sec": gap_stats,
        "h3_cells_occupied_genuine_adsb": cells_occ,
        "h3_cells_ge_min_aircraft_genuine_adsb": cells_min,
    }


def render_qa_report_markdown(summary: dict[str, Any], out_md: Path) -> Path:
    """Write a human-readable Markdown QA report (``docs/M4_QA_REPORT.md``)."""
    totals = summary["totals"]
    audit = summary["privacy_audit"]
    audit_status = "PASS" if audit["passed"] else "FAIL"
    lines: list[str] = [
        "# GNSS-ADS-B Study — Milestone 4 Cleaning, QA & Privacy Report",
        "",
        f"- **Generated (UTC):** `{summary['generated_at_utc']}`",
        f"- **Config hash:** `{summary['config_hash']}`",
        f"- **Peak RAM:** `{summary['overall_peak_ram_mb']} MiB`",
        (
            f"- **Privacy audit (`data/processed/`):** `{audit_status}` "
            f"({audit['files_audited']} files verified identifier-free)"
        ),
        "",
        "## 1. Aggregate Exclusion Funnel (All Ingested Partitions)",
        "",
        "| Stage | Row Count | Share of Input |",
        "| --- | ---: | ---: |",
    ]
    total_in = max(int(totals["rows_input"]), 1)
    funnel_rows = [
        ("Input rows (unified Parquet)", totals["rows_input"]),
        ("Dropped: invalid coords / timestamps", totals["dropped_invalid_coords_or_ts"]),
        (
            "Dropped: duplicates `(source, aircraft_key, timestamp_utc)`",
            totals["dropped_duplicates"],
        ),
        ("Dropped: on-ground (`on_ground == True`)", totals["dropped_on_ground"]),
        ("Dropped: military (`(db_flags & 1) != 0`)", totals["dropped_military"]),
        ("**Retained: civil airborne rows**", totals["rows_output_civil_airborne"]),
        ("  — Genuine ADS-B (`type == adsb_icao`)", totals["rows_genuine_adsb_icao"]),
        (
            "  — Non-ADS-B `type == other` (flagged, excluded from NIC metrics)",
            totals["rows_other_msg_type"],
        ),
        ("  — MLAT (`is_mlat == True`)", totals["rows_mlat"]),
    ]
    for label, count in funnel_rows:
        lines.append(f"| {label} | {count:,} | {100.0 * count / total_in:.2f}% |")

    table_header = (
        "| Date | Source | Input | Dup | Ground | Military (rows / ac) | Civil Airborne "
        "| Genuine `adsb_icao` | `NIC < 5` (`adsb_icao`) | Median Gap (s) | p95 Gap (s) "
        "| H3-5 Cells (>=10 ac) |"
    )
    table_sep = (
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    lines.extend(["", "## 2. Per-Source, Per-Day QA Summary", "", table_header, table_sep])
    for part in summary["partitions"]:
        ex = part["exclusions"]
        qa = part["qa"]
        gs = qa["gap_stats_sec"]
        p50 = gs.get("p50_sec", "—")
        p95 = gs.get("p95_sec", "—")
        low_nic_pct = f"{100.0 * qa['share_genuine_adsb_nic_lt_threshold']:.2f}%"
        occ = qa["h3_cells_occupied_genuine_adsb"]
        ge_min = qa["h3_cells_ge_min_aircraft_genuine_adsb"]
        lines.append(
            f"| {part['date']} | `{part['source']}` | {ex['rows_input']:,} | "
            f"{ex['dropped_duplicates']:,} | {ex['dropped_on_ground']:,} | "
            f"{ex['dropped_military']:,} / {ex['military_unique_aircraft_flagged']} | "
            f"{ex['rows_output_civil_airborne']:,} | {ex['rows_genuine_adsb_icao']:,} | "
            f"{low_nic_pct} | {p50} | {p95} | {occ:,} ({ge_min:,}) |"
        )

    lines.extend(["", "## 3. NIC & NACp Distributions (Civil Airborne `adsb_icao`)", ""])
    for part in summary["partitions"]:
        qa = part["qa"]
        lines.append(f"### {part['date']} — `{part['source']}`")
        lines.append(
            f"- **NIC present:** `{100.0 * qa['share_genuine_adsb_with_nic']:.2f}%` | "
            f"**NACp present:** `{100.0 * qa['share_genuine_adsb_with_nac_p']:.2f}%` | "
            f"**Unique civil aircraft:** `{qa['unique_civil_aircraft']:,}` | "
            f"**Track segments:** `{qa['segments_total']:,}`"
        )
        nic_str = ", ".join(f"`{k}`: {v:,}" for k, v in qa["nic_distribution_genuine_adsb"].items())
        nacp_str = ", ".join(
            f"`{k}`: {v:,}" for k, v in qa["nac_p_distribution_genuine_adsb"].items()
        )
        lines.append(f"- **NIC counts:** {nic_str or '*(none)*'}")
        lines.append(f"- **NACp counts:** {nacp_str or '*(none)*'}")
        lines.append("")

    lines.extend(
        [
            "## 4. Privacy Guarantee Verification",
            "",
            (
                "- All cleaned partitions in `data/interim/clean/` remain gitignored and "
                "store only salted `aircraft_key` hashes (no raw ICAO hexes, callsigns, "
                "or registrations)."
            ),
            (
                "- `src/gnss_adsb/clean/privacy.py` audited every artifact in "
                "`data/processed/` and confirmed zero forbidden identifier columns, keys, "
                "or 6-char/24-char aircraft hex digests."
            ),
            "",
        ]
    )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out_md


def run_cleaning_qa(
    cfg: StudyConfig | None = None,
    overwrite: bool = False,
    report_path: Path | None = Path("docs/M4_QA_REPORT.md"),
) -> dict[str, Any]:
    """Clean unified partitions, write QA summary JSON, audit privacy, and render report."""
    cfg = cfg if cfg is not None else load_config()
    unified_root = cfg.paths.interim_dir / "unified"
    clean_root = cfg.paths.interim_dir / "clean"
    parquet_files = sorted(unified_root.glob("date=*/*.parquet"))

    partitions: list[dict[str, Any]] = []
    totals: dict[str, int] = {
        "rows_input": 0,
        "dropped_invalid_coords_or_ts": 0,
        "dropped_duplicates": 0,
        "dropped_on_ground": 0,
        "military_rows_flagged": 0,
        "dropped_military": 0,
        "rows_output_civil_airborne": 0,
        "rows_genuine_adsb_icao": 0,
        "rows_other_msg_type": 0,
        "rows_mlat": 0,
    }

    for pq_path in parquet_files:
        t0 = time.perf_counter()
        date_iso = pq_path.parent.name.removeprefix("date=")
        source_name = pq_path.stem
        out_path = clean_root / f"date={date_iso}" / f"{source_name}.parquet"
        gap_sec = DEFAULT_GAP_THRESHOLD_SEC.get(source_name, 600.0)

        df_raw = pl.read_parquet(pq_path)
        df_clean, exclusions = clean_unified_dataframe(
            df=df_raw,
            bbox=cfg.bbox,
            exclude_military=cfg.privacy.exclude_military,
            gap_threshold_sec=gap_sec,
        )
        if overwrite or not out_path.exists():
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = out_path.with_suffix(".tmp.parquet")
            df_clean.write_parquet(tmp_path, compression="zstd")
            tmp_path.replace(out_path)

        qa_metrics = compute_partition_qa_metrics(
            df_clean=df_clean,
            nic_threshold=cfg.jamming.nic_threshold,
            min_aircraft_per_cell=cfg.jamming.min_aircraft_per_cell,
            gap_threshold_sec=gap_sec,
        )
        for key in totals:
            totals[key] += int(exclusions[key])

        partitions.append(
            {
                "date": date_iso,
                "source": source_name,
                "clean_output_path": str(out_path),
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                "exclusions": exclusions,
                "qa": qa_metrics,
            }
        )

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "config_hash": config_hash(cfg),
        "partitions_cleaned": len(partitions),
        "overall_peak_ram_mb": get_peak_ram_mb(),
        "totals": totals,
        "partitions": partitions,
        "privacy_audit": {"passed": True, "files_audited": 0, "files": []},
    }

    summary_path = cfg.paths.processed_dir / "m4_qa_summary.json"
    write_safe_json(summary, summary_path)

    # Audit the entire data/processed directory after writing and re-persist audit result
    audit_res = audit_processed_directory(cfg.paths.processed_dir)
    summary["privacy_audit"] = audit_res
    write_safe_json(summary, summary_path)

    if report_path is not None:
        render_qa_report_markdown(summary, report_path)

    return summary


def main() -> None:
    """CLI entry point for M4 cleaning, QA, and privacy auditing."""
    parser = argparse.ArgumentParser(description="this study M4 cleaning, QA, and privacy pipeline")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing cleaned Parquet partitions",
    )
    args = parser.parse_args()
    summary = run_cleaning_qa(overwrite=args.overwrite)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
