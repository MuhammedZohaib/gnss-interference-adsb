"""Per-H3-cell daily and hourly NIC jamming indicators plus 18-point sensitivity analysis."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import h3
import polars as pl
from scipy.stats import spearmanr

from gnss_adsb.clean.privacy import write_safe_json, write_safe_parquet
from gnss_adsb.config import StudyConfig, config_hash, load_config
from gnss_adsb.parse.schema import get_peak_ram_mb

MODERATE_SHARE_THRESHOLD = 0.02
HIGH_SHARE_THRESHOLD = 0.10
DEFAULT_NACP_THRESHOLD = 8


def _attach_h3_resolution(df: pl.DataFrame, target_resolution: int) -> pl.DataFrame:
    """Return ``df`` with ``h3_cell`` mapped to ``target_resolution``."""
    if df.height == 0:
        return df
    sample_cell = str(df["h3_cell"].drop_nulls().head(1).item())
    current_res = h3.get_resolution(sample_cell)
    if current_res == target_resolution:
        return df
    if target_resolution < current_res:
        return df.with_columns(
            pl.col("h3_cell")
            .map_elements(
                lambda c: h3.cell_to_parent(c, target_resolution),
                return_dtype=pl.Utf8,
            )
            .alias("h3_cell")
        )
    return df.with_columns(
        pl.struct(["lat", "lon"])
        .map_elements(
            lambda s: h3.latlng_to_cell(float(s["lat"]), float(s["lon"]), target_resolution),
            return_dtype=pl.Utf8,
        )
        .alias("h3_cell")
    )


def compute_jamming_cells(
    df_clean: pl.DataFrame,
    date_iso: str,
    *,
    h3_resolution: int = 5,
    nic_threshold: int = 5,
    nacp_threshold: int = DEFAULT_NACP_THRESHOLD,
    min_aircraft: int = 10,
    freq: Literal["daily", "hourly"] = "daily",
) -> pl.DataFrame:
    """Compute per-H3-cell low-integrity share on civil airborne genuine ADS-B rows.

    Enforces Decision ``D-006`` (``is_genuine_adsb == True``) and Rule 4
    (``is_military == False``; zero aircraft identifiers in output).

    Args:
        df_clean: Cleaned M4 partition DataFrame.
        date_iso: Partition UTC calendar date string (``YYYY-MM-DD``).
        h3_resolution: Target H3 spatial resolution (e.g. 4 or 5).
        nic_threshold: Observations with ``nic < nic_threshold`` count as low integrity.
        min_aircraft: Minimum unique civil aircraft per cell to flag ``meets_min_aircraft``.
        freq: Aggregation granularity (``"daily"`` or ``"hourly"``).

    Returns:
        Identifier-free Polars DataFrame aggregated per cell and time bin.
    """
    filtered = df_clean.filter(
        pl.col("is_genuine_adsb")
        & (~pl.col("is_military"))
        & pl.col("nic").is_not_null()
        & pl.col("aircraft_key").is_not_null()
        & pl.col("h3_cell").is_not_null()
    )

    group_cols = ["source", "h3_cell"] if freq == "daily" else ["source", "hour_utc", "h3_cell"]
    if filtered.height == 0:
        schema: dict[str, pl.DataType] = {
            "date": pl.Utf8,
            "source": pl.Utf8,
        }
        if freq == "hourly":
            schema["hour_utc"] = pl.Int8
        schema.update(
            {
                "h3_cell": pl.Utf8,
                "h3_resolution": pl.Int8,
                "nic_threshold": pl.Int8,
                "n_aircraft": pl.Int32,
                "n_low_nic_aircraft": pl.Int32,
                "n_low_nacp_aircraft": pl.Int32,
                "n_dual_low_aircraft": pl.Int32,
                "n_obs": pl.Int32,
                "n_low_nic_obs": pl.Int32,
                "low_nic_aircraft_share": pl.Float64,
                "low_nacp_aircraft_share": pl.Float64,
                "dual_low_aircraft_share": pl.Float64,
                "low_nic_obs_share": pl.Float64,
                "meets_min_aircraft": pl.Boolean,
                "is_interference_mod": pl.Boolean,
                "is_interference_high": pl.Boolean,
            }
        )
        return pl.DataFrame(schema=schema)

    work = (
        _attach_h3_resolution(filtered, h3_resolution)
        .with_columns(
            (pl.col("nic") < nic_threshold).alias("_low_nic"),
            (pl.col("nac_p").is_not_null() & (pl.col("nac_p") < nacp_threshold)).alias("_low_nacp"),
        )
        .with_columns((pl.col("_low_nic") & pl.col("_low_nacp")).alias("_dual_low"))
    )
    if freq == "hourly":
        work = work.with_columns(pl.col("timestamp_utc").dt.hour().cast(pl.Int8).alias("hour_utc"))

    # Per (group, aircraft_key) rollup so each aircraft counts once per cell-bin
    per_ac = work.group_by([*group_cols, "aircraft_key"]).agg(
        pl.col("_low_nic").any().alias("_ac_low_nic"),
        pl.col("_low_nacp").any().alias("_ac_low_nacp"),
        pl.col("_dual_low").any().alias("_ac_dual_low"),
        pl.len().cast(pl.Int32).alias("_ac_obs"),
        pl.col("_low_nic").sum().cast(pl.Int32).alias("_ac_low_obs"),
    )

    agg = (
        per_ac.group_by(group_cols)
        .agg(
            pl.len().cast(pl.Int32).alias("n_aircraft"),
            pl.col("_ac_low_nic").sum().cast(pl.Int32).alias("n_low_nic_aircraft"),
            pl.col("_ac_low_nacp").sum().cast(pl.Int32).alias("n_low_nacp_aircraft"),
            pl.col("_ac_dual_low").sum().cast(pl.Int32).alias("n_dual_low_aircraft"),
            pl.col("_ac_obs").sum().cast(pl.Int32).alias("n_obs"),
            pl.col("_ac_low_obs").sum().cast(pl.Int32).alias("n_low_nic_obs"),
        )
        .with_columns(
            pl.lit(date_iso).alias("date"),
            pl.lit(h3_resolution, dtype=pl.Int8).alias("h3_resolution"),
            pl.lit(nic_threshold, dtype=pl.Int8).alias("nic_threshold"),
            (pl.col("n_low_nic_aircraft") / pl.col("n_aircraft")).alias("low_nic_aircraft_share"),
            (pl.col("n_low_nacp_aircraft") / pl.col("n_aircraft")).alias("low_nacp_aircraft_share"),
            (pl.col("n_dual_low_aircraft") / pl.col("n_aircraft")).alias("dual_low_aircraft_share"),
            (pl.col("n_low_nic_obs") / pl.col("n_obs")).alias("low_nic_obs_share"),
            (pl.col("n_aircraft") >= min_aircraft).alias("meets_min_aircraft"),
        )
        .with_columns(
            (
                pl.col("meets_min_aircraft")
                & (pl.col("low_nic_aircraft_share") >= MODERATE_SHARE_THRESHOLD)
            ).alias("is_interference_mod"),
            (
                pl.col("meets_min_aircraft")
                & (pl.col("low_nic_aircraft_share") >= HIGH_SHARE_THRESHOLD)
            ).alias("is_interference_high"),
        )
    )

    ordered_cols = (
        ["date", "source", "h3_cell"]
        if freq == "daily"
        else ["date", "source", "hour_utc", "h3_cell"]
    ) + [
        "h3_resolution",
        "nic_threshold",
        "n_aircraft",
        "n_low_nic_aircraft",
        "n_low_nacp_aircraft",
        "n_dual_low_aircraft",
        "n_obs",
        "n_low_nic_obs",
        "low_nic_aircraft_share",
        "low_nacp_aircraft_share",
        "dual_low_aircraft_share",
        "low_nic_obs_share",
        "meets_min_aircraft",
        "is_interference_mod",
        "is_interference_high",
    ]
    return agg.select(ordered_cols).sort(group_cols)


def jaccard_overlap(set_a: set[Any], set_b: set[Any]) -> float | None:
    """Compute Jaccard similarity ``|A ∩ B| / |A ∪ B|`` (None if both sets empty)."""
    union = set_a | set_b
    if not union:
        return None
    return round(len(set_a & set_b) / len(union), 4)


def run_sensitivity_grid(
    clean_partitions: list[tuple[str, pl.DataFrame]] | list[Path],
    cfg: StudyConfig,
) -> dict[str, Any]:
    """Evaluate stability across NIC thresholds {4,5,6}, H3 res {4,5}, min_aircraft {5,10,20}.

    Accepts either in-memory ``(date_iso, DataFrame)`` tuples (used in unit tests) or
    Parquet ``Path`` objects (streamed one partition at a time to bound laptop RAM).
    """
    ref_nic = cfg.jamming.nic_threshold
    ref_min = cfg.jamming.min_aircraft_per_cell
    grid_rows: list[dict[str, Any]] = []

    # Accumulate compact cell-day aggregates in a single pass per partition (O(1) RAM)
    accum: dict[tuple[int, int], list[pl.DataFrame]] = {
        (res, nic_t): []
        for res in cfg.spatial.h3_sensitivity_resolutions
        for nic_t in cfg.jamming.nic_sensitivity_thresholds
    }
    for item in clean_partitions:
        if isinstance(item, Path):
            dt = item.parent.name.removeprefix("date=")
            df = pl.read_parquet(item)
        else:
            dt, df = item
        for res in cfg.spatial.h3_sensitivity_resolutions:
            for nic_t in cfg.jamming.nic_sensitivity_thresholds:
                accum[(res, nic_t)].append(
                    compute_jamming_cells(
                        df,
                        date_iso=dt,
                        h3_resolution=res,
                        nic_threshold=nic_t,
                        nacp_threshold=cfg.jamming.nacp_threshold,
                        min_aircraft=1,
                        freq="daily",
                    )
                )

    for res in cfg.spatial.h3_sensitivity_resolutions:
        frames_by_nic: dict[int, pl.DataFrame] = {
            nic_t: (
                pl.concat(accum[(res, nic_t)], how="vertical")
                if accum[(res, nic_t)]
                else pl.DataFrame()
            )
            for nic_t in cfg.jamming.nic_sensitivity_thresholds
        }

        ref_df = frames_by_nic[ref_nic].filter(pl.col("n_aircraft") >= ref_min)
        ref_high_set = {
            (r["date"], r["source"], r["h3_cell"])
            for r in ref_df.filter(pl.col("low_nic_aircraft_share") >= HIGH_SHARE_THRESHOLD)
            .select(["date", "source", "h3_cell"])
            .to_dicts()
        }
        ref_mod_set = {
            (r["date"], r["source"], r["h3_cell"])
            for r in ref_df.filter(pl.col("low_nic_aircraft_share") >= MODERATE_SHARE_THRESHOLD)
            .select(["date", "source", "h3_cell"])
            .to_dicts()
        }

        for nic_t in cfg.jamming.nic_sensitivity_thresholds:
            base_df = frames_by_nic[nic_t]
            for min_ac in cfg.jamming.min_aircraft_sensitivity:
                qual = base_df.filter(pl.col("n_aircraft") >= min_ac)
                high = qual.filter(pl.col("low_nic_aircraft_share") >= HIGH_SHARE_THRESHOLD)
                mod = qual.filter(pl.col("low_nic_aircraft_share") >= MODERATE_SHARE_THRESHOLD)

                high_set = {
                    (r["date"], r["source"], r["h3_cell"])
                    for r in high.select(["date", "source", "h3_cell"]).to_dicts()
                }
                mod_set = {
                    (r["date"], r["source"], r["h3_cell"])
                    for r in mod.select(["date", "source", "h3_cell"]).to_dicts()
                }

                # Spearman correlation vs. reference (nic=ref_nic, min=ref_min) on shared keys
                joined = ref_df.select(
                    ["date", "source", "h3_cell", pl.col("low_nic_aircraft_share").alias("ref")]
                ).join(
                    qual.select(
                        ["date", "source", "h3_cell", pl.col("low_nic_aircraft_share").alias("cur")]
                    ),
                    on=["date", "source", "h3_cell"],
                    how="inner",
                )
                rho: float | None = None
                if joined.height >= 3:
                    val = spearmanr(joined["ref"].to_numpy(), joined["cur"].to_numpy()).statistic
                    if val is not None and val == val:  # not NaN
                        rho = round(float(val), 4)

                mean_share = (
                    round(float(qual["low_nic_aircraft_share"].mean() or 0.0), 4)
                    if qual.height > 0
                    else 0.0
                )
                grid_rows.append(
                    {
                        "h3_resolution": res,
                        "nic_threshold": nic_t,
                        "min_aircraft": min_ac,
                        "qualifying_cell_days": qual.height,
                        "interference_mod_cell_days": mod.height,
                        "interference_high_cell_days": high.height,
                        "share_qualifying_high": (
                            round(high.height / qual.height, 4) if qual.height > 0 else 0.0
                        ),
                        "mean_low_nic_share": mean_share,
                        "spearman_vs_ref": rho,
                        "jaccard_mod_vs_ref": jaccard_overlap(ref_mod_set, mod_set),
                        "jaccard_high_vs_ref": jaccard_overlap(ref_high_set, high_set),
                    }
                )

    return {
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "config_hash": config_hash(cfg),
        "reference": {
            "nic_threshold": ref_nic,
            "min_aircraft_per_cell": ref_min,
            "moderate_share_threshold": MODERATE_SHARE_THRESHOLD,
            "high_share_threshold": HIGH_SHARE_THRESHOLD,
        },
        "grid": grid_rows,
    }


def run_jamming_pipeline(cfg: StudyConfig | None = None) -> dict[str, Any]:
    """Compute daily/hourly jamming Parquets and sensitivity grid across all cleaned days."""
    cfg = cfg if cfg is not None else load_config()
    clean_root = cfg.paths.interim_dir / "clean"
    parquet_files = sorted(clean_root.glob("date=*/*.parquet"))

    daily_res5_parts: list[pl.DataFrame] = []
    daily_res4_parts: list[pl.DataFrame] = []
    hourly_res5_parts: list[pl.DataFrame] = []

    for pq in parquet_files:
        dt = pq.parent.name.removeprefix("date=")
        df = pl.read_parquet(pq)
        daily_res5_parts.append(
            compute_jamming_cells(
                df,
                date_iso=dt,
                h3_resolution=5,
                nic_threshold=cfg.jamming.nic_threshold,
                nacp_threshold=cfg.jamming.nacp_threshold,
                min_aircraft=cfg.jamming.min_aircraft_per_cell,
                freq="daily",
            )
        )
        daily_res4_parts.append(
            compute_jamming_cells(
                df,
                date_iso=dt,
                h3_resolution=4,
                nic_threshold=cfg.jamming.nic_threshold,
                nacp_threshold=cfg.jamming.nacp_threshold,
                min_aircraft=cfg.jamming.min_aircraft_per_cell,
                freq="daily",
            )
        )
        hourly_res5_parts.append(
            compute_jamming_cells(
                df,
                date_iso=dt,
                h3_resolution=5,
                nic_threshold=cfg.jamming.nic_threshold,
                nacp_threshold=cfg.jamming.nacp_threshold,
                min_aircraft=cfg.jamming.min_aircraft_per_cell,
                freq="hourly",
            )
        )

    daily_res5 = pl.concat(daily_res5_parts, how="vertical") if daily_res5_parts else pl.DataFrame()
    daily_res4 = pl.concat(daily_res4_parts, how="vertical") if daily_res4_parts else pl.DataFrame()
    hourly_res5 = (
        pl.concat(hourly_res5_parts, how="vertical") if hourly_res5_parts else pl.DataFrame()
    )

    out_daily_5 = cfg.paths.processed_dir / "jamming_daily_h3_res5.parquet"
    out_daily_4 = cfg.paths.processed_dir / "jamming_daily_h3_res4.parquet"
    out_hourly_5 = cfg.paths.processed_dir / "jamming_hourly_h3_res5.parquet"
    write_safe_parquet(daily_res5, out_daily_5)
    write_safe_parquet(daily_res4, out_daily_4)
    write_safe_parquet(hourly_res5, out_hourly_5)

    sensitivity = run_sensitivity_grid(parquet_files, cfg)
    out_sens = cfg.paths.processed_dir / "m5_sensitivity.json"
    write_safe_json(sensitivity, out_sens)

    return {
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "config_hash": config_hash(cfg),
        "partitions_scanned": len(parquet_files),
        "daily_res5_rows": daily_res5.height,
        "daily_res4_rows": daily_res4.height,
        "hourly_res5_rows": hourly_res5.height,
        "peak_ram_mb": get_peak_ram_mb(),
        "outputs": {
            "daily_res5": str(out_daily_5),
            "daily_res4": str(out_daily_4),
            "hourly_res5": str(out_hourly_5),
            "sensitivity": str(out_sens),
        },
        "sensitivity": sensitivity,
    }


def main() -> None:
    """CLI entry point for M5 jamming indicator computation."""
    parser = argparse.ArgumentParser(description="this study M5 jamming indicator pipeline")
    parser.parse_args()
    summary = run_jamming_pipeline()
    print(json.dumps({k: v for k, v in summary.items() if k != "sensitivity"}, indent=2))


if __name__ == "__main__":
    main()
