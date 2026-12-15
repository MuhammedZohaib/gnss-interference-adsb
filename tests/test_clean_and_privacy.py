"""Unit tests for M4 cleaning, QA metrics, and no-identifier privacy guarantees."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from gnss_adsb.clean.privacy import (
    PrivacyViolationError,
    assert_no_identifiers_df,
    assert_no_identifiers_json,
    audit_processed_directory,
    strip_identifiers,
)
from gnss_adsb.clean.qa import clean_unified_dataframe, compute_partition_qa_metrics
from gnss_adsb.config import BBoxConfig, load_config
from gnss_adsb.parse.schema import build_unified_dataframe, hash_aircraft_id

SOUTH_ASIA_BBOX = BBoxConfig(lat_min=23.0, lat_max=37.5, lon_min=60.0, lon_max=80.0)


def _sample_row(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "timestamp_utc": 1746057600_000,
        "source": "adsbx_readsb_hist",
        "aircraft_key": hash_aircraft_id("000001", "salt"),
        "lat": 31.55,
        "lon": 74.36,
        "alt_baro": 34000.0,
        "alt_geom": 34500.0,
        "on_ground": False,
        "gs": 450.0,
        "track": 100.0,
        "nic": 8,
        "nac_p": 10,
        "rc": 186.0,
        "sil": 3,
        "version": 2,
        "is_mlat": False,
        "db_flags": 0,
        "source_msg_type": "adsb_icao",
        "gps_ok_before": None,
        "rssi": -18.0,
        "h3_cell": "8542a1b3fffffff",
    }
    base.update(overrides)
    return base


def test_clean_unified_dataframe_filters_dedupes_and_segments() -> None:
    """QA cleaner drops invalid, duplicate, on-ground, and military rows and splits gaps."""
    ac1 = hash_aircraft_id("000001", "salt")
    ac_mil = hash_aircraft_id("000002", "salt")
    ac_ladd = hash_aircraft_id("000003", "salt")

    rows = [
        # Duplicate pair at t=0: second row is richer (has nic=8) and must be retained
        _sample_row(aircraft_key=ac1, timestamp_utc=1746057600_000, nic=None, nac_p=None),
        _sample_row(aircraft_key=ac1, timestamp_utc=1746057600_000, nic=8, nac_p=10),
        # Next point 60s later (same segment 1)
        _sample_row(aircraft_key=ac1, timestamp_utc=1746057660_000, nic=4, nac_p=6),
        # Large gap (1200s later -> new segment 2)
        _sample_row(aircraft_key=ac1, timestamp_utc=1746058860_000, nic=8, nac_p=10),
        # Invalid coordinate (outside bbox)
        _sample_row(aircraft_key=ac1, timestamp_utc=1746058920_000, lat=51.5, lon=-0.1),
        # On-ground row (dropped)
        _sample_row(aircraft_key=ac1, timestamp_utc=1746058980_000, on_ground=True, alt_baro=None),
        # Military row (dbFlags & 1 == 1 -> dropped)
        _sample_row(aircraft_key=ac_mil, timestamp_utc=1746057600_000, db_flags=1),
        # Civil LADD aircraft (dbFlags == 8, bit 0 is 0 -> kept!) + type=="other"
        _sample_row(
            aircraft_key=ac_ladd,
            timestamp_utc=1746057600_000,
            db_flags=8,
            source_msg_type="other",
            nic=0,
        ),
    ]
    df_in = build_unified_dataframe(rows)
    df_clean, counts = clean_unified_dataframe(
        df_in, bbox=SOUTH_ASIA_BBOX, exclude_military=True, gap_threshold_sec=600.0
    )

    assert counts["rows_input"] == 8
    assert counts["dropped_invalid_coords_or_ts"] == 1
    assert counts["dropped_duplicates"] == 1
    assert counts["dropped_on_ground"] == 1
    assert counts["dropped_military"] == 1
    assert counts["military_unique_aircraft_flagged"] == 1
    assert counts["rows_output_civil_airborne"] == 4
    assert counts["rows_genuine_adsb_icao"] == 3
    assert counts["rows_other_msg_type"] == 1

    # Richer duplicate row (nic=8) was kept
    ac1_rows = df_clean.filter(pl.col("aircraft_key") == ac1).sort("timestamp_utc")
    assert ac1_rows["nic"].to_list() == [8, 4, 8]
    assert ac1_rows["segment_id"].to_list() == [1, 1, 2]
    assert ac1_rows["dt_prev_sec"].to_list() == [None, 60.0, 1200.0]

    qa = compute_partition_qa_metrics(df_clean, nic_threshold=5, min_aircraft_per_cell=1)
    assert qa["unique_civil_aircraft"] == 2
    assert qa["segments_total"] == 3
    # Only genuine adsb_icao counted in NIC metrics (1 of 3 has nic=4 < 5)
    assert qa["share_genuine_adsb_nic_lt_threshold"] == pytest.approx(1.0 / 3.0, rel=1e-3)


def test_privacy_guards_block_identifiers_and_allow_h3_aggregates() -> None:
    """privacy.py blocks forbidden columns, raw hexes, and salted keys while allowing H3 cells."""
    safe_df = pl.DataFrame(
        {
            "h3_cell": ["8542a1b3fffffff", "8542a1b7fffffff"],
            "unique_civil_aircraft": [25, 14],
            "low_nic_share": [0.12, 0.0],
        }
    )
    assert_no_identifiers_df(safe_df, context="safe_agg")

    # Forbidden column name triggers PrivacyViolationError
    bad_col_df = safe_df.with_columns(pl.lit("PIA301").alias("callsign"))
    with pytest.raises(PrivacyViolationError):
        assert_no_identifiers_df(bad_col_df, context="bad_col")

    # strip_identifiers removes forbidden columns cleanly
    cleaned_df = strip_identifiers(
        safe_df.with_columns(
            pl.lit("7600ab").alias("hex"),
            pl.lit("a" * 24).alias("aircraft_key"),
            pl.lit("PIA301").alias("flight"),
        )
    )
    assert_no_identifiers_df(cleaned_df, context="stripped")

    # Leaked raw 6-char ICAO hex inside a generic column triggers PrivacyViolationError
    leaked_hex_df = safe_df.with_columns(pl.lit("7600ab").alias("note"))
    with pytest.raises(PrivacyViolationError):
        assert_no_identifiers_df(leaked_hex_df, context="leaked_hex")

    # Leaked 24-char salted aircraft_key triggers PrivacyViolationError
    leaked_key_df = safe_df.with_columns(pl.lit(hash_aircraft_id("7600ab", "salt")).alias("label"))
    with pytest.raises(PrivacyViolationError):
        assert_no_identifiers_df(leaked_key_df, context="leaked_salted_key")

    # JSON guard blocks nested forbidden keys
    with pytest.raises(PrivacyViolationError):
        assert_no_identifiers_json({"events": [{"icao24": "7600ab"}]}, context="bad_json")


def test_processed_directory_contains_zero_identifiers() -> None:
    """Automated M4 proof: every file in data/processed/ contains zero ICAO hexes or callsigns."""
    cfg = load_config()
    processed_dir = Path(cfg.paths.processed_dir)
    result = audit_processed_directory(processed_dir)
    assert result["passed"] is True
    assert result["files_audited"] >= 1
