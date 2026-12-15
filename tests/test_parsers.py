"""Unit tests for M3 unified schema and all three source parsers using fixtures."""

from __future__ import annotations

import shutil
from pathlib import Path

import polars as pl
import pytest

from gnss_adsb.config import BBoxConfig
from gnss_adsb.parse.opensky import METERS_TO_FEET, MPS_TO_KNOTS, parse_opensky_parquet
from gnss_adsb.parse.readsb_hist import parse_readsb_hist_day
from gnss_adsb.parse.readsb_trace import (
    apply_short_window_carry_forward,
    parse_readsb_trace_jsonl,
)
from gnss_adsb.parse.schema import (
    UNIFIED_COLUMNS,
    get_peak_ram_mb,
    hash_aircraft_id,
    validate_unified_dataframe,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
SOUTH_ASIA_BBOX = BBoxConfig(lat_min=23.0, lat_max=37.5, lon_min=60.0, lon_max=80.0)
TEST_SALT = "unit-test-salt"


def test_readsb_hist_parser_on_fixture(tmp_path: Path) -> None:
    """readsb-hist parser filters bbox, handles ground/MLAT/other/military, and is idempotent."""
    day_dir = tmp_path / "hist_day"
    day_dir.mkdir()
    shutil.copy2(FIXTURES_DIR / "readsb_hist_000000Z.json.gz", day_dir / "000000Z.json.gz")
    out_pq = tmp_path / "unified" / "date=2025-05-01" / "adsbx_readsb_hist.parquet"

    stats = parse_readsb_hist_day(
        day_dir=day_dir,
        out_path=out_pq,
        bbox=SOUTH_ASIA_BBOX,
        h3_resolution=5,
        salt=TEST_SALT,
    )
    assert stats["status"] == "parsed"
    assert stats["rows_written"] == 5  # 6th row (London) filtered out at read time

    df = pl.read_parquet(out_pq)
    validate_unified_dataframe(df)
    assert tuple(df.columns) == UNIFIED_COLUMNS

    # Raw ICAO hex codes must never appear in aircraft_key
    raw_keys = set(df["aircraft_key"].to_list())
    for raw_hex in ("000001", "000002", "000003", "000004", "000005", "999999"):
        assert raw_hex not in raw_keys
    assert hash_aircraft_id("000001", TEST_SALT) in raw_keys

    # Verify ground handling, MLAT flag, source_msg_type, and military db_flags
    ground_rows = df.filter(pl.col("on_ground") == True)  # noqa: E712
    assert ground_rows.height == 1
    assert ground_rows["alt_baro"].item() is None

    mlat_rows = df.filter(pl.col("is_mlat"))
    assert mlat_rows.height == 1
    assert mlat_rows["source_msg_type"].item() == "mlat"

    other_rows = df.filter(pl.col("source_msg_type") == "other")
    assert other_rows.height == 1
    assert other_rows["rssi"].item() == pytest.approx(-49.5)

    mil_rows = df.filter((pl.col("db_flags").fill_null(0) & 1) != 0)
    assert mil_rows.height == 1

    # Idempotent re-run skips parsing
    second = parse_readsb_hist_day(
        day_dir=day_dir,
        out_path=out_pq,
        bbox=SOUTH_ASIA_BBOX,
        h3_resolution=5,
        salt=TEST_SALT,
        overwrite=False,
    )
    assert second["status"] == "skipped_cached"
    assert second["rows_written"] == 5


def test_readsb_trace_parser_on_fixture(tmp_path: Path) -> None:
    """adsb.lol trace parser unpacks 14-element points and carries forward integrity <= 30 s."""
    out_pq = tmp_path / "unified" / "date=2025-05-01" / "adsblol_trace.parquet"
    stats = parse_readsb_trace_jsonl(
        jsonl_gz_path=FIXTURES_DIR / "adsblol_traces_sample.jsonl.gz",
        out_path=out_pq,
        bbox=SOUTH_ASIA_BBOX,
        h3_resolution=5,
        salt=TEST_SALT,
        carry_forward_sec=30.0,
    )
    assert stats["status"] == "parsed"
    assert stats["rows_written"] == 4  # 3 in-bbox from first trace + 1 from second (London dropped)

    df = pl.read_parquet(out_pq)
    validate_unified_dataframe(df)

    # Trace 1 points at +10s and +20s carry forward nic=8; Trace 2 omits nac_p/sil/version -> null
    assert df["nic"].null_count() == 0
    ac2_key = hash_aircraft_id("000011", TEST_SALT)
    ac2 = df.filter(pl.col("aircraft_key") == ac2_key)
    assert ac2["nic"].item() == 0
    assert ac2["nac_p"].item() is None
    assert ac2["sil"].item() is None
    assert ac2["version"].item() is None
    assert df.filter(pl.col("on_ground") == True).height == 1  # noqa: E712
    assert df.filter((pl.col("db_flags").fill_null(0) & 1) != 0).height == 1

    # Idempotent re-run
    second = parse_readsb_trace_jsonl(
        jsonl_gz_path=FIXTURES_DIR / "adsblol_traces_sample.jsonl.gz",
        out_path=out_pq,
        bbox=SOUTH_ASIA_BBOX,
        h3_resolution=5,
        salt=TEST_SALT,
    )
    assert second["status"] == "skipped_cached"


def test_readsb_trace_absent_fields_never_default_to_zero(tmp_path: Path) -> None:
    """Absent NIC/NACp/SIL/version stay null (never 0); carry-forward stops strictly past 30 s."""
    out_cf = tmp_path / "cf.parquet"
    out_raw = tmp_path / "raw.parquet"
    parse_readsb_trace_jsonl(
        jsonl_gz_path=FIXTURES_DIR / "adsblol_traces_absent_fields.jsonl.gz",
        out_path=out_cf,
        bbox=SOUTH_ASIA_BBOX,
        h3_resolution=5,
        salt=TEST_SALT,
        carry_forward_sec=30.0,
    )
    parse_readsb_trace_jsonl(
        jsonl_gz_path=FIXTURES_DIR / "adsblol_traces_absent_fields.jsonl.gz",
        out_path=out_raw,
        bbox=SOUTH_ASIA_BBOX,
        h3_resolution=5,
        salt=TEST_SALT,
        carry_forward_sec=0.0,
    )
    df = pl.read_parquet(out_cf).sort(["aircraft_key", "timestamp_utc"])
    validate_unified_dataframe(df)

    # Trace 1 (aa0001): all integrity fields absent -> strictly null, NEVER 0
    k1 = hash_aircraft_id("aa0001", TEST_SALT)
    t1 = df.filter(pl.col("aircraft_key") == k1)
    assert t1.height == 2
    for col in ("nic", "nac_p", "rc", "sil", "version"):
        assert t1[col].null_count() == 2, f"{col} must remain null when absent"

    # Trace 2 (aa0002): t=10,25,40 carry forward 8/9/3/2; t=41 (+31s) resets to null;
    # t=80,95 carry explicit raw 0 for nic/nac_p while keeping omitted sil/version null.
    k2 = hash_aircraft_id("aa0002", TEST_SALT)
    t2 = df.filter(pl.col("aircraft_key") == k2).sort("timestamp_utc")
    assert t2["nic"].to_list() == [8, 8, 8, None, 0, 0]
    assert t2["nac_p"].to_list() == [9, 9, 9, None, 0, 0]
    assert t2["sil"].to_list() == [3, 3, 3, None, None, None]
    assert t2["version"].to_list() == [2, 2, 2, None, None, None]

    # Vectorized backfill helper matches direct trace parser identically
    df_backfilled = apply_short_window_carry_forward(
        pl.read_parquet(out_raw), max_age_sec=30.0
    ).sort(["aircraft_key", "timestamp_utc"])
    assert df_backfilled.equals(df)


def test_opensky_parser_on_fixture_and_cross_source_concat(tmp_path: Path) -> None:
    """OpenSky parser converts units cleanly and concatenates with readsb Parquet schemas."""
    os_pq = tmp_path / "opensky.parquet"
    stats = parse_opensky_parquet(
        input_path=FIXTURES_DIR / "opensky_sample.parquet",
        out_path=os_pq,
        bbox=SOUTH_ASIA_BBOX,
        h3_resolution=5,
        salt=TEST_SALT,
    )
    assert stats["status"] == "parsed"
    assert stats["rows_written"] == 2  # Paris row filtered out

    df_os = pl.read_parquet(os_pq)
    validate_unified_dataframe(df_os)

    airborne = df_os.filter(pl.col("on_ground") == False)  # noqa: E712
    assert airborne["alt_baro"].item() == pytest.approx(10000.0 * METERS_TO_FEET, rel=1e-6)
    assert airborne["alt_geom"].item() == pytest.approx(10200.0 * METERS_TO_FEET, rel=1e-6)
    assert airborne["gs"].item() == pytest.approx(200.0 * MPS_TO_KNOTS, rel=1e-6)

    # Confirm all 3 parser outputs share the exact same schema and concatenate cleanly
    day_dir = tmp_path / "hist_day"
    day_dir.mkdir()
    shutil.copy2(FIXTURES_DIR / "readsb_hist_000000Z.json.gz", day_dir / "000000Z.json.gz")
    hist_pq = tmp_path / "hist.parquet"
    trace_pq = tmp_path / "trace.parquet"
    parse_readsb_hist_day(day_dir, hist_pq, SOUTH_ASIA_BBOX, salt=TEST_SALT)
    parse_readsb_trace_jsonl(
        FIXTURES_DIR / "adsblol_traces_sample.jsonl.gz", trace_pq, SOUTH_ASIA_BBOX, salt=TEST_SALT
    )

    merged = pl.concat(
        [pl.read_parquet(hist_pq), pl.read_parquet(trace_pq), df_os],
        how="vertical",
    )
    validate_unified_dataframe(merged)
    assert merged.height == 11
    assert set(merged["source"].to_list()) == {
        "adsbx_readsb_hist",
        "adsblol_trace",
        "opensky_trino",
    }


def test_get_peak_ram_mb_returns_positive_value() -> None:
    """Peak RSS memory instrumentation returns a real positive MiB value."""
    ram_mb = get_peak_ram_mb()
    assert ram_mb > 1.0
