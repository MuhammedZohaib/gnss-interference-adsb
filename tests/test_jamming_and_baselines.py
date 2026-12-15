"""Unit tests for M5 jamming indicator, sensitivity grid, and baseline comparison."""

from __future__ import annotations

from pathlib import Path

import h3
import polars as pl
import pytest

from gnss_adsb.analyze.compare_baselines import (
    compute_spatial_agreement,
    load_gpsjam_bbox,
    load_noisefloor_bbox,
)
from gnss_adsb.clean.privacy import assert_no_identifiers_df
from gnss_adsb.clean.qa import clean_unified_dataframe
from gnss_adsb.config import BBoxConfig, load_config
from gnss_adsb.detect.jamming import compute_jamming_cells, jaccard_overlap, run_sensitivity_grid
from gnss_adsb.parse.schema import build_unified_dataframe, hash_aircraft_id

SOUTH_ASIA_BBOX = BBoxConfig(lat_min=23.0, lat_max=37.5, lon_min=60.0, lon_max=80.0)


def _make_clean_df() -> pl.DataFrame:
    """Create a small cleaned civil+military DataFrame in two H3 cells for testing."""
    cell_lahore = h3.latlng_to_cell(31.55, 74.36, 5)
    cell_delhi = h3.latlng_to_cell(28.61, 77.21, 5)
    rows: list[dict[str, object]] = []

    # 12 civil aircraft in Lahore cell: 3 have NIC=0 (25%), 1 has NIC=5, 8 have NIC=8
    for i in range(12):
        nic = 0 if i < 3 else (5 if i == 3 else 8)
        rows.append(
            {
                "timestamp_utc": 1746057600_000 + i * 60_000,
                "source": "adsbx_readsb_hist",
                "aircraft_key": hash_aircraft_id(f"7600{i:02x}", "salt"),
                "lat": 31.55,
                "lon": 74.36,
                "alt_baro": 34000.0,
                "alt_geom": 34500.0,
                "on_ground": False,
                "gs": 450.0,
                "track": 90.0,
                "nic": nic,
                "nac_p": 9,
                "rc": 186.0,
                "sil": 3,
                "version": 2,
                "is_mlat": False,
                "db_flags": 0,
                "source_msg_type": "adsb_icao",
                "gps_ok_before": None,
                "rssi": -18.0,
                "h3_cell": cell_lahore,
            }
        )
    # Add a duplicate-cell second ping for aircraft 0 with NIC=0 (must still count as 1 aircraft)
    rows.append(dict(rows[0], timestamp_utc=1746057600_000 + 30_000))

    # Add a type=="other" row with NIC=0 in Delhi cell (must be excluded from jamming metrics)
    for i in range(10):
        rows.append(
            {
                "timestamp_utc": 1746057600_000 + i * 60_000,
                "source": "adsbx_readsb_hist",
                "aircraft_key": hash_aircraft_id(f"8000{i:02x}", "salt"),
                "lat": 28.61,
                "lon": 77.21,
                "alt_baro": 32000.0,
                "alt_geom": 32500.0,
                "on_ground": False,
                "gs": 440.0,
                "track": 180.0,
                "nic": 8,
                "nac_p": 10,
                "rc": 186.0,
                "sil": 3,
                "version": 2,
                "is_mlat": False,
                "db_flags": 0,
                "source_msg_type": "adsb_icao",
                "gps_ok_before": None,
                "rssi": -16.0,
                "h3_cell": cell_delhi,
            }
        )
    rows.append(
        dict(
            rows[-1],
            aircraft_key=hash_aircraft_id("8000ff", "salt"),
            source_msg_type="other",
            nic=0,
        )
    )

    df_raw = build_unified_dataframe(rows)
    df_clean, _ = clean_unified_dataframe(df_raw, SOUTH_ASIA_BBOX, exclude_military=True)
    return df_clean


def test_compute_jamming_cells_daily_hourly_and_privacy() -> None:
    """Jamming aggregation counts unique civil adsb_icao aircraft and strips all identifiers."""
    df_clean = _make_clean_df()
    daily5 = compute_jamming_cells(
        df_clean, "2025-05-01", h3_resolution=5, nic_threshold=5, min_aircraft=10, freq="daily"
    )
    assert_no_identifiers_df(daily5, context="daily5")
    assert daily5.height == 2

    lahore_cell = h3.latlng_to_cell(31.55, 74.36, 5)
    lahore = daily5.filter(pl.col("h3_cell") == lahore_cell)
    assert lahore["n_aircraft"].item() == 12
    assert lahore["n_low_nic_aircraft"].item() == 3
    assert lahore["low_nic_aircraft_share"].item() == pytest.approx(0.25)
    assert lahore["is_interference_high"].item() is True

    # Delhi cell had 10 genuine aircraft (all NIC=8) plus 1 type=='other' (excluded!)
    delhi_cell = h3.latlng_to_cell(28.61, 77.21, 5)
    delhi = daily5.filter(pl.col("h3_cell") == delhi_cell)
    assert delhi["n_aircraft"].item() == 10
    assert delhi["n_low_nic_aircraft"].item() == 0
    assert delhi["is_interference_high"].item() is False

    # Hourly granularity works and includes hour_utc
    hourly5 = compute_jamming_cells(
        df_clean, "2025-05-01", h3_resolution=5, nic_threshold=5, min_aircraft=10, freq="hourly"
    )
    assert "hour_utc" in hourly5.columns
    assert_no_identifiers_df(hourly5, context="hourly5")


def test_sensitivity_grid_produces_18_rows_and_unit_reference_agreement() -> None:
    """Sensitivity grid evaluates all 2x3x3=18 parameter combinations cleanly."""
    cfg = load_config()
    df_clean = _make_clean_df()
    sens = run_sensitivity_grid([("2025-05-01", df_clean)], cfg)
    assert len(sens["grid"]) == 18

    ref_rows = [
        r
        for r in sens["grid"]
        if r["h3_resolution"] == 5 and r["nic_threshold"] == 5 and r["min_aircraft"] == 10
    ]
    assert len(ref_rows) == 1
    assert ref_rows[0]["jaccard_high_vs_ref"] == 1.0


def test_baseline_loaders_and_spatial_agreement(tmp_path: Path) -> None:
    """GPSJAM CSV, noise-floor Parquet loaders, and Pearson/Spearman/Jaccard agreement work."""
    c_lah = h3.latlng_to_cell(31.55, 74.36, 4)
    c_del = h3.latlng_to_cell(28.61, 77.21, 4)
    c_khi = h3.latlng_to_cell(24.86, 67.01, 4)
    c_lon = h3.latlng_to_cell(51.50, -0.12, 4)

    gj_csv = tmp_path / "2025-05-01-h3_4.csv"
    gj_csv.write_text(
        "hex,count_good_aircraft,count_bad_aircraft\n"
        f"{c_lah},15,5\n"
        f"{c_del},18,2\n"
        f"{c_khi},20,0\n"
        f"{c_lon},30,0\n",
        encoding="utf-8",
    )
    df_gj = load_gpsjam_bbox(gj_csv, SOUTH_ASIA_BBOX)
    assert df_gj.height == 3  # London cell excluded

    nf_pq = tmp_path / "2026-12-01.parquet"
    pl.DataFrame(
        {
            "h3": [c_lah, c_del, c_khi, c_lon],
            "lat": [31.55, 28.61, 24.86, 51.50],
            "lon": [74.36, 77.21, 67.01, -0.12],
            "aircraft": [20, 20, 20, 20],
            "bad_nic": [5, 2, 0, 0],
        }
    ).write_parquet(nf_pq)
    df_nf = load_noisefloor_bbox(nf_pq, SOUTH_ASIA_BBOX)
    assert df_nf.height == 3

    metrics = compute_spatial_agreement(
        df_nf, df_gj, share_col_a="bad_share", share_col_b="bad_share", min_aircraft=10
    )
    assert metrics["shared_qualifying_cells"] == 3
    assert metrics["pearson_r"] == pytest.approx(1.0)
    assert metrics["spearman_rho"] == pytest.approx(1.0)
    assert metrics["jaccard_high_ge_10pct"] == 1.0
    assert jaccard_overlap({"a", "b"}, {"b", "c"}) == pytest.approx(1.0 / 3.0, abs=1e-4)
