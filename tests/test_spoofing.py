"""Synthetic-injection unit tests for M6 spoofing detectors D1-D5 (proving recall >= 0.9)."""

from __future__ import annotations

import math

import h3
import polars as pl

from gnss_adsb.clean.privacy import assert_no_identifiers_df
from gnss_adsb.clean.qa import clean_unified_dataframe
from gnss_adsb.config import BBoxConfig, load_config
from gnss_adsb.detect.mlat_check import EARTH_RADIUS_KM, detect_mlat_disagreement
from gnss_adsb.detect.spoofing import (
    aggregate_spoofing_events,
    detect_d1_kinematic,
    detect_d2_convergence,
    detect_d3_altitude,
    detect_d5_integrity_sequence,
    run_detectors_on_partition,
)
from gnss_adsb.parse.schema import build_unified_dataframe, hash_aircraft_id

SOUTH_ASIA_BBOX = BBoxConfig(lat_min=23.0, lat_max=37.5, lon_min=60.0, lon_max=80.0)


def _step_latlon(
    lat: float, lon: float, gs_kt: float, track_deg: float, dt_sec: float
) -> tuple[float, float]:
    """Propagate a clean synthetic aircraft forward at constant ground speed and track."""
    dist_km = (gs_kt * 1.852) * (dt_sec / 3600.0)
    ang = dist_km / EARTH_RADIUS_KM
    lat1, lon1, brng = math.radians(lat), math.radians(lon), math.radians(track_deg)
    lat2 = math.asin(
        math.sin(lat1) * math.cos(ang) + math.cos(lat1) * math.sin(ang) * math.cos(brng)
    )
    lon2 = lon1 + math.atan2(
        math.sin(brng) * math.sin(ang) * math.cos(lat1),
        math.cos(ang) - math.sin(lat1) * math.sin(lat2),
    )
    return math.degrees(lat2), math.degrees(lon2)


def _make_clean_track(
    ac_hex: str,
    start_lat: float,
    start_lon: float,
    start_ts_ms: int,
    n_pts: int = 12,
    dt_sec: float = 60.0,
    gs_kt: float = 450.0,
    track_deg: float = 90.0,
    alt_baro: float = 34000.0,
    isa_offset_ft: float = 1400.0,
) -> list[dict[str, object]]:
    """Generate a physically realistic clean synthetic cruise track."""
    rows: list[dict[str, object]] = []
    lat, lon = start_lat, start_lon
    key = hash_aircraft_id(ac_hex, "syn-salt")
    for k in range(n_pts):
        rows.append(
            {
                "timestamp_utc": start_ts_ms + int(k * dt_sec * 1000),
                "source": "adsbx_readsb_hist",
                "aircraft_key": key,
                "lat": lat,
                "lon": lon,
                "alt_baro": alt_baro,
                "alt_geom": alt_baro + isa_offset_ft,
                "on_ground": False,
                "gs": gs_kt,
                "track": track_deg,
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
                "h3_cell": h3.latlng_to_cell(lat, lon, 5),
            }
        )
        lat, lon = _step_latlon(lat, lon, gs_kt, track_deg, dt_sec)
    return rows


def _to_clean(rows: list[dict[str, object]]) -> pl.DataFrame:
    df_raw = build_unified_dataframe(rows)
    df_clean, _ = clean_unified_dataframe(df_raw, SOUTH_ASIA_BBOX, exclude_military=True)
    return df_clean


def test_d1_kinematic_synthetic_injection_recall_ge_0_9() -> None:
    """Inject 10 teleport/impossible-speed jumps into clean tracks and confirm recall >= 0.9."""
    rows: list[dict[str, object]] = []
    injected_keys: set[str] = set()
    base_ts = 1746057600_000

    # 10 clean control tracks (must have 0 false alarms)
    for i in range(10):
        rows.extend(_make_clean_track(f"7601{i:02x}", 26.0 + 0.5 * i, 66.0, base_ts))

    # 10 tracks with synthetic 60 km jump in 60 s (~3,600 km/h) at step 6
    for i in range(10):
        hx = f"7602{i:02x}"
        injected_keys.add(hash_aircraft_id(hx, "syn-salt") or "")
        tr = _make_clean_track(hx, 26.0 + 0.5 * i, 70.0, base_ts)
        tr[6]["lat"] = float(tr[6]["lat"]) + 0.6  # ~67 km sudden jump
        tr[6]["h3_cell"] = h3.latlng_to_cell(float(tr[6]["lat"]), float(tr[6]["lon"]), 5)
        rows.extend(tr)

    df_out = detect_d1_kinematic(_to_clean(rows))
    detected_keys = set(df_out.filter(pl.col("d1_kinematic"))["aircraft_key"].to_list())
    recall = len(injected_keys & detected_keys) / len(injected_keys)
    false_alarms = len(detected_keys - injected_keys)
    assert recall >= 0.9
    assert false_alarms == 0


def test_d2_convergence_synthetic_injection_recall_ge_0_9() -> None:
    """Inject 10 multi-aircraft convergence spoofing clusters and confirm recall >= 0.9."""
    rows: list[dict[str, object]] = []
    base_ts = 1746057600_000
    injected_windows: set[int] = set()

    # 10 independent convergence clusters spaced 20 minutes apart (4 aircraft snapped within 1 km
    # at a spoofed point with conflicting tracks & altitudes)
    for c in range(10):
        t_cluster = base_ts + c * 1200_000
        injected_windows.add(c)
        spoof_lat, spoof_lon = 31.55, 74.36
        for k in range(4):
            tr = _make_clean_track(
                f"76{c:02x}{k:02x}",
                spoof_lat + 0.005 * (k - 1.5),
                spoof_lon + 0.005 * (k - 1.5),
                t_cluster,
                n_pts=3,
                track_deg=float(k * 90),
                alt_baro=28000.0 + k * 2500.0,
            )
            # Snap point 1 onto the false convergence point
            tr[1]["lat"] = spoof_lat + 0.002 * k
            tr[1]["lon"] = spoof_lon + 0.002 * k
            tr[1]["h3_cell"] = h3.latlng_to_cell(float(tr[1]["lat"]), float(tr[1]["lon"]), 5)
            rows.extend(tr)

    df = detect_d1_kinematic(_to_clean(rows))
    df = detect_d3_altitude(df)
    df = detect_d2_convergence(
        df, cluster_radius_km=15.0, cluster_time_window_sec=120, cluster_min_aircraft=3
    )

    detected_clusters = 0
    for c in injected_windows:
        t0 = base_ts + c * 1200_000
        t1 = t0 + 300_000
        hit = df.filter(
            pl.col("d2_convergence")
            & (pl.col("timestamp_utc").cast(pl.Int64) >= t0)
            & (pl.col("timestamp_utc").cast(pl.Int64) <= t1)
        ).height
        if hit > 0:
            detected_clusters += 1

    recall = detected_clusters / len(injected_windows)
    assert recall >= 0.9


def test_d3_altitude_synthetic_injection_recall_ge_0_9() -> None:
    """Inject 10 vertical spoofing offsets (+4,500 ft) amid +2,000 ft summer ISA background."""
    rows: list[dict[str, object]] = []
    injected_keys: set[str] = set()
    base_ts = 1746057600_000

    # 20 clean summer tracks with +2,000 ft normal ISA geometric offset (must yield 0 false alarms)
    for i in range(20):
        rows.extend(
            _make_clean_track(f"7610{i:02x}", 28.0 + 0.2 * i, 72.0, base_ts, isa_offset_ft=2000.0)
        )

    # 10 tracks with synthetic +4,500 ft vertical spoofing bias on top of +2,000 ft ISA at step 5
    for i in range(10):
        hx = f"7611{i:02x}"
        injected_keys.add(hash_aircraft_id(hx, "syn-salt") or "")
        tr = _make_clean_track(hx, 28.0 + 0.2 * i, 74.0, base_ts, isa_offset_ft=2000.0)
        tr[5]["alt_geom"] = float(tr[5]["alt_geom"]) + 4500.0
        rows.extend(tr)

    df_out = detect_d3_altitude(_to_clean(rows), alt_divergence_ft=2500.0)
    detected_keys = set(df_out.filter(pl.col("d3_altitude"))["aircraft_key"].to_list())
    recall = len(injected_keys & detected_keys) / len(injected_keys)
    false_alarms = len(detected_keys - injected_keys)
    assert recall >= 0.9
    assert false_alarms == 0


def test_d4_mlat_synthetic_injection_recall_ge_0_9() -> None:
    """Inject 10 ADS-B vs. MLAT 25 km disagreements plus 10 clean matched pairs (recall >= 0.9)."""
    rows: list[dict[str, object]] = []
    injected_keys: set[str] = set()
    base_ts = 1746057600_000

    # 10 clean aircraft with ADS-B + matching MLAT within ~0.5 km (0 false alarms)
    for i in range(10):
        hx = f"7620{i:02x}"
        tr = _make_clean_track(hx, 30.0 + 0.2 * i, 74.0, base_ts, n_pts=4)
        rows.extend(tr)
        mlat_pt = dict(tr[2])
        mlat_pt["timestamp_utc"] = int(mlat_pt["timestamp_utc"]) + 5_000
        mlat_pt["lat"] = float(mlat_pt["lat"]) + 0.004  # ~0.44 km
        mlat_pt["is_mlat"] = True
        mlat_pt["source_msg_type"] = "mlat"
        mlat_pt["nic"] = 0
        rows.append(mlat_pt)

    # 10 spoofed aircraft where ADS-B diverges ~25 km from true MLAT position
    for i in range(10):
        hx = f"7621{i:02x}"
        injected_keys.add(hash_aircraft_id(hx, "syn-salt") or "")
        tr = _make_clean_track(hx, 30.0 + 0.2 * i, 75.0, base_ts, n_pts=4)
        rows.extend(tr)
        mlat_pt = dict(tr[2])
        mlat_pt["timestamp_utc"] = int(mlat_pt["timestamp_utc"]) + 5_000
        mlat_pt["lat"] = float(mlat_pt["lat"]) + 0.25  # ~27.8 km disagreement
        mlat_pt["is_mlat"] = True
        mlat_pt["source_msg_type"] = "mlat"
        mlat_pt["nic"] = 0
        rows.append(mlat_pt)

    d4_out = detect_mlat_disagreement(_to_clean(rows), disagreement_km=5.0)
    detected_keys = set(d4_out.filter(pl.col("d4_mlat"))["aircraft_key"].to_list())
    recall = len(injected_keys & detected_keys) / len(injected_keys)
    false_alarms = len(detected_keys - injected_keys)
    assert recall >= 0.9
    assert false_alarms == 0


def test_d5_integrity_sequence_synthetic_injection_recall_ge_0_9() -> None:
    """Inject 10 NIC-drop-then-recovery-with-offset sequences and confirm recall >= 0.9."""
    rows: list[dict[str, object]] = []
    injected_keys: set[str] = set()
    base_ts = 1746057600_000

    # 10 clean tracks with a brief NIC=0 drop and NO position offset (must yield 0 false alarms)
    for i in range(10):
        tr = _make_clean_track(f"7630{i:02x}", 27.0 + 0.3 * i, 68.0, base_ts, n_pts=10)
        tr[4]["nic"] = 0
        tr[5]["nic"] = 0
        rows.extend(tr)

    # 10 tracks with NIC=0 drop at steps 4-5, then recovery at step 6 shifted +25 km laterally
    for i in range(10):
        hx = f"7631{i:02x}"
        injected_keys.add(hash_aircraft_id(hx, "syn-salt") or "")
        tr = _make_clean_track(hx, 27.0 + 0.3 * i, 71.0, base_ts, n_pts=10)
        tr[4]["nic"] = 0
        tr[5]["nic"] = 0
        for k in range(6, 10):
            tr[k]["lat"] = float(tr[k]["lat"]) + 0.25  # ~27.8 km recovery offset
            tr[k]["h3_cell"] = h3.latlng_to_cell(float(tr[k]["lat"]), float(tr[k]["lon"]), 5)
        rows.extend(tr)

    df_out = detect_d5_integrity_sequence(_to_clean(rows), recovery_offset_km=10.0)
    detected_keys = set(df_out.filter(pl.col("d5_integrity_seq"))["aircraft_key"].to_list())
    recall = len(injected_keys & detected_keys) / len(injected_keys)
    false_alarms = len(detected_keys - injected_keys)
    assert recall >= 0.9
    assert false_alarms == 0


def test_full_detector_suite_and_identifier_free_event_aggregation() -> None:
    """Combined D1-D5 run produces identifier-free event objects passing privacy guards."""
    cfg = load_config()
    tr = _make_clean_track("769999", 31.55, 74.36, 1746057600_000, n_pts=8)
    tr[4]["lat"] = float(tr[4]["lat"]) + 0.8  # D1 jump
    tr[4]["alt_geom"] = float(tr[4]["alt_geom"]) + 5000.0  # D3 divergence
    tr[4]["h3_cell"] = h3.latlng_to_cell(float(tr[4]["lat"]), float(tr[4]["lon"]), 5)

    flagged = run_detectors_on_partition(_to_clean(tr), spoof_cfg=cfg.spoofing)
    events = aggregate_spoofing_events(flagged, "2025-05-01", "adsbx_readsb_hist")

    assert events.height >= 1
    assert_no_identifiers_df(events, context="synthetic_events")
    assert events["d1_kinematic"].any()
    assert events["d3_altitude"].any()
    assert events["n_aircraft_affected"].max() == 1
