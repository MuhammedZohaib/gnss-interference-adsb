"""Unit tests for M7 gold-set sampler, Parquet cache, Dash+Plotly app, and blind mode."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import plotly.io as pio
import polars as pl
import pytest
from plotly.utils import PlotlyJSONEncoder

from gnss_adsb.config import StudyConfig, load_config
from gnss_adsb.label.labeling_app import (
    SPEED_Y_CAP_KMH,
    LabelingStore,
    break_series_on_gaps,
    build_map_figure,
    build_strips_figure,
    create_dash_app,
    extract_missing_value_spans,
    extract_short_gap_implied_speed,
    filter_nearby_context,
    render_unblind_banner,
)
from gnss_adsb.label.sampler import (
    classify_period,
    classify_region,
    compute_intra_rater_kappa,
    summarize_gold_labels,
)
from gnss_adsb.label.theme import THEMES, verify_wcag_aa


def _make_sample_store(tmp_path: Path) -> tuple[LabelingStore, dict[str, Any], pl.DataFrame]:
    """Create a minimal tmp_path LabelingStore with 1 manifest item and Parquet event cache."""
    base_cfg = load_config()
    cfg_dict = base_cfg.model_dump()
    cfg_dict["paths"]["gold_dir"] = tmp_path / "gold"
    cfg_dict["paths"]["interim_dir"] = tmp_path / "interim"
    cfg = StudyConfig.model_validate(cfg_dict)

    cfg.paths.gold_dir.mkdir(parents=True)
    viz_dir = cfg.paths.interim_dir / "gold_viz_cache"
    viz_dir.mkdir(parents=True)

    item_row: dict[str, Any] = {
        "sample_id": "gs_001",
        "date": "2025-06-01",
        "source": "adsbx_readsb_hist",
        "period": "post_crisis_2025_2026",
        "region": "punjab_border",
        "stratum": "multi_detector",
        "is_flagged_candidate": True,
        "detectors_triggered": "D1+D3+D5",
        "source_event_id": "evt_0001",
        "primary_h3_cell": "85424e2bfffffff",
        "centroid_lat": 31.55,
        "centroid_lon": 74.36,
        "start_ms": 1748736000000,
        "end_ms": 1748736360000,  # +6 min
    }
    manifest_csv = cfg.paths.gold_dir / "sample_manifest.csv"
    with manifest_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(item_row.keys()))
        w.writeheader()
        w.writerow(item_row)

    event_df = pl.DataFrame(
        {
            "track_role": [
                "target",
                "target",
                "target",
                "target",
                "nearby",
                "nearby",
                "nearby",
                "nearby",
                "mlat",
            ],
            "track_idx": pl.Series([0, 0, 0, 0, 1, 1, 2, 2, 0], dtype=pl.Int16),
            "t_rel_min": [-1.0, 0.0, 1.0, 5.0, 0.0, 1.0, 0.0, 25.0, 0.5],
            "lat": [31.50, 31.55, 31.95, 31.62, 31.58, 31.65, 35.50, 31.60, 31.54],
            "lon": [74.30, 74.36, 74.65, 74.45, 74.32, 74.40, 74.36, 74.42, 74.35],
            "alt_baro": [
                34000.0,
                34000.0,
                34000.0,
                34000.0,
                33000.0,
                33000.0,
                33000.0,
                33000.0,
                34000.0,
            ],
            "alt_geom": [35400.0, 35450.0, 39500.0, 35500.0, None, None, None, None, None],
            "alt_res_ft": [100.0, 150.0, 4100.0, 180.0, None, None, None, None, None],
            "gs_kmh": [820.0, 825.0, 820.0, 822.0, 810.0, 810.0, 810.0, 810.0, None],
            "implied_kmh": [None, 815.0, 3800.0, 1450.0, None, None, None, None, None],
            "step_dist_km": [None, 13.6, 52.0, 41.0, None, None, None, None, None],
            "dt_prev_sec": [None, 60.0, 60.0, 240.0, None, None, None, None, None],
            "nic": pl.Series([8, 0, 0, 8, 0, 0, 8, 8, None], dtype=pl.Int16),
            "nac_p": pl.Series([10, 0, 0, 9, 0, 0, 10, 10, None], dtype=pl.Int16),
            "is_mlat": [False, False, False, False, False, False, False, False, True],
        }
    )
    event_df.write_parquet(viz_dir / "gs_001.parquet", compression="zstd")
    store = LabelingStore(cfg, round_num=1)
    return store, item_row, event_df


def test_period_and_region_classifiers() -> None:
    """Dates and coordinates map into expected study periods and geographic corridors."""
    assert classify_period("2024-05-01") == "baseline_2022_2024"
    assert classify_period("2025-04-01") == "pre_crisis_2025"
    assert classify_period("2025-05-07") == "crisis_2025"
    assert classify_period("2025-06-01") == "post_crisis_2025_2026"

    assert classify_region(31.55, 74.36) == "punjab_border"
    assert classify_region(28.61, 77.21) == "delhi_hub"
    assert classify_region(24.86, 67.01) == "karachi_sindh"
    assert classify_region(35.50, 62.00) == "other_corridor"


def test_compute_intra_rater_kappa(tmp_path: Path) -> None:
    """Cohen's kappa returns 1.0 on perfect agreement and reports disagreements accurately."""
    r1 = tmp_path / "r1.csv"
    r2 = tmp_path / "r2.csv"
    rows_r1 = [
        ("gs_001", "real-spoofing"),
        ("gs_002", "real-jamming"),
        ("gs_003", "false-alarm-data-error"),
        ("gs_004", "clean-normal"),
        ("gs_005", "real-spoofing"),
    ]
    rows_r2 = [
        ("gs_001", "real-spoofing"),
        ("gs_002", "real-jamming"),
        ("gs_003", "false-alarm-data-error"),
        ("gs_004", "clean-normal"),
        ("gs_005", "real-jamming"),
    ]
    for path, rows in ((r1, rows_r1), (r2, rows_r2)):
        with path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["sample_id", "round", "label", "note", "blind_mode", "labeled_at_utc"])
            for sid, lbl in rows:
                w.writerow([sid, 1, lbl, "", "true", "2026-12-07T00:00:00+00:00"])

    res = compute_intra_rater_kappa(r1, r2)
    assert res["n_shared"] == 5
    assert res["raw_agreement_rate"] == pytest.approx(0.8)
    assert res["kappa_binary_interference"] == pytest.approx(1.0)
    assert res["kappa_multiclass"] > 0.6
    assert res["meets_threshold_0_6"] is True
    assert res["n_disagreements"] == 1


def test_noise_rules_gap_breaks_implied_dots_and_nearby_filter(tmp_path: Path) -> None:
    """Gap breaks, <2 min implied-speed dots, y-cap, and ±10m/<=150km nearby filter work."""
    _, item_meta, event_df = _make_sample_store(tmp_path)
    target_df = event_df.filter(pl.col("track_role") == "target")

    # 1. Line break across > 2 min gap (t=1.0 -> t=5.0 inserts None)
    b_t, (b_nic,), gaps = break_series_on_gaps(
        target_df["t_rel_min"].to_list(), target_df["nic"].to_list()
    )
    assert gaps == [(1.0, 5.0)]
    assert None in b_t
    assert b_t.index(None) == b_nic.index(None)

    # 2. Implied speed strictly for consecutive points < 2 min apart, capped at 2500 km/h
    imp_t, imp_plot, imp_raw = extract_short_gap_implied_speed(target_df)
    assert imp_t == [0.0, 1.0]  # t=5.0 excluded because dt=4 min (> 2 min)
    assert imp_raw == [815.0, 3800.0]
    assert max(imp_plot) <= SPEED_Y_CAP_KMH

    # 3. Nearby aircraft strictly filtered to ±10 min AND <= 150 km
    nearby_raw = event_df.filter(pl.col("track_role") == "nearby")
    filtered = filter_nearby_context(
        nearby_raw,
        center_lat=float(item_meta["centroid_lat"]),
        center_lon=float(item_meta["centroid_lon"]),
        duration_min=6.0,
    )
    # Track 1 (close in space & time) kept; Track 2 (lat=35.5 > 400km AND t=25m > 16m) dropped
    assert filtered.height == 2
    assert set(filtered["track_idx"].to_list()) == {1}


def test_no_hex_colors_outside_theme_py() -> None:
    """Zero hard-coded hex or rgb/rgba colour literals exist outside theme.py."""
    label_dir = Path("src/gnss_adsb/label")
    hex_re = re.compile(r"#[0-9a-fA-F]{3,8}\b")
    rgb_re = re.compile(r"\brgba?\s*\(")
    offenders: list[str] = []
    for py_file in sorted(label_dir.glob("*.py")):
        if py_file.name == "theme.py":
            continue
        text = py_file.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            if hex_re.search(line) or rgb_re.search(line):
                offenders.append(f"{py_file.name}:{lineno}: {line.strip()}")
    assert offenders == [], f"Hard-coded colours found outside theme.py: {offenders}"


def test_theme_tokens_wcag_aa_templates_and_no_pure_bw() -> None:
    """All Dusk/Paper text contrasts meet WCAG AA (>=4.5:1), templates register, no #FFF/#000."""
    res = verify_wcag_aa(4.5)
    assert res["all_pass"] is True, f"WCAG AA failure: {res['checks']}"

    assert "gnss_adsb_dusk" in pio.templates
    assert "gnss_adsb_paper" in pio.templates
    assert THEMES["dusk"]["basemap"] == "carto-darkmatter"
    assert THEMES["paper"]["basemap"] == "carto-positron"

    for name, tok in THEMES.items():
        for k, val in tok.items():
            low = str(val).strip().lower()
            assert low not in {"#fff", "#ffffff", "#000", "#000000"}, (
                f"Pure white/black forbidden in theme '{name}' token '{k}': {val}"
            )


def test_dash_figures_layout_themes_and_second_cues(tmp_path: Path) -> None:
    """Dusk/Paper switch basemaps & templates, keep second cues, step lines, and no twin axes."""
    _, item_meta, event_df = _make_sample_store(tmp_path)

    # Default Dusk uses carto-darkmatter; Paper uses carto-positron
    map_dusk = build_map_figure(event_df, item_meta, theme_name="dusk")
    assert map_dusk.layout.map.style == "carto-darkmatter"
    assert map_dusk.layout.showlegend is False
    assert all(tr.type == "scattermap" for tr in map_dusk.data)

    map_paper = build_map_figure(event_df, item_meta, theme_name="paper")
    assert map_paper.layout.map.style == "carto-positron"

    # Fixed trace-slot invariant: empty vs rich events emit identical Scattermap trace counts/order
    empty_map = build_map_figure(event_df.head(0), item_meta, theme_name="dusk")
    assert [tr.name for tr in map_dusk.data] == [tr.name for tr in empty_map.data]
    assert len(map_dusk.data) == 14

    map_by_name = {tr.name: tr for tr in map_dusk.data}
    assert "Target degraded shape (NIC<5)" in map_by_name
    assert "MLAT diamond" in map_by_name
    assert "Jump segment" in map_by_name

    strips_fig, cursor_idx = build_strips_figure(event_df, item_meta, theme_name="dusk")
    assert cursor_idx == 0
    assert strips_fig.layout.shapes[0].type == "line"
    assert not hasattr(strips_fig.layout, "yaxis4") or strips_fig.layout.yaxis4.title.text is None
    assert list(strips_fig.layout.yaxis.range) == [-0.5, 11.5]
    assert list(strips_fig.layout.yaxis2.range) == [0, SPEED_Y_CAP_KMH]

    by_name = {tr.name: tr for tr in strips_fig.data}
    assert by_name["NIC (solid)"].line.shape == "hv"
    assert by_name["NIC (solid)"].line.dash == "solid"
    assert by_name["NACp (dotted)"].line.shape == "hv"
    assert by_name["NACp (dotted)"].line.dash == "dot"
    assert by_name["Implied (<2m)"].mode == "markers"
    assert by_name["Motion >1,200 (▲)"].marker.symbol == "triangle-up"
    assert None in list(by_name["NIC (solid)"].x)  # Broken across 4-min gap

    # Missing NIC draws grey hatched polygons distinctly from NIC == 0
    ev_with_null = event_df.with_columns(
        pl.when((pl.col("track_role") == "target") & (pl.col("t_rel_min") == 0.0))
        .then(None)
        .otherwise(pl.col("nic"))
        .alias("nic")
    )
    assert len(extract_missing_value_spans([-1.0, 0.0, 1.0], [8, None, 0])) == 1
    strips_null, _ = build_strips_figure(ev_with_null, item_meta, theme_name="dusk")
    miss_trace = {tr.name: tr for tr in strips_null.data}["Missing NIC (hatched)"]
    assert miss_trace.fillpattern.shape == "/"
    assert len(miss_trace.x) >= 5


def test_nearby_per_segment_coloring_hover_share_and_persistent_dashed(tmp_path: Path) -> None:
    """Nearby tracks colour amber only on NIC<5 segments, report low-NIC %, dash persistent."""
    _, item_meta, _ = _make_sample_store(tmp_path)
    df = pl.DataFrame(
        {
            "track_role": [
                "target",
                "target",
                # Neighbour 1: mixed healthy (8, 8) -> low (0, 0) -> healthy (8) => 40% low-NIC
                "nearby",
                "nearby",
                "nearby",
                "nearby",
                "nearby",
                # Neighbour 2: persistent_low_integrity=True with NIC=0 => dashed amber
                "nearby",
                "nearby",
            ],
            "track_idx": pl.Series([0, 0, 1, 1, 1, 1, 1, 2, 2], dtype=pl.Int16),
            "t_rel_min": [0.0, 1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 1.0],
            "lat": [31.50, 31.55, 31.40, 31.45, 31.50, 31.55, 31.60, 31.70, 31.75],
            "lon": [74.30, 74.36, 74.20, 74.25, 74.30, 74.35, 74.40, 74.50, 74.55],
            "alt_baro": [34000.0] * 9,
            "alt_geom": [35400.0] * 9,
            "alt_res_ft": [100.0] * 9,
            "gs_kmh": [820.0] * 9,
            "implied_kmh": [None, 820.0, None, 820.0, 820.0, 820.0, 820.0, None, 820.0],
            "step_dist_km": [None, 13.0, None, 13.0, 13.0, 13.0, 13.0, None, 13.0],
            "dt_prev_sec": [None, 60.0, None, 60.0, 60.0, 60.0, 60.0, None, 60.0],
            "nic": pl.Series([8, 8, 8, 8, 0, 0, 8, 0, 0], dtype=pl.Int16),
            "nac_p": pl.Series([10, 10, 10, 10, 0, 0, 10, 0, 0], dtype=pl.Int16),
            "is_mlat": [False] * 9,
            "persistent_low_integrity": [
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                True,
                True,
            ],
        }
    )

    fig = build_map_figure(df, item_meta, theme_name="dusk")
    by_name = {tr.name: tr for tr in fig.data}

    # Neighbour 1's healthy segment (31.40 -> 31.45) is grey; its NIC<5 segments are solid amber
    grey_lats = [x for x in by_name["Nearby normal"].lat if x is not None]
    amber_lats = [x for x in by_name["Nearby NIC < 5"].lat if x is not None]
    pers_lats = list(by_name["Nearby persistent low-NIC (dashed)"].lat)

    assert 31.40 in grey_lats and 31.45 in grey_lats
    assert 31.40 not in amber_lats
    assert 31.50 in amber_lats and 31.55 in amber_lats
    assert 31.70 not in amber_lats  # Persistent neighbour goes ONLY to dashed trace!
    assert len(pers_lats) >= 9 and None in pers_lats  # Dashed sub-segments separated by None

    # Hover tooltips report "low-NIC share of this track: X%" for both neighbours
    hover_texts = list(by_name["Nearby points"].text)
    assert any("low-NIC share of this track: 40%" in t for t in hover_texts)
    assert any(
        "low-NIC share of this track: 100%" in t and "persistent low-NIC" in t for t in hover_texts
    )


def test_blind_mode_hides_detector_verdict_and_persists_mode(tmp_path: Path) -> None:
    """When blind mode is ON (default), zero detector names or verdict text render on the tab."""
    store, item_meta, _ = _make_sample_store(tmp_path)
    app = create_dash_app(store)

    # Extract strictly the Labelling Workspace tab (index 0) and inspect serialized content
    tabs_comp = app.layout.children[-1]
    assert tabs_comp.value == "tab-label"
    label_tab = tabs_comp.children[0]
    rendered_blob = json.dumps(label_tab, cls=PlotlyJSONEncoder)

    # Also inspect live HTTP /_dash-layout response for the labelling tab
    client = app.server.test_client()
    assert client.get("/").status_code == 200
    resp_layout = client.get("/_dash-layout")
    assert resp_layout.status_code == 200
    live_label_tab = resp_layout.get_json()["props"]["children"][-1]["props"]["children"][0]
    live_blob = json.dumps(live_label_tab)

    # Forbidden detector names, stratum tags, verdict text, clues, and metric cards
    forbidden_tokens = [
        "D1+D3+D5",
        "multi_detector",
        "d1_kinematic",
        "JAMMING_ONLY",
        "UNBLINDED",
        "OBJECTIVE TELEMETRY",
        "Objective Clues",
        "strong indicator",
        "favors real RF",
        "transponder quirk",
    ]
    for token in forbidden_tokens:
        assert token not in rendered_blob, f"Blind mode leaked '{token}' in labelling tab!"
        assert token not in live_blob, f"Blind mode leaked '{token}' in live /_dash-layout!"

    # Decision Guide tab (separate from labelling tab) contains GPS altitude consistency rule
    guide_blob = json.dumps(tabs_comp.children[1], cls=PlotlyJSONEncoder)
    assert "GPS altitude still reported and consistent while NIC/NACp = 0" in guide_blob

    assert render_unblind_banner(item_meta, blind_mode=True) == ""
    unblind_el = render_unblind_banner(item_meta, blind_mode=False)
    assert "D1+D3+D5" in str(unblind_el) and "multi_detector" in str(unblind_el)

    # Verify blind_mode is persisted cleanly alongside each saved label
    store.save_label("gs_001", "real-spoofing", "clear jump + alt", blind_mode=True)
    reloaded = LabelingStore(store.cfg, round_num=1)
    assert reloaded.labels["gs_001"]["label"] == "real-spoofing"
    assert reloaded.labels["gs_001"]["blind_mode"] is True

    store.save_label("gs_001", "real-spoofing", "verified unblinded", blind_mode=False)
    reloaded2 = LabelingStore(store.cfg, round_num=1)
    assert reloaded2.labels["gs_001"]["blind_mode"] is False

    # Verify summarize_gold_labels produces privacy-safe JSON without fabricating kappa
    iso_cfg = store.cfg.model_copy(
        update={
            "paths": store.cfg.paths.model_copy(update={"processed_dir": tmp_path / "processed"})
        }
    )
    iso_cfg.paths.processed_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize_gold_labels(iso_cfg, write_report=False)
    assert summary["human_labeled_total"] == 1
    assert summary["by_label"]["real-spoofing"] == 1
    assert summary["intra_rater_kappa"]["status"] == "deferred_not_yet_collected"
