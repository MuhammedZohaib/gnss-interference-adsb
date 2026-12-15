"""Milestone 2 feasibility runner: download samples, compute coverage, and render heatmap."""

from __future__ import annotations

import gzip
import json
import math
from collections import Counter, defaultdict
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import h3
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm

from gnss_adsb.config import BBoxConfig, StudyConfig, config_hash, load_config
from gnss_adsb.download.adsblol import download_release_parts, extract_bbox_traces
from gnss_adsb.download.adsbx_samples import decode_json_payload, download_day

DEFAULT_ADSBX_DATES: tuple[date, ...] = (date(2025, 5, 1), date(2025, 6, 1))
DEFAULT_ADSBLOL_DATE: date = date(2025, 5, 1)


def _is_military(db_flags: Any) -> bool:
    """Return True if readsb dbFlags has bit 0 (military) set."""
    if db_flags is None:
        return False
    try:
        return (int(db_flags) & 1) != 0
    except (TypeError, ValueError):
        return False


def summarize_adsbx_day(
    day_dir: Path,
    bbox: BBoxConfig,
    h3_resolution: int = 5,
    nic_threshold: int = 5,
    min_aircraft_per_cell: int = 10,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Compute aggregate coverage and low-NIC metrics for one cached readsb-hist day.

    Returns aggregate statistics (with zero aircraft identifiers) plus per-H3-cell
    aggregate dictionaries for mapping.
    """
    snapshot_files = sorted(day_dir.glob("*Z.json.gz"))
    manifest_path = day_dir / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    )

    hourly_obs: Counter[int] = Counter()
    hourly_snapshots: Counter[int] = Counter()
    all_hexes: set[str] = set()
    civil_hexes: set[str] = set()
    military_hexes: set[str] = set()

    total_obs = 0
    civil_obs = 0
    military_obs = 0
    civil_adsb_icao_obs = 0
    civil_other_type_obs = 0
    civil_other_type_nic0 = 0
    obs_with_nic = 0
    obs_nic_low = 0
    obs_nic_zero = 0
    civil_obs_with_nic = 0
    civil_obs_nic_low = 0
    civil_adsb_with_nic = 0
    civil_adsb_nic_low = 0
    obs_with_nacp = 0
    obs_with_alt_geom = 0
    obs_with_gps_ok_before = 0
    type_counts: Counter[str] = Counter()
    nic_hist: Counter[str] = Counter()
    adsb_icao_nic_hist: Counter[str] = Counter()

    cell_civil_hexes: dict[str, set[str]] = defaultdict(set)
    cell_civil_low_nic_hexes: dict[str, set[str]] = defaultdict(set)
    cell_civil_obs: Counter[str] = Counter()
    cell_civil_with_nic: Counter[str] = Counter()
    cell_civil_low_nic_obs: Counter[str] = Counter()

    cell_res4_civil_hexes: dict[str, set[str]] = defaultdict(set)

    for snap_path in snapshot_files:
        data = decode_json_payload(snap_path.read_bytes())
        now_ts = data.get("now")
        if isinstance(now_ts, (int, float)):
            hour = datetime.fromtimestamp(float(now_ts), tz=UTC).hour
        else:
            hour = int(snap_path.name[:2])
        hourly_snapshots[hour] += 1

        for row in data.get("aircraft", []):
            if not isinstance(row, dict):
                continue
            lat, lon = row.get("lat"), row.get("lon")
            if lat is None or lon is None:
                continue
            lat_f, lon_f = float(lat), float(lon)
            if not (
                bbox.lat_min <= lat_f <= bbox.lat_max and bbox.lon_min <= lon_f <= bbox.lon_max
            ):
                continue

            total_obs += 1
            hourly_obs[hour] += 1
            hex_id = str(row.get("hex", "")).strip().lower()
            if hex_id:
                all_hexes.add(hex_id)

            mil = _is_military(row.get("dbFlags"))
            if mil:
                military_obs += 1
                if hex_id:
                    military_hexes.add(hex_id)
            else:
                civil_obs += 1
                if hex_id:
                    civil_hexes.add(hex_id)

            row_type = str(row.get("type", "missing"))
            type_counts[row_type] += 1
            is_adsb_icao = row_type == "adsb_icao"

            if row.get("nac_p") is not None:
                obs_with_nacp += 1
            if row.get("alt_geom") is not None:
                obs_with_alt_geom += 1
            if row.get("gpsOkBefore") is not None:
                obs_with_gps_ok_before += 1

            nic = row.get("nic")
            nic_val: int | None = None
            if nic is not None:
                try:
                    nic_val = int(nic)
                except (TypeError, ValueError):
                    nic_val = None

            if not mil:
                if is_adsb_icao:
                    civil_adsb_icao_obs += 1
                elif row_type == "other":
                    civil_other_type_obs += 1
                    if nic_val == 0:
                        civil_other_type_nic0 += 1

            if nic_val is not None:
                obs_with_nic += 1
                nic_hist[str(nic_val)] += 1
                if nic_val < nic_threshold:
                    obs_nic_low += 1
                if nic_val == 0:
                    obs_nic_zero += 1
                if not mil:
                    civil_obs_with_nic += 1
                    if nic_val < nic_threshold:
                        civil_obs_nic_low += 1
                    if is_adsb_icao:
                        adsb_icao_nic_hist[str(nic_val)] += 1
                        civil_adsb_with_nic += 1
                        if nic_val < nic_threshold:
                            civil_adsb_nic_low += 1

            if not mil and is_adsb_icao:
                cell = h3.latlng_to_cell(lat_f, lon_f, h3_resolution)
                cell4 = h3.latlng_to_cell(lat_f, lon_f, 4)
                cell_civil_obs[cell] += 1
                if hex_id:
                    cell_civil_hexes[cell].add(hex_id)
                    cell_res4_civil_hexes[cell4].add(hex_id)
                if nic_val is not None:
                    cell_civil_with_nic[cell] += 1
                    if nic_val < nic_threshold:
                        cell_civil_low_nic_obs[cell] += 1
                        if hex_id:
                            cell_civil_low_nic_hexes[cell].add(hex_id)

    hourly_summary = {f"{h:02d}": hourly_obs.get(h, 0) for h in range(24)}
    hourly_values = list(hourly_summary.values())

    cell_agg: dict[str, dict[str, Any]] = {}
    for cell, obs_n in cell_civil_obs.items():
        n_ac = len(cell_civil_hexes[cell])
        n_low_ac = len(cell_civil_low_nic_hexes[cell])
        n_with_nic = cell_civil_with_nic[cell]
        n_low_obs = cell_civil_low_nic_obs[cell]
        cell_agg[cell] = {
            "civil_obs": obs_n,
            "unique_civil_aircraft": n_ac,
            "unique_civil_low_nic_aircraft": n_low_ac,
            "low_nic_aircraft_share": round(n_low_ac / n_ac, 4) if n_ac > 0 else 0.0,
            "low_nic_obs_share": round(n_low_obs / n_with_nic, 4) if n_with_nic > 0 else 0.0,
        }

    cells_meeting_min = [
        c for c, v in cell_agg.items() if v["unique_civil_aircraft"] >= min_aircraft_per_cell
    ]
    cells_low_nic_gt10pct = [
        c for c in cells_meeting_min if cell_agg[c]["low_nic_aircraft_share"] >= 0.10
    ]
    cells_res4_meeting_min = [
        c for c, hexes in cell_res4_civil_hexes.items() if len(hexes) >= min_aircraft_per_cell
    ]

    summary = {
        "date": manifest.get("date", day_dir.name),
        "snapshots_read": len(snapshot_files),
        "snapshots_missing": manifest.get("snapshots_missing", 0),
        "raw_wire_bytes_total": manifest.get("raw_wire_bytes_total", 0),
        "cached_bytes_total": manifest.get("cached_bytes_total", 0),
        "total_bbox_observations": total_obs,
        "civil_bbox_observations": civil_obs,
        "civil_adsb_icao_observations": civil_adsb_icao_obs,
        "civil_other_type_observations": civil_other_type_obs,
        "civil_other_type_nic0_observations": civil_other_type_nic0,
        "military_bbox_observations": military_obs,
        "unique_aircraft_all": len(all_hexes),
        "unique_aircraft_civil": len(civil_hexes),
        "unique_aircraft_military": len(military_hexes),
        "snapshots_per_hour_mean": round(sum(hourly_values) / 24.0, 1),
        "snapshots_per_hour_min": min(hourly_values) if hourly_values else 0,
        "snapshots_per_hour_max": max(hourly_values) if hourly_values else 0,
        "hourly_observations": hourly_summary,
        "share_with_nic": round(obs_with_nic / total_obs, 4) if total_obs > 0 else 0.0,
        "share_nic_lt_threshold_all": (
            round(obs_nic_low / obs_with_nic, 4) if obs_with_nic > 0 else 0.0
        ),
        "share_nic_lt_threshold_civil_all_types": (
            round(civil_obs_nic_low / civil_obs_with_nic, 4) if civil_obs_with_nic > 0 else 0.0
        ),
        "share_nic_lt_threshold_civil_adsb_icao": (
            round(civil_adsb_nic_low / civil_adsb_with_nic, 4) if civil_adsb_with_nic > 0 else 0.0
        ),
        "share_nic_eq_0_all": round(obs_nic_zero / obs_with_nic, 4) if obs_with_nic > 0 else 0.0,
        "share_with_nac_p": round(obs_with_nacp / total_obs, 4) if total_obs > 0 else 0.0,
        "share_with_alt_geom": round(obs_with_alt_geom / total_obs, 4) if total_obs > 0 else 0.0,
        "share_with_gps_ok_before": (
            round(obs_with_gps_ok_before / total_obs, 4) if total_obs > 0 else 0.0
        ),
        "nic_histogram_all_types": dict(sorted(nic_hist.items(), key=lambda kv: int(kv[0]))),
        "nic_histogram_civil_adsb_icao": dict(
            sorted(adsb_icao_nic_hist.items(), key=lambda kv: int(kv[0]))
        ),
        "type_counts": dict(type_counts.most_common()),
        "h3_res5_cells_occupied": len(cell_agg),
        "h3_res5_cells_ge_min_aircraft": len(cells_meeting_min),
        "h3_res5_cells_low_nic_ge_10pct": len(cells_low_nic_gt10pct),
        "h3_res4_cells_occupied": len(cell_res4_civil_hexes),
        "h3_res4_cells_ge_min_aircraft": len(cells_res4_meeting_min),
        "observed_top_keys": manifest.get("observed_top_keys", []),
        "observed_aircraft_keys": manifest.get("observed_aircraft_keys", []),
    }
    return summary, cell_agg


def summarize_adsblol_day(
    day_dir: Path,
    bbox: BBoxConfig,
    h3_resolution: int = 5,
    nic_threshold: int = 5,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Compute aggregate coverage and MLAT availability from cached adsb.lol bbox traces."""
    cache_path = day_dir / "bbox_traces.jsonl.gz"
    manifest = json.loads((day_dir / "manifest.json").read_text(encoding="utf-8"))

    total_traces = 0
    civil_traces = 0
    military_traces = 0
    traces_with_mlat = 0
    civil_traces_with_mlat = 0

    points_in_bbox = 0
    civil_points_in_bbox = 0
    mlat_points_in_bbox = 0
    civil_mlat_points_in_bbox = 0
    points_with_nested_dict = 0
    points_with_nic = 0
    points_low_nic = 0
    nested_types: Counter[str] = Counter()
    source_flags_counter: Counter[str] = Counter()
    mlat_cells: set[str] = set()
    civil_cells: dict[str, set[str]] = defaultdict(set)
    civil_cell_pts: Counter[str] = Counter()

    with gzip.open(cache_path, mode="rt", encoding="utf-8") as handle:
        for line in handle:
            trace_obj = json.loads(line)
            total_traces += 1
            icao = str(trace_obj.get("icao", "")).strip().lower()
            mil = _is_military(trace_obj.get("dbFlags"))
            if mil:
                military_traces += 1
            else:
                civil_traces += 1

            trace_has_mlat = False
            for pt in trace_obj.get("trace", []):
                if not isinstance(pt, list) or len(pt) < 3:
                    continue
                lat, lon = pt[1], pt[2]
                if not (isinstance(lat, (int, float)) and isinstance(lon, (int, float))):
                    continue
                if not (
                    bbox.lat_min <= lat <= bbox.lat_max and bbox.lon_min <= lon <= bbox.lon_max
                ):
                    continue

                points_in_bbox += 1
                if not mil:
                    civil_points_in_bbox += 1
                    cell = h3.latlng_to_cell(float(lat), float(lon), h3_resolution)
                    civil_cell_pts[cell] += 1
                    if icao:
                        civil_cells[cell].add(icao)

                pt_is_mlat = False
                for idx, elem in enumerate(pt):
                    if isinstance(elem, str) and idx >= 5:
                        source_flags_counter[f"idx{idx}:{elem}"] += 1
                        if "mlat" in elem.lower():
                            pt_is_mlat = True
                    elif isinstance(elem, dict):
                        points_with_nested_dict += 1
                        t_val = elem.get("type")
                        if t_val is not None:
                            nested_types[str(t_val)] += 1
                            if "mlat" in str(t_val).lower():
                                pt_is_mlat = True
                        if elem.get("mlat"):
                            pt_is_mlat = True
                        nic = elem.get("nic")
                        if nic is not None:
                            try:
                                nic_int = int(nic)
                                points_with_nic += 1
                                if nic_int < nic_threshold:
                                    points_low_nic += 1
                            except (TypeError, ValueError):
                                pass

                if pt_is_mlat:
                    trace_has_mlat = True
                    mlat_points_in_bbox += 1
                    if not mil:
                        civil_mlat_points_in_bbox += 1
                        mlat_cells.add(h3.latlng_to_cell(float(lat), float(lon), h3_resolution))

            if trace_has_mlat:
                traces_with_mlat += 1
                if not mil:
                    civil_traces_with_mlat += 1

    cell_agg = {
        cell: {
            "civil_points": civil_cell_pts[cell],
            "unique_civil_aircraft": len(hexes),
            "has_mlat": cell in mlat_cells,
        }
        for cell, hexes in civil_cells.items()
    }

    summary = {
        "date": day_dir.name,
        "raw_tar_bytes": manifest.get("raw_tar_bytes", 0),
        "cached_bbox_jsonl_gz_bytes": manifest.get("cached_bbox_jsonl_gz_bytes", 0),
        "trace_files_scanned_global": manifest.get("trace_files_scanned", 0),
        "bbox_traces_total": total_traces,
        "bbox_traces_civil": civil_traces,
        "bbox_traces_military": military_traces,
        "bbox_points_total": points_in_bbox,
        "bbox_points_civil": civil_points_in_bbox,
        "traces_with_mlat_in_bbox": traces_with_mlat,
        "civil_traces_with_mlat_in_bbox": civil_traces_with_mlat,
        "mlat_points_in_bbox": mlat_points_in_bbox,
        "civil_mlat_points_in_bbox": civil_mlat_points_in_bbox,
        "share_civil_points_mlat": (
            round(civil_mlat_points_in_bbox / civil_points_in_bbox, 5)
            if civil_points_in_bbox > 0
            else 0.0
        ),
        "h3_res5_cells_occupied": len(cell_agg),
        "h3_res5_cells_ge_10_civil": sum(
            1 for v in cell_agg.values() if v["unique_civil_aircraft"] >= 10
        ),
        "h3_res5_cells_with_mlat": len(mlat_cells),
        "points_with_nested_dict": points_with_nested_dict,
        "points_with_nic": points_with_nic,
        "share_nested_nic_lt_threshold": (
            round(points_low_nic / points_with_nic, 4) if points_with_nic > 0 else 0.0
        ),
        "nested_type_counts": dict(nested_types.most_common()),
        "point_string_indicators": dict(source_flags_counter.most_common(20)),
        "observed_trace_top_keys": manifest.get("observed_trace_top_keys", []),
        "observed_point_lengths": manifest.get("observed_point_lengths", []),
        "observed_point_index_types": manifest.get("observed_point_index_types", {}),
        "observed_point_nested_dict_keys": manifest.get("observed_point_nested_dict_keys", []),
    }
    return summary, cell_agg


def render_coverage_heatmap(
    cell_aggs_by_label: dict[str, dict[str, dict[str, Any]]],
    bbox: BBoxConfig,
    out_pdf: Path,
    out_png: Path,
) -> None:
    """Render side-by-side H3 resolution-5 coverage heatmaps (unique civil aircraft/cell)."""
    labels = list(cell_aggs_by_label.keys())
    n_panels = len(labels)
    fig, axes = plt.subplots(1, n_panels, figsize=(5.2 * n_panels, 4.6), constrained_layout=True)
    if n_panels == 1:
        axes = [axes]

    all_counts = [
        v["unique_civil_aircraft"]
        for agg in cell_aggs_by_label.values()
        for v in agg.values()
        if v["unique_civil_aircraft"] > 0
    ]
    vmax = max(all_counts) if all_counts else 10
    norm = LogNorm(vmin=1, vmax=max(vmax, 10))
    cmap = plt.get_cmap("viridis")

    # Key reference cities for geographic orientation (offset labels to avoid overlap)
    landmarks = [
        ("Karachi", 24.86, 67.01, 0.25, 0.15, "left"),
        ("Lahore", 31.55, 74.36, -0.30, -0.45, "right"),
        ("Islamabad", 33.68, 73.05, 0.25, 0.20, "left"),
        ("Kabul", 34.55, 69.21, 0.25, 0.15, "left"),
        ("Delhi", 28.61, 77.21, 0.25, 0.15, "left"),
        ("Amritsar", 31.63, 74.87, 0.30, 0.25, "left"),
    ]

    last_collection: PolyCollection | None = None
    for ax, label in zip(axes, labels, strict=True):
        agg = cell_aggs_by_label[label]
        polys: list[list[tuple[float, float]]] = []
        values: list[float] = []
        for cell, stats in agg.items():
            count = stats["unique_civil_aircraft"]
            if count <= 0:
                continue
            boundary = h3.cell_to_boundary(cell)
            polys.append([(lon, lat) for lat, lon in boundary])
            values.append(float(count))

        if polys:
            coll = PolyCollection(
                polys,
                cmap=cmap,
                norm=norm,
                edgecolors="none",
                alpha=0.92,
            )
            coll.set_array(values)
            ax.add_collection(coll)
            last_collection = coll

        for city, lat, lon, dx, dy, ha in landmarks:
            ax.plot(
                lon, lat, marker="o", markersize=3.0, color="#ffffff", markeredgecolor="#111111"
            )
            ax.text(
                lon + dx,
                lat + dy,
                city,
                fontsize=7.5,
                ha=ha,
                color="#111111",
                bbox={"facecolor": "white", "alpha": 0.72, "edgecolor": "none", "pad": 0.8},
            )

        ax.set_xlim(bbox.lon_min, bbox.lon_max)
        ax.set_ylim(bbox.lat_min, bbox.lat_max)
        ax.set_aspect(1.0 / math.cos(math.radians(0.5 * (bbox.lat_min + bbox.lat_max))))
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.set_title(label, fontsize=10)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.4)

    if last_collection is not None:
        cbar = fig.colorbar(last_collection, ax=axes, shrink=0.88, pad=0.02)
        cbar.set_label("Unique civil aircraft per H3 res-5 cell (log scale)")

    fig.suptitle(
        "This study M2 Feasibility: South Asia H3 Res-5 Civil ADS-B (adsb_icao) Coverage",
        fontsize=11,
    )
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_png, format="png", dpi=200)
    plt.close(fig)


def render_low_nic_heatmap(
    cell_aggs_by_label: dict[str, dict[str, dict[str, Any]]],
    bbox: BBoxConfig,
    min_aircraft: int,
    out_pdf: Path,
    out_png: Path,
) -> None:
    """Render side-by-side H3 res-5 share of civil adsb_icao aircraft with NIC < 5."""
    labels = list(cell_aggs_by_label.keys())
    n_panels = len(labels)
    fig, axes = plt.subplots(1, n_panels, figsize=(5.5 * n_panels, 4.6), constrained_layout=True)
    if n_panels == 1:
        axes = [axes]

    cmap = plt.get_cmap("magma_r")
    landmarks = [
        ("Karachi", 24.86, 67.01, 0.25, 0.15, "left"),
        ("Lahore", 31.55, 74.36, -0.30, -0.45, "right"),
        ("Islamabad", 33.68, 73.05, 0.25, 0.20, "left"),
        ("Kabul", 34.55, 69.21, 0.25, 0.15, "left"),
        ("Delhi", 28.61, 77.21, 0.25, 0.15, "left"),
        ("Amritsar", 31.63, 74.87, 0.30, 0.25, "left"),
    ]

    last_collection: PolyCollection | None = None
    for ax, label in zip(axes, labels, strict=True):
        agg = cell_aggs_by_label[label]
        polys: list[list[tuple[float, float]]] = []
        values: list[float] = []
        for cell, stats in agg.items():
            if stats["unique_civil_aircraft"] < min_aircraft:
                continue
            boundary = h3.cell_to_boundary(cell)
            polys.append([(lon, lat) for lat, lon in boundary])
            values.append(100.0 * float(stats["low_nic_aircraft_share"]))

        if polys:
            coll = PolyCollection(
                polys,
                cmap=cmap,
                edgecolors="none",
                alpha=0.92,
            )
            coll.set_array(values)
            coll.set_clim(0.0, 50.0)
            ax.add_collection(coll)
            last_collection = coll

        for city, lat, lon, dx, dy, ha in landmarks:
            ax.plot(
                lon, lat, marker="o", markersize=3.0, color="#ffffff", markeredgecolor="#111111"
            )
            ax.text(
                lon + dx,
                lat + dy,
                city,
                fontsize=7.5,
                ha=ha,
                color="#111111",
                bbox={"facecolor": "white", "alpha": 0.72, "edgecolor": "none", "pad": 0.8},
            )

        ax.set_xlim(bbox.lon_min, bbox.lon_max)
        ax.set_ylim(bbox.lat_min, bbox.lat_max)
        ax.set_aspect(1.0 / math.cos(math.radians(0.5 * (bbox.lat_min + bbox.lat_max))))
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.set_title(label, fontsize=10)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.4)

    if last_collection is not None:
        cbar = fig.colorbar(last_collection, ax=axes, shrink=0.88, pad=0.02, extend="max")
        cbar.set_label("Civil adsb_icao aircraft with NIC < 5 (%)")

    fig.suptitle(
        f"M2 Feasibility: Low-NIC Share (NIC < 5, >= {min_aircraft} Civil Aircraft/Cell)",
        fontsize=11,
    )
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_png, format="png", dpi=200)
    plt.close(fig)


def run_feasibility(cfg: StudyConfig | None = None) -> dict[str, Any]:
    """Execute full M2 feasibility pipeline using real downloaded/cached files."""
    cfg = cfg if cfg is not None else load_config()
    raw_root = cfg.paths.raw_data_dir
    adsbx_root = raw_root / "adsbx_samples"
    adsblol_root = raw_root / "adsblol"

    adsbx_summaries: dict[str, dict[str, Any]] = {}
    heatmap_inputs: dict[str, dict[str, dict[str, Any]]] = {}
    low_nic_inputs: dict[str, dict[str, dict[str, Any]]] = {}

    for target_date in DEFAULT_ADSBX_DATES:
        download_day(
            target_date=target_date,
            out_root=adsbx_root,
            bbox=cfg.bbox,
            step_seconds=60,
            max_workers=8,
        )
        day_dir = (
            adsbx_root
            / target_date.strftime("%Y")
            / target_date.strftime("%m")
            / target_date.strftime("%d")
        )
        summary, cell_agg = summarize_adsbx_day(
            day_dir=day_dir,
            bbox=cfg.bbox,
            h3_resolution=cfg.spatial.h3_resolution,
            nic_threshold=cfg.jamming.nic_threshold,
            min_aircraft_per_cell=cfg.jamming.min_aircraft_per_cell,
        )
        iso = target_date.isoformat()
        adsbx_summaries[iso] = summary
        heatmap_inputs[f"ADS-B Exchange\n{iso} (adsb_icao, 1/min)"] = cell_agg
        low_nic_inputs[f"ADS-B Exchange {iso}\n(civil adsb_icao)"] = cell_agg

    part_paths, _ = download_release_parts(
        target_date=DEFAULT_ADSBLOL_DATE,
        out_root=adsblol_root,
    )
    lol_day_dir = adsblol_root / DEFAULT_ADSBLOL_DATE.isoformat()
    extract_bbox_traces(part_paths=part_paths, out_dir=lol_day_dir, bbox=cfg.bbox)
    lol_summary, lol_cells = summarize_adsblol_day(
        day_dir=lol_day_dir,
        bbox=cfg.bbox,
        h3_resolution=cfg.spatial.h3_resolution,
        nic_threshold=cfg.jamming.nic_threshold,
    )
    heatmap_inputs[f"adsb.lol Traces\n{DEFAULT_ADSBLOL_DATE.isoformat()} (full)"] = lol_cells

    out_pdf = cfg.paths.figures_dir / "m2_coverage_heatmap.pdf"
    out_png = cfg.paths.figures_dir / "m2_coverage_heatmap.png"
    render_coverage_heatmap(
        cell_aggs_by_label=heatmap_inputs,
        bbox=cfg.bbox,
        out_pdf=out_pdf,
        out_png=out_png,
    )

    low_nic_pdf = cfg.paths.figures_dir / "m2_low_nic_heatmap.pdf"
    low_nic_png = cfg.paths.figures_dir / "m2_low_nic_heatmap.png"
    render_low_nic_heatmap(
        cell_aggs_by_label=low_nic_inputs,
        bbox=cfg.bbox,
        min_aircraft=cfg.jamming.min_aircraft_per_cell,
        out_pdf=low_nic_pdf,
        out_png=low_nic_png,
    )

    result = {
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "config_hash": config_hash(cfg),
        "bbox": cfg.bbox.model_dump(),
        "h3_resolution": cfg.spatial.h3_resolution,
        "nic_threshold": cfg.jamming.nic_threshold,
        "min_aircraft_per_cell": cfg.jamming.min_aircraft_per_cell,
        "adsbx_samples": adsbx_summaries,
        "adsblol": {DEFAULT_ADSBLOL_DATE.isoformat(): lol_summary},
        "figures": {
            "coverage_heatmap_pdf": str(out_pdf),
            "coverage_heatmap_png": str(out_png),
            "low_nic_heatmap_pdf": str(low_nic_pdf),
            "low_nic_heatmap_png": str(low_nic_png),
        },
    }
    summary_path = cfg.paths.processed_dir / "m2_feasibility_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    """CLI entry point for ``make feasibility``."""
    summary = run_feasibility()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
