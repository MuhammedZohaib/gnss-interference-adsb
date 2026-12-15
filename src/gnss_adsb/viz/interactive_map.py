"""Milestone 10: Aggregate-only interactive HTML hotspot map for README and Zenodo.

Uses Plotly ``Choroplethmap`` over Carto Positron (no API token required) to render
persistent H3 resolution-5 dual-integrity (``NIC<5 & NACp<8``) interference rates
across South Asia (2022-2026) with major civil airport overlays. Strictly aggregate
cell statistics only—zero aircraft identifiers or individual trajectories.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import h3
import plotly.graph_objects as go
import polars as pl

from gnss_adsb.analyze.study_analysis import MAJOR_AIRPORTS
from gnss_adsb.config import StudyConfig, load_config


def build_interactive_hotspot_map(
    cfg: StudyConfig,
    *,
    min_active_months: int = 12,
) -> Path:
    """Build and save the standalone aggregate interactive HTML map."""
    jam_path = cfg.paths.processed_dir / "jamming_daily_h3_res5.parquet"
    df = pl.read_parquet(jam_path).filter(
        (pl.col("source") == "adsbx_readsb_hist") & pl.col("meets_min_aircraft")
    )

    agg = (
        df.group_by("h3_cell")
        .agg(
            pl.len().alias("active_months"),
            pl.col("n_aircraft").mean().alias("mean_daily_ac"),
            pl.col("dual_low_aircraft_share").mean().alias("mean_dual"),
            (pl.col("dual_low_aircraft_share") >= 0.10).sum().alias("months_ge10"),
        )
        .filter(pl.col("active_months") >= min_active_months)
        .sort("mean_dual", descending=True)
    )

    features: list[dict[str, Any]] = []
    ids: list[str] = []
    z_vals: list[float] = []
    hover_texts: list[str] = []

    for r in agg.iter_rows(named=True):
        cell = str(r["h3_cell"])
        boundary = h3.cell_to_boundary(cell)
        ring = [[round(lon, 4), round(lat, 4)] for lat, lon in boundary]
        ring.append(ring[0])
        features.append(
            {
                "type": "Feature",
                "id": cell,
                "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": {"h3_cell": cell},
            }
        )
        pct = 100.0 * float(r["mean_dual"])
        ids.append(cell)
        z_vals.append(round(pct, 2))
        hover_texts.append(
            f"H3-5 cell: {cell}<br>"
            f"Mean dual-low (NIC<5 & NACp<8): {pct:.2f}%<br>"
            f"Active months (>=10 ac/day): {int(r['active_months'])} / 60<br>"
            f"High-interference months (>=10%): {int(r['months_ge10'])}<br>"
            f"Mean civil aircraft/day: {float(r['mean_daily_ac']):.1f}"
        )

    geojson = {"type": "FeatureCollection", "features": features}

    fig = go.Figure()
    fig.add_trace(
        go.Choroplethmap(
            geojson=geojson,
            locations=ids,
            z=z_vals,
            zmin=0.0,
            zmax=12.0,
            colorscale="YlOrRd",
            marker_opacity=0.72,
            marker_line_width=0.3,
            marker_line_color="#DDD7CB",
            text=hover_texts,
            hovertemplate="%{text}<extra></extra>",
            colorbar={"title": "Mean Dual-Low (%)"},
            name="Persistent H3-5 Hotspots",
        )
    )

    fig.add_trace(
        go.Scattermap(
            lat=[ap["lat"] for ap in MAJOR_AIRPORTS],
            lon=[ap["lon"] for ap in MAJOR_AIRPORTS],
            mode="markers+text",
            marker={"size": 8, "color": "#2B2A28"},
            text=[ap["iata"] for ap in MAJOR_AIRPORTS],
            textposition="top right",
            hovertext=[f"{ap['iata']} — {ap['name']} ({ap['country']})" for ap in MAJOR_AIRPORTS],
            hoverinfo="text",
            name="Major Civil Airports",
        )
    )

    fig.update_layout(
        title=(
            "Persistent South Asia GNSS Dual-Integrity Hotspots "
            "(H3 Res-5, 2022–2026, Aggregate Civil ADS-B Only)"
        ),
        map={
            "style": "carto-positron",
            "center": {"lat": 30.2, "lon": 71.5},
            "zoom": 4.6,
        },
        margin={"r": 12, "t": 46, "l": 12, "b": 12},
        height=720,
        legend={"orientation": "h", "yanchor": "bottom", "y": 0.01, "x": 0.01},
    )

    out_path = cfg.paths.figures_dir / "interference_map.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    return out_path


def main() -> None:
    """CLI entry point for building the aggregate interactive HTML map."""
    parser = argparse.ArgumentParser(description="Build this study aggregate interactive HTML map.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = build_interactive_hotspot_map(cfg)
    print(f"Saved interactive aggregate map to: {out}")


if __name__ == "__main__":
    main()
