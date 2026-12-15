"""Dash + Plotly interactive labelling application for Milestone 7 gold-set annotation.

Design:
- Colour theme: centralized Okabe-Ito tokens in ``gnss_adsb.label.theme`` with two themes
  (``dusk`` default, ``paper`` daytime/export) persisted via ``dcc.Store(storage_type="local")``.
  Zero hard-coded colour hexes live in this module.
- Left pane: real map (``go.Scattermap``; ``carto-darkmatter`` in Dusk, ``carto-positron`` in
  Paper, no API token required).
- Right pane: three stacked time strips sharing one x-axis (integrity, speed, altitude residual).
- Bottom bar: 6-class label buttons (subtle coloured left border; selected gets 2px border + ✓),
  navigation, notes, and blind-mode persistence.
- Separate tab: Decision Guide & Field Glossary (kept strictly off the labelling canvas).
- Linked interaction: hovering/clicking any strip moves the map cursor marker and vertical
  cursor line across all strips; clicking/selecting a target point on the map highlights
  that timestamp across all strips.
- Blind mode (default ON): hides detector names, stratum tags, verdict text, objective
  clues, and metric cards; saves ``blind_mode`` with every saved label row.
"""

from __future__ import annotations

import argparse
import csv
import math
from datetime import UTC, datetime
from functools import lru_cache
from typing import Any
from urllib.parse import parse_qs

import dash
import plotly.graph_objects as go
import polars as pl
from dash import Input, Output, Patch, State, ctx, dcc, html
from plotly.subplots import make_subplots

from gnss_adsb.config import StudyConfig, load_config
from gnss_adsb.label.sampler import EVENT_CACHE_SCHEMA, VALID_LABELS
from gnss_adsb.label.theme import (
    DEFAULT_THEME,
    EVIDENCE_LEGEND_TEXT,
    build_theme_css,
    get_theme,
    normalize_theme_name,
    register_plotly_templates,
)

register_plotly_templates()

MAX_GAP_MIN = 2.0
SPEED_Y_CAP_KMH = 2500.0
JUMP_SPEED_KMH = 1200.0
NEARBY_PAD_MIN = 10.0
NEARBY_MAX_KM = 150.0

LABEL_BUTTON_SPECS: tuple[tuple[str, str], ...] = (
    ("1", "real-jamming"),
    ("2", "real-spoofing"),
    ("3", "false-alarm-coverage"),
    ("4", "false-alarm-data-error"),
    ("5", "uncertain"),
    ("6", "clean-normal"),
)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two WGS84 points."""
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * 6371.0088 * math.asin(min(1.0, math.sqrt(a)))


def _dashed_map_segment(
    lat1: float, lon1: float, lat2: float, lon2: float, n_dashes: int = 9
) -> tuple[list[float | None], list[float | None]]:
    """Build alternating dash sub-segments separated by ``None`` for MapLibre ``Scattermap``."""
    lats: list[float | None] = []
    lons: list[float | None] = []
    steps = max(3, n_dashes * 2 - 1)
    for k in range(0, steps, 2):
        f0 = k / steps
        f1 = min(1.0, (k + 1) / steps)
        lats.extend([lat1 + (lat2 - lat1) * f0, lat1 + (lat2 - lat1) * f1, None])
        lons.extend([lon1 + (lon2 - lon1) * f0, lon1 + (lon2 - lon1) * f1, None])
    return lats, lons


def _map_shape_polylines(
    lats: list[float],
    lons: list[float],
    *,
    shape: str,
    radius_deg: float,
) -> tuple[list[float | None], list[float | None]]:
    """Build vector triangle or hollow-diamond polylines for MapLibre (zero font dependency)."""
    out_lat: list[float | None] = []
    out_lon: list[float | None] = []
    for la, lo in zip(lats, lons, strict=True):
        cos_lat = max(0.25, math.cos(math.radians(la)))
        dlon = radius_deg / cos_lat
        dlat = radius_deg
        if shape == "triangle":
            pts = [
                (la + dlat, lo),
                (la - 0.75 * dlat, lo + 0.9 * dlon),
                (la - 0.75 * dlat, lo - 0.9 * dlon),
                (la + dlat, lo),
            ]
        else:  # hollow diamond
            pts = [
                (la + dlat, lo),
                (la, lo + dlon),
                (la - dlat, lo),
                (la, lo - dlon),
                (la + dlat, lo),
            ]
        out_lat.extend([p[0] for p in pts] + [None])
        out_lon.extend([p[1] for p in pts] + [None])
    return out_lat, out_lon


def break_series_on_gaps(
    times: list[float],
    *series_list: list[Any],
    max_gap_min: float = MAX_GAP_MIN,
) -> tuple[list[float | None], list[list[Any]], list[tuple[float, float]]]:
    """Insert ``None`` breaks into aligned series wherever consecutive ``times`` jump > max_gap_min.

    Returns:
        ``(broken_times, broken_series_list, gap_spans)`` where ``gap_spans`` lists
        ``(t_prev, t_curr)`` pairs exceeding ``max_gap_min``.
    """
    if not times:
        return [], [[] for _ in series_list], []

    out_t: list[float | None] = [times[0]]
    out_s: list[list[Any]] = [[s[0]] for s in series_list]
    gaps: list[tuple[float, float]] = []

    for i in range(1, len(times)):
        dt = times[i] - times[i - 1]
        if dt > max_gap_min:
            gaps.append((times[i - 1], times[i]))
            out_t.append(None)
            for acc in out_s:
                acc.append(None)
        out_t.append(times[i])
        for acc, src in zip(out_s, series_list, strict=True):
            acc.append(src[i])

    return out_t, out_s, gaps


def extract_missing_value_spans(
    times: list[float],
    values: list[Any],
    *,
    default_half_pad_min: float = 0.12,
) -> list[tuple[float, float]]:
    """Return contiguous ``(t0, t1)`` intervals where ``values[i] is None``."""
    if not times or len(times) != len(values):
        return []
    spans: list[tuple[float, float]] = []
    n = len(times)
    i = 0
    while i < n:
        if values[i] is not None:
            i += 1
            continue
        start_idx = i
        while i < n and values[i] is None:
            i += 1
        end_idx = i - 1
        t_left = (
            0.5 * (times[start_idx - 1] + times[start_idx])
            if start_idx > 0
            else times[start_idx] - default_half_pad_min
        )
        t_right = (
            0.5 * (times[end_idx] + times[end_idx + 1])
            if end_idx + 1 < n
            else times[end_idx] + default_half_pad_min
        )
        if t_right <= t_left:
            t_left -= default_half_pad_min
            t_right += default_half_pad_min
        spans.append((t_left, t_right))
    return spans


def extract_short_gap_implied_speed(
    target_df: pl.DataFrame,
    *,
    max_gap_min: float = MAX_GAP_MIN,
    cap_kmh: float = SPEED_Y_CAP_KMH,
) -> tuple[list[float], list[float], list[float]]:
    """Return ``(times, plotted_kmh, raw_kmh)`` strictly for consecutive points < max_gap_min apart.

    Values exceeding ``cap_kmh`` are clamped visually to ``cap_kmh - 20`` while preserving
    ``raw_kmh`` for hover tooltips so extreme teleports remain visible on the capped axis.
    """
    if target_df.height < 2:
        return [], [], []

    df = target_df.sort("t_rel_min")
    t_vals = df["t_rel_min"].to_list()
    imp_vals = df["implied_kmh"].to_list()
    dt_prev_vals = (
        df["dt_prev_sec"].to_list() if "dt_prev_sec" in df.columns else [None] * len(t_vals)
    )

    out_t: list[float] = []
    out_plot: list[float] = []
    out_raw: list[float] = []
    max_gap_sec = max_gap_min * 60.0

    for i in range(1, len(t_vals)):
        imp = imp_vals[i]
        if imp is None:
            continue
        dt_min = float(t_vals[i]) - float(t_vals[i - 1])
        dt_s = dt_prev_vals[i]
        if not (0.0 < dt_min < max_gap_min):
            continue
        if dt_s is not None and not (0.0 < float(dt_s) < max_gap_sec):
            continue
        raw_v = float(imp)
        out_t.append(float(t_vals[i]))
        out_plot.append(min(raw_v, cap_kmh - 90.0))
        out_raw.append(raw_v)

    return out_t, out_plot, out_raw


def filter_nearby_context(
    nearby_df: pl.DataFrame,
    *,
    center_lat: float,
    center_lon: float,
    duration_min: float,
    pad_min: float = NEARBY_PAD_MIN,
    max_km: float = NEARBY_MAX_KM,
) -> pl.DataFrame:
    """Enforce ±10 min and <=150 km spatial-temporal bounds on nearby aircraft."""
    if nearby_df.height == 0:
        return nearby_df

    in_t = nearby_df.filter(
        (pl.col("t_rel_min") >= -pad_min) & (pl.col("t_rel_min") <= duration_min + pad_min)
    )
    if in_t.height == 0:
        return in_t

    keep_mask = [
        _haversine_km(center_lat, center_lon, float(la), float(lo)) <= max_km
        for la, lo in zip(in_t["lat"].to_list(), in_t["lon"].to_list(), strict=True)
    ]
    return in_t.filter(pl.Series(keep_mask))


def _estimate_map_zoom(lats: list[float], lons: list[float]) -> float:
    """Compute a comfortable basemap zoom level fitting the target track."""
    if not lats or not lons:
        return 6.5
    span = max(max(lats) - min(lats), max(lons) - min(lons), 0.15)
    zoom = math.log2(360.0 / (span * 2.4))
    return round(min(10.5, max(4.5, zoom)), 2)


def build_map_figure(
    event_df: pl.DataFrame,
    item_meta: dict[str, Any],
    cursor_t: float | None = None,
    theme_name: str = DEFAULT_THEME,
) -> go.Figure:
    """Build the left-hand Plotly ``Scattermap`` using centralized theme tokens & second cues."""
    tok = get_theme(theme_name)
    center_lat = float(item_meta["centroid_lat"])
    center_lon = float(item_meta["centroid_lon"])
    dur_min = max(0.0, (int(item_meta["end_ms"]) - int(item_meta["start_ms"])) / 60_000.0)

    target_df = event_df.filter(pl.col("track_role") == "target").sort("t_rel_min")
    nearby_df = filter_nearby_context(
        event_df.filter(pl.col("track_role") == "nearby").sort(["track_idx", "t_rel_min"]),
        center_lat=center_lat,
        center_lon=center_lon,
        duration_min=dur_min,
    )
    mlat_df = event_df.filter(pl.col("track_role") == "mlat").sort("t_rel_min")

    fig = go.Figure()

    # 1. Nearby tracks coloured per segment:
    #    - faded grey where healthy (NIC >= 5 or null)
    #    - solid amber ONLY on segments where that neighbour's NIC < 5
    #    - dashed amber on low-NIC segments of persistent_low_integrity neighbours (weak evidence)
    #    Plus a fixed hover trace reporting "low-NIC share of this track: X%" (zero identifiers).
    grey_lats: list[float | None] = []
    grey_lons: list[float | None] = []
    low_lats: list[float | None] = []
    low_lons: list[float | None] = []
    pers_lats: list[float | None] = []
    pers_lons: list[float | None] = []
    nb_hover_lats: list[float] = []
    nb_hover_lons: list[float] = []
    nb_hover_txt: list[str] = []

    has_pers_col = "persistent_low_integrity" in nearby_df.columns
    if nearby_df.height > 0:
        for tid in nearby_df["track_idx"].unique(maintain_order=True).to_list():
            sub = nearby_df.filter(pl.col("track_idx") == tid).sort("t_rel_min")
            if sub.height < 2:
                continue
            t_nb = [float(x) for x in sub["t_rel_min"].to_list()]
            la_nb = [float(x) for x in sub["lat"].to_list()]
            lo_nb = [float(x) for x in sub["lon"].to_list()]
            nic_nb = sub["nic"].to_list()
            is_persistent = (
                bool(sub["persistent_low_integrity"].fill_null(False).any())
                if has_pers_col
                else False
            )

            valid_nics = [int(v) for v in nic_nb if v is not None]
            if valid_nics:
                low_pct = round(100.0 * sum(1 for v in valid_nics if v < 5) / len(valid_nics))
                share_str = f"{low_pct}%"
            else:
                share_str = "N/A"
            pers_suffix = " · persistent low-NIC (weak evidence)" if is_persistent else ""

            for la, lo, t_v, n_v in zip(la_nb, lo_nb, t_nb, nic_nb, strict=True):
                dist_km = _haversine_km(center_lat, center_lon, la, lo)
                nic_str = str(int(n_v)) if n_v is not None else "—"
                nb_hover_lats.append(la)
                nb_hover_lons.append(lo)
                nb_hover_txt.append(
                    f"{t_v:+.1f} min · {dist_km:.0f} km · NIC {nic_str}<br>"
                    f"low-NIC share of this track: {share_str}{pers_suffix}"
                )

            for i in range(len(t_nb) - 1):
                if t_nb[i + 1] - t_nb[i] > MAX_GAP_MIN:
                    continue
                seg_low = (nic_nb[i] is not None and int(nic_nb[i]) < 5) or (
                    nic_nb[i + 1] is not None and int(nic_nb[i + 1]) < 5
                )
                if not seg_low:
                    grey_lats.extend([la_nb[i], la_nb[i + 1], None])
                    grey_lons.extend([lo_nb[i], lo_nb[i + 1], None])
                elif is_persistent:
                    dlats, dlons = _dashed_map_segment(
                        la_nb[i], lo_nb[i], la_nb[i + 1], lo_nb[i + 1], n_dashes=5
                    )
                    pers_lats.extend(dlats)
                    pers_lons.extend(dlons)
                else:
                    low_lats.extend([la_nb[i], la_nb[i + 1], None])
                    low_lons.extend([lo_nb[i], lo_nb[i + 1], None])

    # ALWAYS emit the exact same fixed trace slots in fixed order (empty lat/lon when unused).
    # Dynamically adding/removing Scattermap traces across Plotly.react updates triggers a
    # MapLibre GL layer-diff promise rejection after ~6-8 switches that freezes the map.
    fig.add_trace(
        go.Scattermap(
            lat=grey_lats,
            lon=grey_lons,
            mode="lines",
            line={"color": tok["nearby_normal_rgba"], "width": 1.3},
            hoverinfo="skip",
            showlegend=False,
            name="Nearby normal",
        )
    )
    fig.add_trace(
        go.Scattermap(
            lat=low_lats,
            lon=low_lons,
            mode="lines",
            line={"color": tok["nearby_low_nic"], "width": 1.9},
            opacity=0.88,
            hoverinfo="skip",
            showlegend=False,
            name="Nearby NIC < 5",
        )
    )
    fig.add_trace(
        go.Scattermap(
            lat=pers_lats,
            lon=pers_lons,
            mode="lines",
            line={"color": tok["nearby_low_nic"], "width": 1.6},
            opacity=0.72,
            hoverinfo="skip",
            showlegend=False,
            name="Nearby persistent low-NIC (dashed)",
        )
    )
    fig.add_trace(
        go.Scattermap(
            lat=nb_hover_lats,
            lon=nb_hover_lons,
            mode="markers",
            marker={"size": 7, "color": tok["nearby_normal_rgba"], "opacity": 0.01},
            text=nb_hover_txt,
            hovertemplate="%{text}<extra></extra>",
            showlegend=False,
            name="Nearby points",
        )
    )

    # 2. Target segments, markers, and endpoints (all fixed trace slots)
    norm_lats: list[float | None] = []
    norm_lons: list[float | None] = []
    jump_lats: list[float | None] = []
    jump_lons: list[float | None] = []
    jump_mid_lat: list[float] = []
    jump_mid_lon: list[float] = []
    jump_mid_txt: list[str] = []
    h_lats: list[float] = []
    h_lons: list[float] = []
    h_t: list[float] = []
    h_hover: list[str] = []
    tri_lat: list[float | None] = []
    tri_lon: list[float | None] = []
    d_lats: list[float] = []
    d_lons: list[float] = []
    d_t: list[float] = []
    d_hover: list[str] = []
    end_lats: list[float] = []
    end_lons: list[float] = []
    end_txt: list[str] = []
    cursor_lat: list[float] = []
    cursor_lon: list[float] = []
    cursor_txt: list[str] = []

    if target_df.height > 0:
        t_list = [float(x) for x in target_df["t_rel_min"].to_list()]
        lat_list = [float(x) for x in target_df["lat"].to_list()]
        lon_list = [float(x) for x in target_df["lon"].to_list()]
        nic_list = target_df["nic"].to_list()
        nacp_list = target_df["nac_p"].to_list()
        gs_list = target_df["gs_kmh"].to_list()
        imp_list = target_df["implied_kmh"].to_list()

        for i in range(len(t_list) - 1):
            dt_min = t_list[i + 1] - t_list[i]
            d_km = _haversine_km(lat_list[i], lon_list[i], lat_list[i + 1], lon_list[i + 1])
            dt_h = dt_min / 60.0
            is_jump = (imp_list[i + 1] is not None and float(imp_list[i + 1]) > JUMP_SPEED_KMH) or (
                dt_h > 0 and d_km > JUMP_SPEED_KMH * dt_h + 20.0
            )
            if is_jump:
                dlats, dlons = _dashed_map_segment(
                    lat_list[i], lon_list[i], lat_list[i + 1], lon_list[i + 1]
                )
                jump_lats.extend(dlats)
                jump_lons.extend(dlons)
                jump_mid_lat.append(0.5 * (lat_list[i] + lat_list[i + 1]))
                jump_mid_lon.append(0.5 * (lon_list[i] + lon_list[i + 1]))
                spd_lbl = d_km / dt_h if dt_h > 0 else float(imp_list[i + 1] or 0.0)
                jump_mid_txt.append(f"JUMP {d_km:.0f} km · {spd_lbl:,.0f} km/h")
            elif dt_min <= MAX_GAP_MIN:
                norm_lats.extend([lat_list[i], lat_list[i + 1], None])
                norm_lons.extend([lon_list[i], lon_list[i + 1], None])

        h_idx = [i for i, n in enumerate(nic_list) if n is None or int(n) >= 5]
        d_idx = [i for i, n in enumerate(nic_list) if n is not None and int(n) < 5]

        def _hover_for(indices: list[int]) -> list[str]:
            out: list[str] = []
            for idx in indices:
                t_v, n_v, p_v, g_v = t_list[idx], nic_list[idx], nacp_list[idx], gs_list[idx]
                gs_part = f" · GS={g_v:.0f} km/h" if g_v is not None else ""
                out.append(
                    f"t = {t_v:+.2f} min<br>"
                    f"NIC={n_v if n_v is not None else '—'} · "
                    f"NACp={p_v if p_v is not None else '—'}{gs_part}"
                )
            return out

        mid_lat = 0.5 * (min(lat_list) + max(lat_list))
        mid_lon = 0.5 * (min(lon_list) + max(lon_list))
        zoom = _estimate_map_zoom(lat_list, lon_list)
        sym_rad = 0.065 * (2.0 ** (6.0 - zoom))

        h_lats = [lat_list[i] for i in h_idx]
        h_lons = [lon_list[i] for i in h_idx]
        h_t = [t_list[i] for i in h_idx]
        h_hover = _hover_for(h_idx)

        d_lats = [lat_list[i] for i in d_idx]
        d_lons = [lon_list[i] for i in d_idx]
        d_t = [t_list[i] for i in d_idx]
        d_hover = _hover_for(d_idx)
        if d_lats:
            tri_lat, tri_lon = _map_shape_polylines(
                d_lats, d_lons, shape="triangle", radius_deg=sym_rad
            )

        end_lats = [lat_list[0], lat_list[-1]]
        end_lons = [lon_list[0], lon_list[-1]]
        end_txt = ["Start", "End"]

        if cursor_t is not None:
            best_idx = min(range(len(t_list)), key=lambda idx: abs(t_list[idx] - cursor_t))
            cursor_lat = [lat_list[best_idx]]
            cursor_lon = [lon_list[best_idx]]
            cursor_txt = [f"Selected t = {t_list[best_idx]:+.2f} min"]
    else:
        mid_lat, mid_lon, zoom = center_lat, center_lon, 6.5
        sym_rad = 0.065 * (2.0 ** (6.0 - zoom))

    fig.add_trace(
        go.Scattermap(
            lat=norm_lats,
            lon=norm_lons,
            mode="lines",
            line={"color": tok["target_healthy"], "width": 2.4},
            hoverinfo="skip",
            showlegend=False,
            name="Target track",
        )
    )
    fig.add_trace(
        go.Scattermap(
            lat=jump_lats,
            lon=jump_lons,
            mode="lines",
            line={"color": tok["motion_alt_anomaly"], "width": 2.8},
            hoverinfo="skip",
            showlegend=False,
            name="Jump segment",
        )
    )
    fig.add_trace(
        go.Scattermap(
            lat=jump_mid_lat,
            lon=jump_mid_lon,
            mode="text",
            text=jump_mid_txt,
            textfont={"size": 12, "color": tok["motion_alt_anomaly"]},
            hoverinfo="skip",
            showlegend=False,
            name="Jump label",
        )
    )
    fig.add_trace(
        go.Scattermap(
            lat=h_lats,
            lon=h_lons,
            mode="markers",
            marker={"size": 8, "color": tok["target_healthy"]},
            customdata=h_t,
            text=h_hover,
            hovertemplate="%{text}<extra></extra>",
            showlegend=False,
            name="Target healthy (NIC>=5)",
        )
    )
    fig.add_trace(
        go.Scattermap(
            lat=tri_lat,
            lon=tri_lon,
            mode="lines",
            line={"color": tok["target_degraded"], "width": 2.4},
            hoverinfo="skip",
            showlegend=False,
            name="Target degraded shape (NIC<5)",
        )
    )
    fig.add_trace(
        go.Scattermap(
            lat=d_lats,
            lon=d_lons,
            mode="markers",
            marker={"size": 6, "color": tok["target_degraded"]},
            customdata=d_t,
            text=d_hover,
            hovertemplate="%{text}<extra></extra>",
            showlegend=False,
            name="Target degraded (NIC<5)",
        )
    )
    fig.add_trace(
        go.Scattermap(
            lat=end_lats,
            lon=end_lons,
            mode="markers+text",
            marker={"size": 9, "color": tok["text_primary"]},
            text=end_txt,
            textfont={"size": 12, "color": tok["text_primary"]},
            textposition="top right",
            hoverinfo="skip",
            showlegend=False,
            name="Endpoints",
        )
    )

    # 3. MLAT positions: bluish green vector hollow diamond (fixed trace slots)
    mlat_lats: list[float] = []
    mlat_lons: list[float] = []
    mlat_t: list[float] = []
    dia_lat: list[float | None] = []
    dia_lon: list[float | None] = []
    if mlat_df.height > 0:
        mlat_lats = [float(x) for x in mlat_df["lat"].to_list()]
        mlat_lons = [float(x) for x in mlat_df["lon"].to_list()]
        mlat_t = [float(x) for x in mlat_df["t_rel_min"].to_list()]
        dia_lat, dia_lon = _map_shape_polylines(
            mlat_lats, mlat_lons, shape="diamond", radius_deg=sym_rad * 1.15
        )
    fig.add_trace(
        go.Scattermap(
            lat=dia_lat,
            lon=dia_lon,
            mode="lines",
            line={"color": tok["mlat"], "width": 2.6},
            hoverinfo="skip",
            showlegend=False,
            name="MLAT diamond",
        )
    )
    fig.add_trace(
        go.Scattermap(
            lat=mlat_lats,
            lon=mlat_lons,
            mode="markers",
            marker={"size": 6, "color": tok["mlat"], "opacity": 0.05},
            customdata=mlat_t,
            hovertemplate="MLAT (hollow diamond) t=%{customdata:+.2f} min<extra></extra>",
            showlegend=False,
            name="MLAT",
        )
    )

    # 4. Linked cursor marker (ALWAYS trace index -1)
    fig.add_trace(
        go.Scattermap(
            lat=cursor_lat,
            lon=cursor_lon,
            mode="markers",
            marker={"size": 16, "color": tok["cursor"]},
            text=cursor_txt,
            hovertemplate="%{text}<extra></extra>",
            showlegend=False,
            name="Linked cursor",
        )
    )

    fig.update_layout(
        template=tok["plotly_template"],
        map={
            "style": tok["basemap"],
            "center": {"lat": mid_lat, "lon": mid_lon},
            "zoom": zoom,
        },
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        showlegend=False,
        clickmode="event+select",
        uirevision=f"{item_meta['sample_id']}-{normalize_theme_name(theme_name)}",
    )
    return fig


def build_strips_figure(
    event_df: pl.DataFrame,
    item_meta: dict[str, Any],
    cursor_t: float | None = None,
    theme_name: str = DEFAULT_THEME,
) -> tuple[go.Figure, int]:
    """Build three stacked shared-x strips using centralized theme tokens & second cues.

    Returns:
        ``(figure, cursor_shape_index)`` so linked hover/click callbacks can patch the cursor
        vertical line in place without rebuilding the figure.
    """
    tok = get_theme(theme_name)
    dur_min = max(0.0, (int(item_meta["end_ms"]) - int(item_meta["start_ms"])) / 60_000.0)
    target_df = event_df.filter(pl.col("track_role") == "target").sort("t_rel_min")

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.075,
        subplot_titles=(
            "Integrity (NIC solid · NACp dotted)",
            "Speed (km/h · ▲ >1,200)",
            "Altitude Residual (ft)",
        ),
    )

    gap_spans: list[tuple[float, float]] = []
    miss_x: list[float | None] = []
    miss_y: list[float | None] = []
    b_t: list[float | None] = []
    b_nic: list[Any] = []
    b_nacp: list[Any] = []
    b_gs: list[Any] = []
    b_alt: list[Any] = []
    imp_norm: list[tuple[float, float, float]] = []
    imp_high: list[tuple[float, float, float]] = []
    alt_hi: list[tuple[float, float]] = []

    if target_df.height > 0:
        t_list = [float(x) for x in target_df["t_rel_min"].to_list()]
        nic_list = target_df["nic"].to_list()
        nacp_list = target_df["nac_p"].to_list()
        gs_list = target_df["gs_kmh"].to_list()
        alt_res_list = target_df["alt_res_ft"].to_list()

        b_t, (b_nic, b_nacp, b_gs, b_alt), gap_spans = break_series_on_gaps(
            t_list, nic_list, nacp_list, gs_list, alt_res_list
        )
        for m0, m1 in extract_missing_value_spans(t_list, nic_list):
            miss_x.extend([m0, m1, m1, m0, m0, None])
            miss_y.extend([-0.5, -0.5, 11.5, 11.5, -0.5, None])

        imp_t, imp_plot, imp_raw = extract_short_gap_implied_speed(target_df)
        imp_norm = [
            (t, p, r)
            for t, p, r in zip(imp_t, imp_plot, imp_raw, strict=True)
            if r <= JUMP_SPEED_KMH
        ]
        imp_high = [
            (t, p, r)
            for t, p, r in zip(imp_t, imp_plot, imp_raw, strict=True)
            if r > JUMP_SPEED_KMH
        ]
        alt_hi = [
            (t, float(a))
            for t, a in zip(t_list, alt_res_list, strict=True)
            if a is not None and float(a) > 2500.0
        ]

    # Strip 1: Missing NIC grey hatched polygons (clearly distinct from a vermillion line at 0!)
    fig.add_trace(
        go.Scatter(
            x=miss_x,
            y=miss_y,
            mode="none",
            fill="toself",
            fillcolor=tok["gap_fill_rgba"],
            fillpattern={
                "shape": "/",
                "fgcolor": tok["axis"],
                "bgcolor": tok["gap_fill_rgba"],
                "size": 7,
                "solidity": 0.35,
            },
            hoverinfo="skip",
            name="Missing NIC (hatched)",
            showlegend=bool(miss_x),
        ),
        row=1,
        col=1,
    )
    # NIC (vermillion, solid step) & NACp (blue, dotted step), broken on >2m gaps & nulls
    fig.add_trace(
        go.Scatter(
            x=b_t,
            y=b_nic,
            mode="lines+markers",
            line={"color": tok["nic_line"], "width": 2.4, "shape": "hv", "dash": "solid"},
            marker={"color": tok["nic_line"], "size": 4},
            connectgaps=False,
            name="NIC (solid)",
            hovertemplate="t=%{x:+.2f} min · NIC=%{y}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=b_t,
            y=b_nacp,
            mode="lines+markers",
            line={"color": tok["nacp_line"], "width": 2.0, "shape": "hv", "dash": "dot"},
            marker={"color": tok["nacp_line"], "size": 3.5},
            connectgaps=False,
            name="NACp (dotted)",
            hovertemplate="t=%{x:+.2f} min · NACp=%{y}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # Strip 2: Reported GS (blue solid) + Implied Speed (<2m dots: blue ● normal, purple ▲ jump)
    fig.add_trace(
        go.Scatter(
            x=b_t,
            y=b_gs,
            mode="lines",
            line={"color": tok["target_healthy"], "width": 2.0},
            connectgaps=False,
            name="Reported GS",
            hovertemplate="t=%{x:+.2f} min · GS=%{y:.0f} km/h<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[x[0] for x in imp_norm],
            y=[x[1] for x in imp_norm],
            mode="markers",
            marker={"color": tok["target_healthy"], "size": 6, "symbol": "circle"},
            customdata=[x[2] for x in imp_norm],
            name="Implied (<2m)",
            hovertemplate="t=%{x:+.2f} min · Implied=%{customdata:,.0f} km/h<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[x[0] for x in imp_high],
            y=[x[1] for x in imp_high],
            mode="markers",
            marker={
                "color": tok["motion_alt_anomaly"],
                "size": 10,
                "symbol": "triangle-up",
            },
            customdata=[x[2] for x in imp_high],
            name="Motion >1,200 (▲)",
            showlegend=bool(imp_high),
            hovertemplate="t=%{x:+.2f} min · ▲ %{customdata:,.0f} km/h<extra></extra>",
        ),
        row=2,
        col=1,
    )

    # Strip 3: Altitude residual in its own strip (no twin axes); >2500 ft gets purple ▲
    fig.add_trace(
        go.Scatter(
            x=b_t,
            y=b_alt,
            mode="lines",
            line={"color": tok["target_healthy"], "width": 2.0, "shape": "hv"},
            connectgaps=False,
            name="Alt Residual",
            hovertemplate="t=%{x:+.2f} min · |Alt Res|=%{y:,.0f} ft<extra></extra>",
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[x[0] for x in alt_hi],
            y=[x[1] for x in alt_hi],
            mode="markers",
            marker={
                "color": tok["motion_alt_anomaly"],
                "size": 9,
                "symbol": "triangle-up",
            },
            showlegend=False,
            hovertemplate="t=%{x:+.2f} min · ▲ %{y:,.0f} ft<extra></extra>",
        ),
        row=3,
        col=1,
    )

    # Threshold lines: colour of the related anomaly at 50% opacity, dashed
    fig.add_hline(
        y=5,
        line={"color": tok["threshold_integrity"], "width": 1.4, "dash": "dash"},
        row=1,
        col=1,
    )
    fig.add_hline(
        y=JUMP_SPEED_KMH,
        line={"color": tok["threshold_motion"], "width": 1.4, "dash": "dash"},
        row=2,
        col=1,
    )
    fig.add_hline(
        y=2500,
        line={"color": tok["threshold_motion"], "width": 1.4, "dash": "dash"},
        row=3,
        col=1,
    )

    # Shapes: linked cursor line ALWAYS at fixed index 0 (prevents stale-index Patch races),
    # followed by thin event-window bar and grey gap shading.
    cursor_shape_idx = 0
    shapes: list[dict[str, Any]] = [
        {
            "type": "line",
            "xref": "x",
            "yref": "paper",
            "x0": cursor_t if cursor_t is not None else 0.0,
            "x1": cursor_t if cursor_t is not None else 0.0,
            "y0": 0.0,
            "y1": 0.985,
            "line": {"color": tok["cursor"], "width": 2.0},
            "visible": cursor_t is not None,
        }
    ]

    bar_x1 = dur_min if dur_min > 0.0 else 0.15
    shapes.append(
        {
            "type": "rect",
            "xref": "x",
            "yref": "paper",
            "x0": 0.0,
            "x1": bar_x1,
            "y0": 0.988,
            "y1": 1.0,
            "fillcolor": tok["event_bar"],
            "line": {"width": 0},
        }
    )

    for g0, g1 in gap_spans:
        shapes.append(
            {
                "type": "rect",
                "xref": "x",
                "yref": "paper",
                "x0": g0,
                "x1": g1,
                "y0": 0.0,
                "y1": 0.985,
                "fillcolor": tok["gap_fill_rgba"],
                "line": {"width": 0},
                "layer": "below",
            }
        )

    # Readability rules: strip titles 14 px, minimum font 12 px
    for ann in fig.layout.annotations:
        ann.font = {"size": 14, "color": tok["text_primary"]}

    fig.update_yaxes(
        range=[-0.5, 11.5],
        tickvals=[0, 5, 8, 11],
        zeroline=True,
        zerolinecolor=tok["axis"],
        zerolinewidth=1,
        title_text="Code",
        row=1,
        col=1,
    )
    fig.update_yaxes(range=[0, SPEED_Y_CAP_KMH], title_text="km/h", row=2, col=1)
    fig.update_yaxes(rangemode="tozero", title_text="ft", row=3, col=1)
    fig.update_xaxes(title_text="Time relative to event start (min)", row=3, col=1)

    fig.update_layout(
        template=tok["plotly_template"],
        shapes=shapes,
        margin={"l": 56, "r": 16, "t": 58, "b": 42},
        hovermode="x",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.04,
            "xanchor": "center",
            "x": 0.5,
            "font": {"size": 12, "color": tok["text_primary"]},
        },
        uirevision=f"{item_meta['sample_id']}-{normalize_theme_name(theme_name)}",
    )
    return fig, cursor_shape_idx


def render_unblind_banner(item_meta: dict[str, Any], *, blind_mode: bool) -> Any:
    """Return unblinded stratum/detector text ONLY when ``blind_mode`` is False.

    When ``blind_mode=True``, returns an empty string so zero detector names, stratum
    tags, verdict text, objective clues, or metric cards appear in the DOM.
    """
    if blind_mode:
        return ""
    return html.Span(
        f"[UNBLINDED] Stratum: {item_meta['stratum']} | "
        f"Detectors: {item_meta['detectors_triggered']}",
        className="gl-unblind-badge",
    )


def _format_label_button(key: str, label: str, is_active: bool) -> tuple[str, str]:
    """Return ``(button_text, css_class)`` with subtle left-border + ✓ on selected."""
    prefix = "✓ " if is_active else ""
    cls = f"lbl-btn lbl-{label} active" if is_active else f"lbl-btn lbl-{label}"
    return f"{prefix}[{key}] {label}", cls


class LabelingStore:
    """Loader/saver for M7 gold-set manifest, Parquet event caches, and label CSVs."""

    def __init__(self, cfg: StudyConfig, round_num: int = 1) -> None:
        self.cfg = cfg
        self.round_num = round_num
        self.gold_dir = cfg.paths.gold_dir
        self.viz_dir = cfg.paths.interim_dir / "gold_viz_cache"
        self.manifest_csv = self.gold_dir / "sample_manifest.csv"
        self.labels_csv = self.gold_dir / f"labels_round{round_num}.csv"
        self.items = self._load_items()
        self.items_by_id = {it["sample_id"]: it for it in self.items}
        self.labels = self._load_labels()
        self._read_event_cached = lru_cache(maxsize=300)(self._read_event_parquet)

    def _load_items(self) -> list[dict[str, Any]]:
        if not self.manifest_csv.exists():
            raise FileNotFoundError(
                f"Missing {self.manifest_csv}; run `python -m gnss_adsb.label.sampler` first."
            )
        all_rows: dict[str, dict[str, Any]] = {}
        ordered_ids: list[str] = []
        with self.manifest_csv.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                row["start_ms"] = int(row["start_ms"])
                row["end_ms"] = int(row["end_ms"])
                row["centroid_lat"] = float(row["centroid_lat"])
                row["centroid_lon"] = float(row["centroid_lon"])
                sid = row["sample_id"]
                all_rows[sid] = row
                ordered_ids.append(sid)

        if self.round_num == 2:
            intra_csv = self.gold_dir / "intra_rater_subset.csv"
            with intra_csv.open("r", encoding="utf-8", newline="") as fh:
                relabel_ids = [r["sample_id"] for r in csv.DictReader(fh)]
            return [all_rows[sid] for sid in relabel_ids if sid in all_rows]
        return [all_rows[sid] for sid in ordered_ids]

    def _load_labels(self) -> dict[str, dict[str, Any]]:
        if not self.labels_csv.exists():
            return {}
        loaded: dict[str, dict[str, Any]] = {}
        with self.labels_csv.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                sid = row.get("sample_id", "").strip()
                lbl = row.get("label", "").strip()
                if sid and lbl in VALID_LABELS:
                    bm_raw = row.get("blind_mode", "true").strip().lower()
                    loaded[sid] = {
                        "label": lbl,
                        "note": row.get("note", ""),
                        "blind_mode": bm_raw != "false",
                        "labeled_at_utc": row.get("labeled_at_utc", ""),
                    }
        return loaded

    def _read_event_parquet(self, sample_id: str) -> pl.DataFrame:
        pq_path = self.viz_dir / f"{sample_id}.parquet"
        if not pq_path.exists():
            return pl.DataFrame(schema=EVENT_CACHE_SCHEMA)
        return pl.read_parquet(pq_path)

    def load_event_df(self, sample_id: str) -> pl.DataFrame:
        """Return pre-cached Parquet DataFrame for ``sample_id`` (in-memory LRU cached)."""
        return self._read_event_cached(sample_id)

    def save_label(
        self,
        sample_id: str,
        label: str,
        note: str = "",
        *,
        blind_mode: bool = True,
    ) -> None:
        """Persist one label + blind_mode immediately to CSV (atomic temp write + replace)."""
        if label not in VALID_LABELS:
            raise ValueError(f"Invalid label '{label}'; must be one of {VALID_LABELS}")
        self.labels[sample_id] = {
            "label": label,
            "note": note,
            "blind_mode": bool(blind_mode),
            "labeled_at_utc": datetime.now(tz=UTC).isoformat(),
        }
        tmp = self.labels_csv.with_suffix(".tmp.csv")
        with tmp.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "sample_id",
                    "round",
                    "label",
                    "note",
                    "blind_mode",
                    "labeled_at_utc",
                ],
            )
            writer.writeheader()
            for sid in sorted(self.labels.keys()):
                rec = self.labels[sid]
                writer.writerow(
                    {
                        "sample_id": sid,
                        "round": self.round_num,
                        "label": rec["label"],
                        "note": rec["note"],
                        "blind_mode": "true" if rec.get("blind_mode", True) else "false",
                        "labeled_at_utc": rec["labeled_at_utc"],
                    }
                )
        tmp.replace(self.labels_csv)


def _build_decision_guide_tab() -> html.Div:
    """Separate Decision Guide & Field Glossary tab (never rendered on the labelling tab)."""
    return html.Div(
        className="gl-guide-wrap",
        children=[
            html.Div(
                className="gl-guide-card",
                children=[
                    html.H3("Colour = Evidence Type (Okabe-Ito, Colour-Blind Safe)"),
                    html.P(EVIDENCE_LEGEND_TEXT),
                    html.Ul(
                        [
                            html.Li(
                                "Blue (filled circle ● / dotted NACp step): healthy target "
                                "observations (NIC >= 5), reported GS, baseline altitude residual."
                            ),
                            html.Li(
                                "Vermillion (filled triangle ▲ / solid NIC step): GNSS integrity "
                                "degradation (NIC < 5)."
                            ),
                            html.Li(
                                "Reddish purple (dashed jump line / ▲ markers / hollow square): "
                                "motion or altitude anomaly (> 1,200 km/h or > 2,500 ft)."
                            ),
                            html.Li(
                                "Amber (solid where neighbour NIC < 5; dashed amber if neighbour "
                                "is persistent_low_integrity = weak evidence): context from other "
                                "nearby aircraft (±10 min, <= 150 km); healthy segments stay grey."
                            ),
                            html.Li(
                                "Bluish green / teal (hollow diamond ◇): independent ground "
                                "MLAT position."
                            ),
                            html.Li(
                                "Neutral grey (hatched bands / faded tracks): missing NIC values "
                                "(distinct from a solid vermillion line at 0), time gaps > 2 min, "
                                "and normal nearby aircraft."
                            ),
                        ]
                    ),
                ],
            ),
            html.Div(
                className="gl-guide-card",
                children=[
                    html.H3("5-Step Decision Order (Follow Top to Bottom)"),
                    html.Ol(
                        [
                            html.Li(
                                [
                                    html.Span("[2] real-spoofing: ", className="gl-guide-strong"),
                                    "False-position or false-altitude evidence — sustained "
                                    "impossible speed jumps (>1,200 km/h ▲, not an isolated "
                                    "1-point glitch), multiple aircraft converging onto one false "
                                    "coordinate, altitude residual leaping >2,500 ft, MLAT "
                                    "disagreement >5 km, or large displacement upon recovery. "
                                    "Tie-breaker: if BOTH NIC/NACp loss AND false-position "
                                    "evidence appear, choose real-spoofing.",
                                ]
                            ),
                            html.Li(
                                [
                                    html.Span("[1] real-jamming: ", className="gl-guide-strong"),
                                    "Genuine GNSS loss (NIC < 5 AND NACp < 8 dropping together, "
                                    "especially with amber low-NIC neighbours) while trajectory, "
                                    "speed, and altitude residual remain smooth.",
                                ]
                            ),
                            html.Li(
                                [
                                    html.Span(
                                        "[4] false-alarm-data-error: ", className="gl-guide-strong"
                                    ),
                                    "Isolated NIC = 0 while NACp stays >= 8 (older-transponder "
                                    "quirk, D-008) with healthy grey neighbours, a 1-point decode "
                                    "glitch snapping straight back, or normal airport turns. "
                                    "GPS altitude still reported and consistent while NIC/NACp = 0 "
                                    "→ the GPS is probably working; suspect reporting/data issue, "
                                    "not jamming.",
                                ]
                            ),
                            html.Li(
                                [
                                    html.Span(
                                        "[3] false-alarm-coverage: ", className="gl-guide-strong"
                                    ),
                                    "Long grey time gap (>2 min) near an uncovered edge "
                                    "(Balochistan, Afghanistan border, low altitude) with healthy "
                                    "NIC/NACp and smooth straight-line reappearance.",
                                ]
                            ),
                            html.Li(
                                [
                                    html.Span(
                                        "[6] clean-normal vs. [5] uncertain (key U): ",
                                        className="gl-guide-strong",
                                    ),
                                    "Smooth healthy flight (NIC >= 7, NACp >= 8, normal speed & "
                                    "residual) -> clean-normal. Sparse/missing telemetry or "
                                    "genuinely borderline evidence -> uncertain (never guess).",
                                ]
                            ),
                        ]
                    ),
                ],
            ),
            html.Div(
                className="gl-guide-card",
                children=[
                    html.H3("Keyboard Shortcuts"),
                    html.P(
                        "1: real-jamming  |  2: real-spoofing  |  3: false-alarm-coverage  |  "
                        "4: false-alarm-data-error  |  5 or U: uncertain  |  6: clean-normal  |  "
                        "N (or →): Next  |  P (or ←): Prev"
                    ),
                ],
            ),
        ],
    )


def _build_index_string() -> str:
    """Build Dash HTML template with CSS variables strictly from ``theme.py`` and key handler."""
    css = build_theme_css()
    return f"""<!DOCTYPE html>
<html>
<head>
    {{%metas%}}
    <title>this study M7 Labelling App</title>
    {{%favicon%}}
    {{%css%}}
    <style>
{css}
    </style>
</head>
<body>
    {{%app_entry%}}
    <footer>
        {{%config%}}
        {{%scripts%}}
        {{%renderer%}}
        <script>
        document.addEventListener("keydown", function(e) {{
          var tag = (document.activeElement && document.activeElement.tagName || "").toUpperCase();
          if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
          if (e.ctrlKey || e.metaKey || e.altKey) return;
          var keyMap = {{
            "1": "btn-lbl-real-jamming",
            "2": "btn-lbl-real-spoofing",
            "3": "btn-lbl-false-alarm-coverage",
            "4": "btn-lbl-false-alarm-data-error",
            "5": "btn-lbl-uncertain",
            "6": "btn-lbl-clean-normal",
            "u": "btn-lbl-uncertain",
            "U": "btn-lbl-uncertain",
            "n": "btn-next",
            "N": "btn-next",
            "ArrowRight": "btn-next",
            "p": "btn-prev",
            "P": "btn-prev",
            "ArrowLeft": "btn-prev"
          }};
          var btnId = keyMap[e.key];
          if (btnId) {{
            var el = document.getElementById(btnId);
            if (el) {{ e.preventDefault(); el.click(); }}
          }}
        }});
        </script>
    </footer>
</body>
</html>
"""


def _filter_item_ids(store: LabelingStore, mode: str) -> list[str]:
    """Return ordered list of sample IDs matching the active filter mode."""
    out: list[str] = []
    for it in store.items:
        sid = it["sample_id"]
        rec = store.labels.get(sid)
        if mode == "unlabelled" and rec is not None:
            continue
        if mode == "labelled" and rec is None:
            continue
        if mode == "uncertain" and (rec is None or rec["label"] != "uncertain"):
            continue
        out.append(sid)
    return out


def _initial_sample_id(store: LabelingStore) -> str:
    """Pick the first unlabelled sample ID, falling back to the first item."""
    for it in store.items:
        if it["sample_id"] not in store.labels:
            return str(it["sample_id"])
    return str(store.items[0]["sample_id"]) if store.items else ""


def _build_meta_bar_children(item_meta: dict[str, Any]) -> list[Any]:
    """Build strictly neutral, blind-safe metadata elements for an item."""
    start_utc = datetime.fromtimestamp(int(item_meta["start_ms"]) / 1000.0, tz=UTC).strftime(
        "%Y-%m-%d %H:%M:%SZ"
    )
    return [
        html.Span([html.Span("ID:", className="gl-meta-label"), item_meta["sample_id"]]),
        html.Span([html.Span("UTC:", className="gl-meta-label"), start_utc]),
        html.Span([html.Span("Region:", className="gl-meta-label"), item_meta["region"]]),
        html.Span([html.Span("Source:", className="gl-meta-label"), item_meta["source"]]),
        html.Span(
            [
                html.Span("H3-5:", className="gl-meta-label"),
                html.Code(item_meta["primary_h3_cell"]),
            ]
        ),
    ]


def _theme_button_label(theme_name: str) -> str:
    """Display text for the Dusk/Paper theme toggle button."""
    return (
        "Theme: Dusk (switch to Paper)" if theme_name == "dusk" else "Theme: Paper (switch to Dusk)"
    )


def create_dash_app(store: LabelingStore) -> dash.Dash:
    """Construct and wire the this study M7 Dash + Plotly labelling application."""
    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    app.index_string = _build_index_string()

    init_sid = _initial_sample_id(store)
    init_item = store.items_by_id[init_sid] if init_sid else {}
    init_df = store.load_event_df(init_sid) if init_sid else pl.DataFrame(schema=EVENT_CACHE_SCHEMA)
    init_map = (
        build_map_figure(init_df, init_item, theme_name=DEFAULT_THEME) if init_sid else go.Figure()
    )
    init_strips, init_cursor_idx = (
        build_strips_figure(init_df, init_item, theme_name=DEFAULT_THEME)
        if init_sid
        else (go.Figure(), 0)
    )
    init_target_pts = (
        init_df.filter(pl.col("track_role") == "target")
        .sort("t_rel_min")
        .select(["t_rel_min", "lat", "lon"])
        .to_dicts()
        if init_df.height > 0
        else []
    )
    init_saved = store.labels.get(init_sid, {})

    def _dropdown_options(ids: list[str]) -> list[dict[str, str]]:
        opts = []
        for sid in ids:
            rec = store.labels.get(sid)
            suffix = f" [✓ {rec['label']}]" if rec else ""
            opts.append({"label": f"{sid}{suffix}", "value": sid})
        return opts

    all_ids = [it["sample_id"] for it in store.items]

    init_label_buttons = []
    for k, lbl in LABEL_BUTTON_SPECS:
        txt, cls = _format_label_button(k, lbl, init_saved.get("label") == lbl)
        init_label_buttons.append(html.Button(txt, id=f"btn-lbl-{lbl}", n_clicks=0, className=cls))

    label_workspace = html.Div(
        className="gl-workspace",
        children=[
            # Compact metadata + controls strip
            html.Div(
                className="gl-panel gl-meta-strip",
                children=[
                    html.Div(
                        id="meta-bar",
                        className="gl-meta-items",
                        children=_build_meta_bar_children(init_item) if init_sid else [],
                    ),
                    html.Div(
                        className="gl-controls",
                        children=[
                            dcc.Checklist(
                                id="blind-toggle",
                                options=[{"label": " Blind mode", "value": "blind"}],
                                value=["blind"],
                            ),
                            html.Span(
                                id="unblind-banner",
                                children=render_unblind_banner(init_item, blind_mode=True)
                                if init_sid
                                else "",
                            ),
                            dcc.Dropdown(
                                id="filter-dropdown",
                                options=[
                                    {"label": "All", "value": "all"},
                                    {"label": "Unlabelled", "value": "unlabelled"},
                                    {"label": "Uncertain", "value": "uncertain"},
                                    {"label": "Labelled", "value": "labelled"},
                                ],
                                value="all",
                                clearable=False,
                                style={"width": "130px"},
                            ),
                            dcc.Dropdown(
                                id="item-dropdown",
                                options=_dropdown_options(all_ids),
                                value=init_sid,
                                clearable=False,
                                style={"width": "190px"},
                            ),
                        ],
                    ),
                ],
            ),
            # Compact one-line evidence-type legend
            html.Div(EVIDENCE_LEGEND_TEXT, className="gl-evidence-legend"),
            # Main 2-column split: Large real map left | 3 stacked time strips right
            html.Div(
                className="gl-split",
                children=[
                    html.Div(
                        className="gl-chart-card",
                        children=[
                            dcc.Graph(
                                id="map-graph",
                                figure=init_map,
                                style={"height": "64vh", "minHeight": "450px"},
                                config={"displayModeBar": True, "scrollZoom": True},
                            ),
                        ],
                    ),
                    html.Div(
                        className="gl-chart-card",
                        children=[
                            dcc.Graph(
                                id="strips-graph",
                                figure=init_strips,
                                style={"height": "64vh", "minHeight": "450px"},
                                config={"displayModeBar": False},
                            ),
                        ],
                    ),
                ],
            ),
            # Bottom Label Bar
            html.Div(
                className="gl-panel",
                children=[
                    html.Div(className="gl-label-grid", children=init_label_buttons),
                    html.Div(
                        className="gl-nav-row",
                        children=[
                            html.Button(
                                "← Prev (P)", id="btn-prev", n_clicks=0, className="nav-btn"
                            ),
                            html.Button(
                                "Next (N) →", id="btn-next", n_clicks=0, className="nav-btn"
                            ),
                            html.Button(
                                "Next Unlabelled",
                                id="btn-next-unlab",
                                n_clicks=0,
                                className="nav-btn",
                            ),
                            dcc.Input(
                                id="note-input",
                                type="text",
                                value=init_saved.get("note", ""),
                                placeholder="Optional note (saved with label & blind mode)...",
                                className="gl-note-input",
                            ),
                            html.Span(id="save-status", className="gl-save-status"),
                        ],
                    ),
                ],
            ),
        ],
    )

    app.layout = html.Div(
        id="app-shell",
        className="gl-shell",
        **{"data-theme": DEFAULT_THEME},
        children=[
            dcc.Location(id="url", refresh=False),
            dcc.Store(id="theme-store", storage_type="local", data=DEFAULT_THEME),
            dcc.Store(id="current-id-store", data=init_sid),
            dcc.Store(id="target-pts-store", data=init_target_pts),
            dcc.Store(id="cursor-shape-idx-store", data=init_cursor_idx),
            # Top App Bar with Dusk/Paper toggle
            html.Div(
                className="gl-topbar",
                children=[
                    html.Div(
                        style={"display": "flex", "alignItems": "center", "gap": "10px"},
                        children=[
                            html.Span("this study M7 Gold-Set Labelling", className="gl-title"),
                            html.Span(f"Round {store.round_num}", className="gl-pill"),
                            html.Button(
                                _theme_button_label(DEFAULT_THEME),
                                id="btn-theme-toggle",
                                n_clicks=0,
                                className="gl-theme-toggle",
                            ),
                        ],
                    ),
                    html.Span(
                        id="progress-text",
                        className="gl-progress",
                        children=(
                            f"Labelled: {len(store.labels)} / {len(store.items)}  |  "
                            "Keys: 1–6 label · N next · U uncertain"
                        ),
                    ),
                ],
            ),
            # Separate tabs: Labelling Workspace vs. Decision Guide
            dcc.Tabs(
                id="main-tabs",
                value="tab-label",
                children=[
                    dcc.Tab(
                        label="Labelling Workspace",
                        value="tab-label",
                        children=[label_workspace],
                    ),
                    dcc.Tab(
                        label="Decision Guide & Glossary",
                        value="tab-guide",
                        children=[_build_decision_guide_tab()],
                    ),
                ],
            ),
        ],
    )

    # Callback 0: Toggle & persist theme (Dusk <-> Paper) + optional ?theme= query param
    @app.callback(
        Output("theme-store", "data"),
        Input("btn-theme-toggle", "n_clicks"),
        Input("url", "search"),
        State("theme-store", "data"),
        prevent_initial_call=True,
    )
    def _update_theme_store(_clicks: int, search: str | None, current_theme: str | None) -> str:
        cur = normalize_theme_name(current_theme)
        trig = ctx.triggered_id
        if trig == "btn-theme-toggle":
            return "paper" if cur == "dusk" else "dusk"
        if trig == "url" and search:
            params = parse_qs(search.lstrip("?"))
            if "theme" in params and params["theme"]:
                return normalize_theme_name(params["theme"][0])
        raise dash.exceptions.PreventUpdate

    # Callback 0b: Sync data-theme attribute & button text immediately from persisted theme-store
    @app.callback(
        Output("app-shell", "data-theme"),
        Output("btn-theme-toggle", "children"),
        Input("theme-store", "data"),
    )
    def _apply_theme_shell(theme_data: str | None) -> tuple[str, str]:
        name = normalize_theme_name(theme_data)
        return name, _theme_button_label(name)

    # Callback 1: Navigation, Filtering, Theme Change, URL sample jump, and Label Assignment
    @app.callback(
        Output("current-id-store", "data"),
        Output("item-dropdown", "options"),
        Output("item-dropdown", "value"),
        Output("map-graph", "figure", allow_duplicate=True),
        Output("strips-graph", "figure", allow_duplicate=True),
        Output("target-pts-store", "data"),
        Output("cursor-shape-idx-store", "data"),
        Output("meta-bar", "children"),
        Output("unblind-banner", "children"),
        Output("note-input", "value"),
        Output("progress-text", "children"),
        Output("save-status", "children"),
        *[Output(f"btn-lbl-{lbl}", "children") for _, lbl in LABEL_BUTTON_SPECS],
        *[Output(f"btn-lbl-{lbl}", "className") for _, lbl in LABEL_BUTTON_SPECS],
        Input("item-dropdown", "value"),
        Input("filter-dropdown", "value"),
        Input("blind-toggle", "value"),
        Input("theme-store", "data"),
        Input("url", "search"),
        Input("btn-prev", "n_clicks"),
        Input("btn-next", "n_clicks"),
        Input("btn-next-unlab", "n_clicks"),
        *[Input(f"btn-lbl-{lbl}", "n_clicks") for _, lbl in LABEL_BUTTON_SPECS],
        State("current-id-store", "data"),
        State("note-input", "value"),
        prevent_initial_call=True,
    )
    def _handle_workspace_action(
        drop_sid: str,
        filter_mode: str,
        blind_vals: list[str],
        theme_data: str | None,
        url_search: str | None,
        _prev_clicks: int,
        _next_clicks: int,
        _unlab_clicks: int,
        *args: Any,
    ) -> tuple[Any, ...]:
        trig = ctx.triggered_id
        triggered_ids = {t["prop_id"].split(".")[0] for t in (ctx.triggered or [])}
        current_sid: str = str(args[-2] or init_sid)
        note_text: str = str(args[-1] or "").strip()
        blind_on = "blind" in (blind_vals or [])
        theme_name = normalize_theme_name(theme_data)

        visible_ids = _filter_item_ids(store, filter_mode or "all")
        if not visible_ids:
            visible_ids = [it["sample_id"] for it in store.items]

        status_msg = ""
        target_sid = current_sid if current_sid in visible_ids else visible_ids[0]

        if "url" in triggered_ids and url_search:
            params = parse_qs(url_search.lstrip("?"))
            url_sid = params.get("sample", [""])[0]
            url_theme = params.get("theme", [""])[0]
            if url_theme:
                theme_name = normalize_theme_name(url_theme)
            if url_sid and url_sid in store.items_by_id:
                target_sid = url_sid
            elif not url_theme and "theme-store" not in triggered_ids:
                raise dash.exceptions.PreventUpdate
        elif isinstance(trig, str) and trig.startswith("btn-lbl-"):
            chosen_lbl = trig.removeprefix("btn-lbl-")
            if current_sid in store.items_by_id:
                store.save_label(current_sid, chosen_lbl, note_text, blind_mode=blind_on)
                mode_tag = "blind" if blind_on else "unblinded"
                status_msg = f"Saved {current_sid} → {chosen_lbl} ({mode_tag})"
                visible_ids = _filter_item_ids(store, filter_mode or "all") or [
                    it["sample_id"] for it in store.items
                ]
                if current_sid in visible_ids:
                    cur_i = visible_ids.index(current_sid)
                    target_sid = visible_ids[min(len(visible_ids) - 1, cur_i + 1)]
                else:
                    target_sid = visible_ids[0]
        elif trig == "btn-next":
            cur_i = visible_ids.index(target_sid) if target_sid in visible_ids else 0
            target_sid = visible_ids[min(len(visible_ids) - 1, cur_i + 1)]
        elif trig == "btn-prev":
            cur_i = visible_ids.index(target_sid) if target_sid in visible_ids else 0
            target_sid = visible_ids[max(0, cur_i - 1)]
        elif trig == "btn-next-unlab":
            cur_i = visible_ids.index(target_sid) if target_sid in visible_ids else -1
            next_u = next(
                (sid for sid in visible_ids[cur_i + 1 :] if sid not in store.labels),
                None,
            )
            if next_u is None:
                next_u = next((sid for sid in visible_ids if sid not in store.labels), target_sid)
            target_sid = next_u
        elif trig == "item-dropdown":
            if drop_sid == current_sid or drop_sid not in store.items_by_id:
                raise dash.exceptions.PreventUpdate
            target_sid = drop_sid
        elif trig == "filter-dropdown":
            target_sid = visible_ids[0]
        elif trig in ("blind-toggle", "theme-store"):
            target_sid = current_sid if current_sid in store.items_by_id else visible_ids[0]
        else:
            raise dash.exceptions.PreventUpdate

        item_meta = store.items_by_id[target_sid]
        ev_df = store.load_event_df(target_sid)

        if trig == "blind-toggle":
            map_fig: Any = dash.no_update
            strips_fig: Any = dash.no_update
            target_pts: Any = dash.no_update
            cursor_idx: Any = dash.no_update
        else:
            map_fig = build_map_figure(ev_df, item_meta, theme_name=theme_name)
            strips_fig, cursor_idx = build_strips_figure(ev_df, item_meta, theme_name=theme_name)
            target_pts = (
                ev_df.filter(pl.col("track_role") == "target")
                .sort("t_rel_min")
                .select(["t_rel_min", "lat", "lon"])
                .to_dicts()
                if ev_df.height > 0
                else []
            )

        saved = store.labels.get(target_sid, {})
        progress = (
            f"Item {visible_ids.index(target_sid) + 1}/{len(visible_ids)}  |  "
            f"Labelled: {len(store.labels)}/{len(store.items)}  |  "
            "Keys: 1–6 label · N next · U uncertain"
        )
        btn_texts: list[str] = []
        btn_classes: list[str] = []
        for k, lbl in LABEL_BUTTON_SPECS:
            txt, cls = _format_label_button(k, lbl, saved.get("label") == lbl)
            btn_texts.append(txt)
            btn_classes.append(cls)

        return (
            target_sid,
            _dropdown_options(visible_ids),
            target_sid,
            map_fig,
            strips_fig,
            target_pts,
            cursor_idx,
            _build_meta_bar_children(item_meta),
            render_unblind_banner(item_meta, blind_mode=blind_on),
            saved.get("note", ""),
            progress,
            status_msg,
            *btn_texts,
            *btn_classes,
        )

    # Callback 2: Linked hover/click synchronization between strips and map (via fast Patch())
    @app.callback(
        Output("map-graph", "figure", allow_duplicate=True),
        Output("strips-graph", "figure", allow_duplicate=True),
        Input("strips-graph", "hoverData"),
        Input("strips-graph", "clickData"),
        Input("map-graph", "clickData"),
        Input("map-graph", "selectedData"),
        State("target-pts-store", "data"),
        State("cursor-shape-idx-store", "data"),
        prevent_initial_call=True,
    )
    def _sync_linked_cursor(
        strip_hover: dict[str, Any] | None,
        strip_click: dict[str, Any] | None,
        map_click: dict[str, Any] | None,
        map_select: dict[str, Any] | None,
        target_pts: list[dict[str, float]] | None,
        cursor_shape_idx: int | None,
    ) -> tuple[Any, Any]:
        if not target_pts or cursor_shape_idx is None:
            return dash.no_update, dash.no_update

        prop_id = ctx.triggered[0]["prop_id"] if ctx.triggered else ""
        t_sel: float | None = None

        if prop_id == "strips-graph.hoverData":
            payload = strip_hover
        elif prop_id == "strips-graph.clickData":
            payload = strip_click
        elif prop_id == "map-graph.clickData":
            payload = map_click
        elif prop_id == "map-graph.selectedData":
            payload = map_select
        else:
            payload = None

        if payload and payload.get("points"):
            pt = payload["points"][0]
            if prop_id.startswith("strips-graph.") and pt.get("x") is not None:
                t_sel = float(pt["x"])
            elif prop_id.startswith("map-graph.") and pt.get("customdata") is not None:
                t_sel = float(pt["customdata"])

        if t_sel is None:
            return dash.no_update, dash.no_update

        nearest = min(target_pts, key=lambda p: abs(float(p["t_rel_min"]) - t_sel))
        pt_t = float(nearest["t_rel_min"])

        map_patch = Patch()
        map_patch["data"][-1]["lat"] = [float(nearest["lat"])]
        map_patch["data"][-1]["lon"] = [float(nearest["lon"])]
        map_patch["data"][-1]["text"] = [f"Selected t = {pt_t:+.2f} min"]

        strips_patch = Patch()
        strips_patch["layout"]["shapes"][int(cursor_shape_idx)]["x0"] = pt_t
        strips_patch["layout"]["shapes"][int(cursor_shape_idx)]["x1"] = pt_t
        strips_patch["layout"]["shapes"][int(cursor_shape_idx)]["visible"] = True

        return map_patch, strips_patch

    return app


def serve_labeling_app(
    cfg: StudyConfig | None = None,
    *,
    round_num: int = 1,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    """Launch the Dash + Plotly M7 labelling server until interrupted (Ctrl+C)."""
    cfg = cfg if cfg is not None else load_config()
    store = LabelingStore(cfg, round_num=round_num)
    app = create_dash_app(store)
    print(f"this study M7 Dash+Plotly Labelling App (Round {round_num}) -> http://{host}:{port}")
    print(
        f"Loaded {len(store.items)} pre-cached Parquet events; saving labels to {store.labels_csv}"
    )
    print("Default theme: Dusk (toggle Dusk/Paper in top bar). Blind mode is ON by default.")
    app.run(host=host, port=port, debug=False)


def main() -> None:
    """CLI entry point for launching the M7 Dash + Plotly labelling app."""
    parser = argparse.ArgumentParser(description="this study M7 Dash+Plotly labelling app")
    parser.add_argument(
        "--round", type=int, choices=[1, 2], default=1, help="Labelling round (1 or 2)"
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8765, help="Bind port")
    args = parser.parse_args()
    serve_labeling_app(round_num=args.round, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
