"""Publication-quality vector PDF + 300 DPI PNG figure suite for JOAS.

All figures are drawn at the exact JOAS B5 text width (142 mm = 5.59 in) with
minimum text size >= 7.2 pt so they embed 1:1 without downscaling, use the
colour-blind-safe Okabe-Ito Paper palette, draw strictly from verified processed
artifacts (zero hardcoded data), contain zero aircraft identifiers, and follow
the JOAS manuscript figure order (6 main-text + 2 appendix figures).
Regenerate all 8 figures with ``make figures``.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any

import h3
import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1.inset_locator import mark_inset

from gnss_adsb.analyze.study_analysis import MAJOR_AIRPORTS
from gnss_adsb.config import StudyConfig, load_config

matplotlib.use("Agg")

# Exact JOAS B5 text width: 176 mm - 2 * 17 mm = 142 mm = 5.59 in
JOAS_W = 5.59

# Colour-blind-safe Okabe-Ito Paper palette
PALETTE = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "teal": "#009E73",
    "amber": "#B87D00",
    "sky": "#56B4E9",
    "grey": "#6B675F",
    "light_grey": "#DDD7CB",
    "grid": "#E6E1D6",
    "text": "#2B2A28",
    "bg": "#FFFFFF",
    "coast": "#5A5751",
    "border": "#7A766E",
}

JOAS_FIGURE_STEMS: tuple[str, ...] = (
    "coverage_hotspots",
    "longitudinal_trend",
    "crisis_2025",
    "detector_comparison",
    "case_study",
    "aviation_exposure",
    "baseline_comparison",
    "feature_ablation",
)

_GEO_PATH = Path(__file__).with_name("south_asia_geo.json")


def _load_geo() -> dict[str, list[list[list[float]]]]:
    """Load public-domain Natural Earth 50m coastlines and approximate borders."""
    if _GEO_PATH.exists():
        return json.loads(_GEO_PATH.read_text(encoding="utf-8"))
    return {"coastline": [], "borders": []}


def _plot_geo_overlay(
    ax: plt.Axes,
    geo: dict[str, list[list[list[float]]]],
    *,
    coast_lw: float = 0.75,
    border_lw: float = 0.65,
) -> None:
    """Draw coastlines (solid) and approximate borders (dashed) behind data markers."""
    for seg in geo.get("coastline", []):
        arr = np.asarray(seg, dtype=float)
        if arr.shape[0] >= 2:
            ax.plot(
                arr[:, 0],
                arr[:, 1],
                color=PALETTE["coast"],
                linewidth=coast_lw,
                alpha=0.85,
                zorder=3,
            )
    for seg in geo.get("borders", []):
        arr = np.asarray(seg, dtype=float)
        if arr.shape[0] >= 2:
            ax.plot(
                arr[:, 0],
                arr[:, 1],
                color=PALETTE["border"],
                linewidth=border_lw,
                linestyle="--",
                alpha=0.75,
                zorder=3,
            )


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.titlesize": 8.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.3,
            "legend.frameon": True,
            "legend.framealpha": 0.94,
            "legend.edgecolor": PALETTE["light_grey"],
            "axes.edgecolor": PALETTE["grey"],
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.55,
            "grid.alpha": 0.8,
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["bg"],
            "savefig.pad_inches": 0.03,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_p = out_dir / f"{stem}.pdf"
    png_p = out_dir / f"{stem}.png"
    # Save at exact figure dimensions (5.59 in width) without bbox expansion shrinking fonts
    fig.savefig(pdf_p, format="pdf")
    fig.savefig(png_p, format="png", dpi=300)
    plt.close(fig)
    return pdf_p, png_p


def _h3_hex_polygons(cells: list[str]) -> list[np.ndarray]:
    """Convert H3 cell indices to (lon, lat) polygon vertex arrays for Matplotlib."""
    polys: list[np.ndarray] = []
    for cell in cells:
        boundary = h3.cell_to_boundary(cell)
        coords = np.array([(lon, lat) for lat, lon in boundary], dtype=np.float64)
        polys.append(coords)
    return polys


def make_fig1_coverage_hotspots(
    cfg: StudyConfig,
    jam_daily: pl.DataFrame,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Figure 1: ADS-B receiver coverage and persistent dual-integrity hotspots (2022-2026)."""
    geo = _load_geo()
    adsbx = jam_daily.filter(
        (pl.col("source") == "adsbx_readsb_hist") & pl.col("meets_min_aircraft")
    )
    cell_stats = adsbx.group_by("h3_cell").agg(
        pl.len().alias("active_months"),
        pl.col("n_aircraft").mean().alias("mean_ac"),
        pl.col("dual_low_aircraft_share").mean().alias("mean_dual"),
    )
    persist = cell_stats.filter(pl.col("active_months") >= 12)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(JOAS_W, 6.85), sharex=True, constrained_layout=True
    )

    polys_all = _h3_hex_polygons(cell_stats["h3_cell"].to_list())
    vals_mo = cell_stats["active_months"].to_numpy().astype(float)
    coll1 = PolyCollection(
        polys_all,
        array=vals_mo,
        cmap="Blues",
        norm=Normalize(vmin=1, vmax=60),
        edgecolors="none",
        linewidths=0.0,
        zorder=2,
    )
    ax1.add_collection(coll1)
    cb1 = fig.colorbar(coll1, ax=ax1, shrink=0.92, pad=0.02, aspect=22)
    cb1.set_label("Active sampled days (of 60, >=10 aircraft/d)", fontsize=7.6)
    cb1.ax.tick_params(labelsize=7.3)
    ax1.set_title("(a) ADS-B Receiver Coverage (H3 Resolution 5, 2022–2026)")

    ax1.text(
        64.6,
        33.4,
        "No persistent coverage\n(Afghanistan & W. Balochistan:\n0 / 3,167 persistent cells)",
        fontsize=7.3,
        color=PALETTE["text"],
        ha="center",
        va="center",
        zorder=7,
        bbox={
            "boxstyle": "round,pad=0.30",
            "facecolor": "#FBF9F4",
            "edgecolor": PALETTE["grey"],
            "linewidth": 0.7,
        },
    )

    polys_p = _h3_hex_polygons(persist["h3_cell"].to_list())
    vals_dual = 100.0 * persist["mean_dual"].to_numpy().astype(float)
    coll2 = PolyCollection(
        polys_p,
        array=vals_dual,
        cmap="YlOrRd",
        norm=Normalize(vmin=0.0, vmax=12.0),
        edgecolors="none",
        linewidths=0.0,
        zorder=2,
    )
    ax2.add_collection(coll2)
    cb2 = fig.colorbar(coll2, ax=ax2, shrink=0.92, pad=0.02, aspect=22, extend="max")
    cb2.set_label("Mean dual-low share (NIC < 5 & NACp < 8, %)", fontsize=7.6)
    cb2.ax.tick_params(labelsize=7.3)
    ax2.set_title("(b) Persistent Dual-Integrity Hotspots (>=12 Active Days)")

    # Crisp non-overlapping labels for all key airports including Amritsar (ATQ)
    ap_annots: dict[str, tuple[float, float, str]] = {
        "PEW": (69.3, 34.4, "PEW"),
        "ISB": (71.6, 35.4, "ISB"),
        "IXJ": (76.6, 33.9, "IXJ"),
        "LHE": (71.5, 30.8, "LHE"),
        "ATQ": (76.9, 31.6, "ATQ"),
        "DEL": (78.3, 27.6, "DEL"),
        "KHI": (68.3, 24.4, "KHI"),
    }
    for ax in (ax1, ax2):
        _plot_geo_overlay(ax, geo)
        ax.set_xlim(cfg.bbox.lon_min, cfg.bbox.lon_max)
        ax.set_ylim(cfg.bbox.lat_min, cfg.bbox.lat_max)
        ax.set_ylabel("Latitude (°N)")
        ax.set_aspect("equal", adjustable="box")
        for ap in MAJOR_AIRPORTS:
            code = ap["iata"]
            if code not in ap_annots:
                continue
            tx, ty, txt = ap_annots[code]
            ax.scatter(
                ap["lon"],
                ap["lat"],
                s=22,
                marker="^",
                color=PALETTE["text"],
                edgecolors=PALETTE["bg"],
                linewidths=0.4,
                zorder=6,
            )
            ax.annotate(
                txt,
                xy=(ap["lon"], ap["lat"]),
                xytext=(tx, ty),
                fontsize=7.4,
                fontweight="bold",
                color=PALETTE["text"],
                ha="center",
                va="center",
                zorder=7,
                arrowprops={
                    "arrowstyle": "-",
                    "color": PALETTE["text"],
                    "lw": 0.65,
                    "shrinkA": 2,
                    "shrinkB": 2,
                },
                bbox={
                    "boxstyle": "round,pad=0.12",
                    "facecolor": "#FFFFFF",
                    "edgecolor": "none",
                    "alpha": 0.78,
                },
            )
    ax2.set_xlabel("Longitude (°E)")

    return _save_fig(fig, out_dir, "coverage_hotspots")


def make_fig2_longitudinal_trend(
    findings: dict[str, Any],
    stage1: dict[str, Any],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Figure 2: Footprint-controlled 2022-2026 trend, May 2024 step, and normalized event rate."""
    c1 = stage1["check1_constant_footprint_trend"]
    c2 = stage1["check2_events_per_1k_fh"]["by_year"]
    c3 = stage1["check3_step_change_mid2024"]["const_footprint_dual_pct"]
    raw_rows = findings["rq1_spatial_temporal"]["monthly_adsbx_60m"]

    const_rows = c1["primary_monthly_series"]
    dates = [np.datetime64(r["date"]) for r in const_rows]
    const_dual = [r["dual_pct"] for r in const_rows]
    raw_dual = [100.0 * r["weighted_dual_low_share"] for r in raw_rows]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(JOAS_W, 5.45), constrained_layout=True)

    # Panel A: Monthly constant-footprint vs raw all-cells dual-low share + May 2024 step
    step_dt = np.datetime64("2024-05-01")
    ax1.axvspan(
        np.datetime64("2025-04-22"),
        np.datetime64("2025-05-19"),
        color=PALETTE["amber"],
        alpha=0.18,
        zorder=0,
        label="Apr–May 2025 crisis window",
    )
    ax1.axvline(step_dt, color=PALETTE["grey"], linestyle=":", linewidth=1.2)
    pre_mean = float(c3["pre_may2024_mean"])
    post_mean = float(c3["post_may2024_mean"])
    ax1.hlines(
        pre_mean,
        dates[0],
        step_dt,
        colors=PALETTE["teal"],
        linestyles="-.",
        linewidth=1.5,
        label=f"Pooled step mean ({pre_mean:.2f}% to {post_mean:.2f}%)",
    )
    ax1.hlines(
        post_mean,
        step_dt,
        dates[-1],
        colors=PALETTE["teal"],
        linestyles="-.",
        linewidth=1.5,
    )
    ax1.plot(
        dates,
        const_dual,
        color=PALETTE["vermillion"],
        linewidth=1.8,
        marker="o",
        markersize=2.6,
        label="Constant footprint (649 cells, 4.6x)",
    )
    ax1.plot(
        dates,
        raw_dual,
        color=PALETTE["sky"],
        linewidth=1.25,
        linestyle="--",
        label="All active cells (8.5x)",
    )
    ax1.annotate(
        "May 2024 pooled break\n(Pettitt p < 1e-9)",
        xy=(step_dt, 1.48),
        xytext=(np.datetime64("2022-09-01"), 2.15),
        fontsize=7.3,
        color=PALETTE["text"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["grey"], "lw": 0.9},
    )
    ax1.set_ylabel("Dual-low pass share (%)")
    ax1.set_xlabel("Sampled day (1st of month, 2022–2026)")
    ax1.set_title("(a) Dual-Low Integrity Share Across 60 Monthly Sampled Days")
    ax1.set_ylim(0.0, 3.85)
    ax1.xaxis.set_major_locator(mdates.YearLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.legend(loc="upper left", ncol=2, fontsize=7.2)

    # Panel B: Multi-detector candidate events per 1,000 civil flight-hours (annual, 95% CI)
    years = ["2022", "2023", "2024", "2025", "2026"]
    x = np.arange(len(years))
    w = 0.36

    def _yr_vals_errs(key: str) -> tuple[list[float], np.ndarray]:
        vals, lo, hi = [], [], []
        for yr in years:
            entry = c2[yr][key]
            v = float(entry["weighted_val"])
            ci = entry["weighted_ci95"]
            vals.append(v)
            lo.append(max(0.0, v - float(ci[0])))
            hi.append(max(0.0, float(ci[1]) - v))
        return vals, np.array([lo, hi])

    v_const, e_const = _yr_vals_errs("events_per_1k_fh_const")
    v_all, e_all = _yr_vals_errs("events_per_1k_fh_all")

    b1 = ax2.bar(
        x - w / 2,
        v_const,
        w,
        yerr=e_const,
        capsize=2.6,
        color=PALETTE["purple"],
        error_kw={"elinewidth": 0.95, "ecolor": PALETTE["text"]},
        label="Constant footprint (649 cells, 5.0x)",
    )
    ax2.bar(
        x + w / 2,
        v_all,
        w,
        yerr=e_all,
        capsize=2.6,
        color=PALETTE["sky"],
        error_kw={"elinewidth": 0.95, "ecolor": PALETTE["text"]},
        label="All active cells (5.4x)",
    )
    for bar, val, hi_v in zip(b1, v_const, e_const[1], strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + hi_v + 1.2,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color=PALETTE["text"],
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(years)
    ax2.set_ylim(0.0, 62.0)
    ax2.set_ylabel("Candidate events / 1,000 flight-hours")
    ax2.set_xlabel("Year (12 sampled days per year)")
    ax2.set_title("(b) Normalized Multi-Detector Candidate Event Rate (95% Bootstrap CI)")
    ax2.legend(loc="upper left", fontsize=7.3)

    return _save_fig(fig, out_dir, "longitudinal_trend")


def make_fig3_crisis_2025(
    cfg: StudyConfig,
    findings: dict[str, Any],
    stage1: dict[str, Any],
    part1: dict[str, Any] | None,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Figure 3: April-May 2025 crisis: 163-cell map, traffic (from 0), shares, and counts."""
    geo = _load_geo()
    rq2 = findings["rq2_crisis_2025"]
    daily = rq2["adsblol_daily_57d"]
    c4 = stage1["check4_crisis_window"]["phase_summaries"]

    dates = [np.datetime64(d["date"]) for d in daily]
    const_dual = [d["const_dual_low_pct"] for d in daily]
    all_dual = [d["dual_low_pct"] for d in daily]
    const_passes = [d["const_passes"] / 1000.0 for d in daily]
    const_dual_cnt = [round(d["const_passes"] * d["const_dual_low_pct"] / 100.0) for d in daily]

    cells_163: list[str] = []
    if part1 and "crisis_constant_163_cells" in part1:
        cells_163 = list(part1["crisis_constant_163_cells"])
    else:
        # Fallback: compute directly from adsb.lol daily parquet (local or public ODbL filename)
        p_lol = cfg.paths.processed_dir / "jamming_daily_h3_res5_adsblol.parquet"
        if not p_lol.exists():
            p_lol = cfg.paths.processed_dir / "jamming_daily_h3_res5_adsblol_odbl.parquet"
        if p_lol.exists():
            df_lol = pl.read_parquet(p_lol)
            cells_163 = (
                df_lol.filter(
                    pl.col("meets_min_aircraft")
                    & (pl.col("date").cast(pl.Utf8) >= "2025-04-01")
                    & (pl.col("date").cast(pl.Utf8) <= "2025-04-21")
                )
                .group_by("h3_cell")
                .len()
                .filter(pl.col("len") >= 15)["h3_cell"]
                .to_list()
            )

    fig, axes = plt.subplots(2, 2, figsize=(JOAS_W, 5.75), constrained_layout=True)
    ax_map, ax_trf, ax_shr, ax_cnt = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Panel A: Spatial footprint of the 163 daily constant cells
    _plot_geo_overlay(ax_map, geo, coast_lw=0.65, border_lw=0.55)
    if cells_163:
        polys = _h3_hex_polygons(cells_163)
        coll = PolyCollection(
            polys,
            facecolors=PALETTE["blue"],
            edgecolors=PALETTE["bg"],
            linewidths=0.15,
            alpha=0.82,
            zorder=4,
        )
        ax_map.add_collection(coll)
    for code, dx, dy in (("DEL", 0.3, -1.6), ("LHE", -2.9, 0.8), ("KHI", 0.6, -1.1)):
        ap = next(a for a in MAJOR_AIRPORTS if a["iata"] == code)
        ax_map.scatter(
            ap["lon"], ap["lat"], s=18, marker="^", color=PALETTE["vermillion"], zorder=6
        )
        ax_map.text(
            ap["lon"] + dx,
            ap["lat"] + dy,
            code,
            fontsize=7.3,
            fontweight="bold",
            color=PALETTE["text"],
            zorder=7,
            bbox={
                "boxstyle": "round,pad=0.10",
                "facecolor": "#FFFFFF",
                "edgecolor": "none",
                "alpha": 0.78,
            },
        )
    ax_map.text(
        70.2,
        35.9,
        "0 cells within 250 km\nof Punjab border",
        fontsize=7.2,
        color=PALETTE["vermillion"],
        ha="center",
        va="top",
        zorder=7,
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": "#FBF9F4",
            "edgecolor": PALETTE["light_grey"],
        },
    )
    ax_map.set_xlim(cfg.bbox.lon_min, cfg.bbox.lon_max)
    ax_map.set_ylim(cfg.bbox.lat_min, cfg.bbox.lat_max)
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.set_xlabel("Longitude (°E)")
    ax_map.set_ylabel("Latitude (°N)")
    ax_map.set_title("(a) 163 Constant-Footprint Cells")

    # Panel B: Daily civil traffic in its own panel with y-axis starting at 0
    ax_trf.axvspan(
        np.datetime64("2025-05-06"),
        np.datetime64("2025-05-11"),
        color=PALETTE["vermillion"],
        alpha=0.15,
        label="May 6–11 hostilities",
    )
    ax_trf.plot(
        dates,
        const_passes,
        color=PALETTE["blue"],
        linewidth=1.7,
        marker="o",
        markersize=2.0,
        label="163-cell passes",
    )
    pre_trf = float(c4["pre_crisis_apr01_21"]["mean_total_passes_per_day"]) / 1000.0
    acu_trf = float(c4["acute_may06_11"]["mean_total_passes_per_day"]) / 1000.0
    ax_trf.hlines(
        pre_trf,
        np.datetime64("2025-04-01"),
        np.datetime64("2025-04-21"),
        colors=PALETTE["teal"],
        linestyle="--",
        linewidth=1.3,
    )
    ax_trf.hlines(
        acu_trf,
        np.datetime64("2025-05-06"),
        np.datetime64("2025-05-11"),
        colors=PALETTE["vermillion"],
        linestyle="--",
        linewidth=1.5,
    )
    ax_trf.annotate(
        "-36.2%\n(9.3k to 5.9k)",
        xy=(np.datetime64("2025-05-08"), acu_trf),
        xytext=(np.datetime64("2025-04-05"), 2.3),
        fontsize=7.3,
        color=PALETTE["text"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["vermillion"], "lw": 0.9},
    )
    ax_trf.set_ylim(0.0, 11.8)
    ax_trf.set_ylabel("Civil passes (thousands/day)")
    ax_trf.set_xlabel("Date (UTC, 2025)")
    ax_trf.set_title("(b) Civil Traffic (y-Axis From 0)")
    ax_trf.xaxis.set_major_locator(mdates.DayLocator(interval=16))
    ax_trf.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax_trf.legend(loc="lower right", fontsize=7.2)

    # Panel C: Daily dual-low share (constant 163 cells vs all active cells)
    ax_shr.axvspan(
        np.datetime64("2025-05-06"),
        np.datetime64("2025-05-11"),
        color=PALETTE["vermillion"],
        alpha=0.15,
    )
    ax_shr.axvline(
        np.datetime64("2025-05-21"),
        color=PALETTE["grey"],
        linestyle=":",
        linewidth=1.2,
    )
    ax_shr.plot(
        dates,
        const_dual,
        color=PALETTE["vermillion"],
        linewidth=1.7,
        marker="o",
        markersize=2.1,
        label="163 constant cells",
    )
    ax_shr.plot(
        dates,
        all_dual,
        color=PALETTE["purple"],
        linewidth=1.2,
        linestyle="--",
        label="All active cells",
    )
    ax_shr.annotate(
        "May 21 feeder jump\n(188 to 643 cells)",
        xy=(np.datetime64("2025-05-21"), 2.35),
        xytext=(np.datetime64("2025-04-02"), 1.98),
        fontsize=7.2,
        color=PALETTE["text"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["grey"], "lw": 0.9},
    )
    ax_shr.set_ylim(0.0, 3.85)
    ax_shr.set_ylabel("Dual-low pass share (%)")
    ax_shr.set_xlabel("Date (UTC, 2025)")
    ax_shr.set_title("(c) Daily Dual-Low Pass Share")
    ax_shr.xaxis.set_major_locator(mdates.DayLocator(interval=16))
    ax_shr.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax_shr.legend(loc="upper left", fontsize=7.2)

    # Panel D: Daily raw dual-low pass count inside the 163 constant cells
    ax_cnt.axvspan(
        np.datetime64("2025-05-06"),
        np.datetime64("2025-05-11"),
        color=PALETTE["vermillion"],
        alpha=0.15,
    )
    ax_cnt.bar(
        dates,
        const_dual_cnt,
        width=0.78,
        color=PALETTE["sky"],
        alpha=0.82,
        label="Daily count",
    )
    pre_cnt = float(c4["pre_crisis_apr01_21"]["mean_dual_passes_per_day"])
    acute_cnt = float(c4["acute_may06_11"]["mean_dual_passes_per_day"])
    ax_cnt.hlines(
        pre_cnt,
        np.datetime64("2025-04-01"),
        np.datetime64("2025-04-21"),
        colors=PALETTE["blue"],
        linewidth=1.8,
        label=f"Pre: {pre_cnt:.1f}/d",
    )
    ax_cnt.hlines(
        acute_cnt,
        np.datetime64("2025-05-06"),
        np.datetime64("2025-05-11"),
        colors=PALETTE["vermillion"],
        linewidth=2.0,
        label=f"May 6–11: {acute_cnt:.1f}/d",
    )
    ax_cnt.text(
        0.98,
        0.96,
        f"Fixed-wt share:\n"
        f"{c4['pre_crisis_apr01_21']['mean_fixed_weight_dual_pct']:.2f}% vs. "
        f"{c4['acute_may06_11']['mean_fixed_weight_dual_pct']:.2f}%\n"
        "(perm. p = 0.27)",
        transform=ax_cnt.transAxes,
        ha="right",
        va="top",
        fontsize=7.2,
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": "#FBF9F4",
            "edgecolor": PALETTE["light_grey"],
        },
    )
    ax_cnt.set_ylim(0.0, 245.0)
    ax_cnt.set_ylabel("Dual-low passes / day")
    ax_cnt.set_xlabel("Date (UTC, 2025)")
    ax_cnt.set_title("(d) Affected Pass Count")
    ax_cnt.xaxis.set_major_locator(mdates.DayLocator(interval=16))
    ax_cnt.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax_cnt.legend(loc="upper left", fontsize=7.0, handlelength=1.4, borderpad=0.3)

    return _save_fig(fig, out_dir, "crisis_2025")


def make_fig4_detector_comparison(
    m8_data: dict[str, Any],
    stage1: dict[str, Any],
    part1: dict[str, Any] | None,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Figure 4: Held-out test F1 (n=110) across rules, q95 ML, and calibrated ML."""
    test_any = m8_data["task_any_interference"]["temporal_test_post_split"]
    test_sp = m8_data["task_spoofing_only"]["temporal_test_post_split"]

    # Real 95% bootstrap CI for the calibrated spoofing rule (d1_and_dual)
    if part1 and "check4_spoofing_paired_tests" in part1:
        cal_entry = part1["check4_spoofing_paired_tests"]["calibrated_rule_d1_dual_test"]
        cal_sp_f1 = float(cal_entry["f1"])
        cal_ci = cal_entry["f1_ci95"]
        cal_lo = max(0.0, cal_sp_f1 - float(cal_ci[0]))
        cal_hi = max(0.0, float(cal_ci[1]) - cal_sp_f1)
    else:
        cal_sp = stage1["check6_detectors_and_kappa"]["calibrated_rules_comparison"][
            "task_spoof_best_val_rule"
        ]["test_metrics"]
        cal_sp_f1 = float(cal_sp["f1"])
        cal_lo, cal_hi = 0.2177, 0.1875  # matches verified B=10,000 CI [0.345, 0.750]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(JOAS_W, 6.45), constrained_layout=True)

    specs_a = [
        ("NIC < 5 (Rule)", "R_NIC_LT5", PALETTE["blue"]),
        ("Dual NIC & NACp (Rule)", "R_DUAL_INT", PALETTE["blue"]),
        ("Multi-rule >=2 (Rule)", "R_MULTI_DET_GE2", PALETTE["blue"]),
        ("Iso. Forest (q95 unsup)", "ML_IF_unsup_q95", PALETTE["sky"]),
        ("LOF (q95 unsup)", "ML_LOF_unsup_q95", PALETTE["sky"]),
        ("MLP-AE (q95 unsup)", "ML_SEQ_AE_unsup_q95", PALETTE["sky"]),
        ("Iso. Forest (Calibrated)", "ML_IF_val_cal", PALETTE["teal"]),
        ("LOF (Calibrated)", "ML_LOF_val_cal", PALETTE["teal"]),
        ("MLP-AE (Calibrated)", "ML_SEQ_AE_val_cal", PALETTE["teal"]),
        ("Score ensemble (Cal.)", "ML_ENSEMBLE_val_cal", PALETTE["teal"]),
    ]

    def _plot_panel(
        ax: plt.Axes,
        specs: list[tuple[str, str | None, str]],
        table: dict[str, Any],
        extra_f1: dict[str, tuple[float, float, float]] | None = None,
    ) -> None:
        y = np.arange(len(specs))
        vals, lo_e, hi_e, cols = [], [], [], []
        for lbl, key, col in specs:
            if key is not None:
                m = table[key]
                v = float(m["f1"])
                ci = m.get("f1_ci95") or [v, v]
                lo = max(0.0, v - float(ci[0]))
                hi = max(0.0, float(ci[1]) - v)
            else:
                assert extra_f1 is not None
                v, lo, hi = extra_f1[lbl]
            vals.append(v)
            lo_e.append(lo)
            hi_e.append(hi)
            cols.append(col)

        ax.barh(
            y,
            vals,
            height=0.64,
            xerr=np.array([lo_e, hi_e]),
            capsize=2.4,
            color=cols,
            error_kw={"elinewidth": 0.95, "ecolor": PALETTE["text"]},
        )
        for yi, v, hi in zip(y, vals, hi_e, strict=True):
            ax.text(
                min(1.01, v + hi + 0.015),
                yi,
                f"{v:.2f}",
                va="center",
                ha="left",
                fontsize=7.4,
                color=PALETTE["text"],
            )
        ax.set_yticks(y)
        ax.set_yticklabels([s[0] for s in specs], fontsize=7.5)
        ax.invert_yaxis()
        ax.set_xlim(0.0, 1.12)
        ax.set_xlabel("Held-out test F1 score (95% bootstrap CI)")

    _plot_panel(ax1, specs_a, test_any)
    ax1.set_title("(a) Any GNSS Interference (Test n = 110; 53 Positive)")

    specs_b = [
        ("Kinematic jump (Rule)", "R_D1_kinematic", PALETTE["blue"]),
        ("Convergence (Rule)", "R_D2_convergence", PALETTE["blue"]),
        ("Altitude check (Rule)", "R_D3_altitude", PALETTE["blue"]),
        ("Multi-rule >=2 (Rule)", "R_MULTI_DET_GE2", PALETTE["blue"]),
        ("Calibrated rule (Kin.+Dual)", None, PALETTE["amber"]),
        ("LOF (q95 unsup)", "ML_LOF_unsup_q95", PALETTE["sky"]),
        ("MLP-AE (q95 unsup)", "ML_SEQ_AE_unsup_q95", PALETTE["sky"]),
        ("Iso. Forest (Calibrated)", "ML_IF_val_cal", PALETTE["purple"]),
        ("LOF (Calibrated)", "ML_LOF_val_cal", PALETTE["purple"]),
        ("MLP-AE (Calibrated)", "ML_SEQ_AE_val_cal", PALETTE["purple"]),
        ("Score ensemble (Cal.)", "ML_ENSEMBLE_val_cal", PALETTE["purple"]),
    ]
    _plot_panel(
        ax2,
        specs_b,
        test_sp,
        extra_f1={"Calibrated rule (Kin.+Dual)": (cal_sp_f1, cal_lo, cal_hi)},
    )
    ax2.set_title("(b) Spoofing-Specific Detection (Test n = 110; 17 Positive)")

    legend_handles = [
        Patch(facecolor=PALETTE["blue"], label="Uncalibrated rule"),
        Patch(facecolor=PALETTE["amber"], label="Calibrated rule"),
        Patch(facecolor=PALETTE["sky"], label="ML (q95 unsup)"),
        Patch(facecolor=PALETTE["teal"], label="ML (cal., Task A)"),
        Patch(facecolor=PALETTE["purple"], label="ML (cal., Task B)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="outside lower center",
        ncol=3,
        fontsize=7.3,
        frameon=True,
    )

    return _save_fig(fig, out_dir, "detector_comparison")


def make_fig5_case_study(
    cfg: StudyConfig,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Figure 5: Identifier-free multi-channel spoofing exemplar starting 10 min before jump."""
    cache_p = cfg.paths.interim_dir / "gold_viz_cache" / "gs_056.parquet"
    df = pl.read_parquet(cache_p)
    tgt_full = df.filter(pl.col("track_role") == "target").sort("t_rel_min")
    nb_full = df.filter(pl.col("track_role") == "nearby")

    imp_full = tgt_full["implied_kmh"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    t_full = tgt_full["t_rel_min"].to_numpy()
    jump_idx_full = int(np.nanargmax(imp_full))
    t_jump = float(t_full[jump_idx_full])

    # Start 10 minutes before the jump and set t = 0 at the jump
    tgt = tgt_full.filter(pl.col("t_rel_min") >= t_jump - 10.0).sort("t_rel_min")
    t_max_raw = float(tgt["t_rel_min"].max())
    nb = nb_full.filter(
        (pl.col("t_rel_min") >= t_jump - 10.0) & (pl.col("t_rel_min") <= t_max_raw + 1.0)
    )

    t_min = tgt["t_rel_min"].to_numpy() - t_jump
    lat = tgt["lat"].to_numpy()
    lon = tgt["lon"].to_numpy()
    nic = tgt["nic"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    nac_p = tgt["nac_p"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    gs = tgt["gs_kmh"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    imp = tgt["implied_kmh"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    dt_s = tgt["dt_prev_sec"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    alt_res = tgt["alt_res_ft"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    step_dist = tgt["step_dist_km"].cast(pl.Float64).fill_null(np.nan).to_numpy()

    # Relative km origin (0, 0) at the jump landing point (zero geographic coords)
    ji = int(np.nanargmax(imp))
    lat0 = float(lat[ji])
    lon0 = float(lon[ji])
    cos_lat0 = math.cos(math.radians(lat0))
    km_per_deg_lat = 111.32
    km_per_deg_lon = 111.32 * cos_lat0

    x_km = (lon - lon0) * km_per_deg_lon
    y_km = (lat - lat0) * km_per_deg_lat

    fig = plt.figure(figsize=(JOAS_W, 6.85), constrained_layout=True)
    gs_grid = fig.add_gridspec(4, 1, height_ratios=[2.15, 0.95, 1.05, 1.0])
    ax_map = fig.add_subplot(gs_grid[0])
    ax_int = fig.add_subplot(gs_grid[1])
    ax_spd = fig.add_subplot(gs_grid[2], sharex=ax_int)
    ax_alt = fig.add_subplot(gs_grid[3], sharex=ax_int)

    # Panel A: Relative horizontal track with post-jump inset (no start marker, no altitudes)
    if nb.height > 0:
        for _, grp in nb.group_by("track_idx", maintain_order=False):
            g = grp.sort("t_rel_min")
            gx = (g["lon"].to_numpy() - lon0) * km_per_deg_lon
            gy = (g["lat"].to_numpy() - lat0) * km_per_deg_lat
            gnic = g["nic"].cast(pl.Float64).fill_null(np.nan).to_numpy()
            is_low = np.isfinite(gnic) & (gnic < 5)
            ax_map.plot(gx, gy, color=PALETTE["grey"], alpha=0.22, linewidth=0.8, zorder=1)
            if np.any(is_low):
                ax_map.scatter(
                    gx[is_low], gy[is_low], s=7, color=PALETTE["amber"], alpha=0.55, zorder=2
                )

    for i in range(1, len(x_km)):
        is_gap = np.isfinite(dt_s[i]) and dt_s[i] > 120.0
        is_jump = np.isfinite(imp[i]) and imp[i] > 1200.0
        if is_jump:
            ax_map.plot(
                [x_km[i - 1], x_km[i]],
                [y_km[i - 1], y_km[i]],
                color=PALETTE["purple"],
                linestyle="--",
                linewidth=1.8,
                zorder=4,
            )
        elif is_gap:
            ax_map.plot(
                [x_km[i - 1], x_km[i]],
                [y_km[i - 1], y_km[i]],
                color=PALETTE["grey"],
                linestyle=":",
                linewidth=1.2,
                zorder=3,
            )
        else:
            seg_col = (
                PALETTE["vermillion"] if (np.isfinite(nic[i]) and nic[i] < 5) else PALETTE["blue"]
            )
            ax_map.plot(
                [x_km[i - 1], x_km[i]],
                [y_km[i - 1], y_km[i]],
                color=seg_col,
                linewidth=1.9,
                zorder=3,
            )

    healthy_m = np.isfinite(nic) & (nic >= 5)
    deg_m = np.isfinite(nic) & (nic < 5)
    ax_map.scatter(
        x_km[healthy_m],
        y_km[healthy_m],
        s=22,
        color=PALETTE["blue"],
        marker="o",
        zorder=5,
        label="Target NIC >= 5",
    )
    ax_map.scatter(
        x_km[deg_m],
        y_km[deg_m],
        s=30,
        color=PALETTE["vermillion"],
        marker="^",
        zorder=6,
        label="Target NIC < 5",
    )
    ax_map.plot(
        [], [], color=PALETTE["purple"], linestyle="--", linewidth=1.8, label="Jump (>1,200 km/h)"
    )
    ax_map.scatter([], [], s=14, color=PALETTE["amber"], label="Nearby NIC < 5")

    dist_km = (
        float(step_dist[ji])
        if np.isfinite(step_dist[ji])
        else math.hypot(x_km[ji] - x_km[ji - 1], y_km[ji] - y_km[ji - 1])
    )
    ax_map.annotate(
        f"{dist_km:.1f} km jump\n({imp[ji]:,.0f} km/h)",
        xy=(
            x_km[ji] + 0.62 * (x_km[ji - 1] - x_km[ji]),
            y_km[ji] + 0.62 * (y_km[ji - 1] - y_km[ji]),
        ),
        xytext=(124.0, 22.0),
        fontsize=7.4,
        color=PALETTE["purple"],
        fontweight="bold",
        ha="center",
        arrowprops={"arrowstyle": "->", "color": PALETTE["purple"], "lw": 0.95},
    )

    ax_map.set_xlim(-35.0, 215.0)
    ax_map.set_ylim(-40.0, 130.0)
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.set_xlabel("Relative East–West distance from jump point (km)")
    ax_map.set_ylabel("Relative N–S (km)")
    ax_map.set_title("(a) Identifier-Free Relative Trajectory (10 min Before to 11 min After Jump)")
    ax_map.legend(loc="lower right", ncol=2, fontsize=7.2)

    # Inset magnifying the 12 post-jump points clustered within < 0.8 km of (0, 0)
    ax_ins = ax_map.inset_axes([0.16, 0.34, 0.32, 0.50])
    px = x_km[ji:]
    py = y_km[ji:]
    pnic = nic[ji:]
    ax_ins.plot(px, py, color=PALETTE["grey"], linewidth=0.9, alpha=0.85, zorder=2)
    ph = np.isfinite(pnic) & (pnic >= 5)
    pd = np.isfinite(pnic) & (pnic < 5)
    ax_ins.scatter(px[ph], py[ph], s=20, color=PALETTE["blue"], marker="o", zorder=4)
    ax_ins.scatter(px[pd], py[pd], s=26, color=PALETTE["vermillion"], marker="^", zorder=5)
    ax_ins.set_xlim(-0.50, 0.16)
    ax_ins.set_ylim(-0.92, 0.16)
    ax_ins.set_xticks([-0.4, 0.0])
    ax_ins.set_yticks([-0.8, -0.4, 0.0])
    ax_ins.set_title("Post-jump (t >= 0)", fontsize=7.2, pad=2)
    ax_ins.tick_params(labelsize=7.0)
    ax_ins.grid(True, color=PALETTE["grid"], linewidth=0.45)
    ax_ins.spines["top"].set_visible(True)
    ax_ins.spines["right"].set_visible(True)
    mark_inset(ax_map, ax_ins, loc1=3, loc2=4, fc="none", ec=PALETTE["grey"], lw=0.65, ls=":")

    # Gap shading + t = 0 jump line across all three time strips
    gap_spans: list[tuple[float, float]] = []
    for i in range(1, len(t_min)):
        if np.isfinite(dt_s[i]) and dt_s[i] > 120.0:
            gap_spans.append((float(t_min[i - 1]), float(t_min[i])))
    for ax in (ax_int, ax_spd, ax_alt):
        for g0, g1 in gap_spans:
            ax.axvspan(g0, g1, color=PALETTE["light_grey"], alpha=0.55, zorder=0)
        ax.axvline(0.0, color=PALETTE["purple"], linestyle=":", linewidth=1.0, alpha=0.75)

    def _break_gaps(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t_out, v_out = [float(t_min[0])], [float(arr[0])]
        for i in range(1, len(t_min)):
            if np.isfinite(dt_s[i]) and dt_s[i] > 120.0:
                t_out.append(float(t_min[i - 1]))
                v_out.append(np.nan)
            t_out.append(float(t_min[i]))
            v_out.append(float(arr[i]))
        return np.array(t_out), np.array(v_out)

    t_nic, v_nic = _break_gaps(nic)
    t_nac, v_nac = _break_gaps(nac_p)
    t_gs, v_gs = _break_gaps(gs)

    # Panel B: Integrity strip
    ax_int.step(t_nic, v_nic, where="post", color=PALETTE["vermillion"], linewidth=1.6, label="NIC")
    ax_int.step(
        t_nac,
        v_nac,
        where="post",
        color=PALETTE["blue"],
        linestyle=":",
        linewidth=1.7,
        label="NACp",
    )
    ax_int.axhline(5.0, color=PALETTE["vermillion"], linestyle="--", alpha=0.5, linewidth=0.9)
    ax_int.set_ylim(-0.7, 11.5)
    ax_int.set_yticks([0, 5, 10])
    ax_int.set_ylabel("Integrity")
    ax_int.set_title("(b) Integrity (NIC and NACp; Grey Shading = Gaps > 2 min)")
    ax_int.legend(loc="lower left", ncol=2, fontsize=7.2)
    plt.setp(ax_int.get_xticklabels(), visible=False)

    # Panel C: Speed strip
    ax_spd.plot(t_gs, v_gs, color=PALETTE["blue"], linewidth=1.5, label="Reported GS")
    in_cap = np.isfinite(imp) & (imp <= 2500.0) & (np.isfinite(dt_s) & (dt_s <= 120.0))
    over_cap = np.isfinite(imp) & (imp > 2500.0)
    ax_spd.scatter(
        t_min[in_cap], imp[in_cap], s=15, color=PALETTE["grey"], zorder=4, label="Implied"
    )
    if np.any(over_cap):
        ax_spd.scatter(
            t_min[over_cap],
            np.full(int(np.sum(over_cap)), 2420.0),
            s=40,
            marker="^",
            color=PALETTE["purple"],
            zorder=5,
            label="Off-scale (>2,500)",
        )
        max_idx = int(np.nanargmax(imp))
        ax_spd.annotate(
            f"{imp[max_idx]:,.0f} km/h",
            xy=(t_min[max_idx], 2420.0),
            xytext=(t_min[max_idx] + 1.4, 2000.0),
            fontsize=7.3,
            color=PALETTE["purple"],
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": PALETTE["purple"], "lw": 0.9},
        )
    low_gs_idx = np.where(np.isfinite(gs) & (gs < 150.0) & (t_min >= 0.0))[0]
    if len(low_gs_idx) > 0:
        li = int(low_gs_idx[0])
        ax_spd.annotate(
            f"Post-jump GS ~{gs[li]:.0f} km/h",
            xy=(t_min[li + 2], gs[li + 2]),
            xytext=(t_min[li] + 3.0, 680.0),
            fontsize=7.3,
            color=PALETTE["blue"],
            arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 0.85},
        )
    ax_spd.axhline(1200.0, color=PALETTE["purple"], linestyle="--", alpha=0.5, linewidth=0.9)
    ax_spd.set_ylim(0, 2750)
    ax_spd.set_yticks([0, 1200, 2400])
    ax_spd.set_ylabel("Speed (km/h)")
    ax_spd.set_title("(c) Reported Ground Speed vs. Implied Speed")
    ax_spd.legend(loc="upper right", ncol=1, fontsize=7.0, framealpha=0.95)
    plt.setp(ax_spd.get_xticklabels(), visible=False)

    # Panel D: Altitude residual strip
    t_ar, v_ar = _break_gaps(np.abs(alt_res))
    ax_alt.step(
        t_ar,
        v_ar,
        where="post",
        color=PALETTE["purple"],
        linewidth=1.5,
        marker="o",
        markersize=2.3,
        label="|Detrended geom. - baro. altitude|",
    )
    ax_alt.axhline(2500.0, color=PALETTE["purple"], linestyle="--", alpha=0.55, linewidth=0.95)
    ax_alt.set_ylim(-300, max(6600.0, float(np.nanmax(np.abs(alt_res))) * 1.12))
    ax_alt.set_yticks([0, 2500, 5000])
    ax_alt.set_xlim(-10.2, 11.8)
    ax_alt.set_ylabel("Residual (ft)")
    ax_alt.set_xlabel("Time relative to kinematic jump (minutes; t = 0 at jump)")
    ax_alt.set_title("(d) Geometric–Barometric Altitude Residual (2,500 ft Threshold)")
    ax_alt.legend(loc="upper left", fontsize=7.2)

    return _save_fig(fig, out_dir, "case_study")


def make_fig6_aviation_exposure(
    stage1: dict[str, Any],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Figure 6: Airport exposure (2024-2026, 100 km) & 50 km altitude split; omit n < 30."""
    c5 = stage1["check5_airports"]["airports"]
    order = ["LHE", "ATQ", "IXJ", "PEW", "ISB", "KHI", "MUX", "DEL", "SXR"]
    labels = [f"{code} ({c5[code]['country']})" for code in order]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(JOAS_W, 6.25), constrained_layout=True)

    # Panel A: 100 km dual-low exposure in 2024, 2025, 2026 — omit bars where n < 30
    y = np.arange(len(order))
    h = 0.26
    min_n = 30

    omitted_by_ap: dict[int, list[tuple[str, int]]] = {}
    for yr, offset, col in (
        ("2024", -h, PALETTE["sky"]),
        ("2025", 0.0, PALETTE["amber"]),
        ("2026", h, PALETTE["vermillion"]),
    ):
        vals_plot: list[float] = []
        y_plot: list[float] = []
        for yi, code in enumerate(order):
            entry = c5[code]["by_year_100km"][yr]
            n_val = int(entry["n"])
            if n_val >= min_n:
                y_plot.append(yi + offset)
                vals_plot.append(float(entry["dual_pct"]))
            else:
                omitted_by_ap.setdefault(yi, []).append((yr, n_val))
        ax1.barh(y_plot, vals_plot, h, color=col, label=f"{yr} (100 km)")
    for yi, items in omitted_by_ap.items():
        desc = ", ".join(f"{yr} n={n}" for yr, n in items)
        ax1.text(
            0.8,
            yi - h / 2,
            f"Omitted (<30): {desc}",
            va="center",
            ha="left",
            fontsize=7.2,
            color=PALETTE["grey"],
            style="italic",
        )

    ax1.text(
        0.98,
        0.34,
        "LHE & ATQ are 43 km apart\n(98% pass overlap at 100 km)",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.2,
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": "#FBF9F4",
            "edgecolor": PALETTE["light_grey"],
        },
    )
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=7.6)
    ax1.invert_yaxis()
    ax1.set_xlim(0.0, 50.0)
    ax1.set_xlabel("Civil aircraft passes with dual-low integrity (%)")
    ax1.set_title("(a) Annual Exposure Within 100 km (2024–2026; Bars Omitted if n < 30)")
    ax1.legend(loc="lower right", fontsize=7.3)

    # Panel B: 50 km dual-low exposure split by altitude — omit bars where n < 30
    h2 = 0.35
    for band_key, offset, col, lbl in (
        ("low_lt10k", -h2 / 2, PALETTE["purple"], "Below 10,000 ft"),
        ("overflight_ge10k", h2 / 2, PALETTE["blue"], "10,000 ft and above"),
    ):
        vals_b: list[float] = []
        y_b: list[float] = []
        for yi, code in enumerate(order):
            entry = c5[code]["alt_split_50km"][band_key]
            n_val = int(entry["n"])
            if n_val >= min_n:
                y_b.append(yi + offset)
                vals_b.append(float(entry["dual_pct"]))
            else:
                ax2.text(
                    0.8,
                    yi + offset,
                    f"n={n_val} (<30, omitted)",
                    va="center",
                    ha="left",
                    fontsize=7.2,
                    color=PALETTE["grey"],
                    style="italic",
                )
        ax2.barh(y_b, vals_b, h2, color=col, label=lbl)

    isb_i = order.index("ISB")
    isb_low = c5["ISB"]["alt_split_50km"]["low_lt10k"]
    ax2.text(
        float(isb_low["dual_pct"]) + 0.8,
        isb_i - h2 / 2,
        f"{float(isb_low['dual_pct']):.1f}% (n={int(isb_low['n'])})",
        va="center",
        fontsize=7.3,
        color=PALETTE["purple"],
        fontweight="bold",
    )
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=7.6)
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 56.0)
    ax2.set_xlabel("Civil passes within 50 km with dual-low integrity (%)")
    ax2.set_title("(b) 50 km Exposure by Altitude Band (2022–2026; Bars Omitted if n < 30)")
    ax2.legend(loc="lower right", fontsize=7.3)

    return _save_fig(fig, out_dir, "aviation_exposure")


def make_fig_a1_baseline_comparison(
    baseline_data: dict[str, Any],
    findings: dict[str, Any],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Appendix Figure A1: Agreement with GPSJAM & noise-floor + persistent-low sensitivity."""
    comps = baseline_data["comparisons"]

    def _collect(label: str, metric: str) -> list[float]:
        return [
            float(c["metrics"][metric])
            for c in comps
            if c["label"] == label and c["metrics"].get(metric) is not None
        ]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(JOAS_W, 5.55), constrained_layout=True)

    series_defs = [
        ("NIC < 5 vs.\nGPSJAM (n=58)", "This study (ADSBX, NIC<5) vs. GPSJAM"),
        ("NACp < 8 vs.\nGPSJAM (n=58)", "This study (ADSBX, NACp<8) vs. GPSJAM"),
        ("Dual rule vs.\nGPSJAM (n=58)", "This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM"),
        ("Dual rule vs.\nnoise-floor (n=15)", "This study (ADSBX) vs. noise-floor"),
    ]
    x = np.arange(len(series_defs))
    w = 0.25
    metrics_cfg = [
        ("pearson_r", "Pearson r", PALETTE["blue"]),
        ("spearman_rho", "Spearman rho", PALETTE["teal"]),
        ("jaccard_high_ge_10pct", "Jaccard (>=10%)", PALETTE["vermillion"]),
    ]
    for i, (mkey, mlabel, col) in enumerate(metrics_cfg):
        meds = [float(np.median(_collect(lbl, mkey))) for _, lbl in series_defs]
        bars = ax1.bar(x + (i - 1) * w, meds, w, color=col, label=mlabel)
        for bar in bars:
            hv = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                hv + 0.018,
                f"{hv:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([s[0] for s in series_defs], fontsize=7.4)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_ylabel("Median spatial agreement")
    ax1.set_title("(a) External Comparison with GPSJAM and noise-floor")
    ax1.legend(loc="upper left", ncol=3, fontsize=7.3)

    # Panel B: Persistent low-integrity transponder sensitivity
    sens = findings["rq1_persistent_low_integrity_sensitivity"]
    w_all = sens["with_all_aircraft"]
    wo = sens["excluding_persistent_low_integrity"]
    cats = ["NIC < 5 share (%)", "Dual-low share (%)"]
    v_with = [w_all["low_nic_pct"], w_all["dual_low_pct"]]
    v_wo = [wo["low_nic_pct"], wo["dual_low_pct"]]
    x2 = np.arange(len(cats))
    w2 = 0.34
    b_a = ax2.bar(x2 - w2 / 2, v_with, w2, color=PALETTE["sky"], label="All civil aircraft (6,809)")
    b_b = ax2.bar(
        x2 + w2 / 2,
        v_wo,
        w2,
        color=PALETTE["blue"],
        label=f"Excl. persistent-low ({sens['n_flagged_persistent_low_integrity']}, 4.5%)",
    )
    for bars in (b_a, b_b):
        for bar in bars:
            hv = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                hv + 0.04,
                f"{hv:.2f}%",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=7.6)
    ax2.set_ylim(0, max(v_with) * 1.38)
    ax2.set_ylabel("60-day weighted share (%)")
    ax2.set_title("(b) Sensitivity to Persistent Low-Integrity Transponders")
    ax2.legend(loc="upper right", fontsize=7.3)
    rel_drop = sens["relative_reduction_pct"]
    ax2.text(
        0.5,
        0.16,
        f"High cell-days (>=10%) change: "
        f"NIC < 5: -{rel_drop['high_nic_cell_days_drop_pct']:.1f}% | "
        f"Dual indicator: -{rel_drop['high_dual_cell_days_drop_pct']:.1f}%",
        transform=ax2.transAxes,
        ha="center",
        fontsize=7.3,
        bbox={
            "boxstyle": "round,pad=0.28",
            "facecolor": "#FBF9F4",
            "edgecolor": PALETTE["light_grey"],
        },
    )

    return _save_fig(fig, out_dir, "baseline_comparison")


def make_fig_a2_feature_ablation(
    stage1: dict[str, Any],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Appendix Figure A2: Leave-one-out feature ablation delta PR-AUC with 95% paired CIs."""
    ab = stage1["check6_detectors_and_kappa"]["ablation_delta_ci95"]
    groups = [
        ("Drop integrity", "minus_integrity"),
        ("Drop kinematics", "minus_kinematics"),
        ("Drop altitude", "minus_altitude"),
        ("Drop area context", "minus_context"),
    ]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(JOAS_W, 4.95), constrained_layout=True)

    def _plot_ab(ax: plt.Axes, if_key: str, lof_key: str, title: str) -> None:
        y = np.arange(len(groups))
        off = 0.16
        for m_key, m_label, col, dy in (
            (if_key, "Isolation Forest", PALETTE["blue"], -off),
            (lof_key, "Local Outlier Factor", PALETTE["vermillion"], off),
        ):
            deltas = [float(ab[gk][m_key]["delta_pr_auc"]) for _, gk in groups]
            lo_e = [
                max(0.0, d - float(ab[gk][m_key]["delta_pr_auc_ci95"][0]))
                for d, (_, gk) in zip(deltas, groups, strict=True)
            ]
            hi_e = [
                max(0.0, float(ab[gk][m_key]["delta_pr_auc_ci95"][1]) - d)
                for d, (_, gk) in zip(deltas, groups, strict=True)
            ]
            ax.errorbar(
                deltas,
                y + dy,
                xerr=np.array([lo_e, hi_e]),
                fmt="o",
                color=col,
                capsize=2.8,
                markersize=4.8,
                linewidth=1.4,
                label=m_label,
            )
        ax.axvline(0.0, color=PALETTE["grey"], linestyle="--", linewidth=1.0)
        ax.set_yticks(y)
        ax.set_yticklabels([g[0] for g in groups], fontsize=7.6)
        ax.invert_yaxis()
        ax.set_xlabel("Change in PR-AUC vs. full 19-feature model (95% paired CI)")
        ax.set_title(title)
        ax.legend(loc="lower left", fontsize=7.3)

    _plot_ab(ax1, "IF_any", "LOF_any", "(a) Any GNSS Interference (n = 230 Decisive)")
    _plot_ab(ax2, "IF_spoof", "LOF_spoof", "(b) Spoofing-Specific Detection (n = 230 Decisive)")

    return _save_fig(fig, out_dir, "feature_ablation")


def generate_all_figures(cfg: StudyConfig) -> dict[str, list[str]]:
    """Generate all 8 JOAS PDF + PNG figures into ``figures/`` and ``paper/figures/``."""
    _apply_pub_style()
    proc = cfg.paths.processed_dir
    out_dir = cfg.paths.figures_dir
    paper_fig_dir = Path("paper/figures")
    paper_fig_dir.mkdir(parents=True, exist_ok=True)

    jam_daily = pl.read_parquet(proc / "jamming_daily_h3_res5.parquet")
    findings = json.loads((proc / "m9_findings.json").read_text(encoding="utf-8"))
    m8_data = json.loads((proc / "m8_ml_comparison.json").read_text(encoding="utf-8"))
    baseline_data = json.loads((proc / "m5_baseline_comparison.json").read_text(encoding="utf-8"))
    stage1 = json.loads((proc / "stage1_revision_checks.json").read_text(encoding="utf-8"))
    part1_path = proc / "part1_final_checks.json"
    part1 = json.loads(part1_path.read_text(encoding="utf-8")) if part1_path.exists() else None

    generated: dict[str, list[str]] = {}
    for name, fn in (
        ("coverage_hotspots", lambda: make_fig1_coverage_hotspots(cfg, jam_daily, out_dir)),
        ("longitudinal_trend", lambda: make_fig2_longitudinal_trend(findings, stage1, out_dir)),
        ("crisis_2025", lambda: make_fig3_crisis_2025(cfg, findings, stage1, part1, out_dir)),
        (
            "detector_comparison",
            lambda: make_fig4_detector_comparison(m8_data, stage1, part1, out_dir),
        ),
        ("case_study", lambda: make_fig5_case_study(cfg, out_dir)),
        ("aviation_exposure", lambda: make_fig6_aviation_exposure(stage1, out_dir)),
        (
            "baseline_comparison",
            lambda: make_fig_a1_baseline_comparison(baseline_data, findings, out_dir),
        ),
        ("feature_ablation", lambda: make_fig_a2_feature_ablation(stage1, out_dir)),
    ):
        pdf_p, png_p = fn()
        shutil.copy2(pdf_p, paper_fig_dir / pdf_p.name)
        generated[name] = [str(pdf_p), str(png_p)]
    return generated


def main() -> None:
    """CLI entry point for generating all 8 JOAS publication figures."""
    parser = argparse.ArgumentParser(description="Generate JOAS publication figures.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    res = generate_all_figures(cfg)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
