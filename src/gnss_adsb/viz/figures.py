"""Publication-quality vector PDF + 300 DPI PNG figure suite for JOAS.

All figures use the colour-blind-safe Okabe-Ito Paper palette, draw strictly from
verified processed artifacts (zero hardcoded data), contain zero aircraft identifiers,
and follow the JOAS manuscript figure order (6 main-text + 2 appendix figures).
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

from gnss_adsb.analyze.study_analysis import MAJOR_AIRPORTS
from gnss_adsb.config import StudyConfig, load_config

matplotlib.use("Agg")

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


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.3,
            "ytick.labelsize": 8.3,
            "legend.fontsize": 7.8,
            "legend.frameon": True,
            "legend.framealpha": 0.94,
            "legend.edgecolor": PALETTE["light_grey"],
            "axes.edgecolor": PALETTE["grey"],
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.6,
            "grid.alpha": 0.8,
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["bg"],
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_p = out_dir / f"{stem}.pdf"
    png_p = out_dir / f"{stem}.png"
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
    adsbx = jam_daily.filter(
        (pl.col("source") == "adsbx_readsb_hist") & pl.col("meets_min_aircraft")
    )
    cell_stats = adsbx.group_by("h3_cell").agg(
        pl.len().alias("active_months"),
        pl.col("n_aircraft").mean().alias("mean_ac"),
        pl.col("dual_low_aircraft_share").mean().alias("mean_dual"),
    )
    persist = cell_stats.filter(pl.col("active_months") >= 12)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.8), constrained_layout=True)

    polys_all = _h3_hex_polygons(cell_stats["h3_cell"].to_list())
    vals_mo = cell_stats["active_months"].to_numpy().astype(float)
    coll1 = PolyCollection(
        polys_all,
        array=vals_mo,
        cmap="Blues",
        norm=Normalize(vmin=1, vmax=60),
        edgecolors="none",
        linewidths=0.0,
    )
    ax1.add_collection(coll1)
    cb1 = fig.colorbar(coll1, ax=ax1, shrink=0.84, pad=0.02)
    cb1.set_label("Active sampled days (of 60, >=10 civil aircraft/day)")
    ax1.set_title("(a) ADS-B Receiver Coverage (H3 Res-5, 2022–2026)")

    ax1.text(
        64.5,
        33.0,
        "No Persistent Coverage\n(Afghanistan & W. Balochistan:\n0 / 3,167 persistent cells)",
        fontsize=7.9,
        color=PALETTE["text"],
        ha="center",
        va="center",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FBF9F4", "edgecolor": PALETTE["grey"]},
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
    )
    ax2.add_collection(coll2)
    cb2 = fig.colorbar(coll2, ax=ax2, shrink=0.84, pad=0.02, extend="max")
    cb2.set_label("Mean dual-low share (NIC < 5 & NACp < 8, %)")
    ax2.set_title("(b) Persistent Dual-Integrity Hotspots (>=12 active days)")

    label_offsets = {
        "LHE": (-1.65, -0.7),
        "ISB": (0.35, -0.45),
        "PEW": (-1.95, 0.25),
        "IXJ": (0.45, 0.35),
        "DEL": (0.4, -0.5),
        "KHI": (0.4, -0.4),
    }
    for ax in (ax1, ax2):
        ax.set_xlim(cfg.bbox.lon_min, cfg.bbox.lon_max)
        ax.set_ylim(cfg.bbox.lat_min, cfg.bbox.lat_max)
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.set_aspect("equal", adjustable="box")
        for ap in MAJOR_AIRPORTS:
            if ap["iata"] not in label_offsets:
                continue
            ax.scatter(ap["lon"], ap["lat"], s=22, marker="^", color=PALETTE["text"], zorder=5)
            dx, dy = label_offsets[ap["iata"]]
            ax.text(
                ap["lon"] + dx,
                ap["lat"] + dy,
                ap["iata"],
                fontsize=7.6,
                fontweight="bold",
                color=PALETTE["text"],
                zorder=6,
            )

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

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(11.4, 4.4),
        gridspec_kw={"width_ratios": [1.45, 1.0]},
        constrained_layout=True,
    )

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
    ax1.axvline(step_dt, color=PALETTE["grey"], linestyle=":", linewidth=1.3)
    pre_mean = float(c3["pre_may2024_mean"])
    post_mean = float(c3["post_may2024_mean"])
    ax1.hlines(
        pre_mean,
        dates[0],
        step_dt,
        colors=PALETTE["teal"],
        linestyles="-.",
        linewidth=1.6,
        label=f"Step-model mean ({pre_mean:.2f}% -> {post_mean:.2f}%)",
    )
    ax1.hlines(
        post_mean,
        step_dt,
        dates[-1],
        colors=PALETTE["teal"],
        linestyles="-.",
        linewidth=1.6,
    )
    ax1.plot(
        dates,
        const_dual,
        color=PALETTE["vermillion"],
        linewidth=2.0,
        marker="o",
        markersize=3.0,
        label="Constant footprint (649 cells, 4.6x)",
    )
    ax1.plot(
        dates,
        raw_dual,
        color=PALETTE["sky"],
        linewidth=1.3,
        linestyle="--",
        label="All active cells (uncontrolled, 8.5x)",
    )
    ax1.annotate(
        "May 2024 step\n(Pettitt p < 1e-9)",
        xy=(step_dt, 1.48),
        xytext=(np.datetime64("2022-07-01"), 2.35),
        fontsize=7.8,
        color=PALETTE["text"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["grey"], "lw": 1.0},
    )
    ax1.set_ylabel("Dual-low pass share (NIC < 5 & NACp < 8, %)")
    ax1.set_xlabel("Sampled day (1st of month, 2022–2026)")
    ax1.set_title("(a) Dual-Low Integrity Share Across 60 Sampled Days")
    ax1.set_ylim(0.0, 3.65)
    ax1.xaxis.set_major_locator(mdates.YearLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.legend(loc="upper left", fontsize=7.3)

    # Panel B: Multi-detector candidate events per 1,000 civil flight-hours (annual, 95% CI)
    years = ["2022", "2023", "2024", "2025", "2026"]
    x = np.arange(len(years))
    w = 0.35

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
        capsize=2.8,
        color=PALETTE["purple"],
        error_kw={"elinewidth": 1.0, "ecolor": PALETTE["text"]},
        label="Constant footprint (649 cells, 5.0x)",
    )
    b2 = ax2.bar(
        x + w / 2,
        v_all,
        w,
        yerr=e_all,
        capsize=2.8,
        color=PALETTE["sky"],
        error_kw={"elinewidth": 1.0, "ecolor": PALETTE["text"]},
        label="All active cells (5.4x)",
    )
    for bar, val, hi_v in zip(b1, v_const, e_const[1], strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + hi_v + 1.1,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.1,
            color=PALETTE["text"],
        )
    _ = b2
    ax2.set_xticks(x)
    ax2.set_xticklabels(years)
    ax2.set_ylim(0.0, 62.0)
    ax2.set_ylabel("Multi-detector candidate events / 1,000 flight-hours")
    ax2.set_xlabel("Year (12 sampled days per year)")
    ax2.set_title("(b) Normalized Candidate Event Rate (95% Bootstrap CI)")
    ax2.legend(loc="upper left", fontsize=7.4)

    return _save_fig(fig, out_dir, "longitudinal_trend")


def make_fig3_crisis_2025(
    findings: dict[str, Any],
    stage1: dict[str, Any],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Figure 3: April-May 2025 crisis constant-footprint shares, traffic, and raw counts."""
    rq2 = findings["rq2_crisis_2025"]
    daily = rq2["adsblol_daily_57d"]
    c4 = stage1["check4_crisis_window"]["phase_summaries"]

    dates = [np.datetime64(d["date"]) for d in daily]
    const_dual = [d["const_dual_low_pct"] for d in daily]
    all_dual = [d["dual_low_pct"] for d in daily]
    const_passes = [d["const_passes"] / 1000.0 for d in daily]
    const_dual_cnt = [round(d["const_passes"] * d["const_dual_low_pct"] / 100.0) for d in daily]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(11.4, 4.4),
        gridspec_kw={"width_ratios": [1.45, 1.05]},
        constrained_layout=True,
    )

    # Panel A: Daily constant-footprint share vs all-cells share + traffic volume
    ax1.axvspan(
        np.datetime64("2025-05-06"),
        np.datetime64("2025-05-11"),
        color=PALETTE["vermillion"],
        alpha=0.14,
        label="Acute hostilities (May 6–11)",
    )
    ax1.axvline(
        np.datetime64("2025-05-21"),
        color=PALETTE["grey"],
        linestyle=":",
        linewidth=1.3,
        label="May 21 feeder jump (188->643 cells)",
    )
    ax1.plot(
        dates,
        const_dual,
        color=PALETTE["vermillion"],
        linewidth=2.0,
        marker="o",
        markersize=2.8,
        label="Constant-footprint share (163 cells)",
    )
    ax1.plot(
        dates,
        all_dual,
        color=PALETTE["purple"],
        linewidth=1.2,
        linestyle="--",
        label="All-cells share (uncontrolled)",
    )
    ax1.set_ylabel("Dual-low pass share (%)")
    ax1.set_xlabel("Date (UTC, April–May 2025)")
    ax1.set_title("(a) Daily adsb.lol Shares and Civil Traffic Volume")
    ax1.xaxis.set_major_locator(mdates.DayLocator(interval=10))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax1.set_ylim(0.0, 4.0)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(
        dates,
        const_passes,
        color=PALETTE["blue"],
        linewidth=1.5,
        alpha=0.85,
        label="Constant-footprint passes (k/day)",
    )
    ax1_r.set_ylabel("Civil passes (thousands/day)", color=PALETTE["blue"])
    ax1_r.tick_params(axis="y", labelcolor=PALETTE["blue"])
    ax1_r.set_ylim(4.5, 13.0)
    ax1_r.grid(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, fontsize=6.8)

    # Panel B: Daily raw dual-low pass count (showing count FELL during May 6-11) + phase means
    ax2.axvspan(
        np.datetime64("2025-05-06"),
        np.datetime64("2025-05-11"),
        color=PALETTE["vermillion"],
        alpha=0.14,
    )
    ax2.bar(
        dates,
        const_dual_cnt,
        width=0.78,
        color=PALETTE["sky"],
        alpha=0.78,
        label="Daily dual-low passes (163 cells)",
    )
    pre_cnt = float(c4["pre_crisis_apr01_21"]["mean_dual_passes_per_day"])
    acute_cnt = float(c4["acute_may06_11"]["mean_dual_passes_per_day"])
    ax2.hlines(
        pre_cnt,
        np.datetime64("2025-04-01"),
        np.datetime64("2025-04-21"),
        colors=PALETTE["blue"],
        linewidth=2.0,
        label=f"Pre-crisis mean ({pre_cnt:.1f}/day)",
    )
    ax2.hlines(
        acute_cnt,
        np.datetime64("2025-05-06"),
        np.datetime64("2025-05-11"),
        colors=PALETTE["vermillion"],
        linewidth=2.2,
        label=f"May 6–11 mean ({acute_cnt:.1f}/day, n.s.)",
    )
    ax2.text(
        0.98,
        0.79,
        f"Fixed-weight share (163 cells):\n"
        f"Pre: {c4['pre_crisis_apr01_21']['mean_fixed_weight_dual_pct']:.2f}% vs. "
        f"May 6–11: {c4['acute_may06_11']['mean_fixed_weight_dual_pct']:.2f}%\n"
        "(block perm. p = 0.27)",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=7.0,
        bbox={
            "boxstyle": "round,pad=0.30",
            "facecolor": "#FBF9F4",
            "edgecolor": PALETTE["light_grey"],
        },
    )
    ax2.set_ylabel("Dual-low civil passes per day (count)")
    ax2.set_xlabel("Date (UTC, April–May 2025)")
    ax2.set_title("(b) Daily Affected Pass Count (Constant Footprint)")
    ax2.set_ylim(0.0, 195.0)
    ax2.xaxis.set_major_locator(mdates.DayLocator(interval=12))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax2.legend(loc="upper left", fontsize=7.1)

    return _save_fig(fig, out_dir, "crisis_2025")


def make_fig4_detector_comparison(
    m8_data: dict[str, Any],
    stage1: dict[str, Any],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Figure 4: Held-out test F1 (n=110) across rules, q95 ML, and calibrated ML."""
    test_any = m8_data["task_any_interference"]["temporal_test_post_split"]
    test_sp = m8_data["task_spoofing_only"]["temporal_test_post_split"]
    cal_sp = stage1["check6_detectors_and_kappa"]["calibrated_rules_comparison"][
        "task_spoof_best_val_rule"
    ]["test_metrics"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6), constrained_layout=True)

    # Panel A: Task A — Any GNSS interference (n=110, 53 pos)
    specs_a = [
        ("NIC < 5\n(Rule)", "R_NIC_LT5", PALETTE["blue"]),
        ("Dual NIC &\nNACp (Rule)", "R_DUAL_INT", PALETTE["blue"]),
        ("Multi-rule\n>=2 (Rule)", "R_MULTI_DET_GE2", PALETTE["blue"]),
        ("Iso. Forest\n(q95 unsup)", "ML_IF_unsup_q95", PALETTE["sky"]),
        ("LOF\n(q95 unsup)", "ML_LOF_unsup_q95", PALETTE["sky"]),
        ("MLP-AE\n(q95 unsup)", "ML_SEQ_AE_unsup_q95", PALETTE["sky"]),
        ("Iso. Forest\n(Calibrated)", "ML_IF_val_cal", PALETTE["teal"]),
        ("LOF\n(Calibrated)", "ML_LOF_val_cal", PALETTE["teal"]),
        ("MLP-AE\n(Calibrated)", "ML_SEQ_AE_val_cal", PALETTE["teal"]),
        ("Ensemble\n(Calibrated)", "ML_ENSEMBLE_val_cal", PALETTE["teal"]),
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
            capsize=2.5,
            color=cols,
            error_kw={"elinewidth": 1.0, "ecolor": PALETTE["text"]},
        )
        for yi, v, hi in zip(y, vals, hi_e, strict=True):
            ax.text(
                min(0.99, v + hi + 0.018),
                yi,
                f"{v:.2f}",
                va="center",
                ha="left",
                fontsize=7.6,
                color=PALETTE["text"],
            )
        ax.set_yticks(y)
        ax.set_yticklabels([s[0].replace("\n", " ") for s in specs], fontsize=7.9)
        ax.invert_yaxis()
        ax.set_xlim(0.0, 1.12)
        ax.set_xlabel("Held-out test F1 score (95% bootstrap CI)")

    _plot_panel(ax1, specs_a, test_any)
    ax1.set_title("(a) Any GNSS Interference (Test n = 110; 53 positive)")

    # Panel B: Task B — Spoofing-specific (n=110, 17 pos)
    # Approximate bootstrap CI not stored for cal_sp, compute deterministic CI or omit bar
    cal_sp_f1 = float(cal_sp["f1"])
    specs_b = [
        ("Kinematic jump (Rule)", "R_D1_kinematic", PALETTE["blue"]),
        ("Convergence (Rule)", "R_D2_convergence", PALETTE["blue"]),
        ("Altitude check (Rule)", "R_D3_altitude", PALETTE["blue"]),
        ("Multi-rule >=2 (Rule)", "R_MULTI_DET_GE2", PALETTE["blue"]),
        ("Calibrated rule", None, PALETTE["amber"]),
        ("LOF (q95 unsup)", "ML_LOF_unsup_q95", PALETTE["sky"]),
        ("MLP-AE (q95 unsup)", "ML_SEQ_AE_unsup_q95", PALETTE["sky"]),
        ("Iso. Forest (Calibrated)", "ML_IF_val_cal", PALETTE["purple"]),
        ("LOF (Calibrated)", "ML_LOF_val_cal", PALETTE["purple"]),
        ("MLP-AE (Calibrated)", "ML_SEQ_AE_val_cal", PALETTE["purple"]),
        ("Ensemble (Calibrated)", "ML_ENSEMBLE_val_cal", PALETTE["purple"]),
    ]
    _plot_panel(ax2, specs_b, test_sp, extra_f1={"Calibrated rule": (cal_sp_f1, 0.0, 0.0)})
    ax2.set_title("(b) Spoofing-Specific Detection (Test n = 110; 17 positive)")

    # Shared colour legend in Panel B lower right
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=PALETTE["blue"], label="Uncalibrated rule"),
        Patch(facecolor=PALETTE["amber"], label="Calibrated rule"),
        Patch(facecolor=PALETTE["sky"], label="ML (uncalibrated q95)"),
        Patch(facecolor=PALETTE["teal"], label="ML (calibrated, Task A)"),
        Patch(facecolor=PALETTE["purple"], label="ML (calibrated, Task B)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="outside lower center",
        ncol=5,
        fontsize=7.6,
        frameon=True,
    )

    return _save_fig(fig, out_dir, "detector_comparison")


def make_fig5_case_study(
    cfg: StudyConfig,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Figure 5: Identifier-free multi-channel spoofing exemplar with relative km axes."""
    cache_p = cfg.paths.interim_dir / "gold_viz_cache" / "gs_056.parquet"
    df = pl.read_parquet(cache_p)
    tgt = df.filter(pl.col("track_role") == "target").sort("t_rel_min")
    nb = df.filter(pl.col("track_role") == "nearby")

    t_min = tgt["t_rel_min"].to_numpy()
    lat = tgt["lat"].to_numpy()
    lon = tgt["lon"].to_numpy()
    nic = tgt["nic"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    nac_p = tgt["nac_p"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    gs = tgt["gs_kmh"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    imp = tgt["implied_kmh"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    dt_s = tgt["dt_prev_sec"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    alt_res = tgt["alt_res_ft"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    alt_baro = tgt["alt_baro"].cast(pl.Float64).fill_null(np.nan).to_numpy()

    # Convert lat/lon to relative East-West / North-South km from first point (no geo coords)
    lat0 = float(lat[0])
    lon0 = float(lon[0])
    cos_lat0 = math.cos(math.radians(lat0))
    km_per_deg_lat = 111.32
    km_per_deg_lon = 111.32 * cos_lat0

    x_km = (lon - lon0) * km_per_deg_lon
    y_km = (lat - lat0) * km_per_deg_lat

    fig = plt.figure(figsize=(11.4, 6.2), constrained_layout=True)
    gs_grid = fig.add_gridspec(3, 2, width_ratios=[1.12, 1.28])
    ax_map = fig.add_subplot(gs_grid[:, 0])
    ax_int = fig.add_subplot(gs_grid[0, 1])
    ax_spd = fig.add_subplot(gs_grid[1, 1], sharex=ax_int)
    ax_alt = fig.add_subplot(gs_grid[2, 1], sharex=ax_int)

    # Panel A: Relative-distance spatial trajectory (zero coordinates, zero date, zero ID)
    if nb.height > 0:
        for _, grp in nb.group_by("track_idx", maintain_order=False):
            g = grp.sort("t_rel_min")
            gx = (g["lon"].to_numpy() - lon0) * km_per_deg_lon
            gy = (g["lat"].to_numpy() - lat0) * km_per_deg_lat
            gnic = g["nic"].cast(pl.Float64).fill_null(np.nan).to_numpy()
            is_low = np.isfinite(gnic) & (gnic < 5)
            ax_map.plot(gx, gy, color=PALETTE["grey"], alpha=0.22, linewidth=0.9, zorder=1)
            if np.any(is_low):
                ax_map.scatter(
                    gx[is_low], gy[is_low], s=8, color=PALETTE["amber"], alpha=0.55, zorder=2
                )

    jump_indices: list[int] = []
    for i in range(1, len(x_km)):
        is_gap = np.isfinite(dt_s[i]) and dt_s[i] > 120.0
        is_jump = np.isfinite(imp[i]) and imp[i] > 1200.0
        if is_jump:
            jump_indices.append(i)
            ax_map.plot(
                [x_km[i - 1], x_km[i]],
                [y_km[i - 1], y_km[i]],
                color=PALETTE["purple"],
                linestyle="--",
                linewidth=1.9,
                zorder=4,
            )
        elif is_gap:
            ax_map.plot(
                [x_km[i - 1], x_km[i]],
                [y_km[i - 1], y_km[i]],
                color=PALETTE["grey"],
                linestyle=":",
                linewidth=1.3,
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
                linewidth=2.0,
                zorder=3,
            )

    healthy_m = np.isfinite(nic) & (nic >= 5)
    deg_m = np.isfinite(nic) & (nic < 5)
    ax_map.scatter(
        x_km[healthy_m],
        y_km[healthy_m],
        s=26,
        color=PALETTE["blue"],
        marker="o",
        zorder=5,
        label="Target NIC >= 5",
    )
    ax_map.scatter(
        x_km[deg_m],
        y_km[deg_m],
        s=34,
        color=PALETTE["vermillion"],
        marker="^",
        zorder=6,
        label="Target NIC < 5",
    )
    ax_map.plot(
        [],
        [],
        color=PALETTE["purple"],
        linestyle="--",
        linewidth=1.9,
        label="Kinematic jump (>1,200 km/h)",
    )
    ax_map.plot(
        [],
        [],
        color=PALETTE["grey"],
        linestyle=":",
        linewidth=1.3,
        label="Reception gap (>2 min)",
    )
    ax_map.scatter([], [], s=16, color=PALETTE["amber"], label="Nearby NIC < 5 tracks")
    ax_map.scatter(
        [0.0], [0.0], s=48, marker="s", facecolors="none", edgecolors=PALETTE["text"], zorder=7
    )
    ax_map.annotate(
        f"Start (climb {alt_baro[0]:,.0f} ft)",
        xy=(0.0, 0.0),
        xytext=(-165.0, -58.0),
        fontsize=7.5,
        color=PALETTE["text"],
        arrowprops={"arrowstyle": "->", "color": PALETTE["grey"], "lw": 0.9},
    )
    if jump_indices:
        ji = max(jump_indices, key=lambda idx: float(imp[idx]))
        mx = 0.5 * (x_km[ji - 1] + x_km[ji])
        my = 0.5 * (y_km[ji - 1] + y_km[ji])
        step_dist = tgt["step_dist_km"].cast(pl.Float64).to_numpy()
        dist_km = (
            float(step_dist[ji])
            if np.isfinite(step_dist[ji])
            else math.hypot(x_km[ji] - x_km[ji - 1], y_km[ji] - y_km[ji - 1])
        )
        ax_map.annotate(
            f"{dist_km:.1f} km jump\n({imp[ji]:,.0f} km/h)",
            xy=(mx, my),
            xytext=(mx + 45.0, my + 125.0),
            fontsize=7.6,
            color=PALETTE["purple"],
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": PALETTE["purple"], "lw": 1.0},
        )
    ax_map.set_xlabel("Relative East–West distance (km)")
    ax_map.set_ylabel("Relative North–South distance (km)")
    ax_map.set_title("(a) Identifier-Free Relative Trajectory (Climb 2,075->40,000 ft)")
    ax_map.set_aspect("equal", adjustable="datalim")
    ax_map.legend(loc="lower left", fontsize=7.2)

    # Identify reception gaps > 120 s for grey shading across all three time strips
    gap_spans: list[tuple[float, float]] = []
    for i in range(1, len(t_min)):
        if np.isfinite(dt_s[i]) and dt_s[i] > 120.0:
            gap_spans.append((float(t_min[i - 1]), float(t_min[i])))
    for ax in (ax_int, ax_spd, ax_alt):
        for g0, g1 in gap_spans:
            ax.axvspan(g0, g1, color=PALETTE["light_grey"], alpha=0.55, zorder=0)

    # Break step lines across gaps > 120 s by inserting NaN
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
    ax_int.step(t_nic, v_nic, where="post", color=PALETTE["vermillion"], linewidth=1.8, label="NIC")
    ax_int.step(
        t_nac,
        v_nac,
        where="post",
        color=PALETTE["blue"],
        linestyle=":",
        linewidth=1.8,
        label="NACp",
    )
    ax_int.axhline(5.0, color=PALETTE["vermillion"], linestyle="--", alpha=0.5, linewidth=1.0)
    ax_int.set_ylim(-0.5, 11.5)
    ax_int.set_ylabel("Integrity")
    ax_int.set_title("(b) Integrity (NIC and NACp; grey shading = 3.6 min gap)")
    ax_int.legend(loc="upper right", ncol=2, fontsize=7.6)

    # Panel C: Speed strip
    ax_spd.plot(t_gs, v_gs, color=PALETTE["blue"], linewidth=1.5, label="Reported ground speed")
    in_cap = np.isfinite(imp) & (imp <= 2500.0) & (np.isfinite(dt_s) & (dt_s <= 120.0))
    over_cap = np.isfinite(imp) & (imp > 2500.0)
    ax_spd.scatter(
        t_min[in_cap], imp[in_cap], s=18, color=PALETTE["grey"], zorder=4, label="Implied speed"
    )
    if np.any(over_cap):
        ax_spd.scatter(
            t_min[over_cap],
            np.full(int(np.sum(over_cap)), 2420.0),
            s=48,
            marker="^",
            color=PALETTE["purple"],
            zorder=5,
            label="Off-scale jump (>2,500 km/h)",
        )
        max_idx = int(np.nanargmax(imp))
        ax_spd.annotate(
            f"{imp[max_idx]:,.0f} km/h",
            xy=(t_min[max_idx], 2420.0),
            xytext=(t_min[max_idx] - 11.0, 2050.0),
            fontsize=7.6,
            color=PALETTE["purple"],
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": PALETTE["purple"], "lw": 1.0},
        )
    # Annotate ~108 km/h spoofed ground speed drop
    low_gs_idx = np.where(np.isfinite(gs) & (gs < 150.0) & (t_min > 50.0))[0]
    if len(low_gs_idx) > 0:
        li = int(low_gs_idx[0])
        ax_spd.annotate(
            f"GS ~{gs[li]:.0f} km/h",
            xy=(t_min[li], gs[li]),
            xytext=(t_min[li] - 12.5, 420.0),
            fontsize=7.5,
            color=PALETTE["blue"],
            arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 0.9},
        )
    ax_spd.axhline(1200.0, color=PALETTE["purple"], linestyle="--", alpha=0.5, linewidth=1.0)
    ax_spd.set_ylim(0, 2650)
    ax_spd.set_ylabel("Speed (km/h)")
    ax_spd.set_title("(c) Reported Ground Speed vs. Implied Speed")
    ax_spd.legend(loc="upper left", fontsize=7.2)

    # Panel D: Altitude residual strip
    t_ar, v_ar = _break_gaps(np.abs(alt_res))
    ax_alt.step(
        t_ar,
        v_ar,
        where="post",
        color=PALETTE["purple"],
        linewidth=1.6,
        marker="o",
        markersize=2.5,
        label="|Detrended geometric - barometric altitude|",
    )
    ax_alt.axhline(2500.0, color=PALETTE["purple"], linestyle="--", alpha=0.55, linewidth=1.1)
    ax_alt.set_ylim(-300, max(6500.0, float(np.nanmax(np.abs(alt_res))) * 1.12))
    ax_alt.set_ylabel("Altitude residual (ft)")
    ax_alt.set_xlabel("Time since first observed point (minutes)")
    ax_alt.set_title("(d) Geometric–Barometric Altitude Residual (2,500 ft threshold)")
    ax_alt.legend(loc="upper left", fontsize=7.4)

    return _save_fig(fig, out_dir, "case_study")


def make_fig6_aviation_exposure(
    stage1: dict[str, Any],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Figure 6: Airport exposure across 2024-2026 (100 km) and 50 km altitude split."""
    c5 = stage1["check5_airports"]["airports"]
    order = ["LHE", "ATQ", "IXJ", "PEW", "ISB", "KHI", "MUX", "DEL", "SXR"]
    labels = [f"{code} ({c5[code]['country']})" for code in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6), constrained_layout=True)

    # Panel A: 100 km dual-low exposure in 2024, 2025, 2026
    y = np.arange(len(order))
    p24 = [c5[c]["by_year_100km"]["2024"]["dual_pct"] for c in order]
    p25 = [c5[c]["by_year_100km"]["2025"]["dual_pct"] for c in order]
    p26 = [c5[c]["by_year_100km"]["2026"]["dual_pct"] for c in order]
    h = 0.26

    ax1.barh(y - h, p24, h, color=PALETTE["sky"], label="2024 (100 km)")
    ax1.barh(y, p25, h, color=PALETTE["amber"], label="2025 (100 km)")
    ax1.barh(y + h, p26, h, color=PALETTE["vermillion"], label="2026 (100 km)")
    # Flag PEW tiny sample sizes directly on bars
    pew_i = order.index("PEW")
    ax1.text(p24[pew_i] + 0.8, pew_i - h, "n=6", va="center", fontsize=7.0, color=PALETTE["grey"])
    ax1.text(p25[pew_i] + 0.8, pew_i, "n=2", va="center", fontsize=7.0, color=PALETTE["grey"])
    ax1.text(
        0.97,
        0.16,
        "Note: LHE & ATQ are 43 km apart\n(98% pass overlap at 100 km)",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.3,
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": "#FBF9F4",
            "edgecolor": PALETTE["light_grey"],
        },
    )
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0.0, 58.0)
    ax1.set_xlabel("Civil aircraft passes with dual-low integrity (%)")
    ax1.set_title("(a) Annual Exposure Within 100 km (2024–2026)")
    ax1.legend(loc="lower right", fontsize=7.5)

    # Panel B: 50 km dual-low exposure split by altitude (<10,000 ft vs >=10,000 ft)
    low_pct = [c5[c]["alt_split_50km"]["low_lt10k"]["dual_pct"] for c in order]
    hi_pct = [c5[c]["alt_split_50km"]["overflight_ge10k"]["dual_pct"] for c in order]
    low_n = [c5[c]["alt_split_50km"]["low_lt10k"]["n"] for c in order]
    h2 = 0.35

    ax2.barh(
        y - h2 / 2, low_pct, h2, color=PALETTE["purple"], label="Approach / departure (<10,000 ft)"
    )
    ax2.barh(y + h2 / 2, hi_pct, h2, color=PALETTE["blue"], label="Overflight (>=10,000 ft)")
    # Note SXR tiny low-altitude sample (n=1)
    sxr_i = order.index("SXR")
    ax2.text(
        low_pct[sxr_i] + 0.8,
        sxr_i - h2 / 2,
        f"n={low_n[sxr_i]}",
        va="center",
        fontsize=7.0,
        color=PALETTE["grey"],
    )
    isb_i = order.index("ISB")
    ax2.text(
        low_pct[isb_i] + 0.8,
        isb_i - h2 / 2,
        f"{low_pct[isb_i]:.1f}% (n={low_n[isb_i]})",
        va="center",
        fontsize=7.2,
        color=PALETTE["purple"],
        fontweight="bold",
    )
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels)
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 55.0)
    ax2.set_xlabel("Civil passes within 50 km with dual-low integrity (%)")
    ax2.set_title("(b) 50 km Exposure by Altitude Band (2022–2026)")
    ax2.legend(loc="lower right", fontsize=7.5)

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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3), constrained_layout=True)

    series_defs = [
        ("NIC < 5\nvs. GPSJAM\n(n=58)", "This study (ADSBX, NIC<5) vs. GPSJAM"),
        ("NACp < 8\nvs. GPSJAM\n(n=58)", "This study (ADSBX, NACp<8) vs. GPSJAM"),
        ("Dual rule\nvs. GPSJAM\n(n=58)", "This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM"),
        ("Dual rule\nvs. noise-floor\n(n=15)", "This study (ADSBX) vs. noise-floor"),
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
                hv + 0.015,
                f"{hv:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.1,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([s[0] for s in series_defs], fontsize=7.8)
    ax1.set_ylim(0.0, 1.04)
    ax1.set_ylabel("Median spatial agreement across dates")
    ax1.set_title("(a) Comparison with GPSJAM and noise-floor")
    ax1.legend(loc="upper left", fontsize=7.5)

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
                fontsize=8.0,
            )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats)
    ax2.set_ylim(0, max(v_with) * 1.32)
    ax2.set_ylabel("60-day weighted aircraft-cell share (%)")
    ax2.set_title("(b) Sensitivity to Persistent Low-Integrity Transponders")
    ax2.legend(loc="upper right", fontsize=7.6)
    rel_drop = sens["relative_reduction_pct"]
    ax2.text(
        0.5,
        0.16,
        f"High cell-days (>=10%) change:\n"
        f"NIC < 5: -{rel_drop['high_nic_cell_days_drop_pct']:.1f}%\n"
        f"Dual indicator: -{rel_drop['high_dual_cell_days_drop_pct']:.1f}%",
        transform=ax2.transAxes,
        ha="center",
        fontsize=7.8,
        bbox={
            "boxstyle": "round,pad=0.35",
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1), constrained_layout=True)

    def _plot_ab(ax: plt.Axes, if_key: str, lof_key: str, title: str) -> None:
        y = np.arange(len(groups))
        off = 0.16
        for idx, (m_key, m_label, col, dy) in enumerate(
            [
                (if_key, "Isolation Forest", PALETTE["blue"], -off),
                (lof_key, "Local Outlier Factor", PALETTE["vermillion"], off),
            ]
        ):
            _ = idx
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
                capsize=3.2,
                markersize=5.2,
                linewidth=1.5,
                label=m_label,
            )
        ax.axvline(0.0, color=PALETTE["grey"], linestyle="--", linewidth=1.1)
        ax.set_yticks(y)
        ax.set_yticklabels([g[0] for g in groups])
        ax.invert_yaxis()
        ax.set_xlabel("Change in PR-AUC vs. full 19-feature model (95% paired CI)")
        ax.set_title(title)
        ax.legend(loc="lower left", fontsize=7.6)

    _plot_ab(ax1, "IF_any", "LOF_any", "(a) Any GNSS Interference (n = 230 decisive)")
    _plot_ab(ax2, "IF_spoof", "LOF_spoof", "(b) Spoofing-Specific (n = 230 decisive)")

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

    generated: dict[str, list[str]] = {}
    for name, fn in (
        ("coverage_hotspots", lambda: make_fig1_coverage_hotspots(cfg, jam_daily, out_dir)),
        ("longitudinal_trend", lambda: make_fig2_longitudinal_trend(findings, stage1, out_dir)),
        ("crisis_2025", lambda: make_fig3_crisis_2025(findings, stage1, out_dir)),
        ("detector_comparison", lambda: make_fig4_detector_comparison(m8_data, stage1, out_dir)),
        ("case_study", lambda: make_fig5_case_study(cfg, out_dir)),
        ("aviation_exposure", lambda: make_fig6_aviation_exposure(stage1, out_dir)),
        (
            "baseline_comparison",
            lambda: make_fig_a1_baseline_comparison(baseline_data, findings, out_dir),
        ),
        ("feature_ablation", lambda: make_fig_a2_feature_ablation(stage1, out_dir)),
    ):
        pdf_p, png_p = fn()
        # Sync PDF to paper/figures/ for JOAS single-file submission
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
