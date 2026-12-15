"""Centralized Okabe-Ito colour theme tokens, Plotly templates, CSS variables, and WCAG checker.

ALL colours for the this study labelling app live in this single module.
Zero pure white (#FFFFFF) and zero pure black (#000000) appear anywhere.
Two themes are provided:
- ``dusk`` (default): soft dark slate with low glare for long sessions.
- ``paper``: warm off-white for daytime use and exported casebook images.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

DEFAULT_THEME = "dusk"
VALID_THEMES: tuple[str, ...] = ("dusk", "paper")


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Convert ``#RRGGBB`` to ``rgba(r, g, b, alpha)``."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha:.2f})"


THEMES: dict[str, dict[str, str]] = {
    "dusk": {
        # Surface and text tokens
        "bg": "#1B1F27",
        "surface": "#232833",
        "surface_2": "#2B3140",
        "border": "#3A4152",
        "text_primary": "#E6E8EC",
        "text_secondary": "#A9B0BC",
        "grid": "#323948",
        "axis": "#4A5263",
        # Semantic data colours (Okabe-Ito based)
        "target_healthy": "#56B4E9",
        "target_degraded": "#F0794A",
        "nic_line": "#F0794A",
        "nacp_line": "#56B4E9",
        "motion_alt_anomaly": "#E08CC0",
        "nearby_low_nic": "#E6A817",
        "nearby_normal_hex": "#6B7385",
        "nearby_normal_rgba": _hex_to_rgba("#6B7385", 0.35),
        "mlat": "#2EC4A0",
        "gap_fill": "#2E3442",
        "gap_fill_rgba": _hex_to_rgba("#2E3442", 0.72),
        "reception_fresh": "#A9B0BC",
        "reception_heard_no_pos": "#6B7385",
        "event_bar": "#8A7A4A",
        "cursor_hex": "#F0E442",
        "cursor": _hex_to_rgba("#F0E442", 0.80),
        "threshold_integrity": _hex_to_rgba("#F0794A", 0.50),
        "threshold_motion": _hex_to_rgba("#E08CC0", 0.50),
        # Label button left-border accents
        "label_jamming": "#F0794A",
        "label_spoofing": "#E08CC0",
        "label_coverage": "#6B7385",
        "label_data_error": "#7A869A",
        "label_uncertain": "#3A4152",
        "label_normal": "#56B4E9",
        # Map basemap & Plotly template name
        "basemap": "carto-darkmatter",
        "plotly_template": "gnss_adsb_dusk",
    },
    "paper": {
        # Surface and text tokens
        "bg": "#F4F1EA",
        "surface": "#FBF9F4",
        "surface_2": "#EFEBE2",
        "border": "#DDD7CB",
        "text_primary": "#2B2A28",
        "text_secondary": "#6B675F",
        "grid": "#E6E1D6",
        "axis": "#C9C2B4",
        # Semantic data colours (Okabe-Ito based)
        "target_healthy": "#0072B2",
        "target_degraded": "#D55E00",
        "nic_line": "#D55E00",
        "nacp_line": "#0072B2",
        "motion_alt_anomaly": "#CC79A7",
        "nearby_low_nic": "#B87D00",
        "nearby_normal_hex": "#9A958B",
        "nearby_normal_rgba": _hex_to_rgba("#9A958B", 0.40),
        "mlat": "#009E73",
        "gap_fill": "#E9E4D8",
        "gap_fill_rgba": _hex_to_rgba("#E9E4D8", 0.78),
        "reception_fresh": "#6B675F",
        "reception_heard_no_pos": "#B5AFA2",
        "event_bar": "#E3D5A8",
        "cursor_hex": "#3D3B37",
        "cursor": "#3D3B37",
        "threshold_integrity": _hex_to_rgba("#D55E00", 0.50),
        "threshold_motion": _hex_to_rgba("#CC79A7", 0.50),
        # Label button left-border accents
        "label_jamming": "#D55E00",
        "label_spoofing": "#CC79A7",
        "label_coverage": "#9A958B",
        "label_data_error": "#6B7A90",
        "label_uncertain": "#DDD7CB",
        "label_normal": "#0072B2",
        # Map basemap & Plotly template name
        "basemap": "carto-positron",
        "plotly_template": "gnss_adsb_paper",
    },
}

EVIDENCE_LEGEND_TEXT = (
    "Colour = evidence type: "
    "blue = healthy · vermillion = integrity · purple = motion/altitude · "
    "amber = other aircraft · teal = MLAT · grey = missing data"
)


def normalize_theme_name(name: str | None) -> str:
    """Normalize a theme name to ``'dusk'`` or ``'paper'`` (defaulting to ``'dusk'``)."""
    val = (name or DEFAULT_THEME).strip().lower()
    return val if val in THEMES else DEFAULT_THEME


def get_theme(name: str | None = None) -> dict[str, str]:
    """Return the token dictionary for the requested theme (``'dusk'`` or ``'paper'``)."""
    return THEMES[normalize_theme_name(name)]


def register_plotly_templates() -> None:
    """Register ``gnss_adsb_dusk`` and ``gnss_adsb_paper`` in ``plotly.io.templates``."""
    for theme_name, tok in THEMES.items():
        tpl = go.layout.Template(
            layout={
                "paper_bgcolor": tok["surface"],
                "plot_bgcolor": tok["surface"],
                "font": {
                    "family": 'system-ui, -apple-system, "Segoe UI", sans-serif',
                    "size": 12,
                    "color": tok["text_primary"],
                },
                "xaxis": {
                    "gridcolor": tok["grid"],
                    "linecolor": tok["axis"],
                    "zerolinecolor": tok["axis"],
                    "tickfont": {"size": 12, "color": tok["text_secondary"]},
                    "title": {"font": {"size": 12, "color": tok["text_secondary"]}},
                },
                "yaxis": {
                    "gridcolor": tok["grid"],
                    "linecolor": tok["axis"],
                    "zerolinecolor": tok["axis"],
                    "tickfont": {"size": 12, "color": tok["text_secondary"]},
                    "title": {"font": {"size": 12, "color": tok["text_secondary"]}},
                },
                "legend": {
                    "bgcolor": tok["surface"],
                    "bordercolor": tok["border"],
                    "font": {"size": 12, "color": tok["text_primary"]},
                },
                "hoverlabel": {
                    "bgcolor": tok["surface_2"],
                    "bordercolor": tok["border"],
                    "font": {"size": 12, "color": tok["text_primary"]},
                },
                "colorway": [
                    tok["target_healthy"],
                    tok["target_degraded"],
                    tok["motion_alt_anomaly"],
                    tok["nearby_low_nic"],
                    tok["mlat"],
                ],
            }
        )
        pio.templates[f"gnss_adsb_{theme_name}"] = tpl


def _css_vars_block(selector: str, tok: dict[str, str]) -> str:
    """Generate CSS custom properties for one theme."""
    mapping = {
        "--bg": tok["bg"],
        "--surface": tok["surface"],
        "--surface-2": tok["surface_2"],
        "--border": tok["border"],
        "--text-primary": tok["text_primary"],
        "--text-secondary": tok["text_secondary"],
        "--grid": tok["grid"],
        "--axis": tok["axis"],
        "--accent-healthy": tok["target_healthy"],
        "--accent-integrity": tok["target_degraded"],
        "--accent-motion": tok["motion_alt_anomaly"],
        "--accent-context": tok["nearby_low_nic"],
        "--accent-mlat": tok["mlat"],
        "--accent-gap": tok["gap_fill"],
        "--lbl-real-jamming": tok["label_jamming"],
        "--lbl-real-spoofing": tok["label_spoofing"],
        "--lbl-false-alarm-coverage": tok["label_coverage"],
        "--lbl-false-alarm-data-error": tok["label_data_error"],
        "--lbl-uncertain": tok["label_uncertain"],
        "--lbl-clean-normal": tok["label_normal"],
    }
    decls = "\n".join(f"  {k}: {v};" for k, v in mapping.items())
    return f"{selector} {{\n{decls}\n}}"


def build_theme_css() -> str:
    """Generate full Dash layout CSS driven strictly by Dusk/Paper CSS variables."""
    dusk_vars = _css_vars_block(':root, [data-theme="dusk"]', THEMES["dusk"])
    paper_vars = _css_vars_block('[data-theme="paper"]', THEMES["paper"])
    rules = """
* { box-sizing: border-box; }
html, body {
  margin: 0;
  padding: 0;
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  font-size: 13px;
  font-weight: 400;
  background: var(--bg);
  color: var(--text-primary);
}
.gl-shell {
  min-height: 100vh;
  background: var(--bg);
  color: var(--text-primary);
}
.gl-topbar {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  padding: 9px 16px;
}
.gl-title { font-size: 15px; font-weight: 500; color: var(--text-primary); }
.gl-pill {
  background: var(--surface-2);
  color: var(--text-primary);
  border: 1px solid var(--border);
  padding: 2px 9px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 500;
}
.gl-theme-toggle {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 6px;
  border: 1px solid var(--border);
  background: var(--surface-2);
  color: var(--text-primary);
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
}
.gl-theme-toggle:hover { border-color: var(--accent-healthy); }
.gl-progress { font-size: 12.5px; font-weight: 400; color: var(--text-secondary); }

.gl-workspace { padding: 10px 14px 16px; }
.gl-panel {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 8px 12px;
  margin-bottom: 10px;
}
.gl-meta-strip {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  font-size: 13px;
}
.gl-meta-items { display: flex; flex-wrap: wrap; gap: 14px; color: var(--text-primary); }
.gl-meta-label { color: var(--text-secondary); font-weight: 500; margin-right: 4px; }
.gl-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
.gl-controls label, .gl-panel label {
  color: var(--text-primary);
  font-size: 12.5px;
  font-weight: 500;
  cursor: pointer;
}
.gl-unblind-badge {
  background: var(--surface-2);
  color: var(--text-primary);
  border: 1px solid var(--border);
  border-left: 4px solid var(--accent-integrity);
  border-radius: 5px;
  padding: 3px 8px;
  font-size: 12px;
  font-weight: 500;
}

.gl-split {
  display: grid;
  grid-template-columns: 1.08fr 0.92fr;
  gap: 10px;
  align-items: stretch;
  margin-bottom: 10px;
}
@media (max-width: 1080px) { .gl-split { grid-template-columns: 1fr; } }
.gl-chart-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 6px;
  display: flex;
  flex-direction: column;
}
.gl-evidence-legend {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 7px;
  padding: 6px 12px;
  margin-bottom: 10px;
  font-size: 12px;
  font-weight: 400;
  color: var(--text-secondary);
}

.gl-label-grid {
  display: grid;
  grid-template-columns: repeat(6, minmax(0, 1fr));
  gap: 8px;
  margin-bottom: 8px;
}
@media (max-width: 900px) { .gl-label-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
.lbl-btn {
  padding: 8px 10px;
  border-radius: 6px;
  border: 1px solid var(--border);
  border-left-width: 4px;
  background: var(--surface);
  color: var(--text-primary);
  font-weight: 500;
  font-size: 12.5px;
  text-align: left;
  cursor: pointer;
}
.lbl-btn:hover { background: var(--surface-2); }
.lbl-btn.lbl-real-jamming { border-left-color: var(--lbl-real-jamming); }
.lbl-btn.lbl-real-spoofing { border-left-color: var(--lbl-real-spoofing); }
.lbl-btn.lbl-false-alarm-coverage { border-left-color: var(--lbl-false-alarm-coverage); }
.lbl-btn.lbl-false-alarm-data-error { border-left-color: var(--lbl-false-alarm-data-error); }
.lbl-btn.lbl-uncertain { border-left-color: var(--lbl-uncertain); }
.lbl-btn.lbl-clean-normal { border-left-color: var(--lbl-clean-normal); }
.lbl-btn.active {
  border-width: 2px;
  border-left-width: 5px;
  border-color: var(--text-primary);
  background: var(--surface-2);
}
.lbl-btn.active.lbl-real-jamming { border-left-color: var(--lbl-real-jamming); }
.lbl-btn.active.lbl-real-spoofing { border-left-color: var(--lbl-real-spoofing); }
.lbl-btn.active.lbl-false-alarm-coverage { border-left-color: var(--lbl-false-alarm-coverage); }
.lbl-btn.active.lbl-false-alarm-data-error { border-left-color: var(--lbl-false-alarm-data-error); }
.lbl-btn.active.lbl-uncertain { border-left-color: var(--lbl-uncertain); }
.lbl-btn.active.lbl-clean-normal { border-left-color: var(--lbl-clean-normal); }

.gl-nav-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}
.nav-btn {
  padding: 7px 11px;
  border-radius: 6px;
  border: 1px solid var(--border);
  background: var(--surface-2);
  color: var(--text-primary);
  cursor: pointer;
  font-weight: 500;
  font-size: 12.5px;
}
.nav-btn:hover { border-color: var(--accent-healthy); }
.gl-note-input {
  flex: 1;
  min-width: 220px;
  padding: 7px 10px;
  border-radius: 6px;
  border: 1px solid var(--border);
  background: var(--bg);
  color: var(--text-primary);
  font-size: 13px;
}
.gl-save-status {
  font-size: 12px;
  font-weight: 500;
  color: var(--text-primary);
  min-width: 170px;
  text-align: right;
}

/* Guide tab */
.gl-guide-wrap {
  max-width: 1020px;
  margin: 14px auto;
  padding: 0 14px;
  line-height: 1.55;
  font-size: 13.5px;
  color: var(--text-primary);
}
.gl-guide-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 14px 18px;
  margin-bottom: 12px;
}
.gl-guide-card h3 {
  margin: 0 0 8px 0;
  font-size: 14px;
  font-weight: 500;
  color: var(--text-primary);
}
.gl-guide-card li, .gl-guide-card p { color: var(--text-primary); font-weight: 400; }
.gl-guide-strong { font-weight: 500; color: var(--text-primary); }

/* Dash Tabs & Dropdown theming via CSS variables */
.tab {
  background: var(--surface) !important;
  color: var(--text-secondary) !important;
  border-color: var(--border) !important;
  font-size: 13px !important;
  font-weight: 400 !important;
  padding: 9px 16px !important;
}
.tab--selected {
  background: var(--surface-2) !important;
  color: var(--text-primary) !important;
  border-top: 2px solid var(--accent-healthy) !important;
  font-weight: 500 !important;
}
.dash-dropdown, .Select-control, .Select-menu-outer {
  background-color: var(--surface-2) !important;
  color: var(--text-primary) !important;
  border-color: var(--border) !important;
}
.Select-value-label, .Select-option {
  color: var(--text-primary) !important;
  background-color: var(--surface-2) !important;
}
.Select-option.is-focused {
  background-color: var(--surface) !important;
}
"""
    return f"{dusk_vars}\n{paper_vars}\n{rules}"


def _srgb_channel_to_linear(channel_255: int) -> float:
    c = channel_255 / 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def relative_luminance(hex_color: str) -> float:
    """Compute WCAG 2.1 relative luminance for ``#RRGGBB``."""
    h = hex_color.lstrip("#")
    r = _srgb_channel_to_linear(int(h[0:2], 16))
    g = _srgb_channel_to_linear(int(h[2:4], 16))
    b = _srgb_channel_to_linear(int(h[4:6], 16))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(hex1: str, hex2: str) -> float:
    """Compute WCAG 2.1 contrast ratio between two ``#RRGGBB`` colours."""
    l1 = relative_luminance(hex1)
    l2 = relative_luminance(hex2)
    hi, lo = max(l1, l2), min(l1, l2)
    return round((hi + 0.05) / (lo + 0.05), 2)


def verify_wcag_aa(min_ratio: float = 4.5) -> dict[str, Any]:
    """Verify every text-on-surface pair in Dusk and Paper meets WCAG AA (>= 4.5:1)."""
    checks: list[dict[str, Any]] = []
    all_pass = True
    for theme_name, tok in THEMES.items():
        for text_key in ("text_primary", "text_secondary"):
            for bg_key in ("bg", "surface", "surface_2"):
                ratio = contrast_ratio(tok[text_key], tok[bg_key])
                passed = ratio >= min_ratio
                if not passed:
                    all_pass = False
                checks.append(
                    {
                        "theme": theme_name,
                        "text_token": text_key,
                        "text_hex": tok[text_key],
                        "bg_token": bg_key,
                        "bg_hex": tok[bg_key],
                        "ratio": ratio,
                        "passes_aa": passed,
                    }
                )
    return {"min_required": min_ratio, "all_pass": all_pass, "checks": checks}


# Exact Vienot, Brettel & Mollon (1999) dichromacy simulation matrices in linear RGB
_VIENOT_MATRICES: dict[str, np.ndarray] = {
    "protanopia": np.array(
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ],
        dtype=np.float64,
    ),
    "deuteranopia": np.array(
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ],
        dtype=np.float64,
    ),
}


def simulate_cvd_rgb(rgb_uint8: np.ndarray, deficiency: str) -> np.ndarray:
    """Simulate protanopia or deuteranopia (Vienot et al. 1999) on an ``(H, W, 3)`` RGB array."""
    mat = _VIENOT_MATRICES[deficiency.lower()]
    srgb = rgb_uint8.astype(np.float64) / 255.0
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    sim_lin = np.clip(lin @ mat.T, 0.0, 1.0)
    sim_srgb = np.where(
        sim_lin <= 0.0031308,
        sim_lin * 12.92,
        1.055 * np.power(sim_lin, 1.0 / 2.4) - 0.055,
    )
    return np.clip(np.round(sim_srgb * 255.0), 0, 255).astype(np.uint8)


# Register Plotly templates immediately on module import
register_plotly_templates()


def main() -> None:
    """CLI entry point for WCAG AA contrast verification."""
    parser = argparse.ArgumentParser(
        description="this study Phase 0 theme WCAG AA contrast checker"
    )
    parser.add_argument(
        "--check-contrast",
        action="store_true",
        help="Verify all Dusk and Paper text-on-surface contrast ratios against WCAG AA (4.5:1)",
    )
    parser.parse_args()
    res = verify_wcag_aa()
    print(json.dumps(res, indent=2))
    if not res["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
