"""Tests verifying publication figures and interactive HTML map."""

from __future__ import annotations

from pathlib import Path

from gnss_adsb.viz.figures import JOAS_FIGURE_STEMS


def test_publication_figures_and_interactive_map_exist_and_nonempty() -> None:
    """All 8 JOAS vector PDFs, 8 PNGs, paper/figures PDFs, and interactive HTML map exist."""
    fig_dir = Path("figures")
    paper_fig_dir = Path("paper/figures")
    for stem in JOAS_FIGURE_STEMS:
        pdf_p = fig_dir / f"{stem}.pdf"
        png_p = fig_dir / f"{stem}.png"
        paper_pdf_p = paper_fig_dir / f"{stem}.pdf"
        assert pdf_p.exists() and pdf_p.stat().st_size > 5_000, f"Missing/tiny {pdf_p}"
        assert png_p.exists() and png_p.stat().st_size > 10_000, f"Missing/tiny {png_p}"
        assert paper_pdf_p.exists() and paper_pdf_p.stat().st_size > 5_000, (
            f"Missing/tiny {paper_pdf_p}"
        )

    html_p = fig_dir / "interference_map.html"
    assert html_p.exists() and html_p.stat().st_size > 20_000
    text = html_p.read_text(encoding="utf-8")
    for forbidden in ("aircraft_key", "icao_hex", "callsign", "registration"):
        assert forbidden not in text, f"Forbidden identifier token '{forbidden}' in HTML map!"
