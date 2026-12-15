"""Unit test verifying JOAS single-file LaTeX manuscript integrity."""

from __future__ import annotations

from pathlib import Path

from gnss_adsb.release.check_paper import audit_manuscript


def test_manuscript_audit_passes_all_joas_checks() -> None:
    """JOAS single-file manuscript passes all structural, citation, figure, and style checks."""
    report = audit_manuscript(Path("paper"), compile_pdf=False)
    assert report["status"] == "PASS"
    assert report["single_file"] is True
    assert report["title_words"] <= 12
    assert report["n_keywords"] <= 5
    assert report["figures_included"] == 8
    assert report["missing_cites"] == []
    assert report["uncited_bib"] == []
    assert report["missing_refs"] == []
    assert report["missing_figs"] == []
    assert not report["abstract_has_cite"]
    assert 150 <= report["abstract_words"] <= 200
    assert report["abstract_numbers_count"] <= 6
    assert report["banned_words_found"] == []
    assert report["fig_dot_hits"] == 0
