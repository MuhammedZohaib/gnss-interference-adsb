"""Tests for Milestone 11 open-science release packager and privacy enforcement."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import polars as pl
import pytest

from gnss_adsb.config import load_config
from gnss_adsb.release.package import build_release_bundle


def test_build_release_bundle_creates_audited_archive(tmp_path: Path) -> None:
    """Release packager audits outputs, builds ZIP + SHA256SUMS + manifest cleanly."""
    cfg = load_config()
    manifest = build_release_bundle(cfg, release_dir=tmp_path, version="0.1.0-test")

    zip_path = tmp_path / manifest["archive_filename"]
    sha_path = tmp_path / "SHA256SUMS.txt"
    man_path = tmp_path / "RELEASE_MANIFEST.json"

    assert zip_path.exists() and zip_path.stat().st_size > 50_000
    assert sha_path.exists() and manifest["archive_sha256"] in sha_path.read_text(encoding="utf-8")
    assert man_path.exists()
    assert manifest["privacy_audit"].startswith("PASS")
    assert manifest["file_count"] >= 15

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "data/jamming_daily_h3_res5_adsblol_odbl.parquet" in names
        assert "data/jamming_daily_h3_res5_adsblol_odbl.csv" in names
        assert "data/spoofing_events_adsblol_odbl.parquet" in names
        assert "gold/labels_round1.csv" in names
        assert "metrics/m8_ml_comparison.json" in names
        assert "metrics/m9_findings.json" in names
        assert "metrics/stage1_revision_checks.json" in names
        assert "docs/DATA_CARD.md" in names
        assert "figures/interference_map.html" not in names
        # Verify zero ADS-B Exchange rows leaked into public ODbL tabular data
        for arc in names:
            if arc.startswith("data/") and arc.endswith(".csv"):
                csv_text = zf.read(arc).decode("utf-8")
                assert "adsbx_readsb_hist" not in csv_text, f"ADSBX leaked in {arc}"


def test_release_packager_rejects_identifier_leak(tmp_path: Path) -> None:
    """Release packager aborts immediately if any processed table contains an identifier."""
    bad_proc = tmp_path / "processed"
    bad_proc.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"h3_cell": ["853da103fffffff"], "icao_hex": ["760123"]}).write_parquet(
        bad_proc / "jamming_daily_h3_res5.parquet"
    )
    cfg = load_config()
    bad_cfg = cfg.model_copy(
        update={"paths": cfg.paths.model_copy(update={"processed_dir": bad_proc})}
    )
    with pytest.raises(ValueError):
        build_release_bundle(bad_cfg, release_dir=tmp_path / "out")

    # Sanity check real RELEASE_MANIFEST.json schema if generated
    real_man = Path("data/release/RELEASE_MANIFEST.json")
    if real_man.exists():
        loaded = json.loads(real_man.read_text(encoding="utf-8"))
        assert loaded["military_excluded"] is True
