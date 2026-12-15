"""Unit tests for this study configuration loading and hashing."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from gnss_adsb.config import BBoxConfig, config_hash, load_config


def test_load_default_config_matches_m0_defaults() -> None:
    """Default config.yaml loads cleanly with all M0 baseline parameters."""
    cfg = load_config()

    assert cfg.project.name == "gnss-interference-adsb"
    assert cfg.bbox.lat_min == 23.0
    assert cfg.bbox.lat_max == 37.5
    assert cfg.bbox.lon_min == 60.0
    assert cfg.bbox.lon_max == 80.0
    assert cfg.spatial.h3_resolution == 5
    assert 4 in cfg.spatial.h3_sensitivity_resolutions
    assert cfg.jamming.nic_threshold == 5
    assert cfg.jamming.min_aircraft_per_cell == 10
    assert cfg.windows.crisis.start == date(2025, 4, 15)
    assert cfg.windows.crisis.end == date(2025, 6, 15)
    assert cfg.windows.baseline_2024.start == date(2024, 4, 15)
    assert cfg.windows.baseline_2024.end == date(2024, 6, 15)
    assert cfg.privacy.exclude_military is True
    assert cfg.privacy.aggregate_only_release is True


def test_config_hash_is_deterministic() -> None:
    """Identical configs yield the same 12-character hex digest."""
    cfg_a = load_config()
    cfg_b = load_config()

    digest_a = config_hash(cfg_a)
    digest_b = config_hash(cfg_b)

    assert digest_a == digest_b
    assert len(digest_a) == 12
    int(digest_a, 16)


def test_bbox_rejects_inverted_bounds() -> None:
    """Bounding box validator rejects lat_min >= lat_max or lon_min >= lon_max."""
    with pytest.raises(ValidationError):
        BBoxConfig(lat_min=40.0, lat_max=20.0, lon_min=60.0, lon_max=80.0)


def test_load_missing_config_raises(tmp_path: Path) -> None:
    """Loading a nonexistent config path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")
