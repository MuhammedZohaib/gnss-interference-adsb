"""Typed configuration loader and hashing utilities for this study."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "config.yaml"


class ProjectConfig(BaseModel):
    """Top-level project metadata."""

    name: str
    timezone: str


class ReproducibilityConfig(BaseModel):
    """Determinism and seeding settings."""

    random_seed: int = Field(ge=0)


class PathsConfig(BaseModel):
    """Configurable filesystem paths (raw_data_dir may point to an external drive)."""

    raw_data_dir: Path
    interim_dir: Path
    processed_dir: Path
    gold_dir: Path
    figures_dir: Path


class BBoxConfig(BaseModel):
    """Geographic bounding box in WGS84 decimal degrees."""

    lat_min: float = Field(ge=-90.0, le=90.0)
    lat_max: float = Field(ge=-90.0, le=90.0)
    lon_min: float = Field(ge=-180.0, le=180.0)
    lon_max: float = Field(ge=-180.0, le=180.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> BBoxConfig:
        if self.lat_min >= self.lat_max:
            raise ValueError("lat_min must be strictly less than lat_max")
        if self.lon_min >= self.lon_max:
            raise ValueError("lon_min must be strictly less than lon_max")
        return self


class SpatialConfig(BaseModel):
    """H3 spatial aggregation configuration."""

    h3_resolution: int = Field(ge=0, le=15)
    h3_sensitivity_resolutions: list[int]


class JammingConfig(BaseModel):
    """NIC/NACp-based jamming indicator thresholds and sensitivity grids."""

    nic_threshold: int = Field(ge=0, le=11)
    nacp_threshold: int = Field(default=8, ge=0, le=11)
    nic_sensitivity_thresholds: list[int]
    min_aircraft_per_cell: int = Field(ge=1)
    min_aircraft_sensitivity: list[int]


class SpoofingConfig(BaseModel):
    """Rule-based spoofing detector thresholds (D1-D5) and event grouping."""

    max_implied_speed_kmh: float = Field(gt=0.0)
    speed_mismatch_kmh: float = Field(gt=0.0)
    d1_min_dt_sec: float = Field(default=2.0, gt=0.0)
    teleport_dist_km: float = Field(default=25.0, gt=0.0)
    teleport_max_dt_sec: float = Field(default=60.0, gt=0.0)
    cluster_radius_km: float = Field(gt=0.0)
    cluster_time_window_sec: int = Field(gt=0)
    cluster_min_aircraft: int = Field(ge=2)
    alt_divergence_ft: float = Field(gt=0.0)
    alt_min_baro_ft: float = Field(default=5000.0, ge=0.0)
    mlat_disagreement_km: float = Field(gt=0.0)
    mlat_max_time_diff_sec: float = Field(default=30.0, gt=0.0)
    d5_nic_recovery_threshold: int = Field(default=7, ge=0, le=11)
    d5_recovery_offset_km: float = Field(default=10.0, gt=0.0)
    d5_max_sequence_duration_sec: float = Field(default=1800.0, gt=0.0)
    event_group_window_sec: float = Field(default=900.0, gt=0.0)


class DateWindow(BaseModel):
    """Inclusive UTC calendar date window."""

    start: date
    end: date

    @model_validator(mode="after")
    def _validate_dates(self) -> DateWindow:
        if self.start > self.end:
            raise ValueError("window start date must be on or before end date")
        return self


class WindowsConfig(BaseModel):
    """Study period windows (crisis, baseline, and monthly samples)."""

    crisis: DateWindow
    baseline_2024: DateWindow
    monthly_samples: DateWindow


class ComputeConfig(BaseModel):
    """Memory and chunking bounds for laptop-scale execution."""

    chunk_size_rows: int = Field(ge=1)
    max_ram_gb: int = Field(ge=1)


class ParsingConfig(BaseModel):
    """Source parser parameters (configurable carry-forward bounds)."""

    trace_integrity_carry_forward_sec: float = Field(default=30.0, ge=0.0)


class MLConfig(BaseModel):
    """Milestone 8 unsupervised ML detector and evaluation parameters."""

    temporal_split_date: date = date(2025, 4, 22)
    background_train_windows: int = Field(default=2000, ge=50)
    sequence_bins: int = Field(default=16, ge=4)
    unsupervised_quantile: float = Field(default=0.95, gt=0.5, lt=1.0)
    bootstrap_resamples: int = Field(default=1000, ge=100)
    if_n_estimators: int = Field(default=300, ge=10)
    lof_n_neighbors: int = Field(default=35, ge=5)
    ae_hidden_layers: list[int] = Field(default_factory=lambda: [48, 12, 48])
    ae_max_iter: int = Field(default=300, ge=20)


class PrivacyConfig(BaseModel):
    """Privacy and ethics enforcement settings."""

    exclude_military: bool = True
    aggregate_only_release: bool = True
    salt_env_var: str = "GNSS_ADSB_HASH_SALT"


class StudyConfig(BaseModel):
    """Complete validated configuration for this study."""

    project: ProjectConfig
    reproducibility: ReproducibilityConfig
    paths: PathsConfig
    bbox: BBoxConfig
    spatial: SpatialConfig
    jamming: JammingConfig
    spoofing: SpoofingConfig
    windows: WindowsConfig
    compute: ComputeConfig
    parsing: ParsingConfig = Field(default_factory=ParsingConfig)
    ml: MLConfig = Field(default_factory=MLConfig)
    privacy: PrivacyConfig


def load_config(path: Path | str | None = None) -> StudyConfig:
    """Load and validate a this study YAML configuration file.

    Args:
        path: Optional path to a YAML file. Defaults to ``config/config.yaml``.

    Returns:
        Validated ``StudyConfig`` instance.
    """
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return StudyConfig.model_validate(raw)


def config_hash(cfg: StudyConfig) -> str:
    """Compute a short deterministic SHA-256 hash of a validated config.

    Args:
        cfg: Validated configuration object.

    Returns:
        First 12 hex characters of the canonical JSON SHA-256 digest.
    """
    canonical = json.dumps(cfg.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
