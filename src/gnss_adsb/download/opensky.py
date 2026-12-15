"""OpenSky Network Trino downloader (implemented in M2; executed only after access approval)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from gnss_adsb.config import BBoxConfig


class TrinoClientProtocol(Protocol):
    """Minimal protocol matching ``pyopensky.trino.Trino`` for dependency injection and tests."""

    def history(
        self,
        start: str | datetime,
        stop: str | datetime | None = None,
        *,
        bounds: tuple[float, float, float, float] | None = None,
        selected_columns: tuple[str, ...] = (),
        cached: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Query historical OpenSky state vectors."""


DEFAULT_OPENSKY_COLUMNS: tuple[str, ...] = (
    "time",
    "icao24",
    "lat",
    "lon",
    "velocity",
    "heading",
    "vertrate",
    "callsign",
    "onground",
    "baroaltitude",
    "geoaltitude",
    "lastposupdate",
    "lastcontact",
)


@dataclass(frozen=True)
class OpenSkyQuerySpec:
    """Parameters for a single bounded OpenSky Trino state-vector query."""

    start_utc: datetime
    stop_utc: datetime
    bbox: BBoxConfig
    selected_columns: tuple[str, ...] = DEFAULT_OPENSKY_COLUMNS

    @property
    def bounds_tuple(self) -> tuple[float, float, float, float]:
        """Return ``(west, south, east, north)`` tuple expected by ``pyopensky.trino.Trino``."""
        return (
            self.bbox.lon_min,
            self.bbox.lat_min,
            self.bbox.lon_max,
            self.bbox.lat_max,
        )


def _default_trino_client() -> TrinoClientProtocol:
    """Instantiate ``pyopensky.trino.Trino`` lazily when the optional extra is installed."""
    try:
        from pyopensky.trino import Trino
    except ImportError as exc:
        raise ImportError(
            "pyopensky is not installed. Install optional dependencies with "
            "`uv sync --extra opensky` once OpenSky Trino access is approved."
        ) from exc
    return Trino()


def download_opensky_window(
    spec: OpenSkyQuerySpec,
    out_path: Path,
    client: TrinoClientProtocol | None = None,
    overwrite: bool = False,
) -> Path:
    """Download OpenSky state vectors for a UTC window and bounding box to Parquet.

    Note: Do not invoke against live OpenSky Trino until user confirms academic
    Trino access approval.

    Args:
        spec: Query specification (UTC start/stop, bounding box, columns).
        out_path: Destination Parquet path.
        client: Optional injected Trino client (used in unit tests).
        overwrite: If False and ``out_path`` exists, return cached path without querying.

    Returns:
        Path to the written or cached Parquet file.
    """
    if out_path.exists() and not overwrite:
        return out_path

    if spec.start_utc >= spec.stop_utc:
        raise ValueError("start_utc must be strictly before stop_utc")

    trino = client if client is not None else _default_trino_client()
    start_str = spec.start_utc.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S")
    stop_str = spec.stop_utc.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S")

    df = trino.history(
        start=start_str,
        stop=stop_str,
        bounds=spec.bounds_tuple,
        selected_columns=spec.selected_columns,
        cached=True,
    )
    if df is None:
        raise RuntimeError(f"OpenSky Trino returned no data for {start_str} to {stop_str}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp_path, index=False)
    tmp_path.replace(out_path)
    return out_path
