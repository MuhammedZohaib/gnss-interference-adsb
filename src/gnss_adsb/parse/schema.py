"""Unified Parquet schema, salted aircraft hashing, and memory instrumentation."""

from __future__ import annotations

import ctypes
import hashlib
import os
import sys
from pathlib import Path
from typing import Any

import polars as pl

UNIFIED_SCHEMA: dict[str, pl.DataType] = {
    "timestamp_utc": pl.Datetime("ms", "UTC"),
    "source": pl.Utf8,
    "aircraft_key": pl.Utf8,
    "lat": pl.Float64,
    "lon": pl.Float64,
    "alt_baro": pl.Float64,
    "alt_geom": pl.Float64,
    "on_ground": pl.Boolean,
    "gs": pl.Float64,
    "track": pl.Float64,
    "nic": pl.Int16,
    "nac_p": pl.Int16,
    "rc": pl.Float64,
    "sil": pl.Int16,
    "version": pl.Int16,
    "is_mlat": pl.Boolean,
    "db_flags": pl.Int32,
    "source_msg_type": pl.Utf8,
    "gps_ok_before": pl.Float64,
    "rssi": pl.Float64,
    "h3_cell": pl.Utf8,
}

UNIFIED_COLUMNS: tuple[str, ...] = tuple(UNIFIED_SCHEMA.keys())

_DEFAULT_DEV_SALT = "gnss-adsb-local-dev-salt-do-not-publish"


def _read_dotenv_value(env_var: str) -> str:
    """Read a key from a local repo ``.env`` file if present (gitignored)."""
    dotenv_path = Path(__file__).resolve().parents[3] / ".env"
    if not dotenv_path.exists():
        return ""
    try:
        for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key.strip() == env_var:
                return val.strip().strip('"').strip("'")
    except OSError:
        return ""
    return ""


def resolve_hash_salt(env_var: str = "GNSS_ADSB_HASH_SALT") -> str:
    """Resolve the internal hashing salt from environment, local ``.env``, or dev fallback.

    Note: ``aircraft_key`` is strictly for internal deduplication and track-level
    detection in ``data/interim/`` and is stripped before any processed output.
    """
    value = os.environ.get(env_var, "").strip()
    if value:
        return value
    dotenv_value = _read_dotenv_value(env_var)
    return dotenv_value if dotenv_value else _DEFAULT_DEV_SALT


def hash_aircraft_id(raw_icao: str | None, salt: str) -> str | None:
    """Return a salted 24-hex-character SHA-256 internal key for an ICAO hex string.

    Args:
        raw_icao: Raw ICAO 24-bit hex identifier (case-insensitive).
        salt: Secret salt string.

    Returns:
        24-character lowercase hex digest, or ``None`` if input is empty.
    """
    if raw_icao is None:
        return None
    normalized = str(raw_icao).strip().lower()
    if not normalized:
        return None
    digest = hashlib.sha256(f"{salt}:{normalized}".encode()).hexdigest()
    return digest[:24]


def coerce_float(value: Any) -> float | None:
    """Safely coerce a scalar value to float, returning ``None`` on failure."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def coerce_int(value: Any) -> int | None:
    """Safely coerce a scalar value to int, returning ``None`` on failure."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_alt_baro_and_ground(value: Any) -> tuple[float | None, bool | None]:
    """Split readsb ``alt_baro`` into ``(alt_baro_ft, on_ground)``.

    In readsb snapshots and traces, on-ground aircraft encode ``alt_baro`` as the
    literal string ``"ground"`` rather than a numeric altitude.
    """
    if value is None:
        return None, None
    if isinstance(value, str):
        if value.strip().lower() == "ground":
            return None, True
        parsed = coerce_float(value)
        return parsed, (False if parsed is not None else None)
    parsed = coerce_float(value)
    return parsed, (False if parsed is not None else None)


def build_unified_dataframe(rows: list[dict[str, Any]]) -> pl.DataFrame:
    """Construct a Polars DataFrame strictly matching ``UNIFIED_SCHEMA``.

    Args:
        rows: List of normalized row dictionaries (``timestamp_utc`` as epoch ms int).

    Returns:
        Validated Polars DataFrame with exact column ordering and dtypes.
    """
    if not rows:
        return pl.DataFrame(schema=UNIFIED_SCHEMA)

    columns: dict[str, list[Any]] = {col: [] for col in UNIFIED_COLUMNS}
    for row in rows:
        for col in UNIFIED_COLUMNS:
            columns[col].append(row.get(col))

    series_list: list[pl.Series] = []
    for col, dtype in UNIFIED_SCHEMA.items():
        if col == "timestamp_utc":
            s = pl.Series(col, columns[col], dtype=pl.Int64).cast(dtype)
        else:
            s = pl.Series(col, columns[col], dtype=dtype)
        series_list.append(s)

    df = pl.DataFrame(series_list)
    validate_unified_dataframe(df)
    return df


def validate_unified_dataframe(df: pl.DataFrame) -> None:
    """Raise ``ValueError`` if ``df`` does not match ``UNIFIED_SCHEMA`` exactly."""
    if tuple(df.columns) != UNIFIED_COLUMNS:
        raise ValueError(
            f"Schema column mismatch: expected {UNIFIED_COLUMNS}, got {tuple(df.columns)}"
        )
    for col, expected_dtype in UNIFIED_SCHEMA.items():
        actual_dtype = df.schema[col]
        if actual_dtype != expected_dtype:
            raise ValueError(
                f"Dtype mismatch for column '{col}': expected {expected_dtype}, got {actual_dtype}"
            )


def write_partition_atomic(df: pl.DataFrame, out_path: Path) -> Path:
    """Validate and atomically write a unified Parquet partition with zstd compression."""
    validate_unified_dataframe(df)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.parquet")
    df.write_parquet(tmp_path, compression="zstd")
    tmp_path.replace(out_path)
    return out_path


def get_peak_ram_mb() -> float:
    """Return current process peak resident memory (RSS / working set) in MiB."""
    if sys.platform == "win32":

        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        get_current_process = ctypes.windll.kernel32.GetCurrentProcess
        get_current_process.restype = ctypes.c_void_p
        get_mem_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_mem_info.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        get_mem_info.restype = ctypes.c_int
        handle = get_current_process()
        ok = get_mem_info(handle, ctypes.byref(counters), counters.cb)
        if ok:
            return round(counters.PeakWorkingSetSize / (1024.0 * 1024.0), 2)
        return 0.0

    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS returns bytes; Linux returns KiB
    divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    return round(usage / divisor, 2)
