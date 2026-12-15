"""Detector D4: GNSS-independent MLAT vs. ADS-B position disagreement check."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import polars as pl

EARTH_RADIUS_KM = 6371.0088


def haversine_km(
    lat1: np.ndarray | float,
    lon1: np.ndarray | float,
    lat2: np.ndarray | float,
    lon2: np.ndarray | float,
) -> np.ndarray:
    """Compute vectorized great-circle Haversine distance in kilometers."""
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2)
    lon2_r = np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def detect_mlat_disagreement(
    df_clean: pl.DataFrame,
    *,
    disagreement_km: float = 5.0,
    max_time_diff_sec: float = 30.0,
) -> pl.DataFrame:
    """Flag ADS-B positions diverging from time-matched MLAT fixes for the same aircraft.

    MLAT relies on terrestrial Time Difference of Arrival (TDOA) rather than GNSS, so
    large ADS-B vs. MLAT residuals provide strong GNSS-independent spoofing evidence
    wherever MLAT coverage is available.

    Args:
        df_clean: Cleaned M4 partition DataFrame (must contain ``is_mlat`` and
            ``is_genuine_adsb`` columns).
        disagreement_km: Distance threshold in km above which D4 triggers.
        max_time_diff_sec: Maximum time separation in seconds between matched ADS-B
            and MLAT fixes.

    Returns:
        Polars DataFrame with columns ``[aircraft_key, timestamp_utc, mlat_dist_km, d4_mlat]``
        for matched pairs where ``d4_mlat`` is True (or all matched pairs if needed).
    """
    empty_schema = {
        "aircraft_key": pl.Utf8,
        "timestamp_utc": pl.Datetime("ms", "UTC"),
        "mlat_dist_km": pl.Float64,
        "d4_mlat": pl.Boolean,
    }
    if df_clean.height == 0:
        return pl.DataFrame(schema=empty_schema)

    mlat_df = (
        df_clean.filter(pl.col("is_mlat") & pl.col("aircraft_key").is_not_null())
        .select(
            "aircraft_key",
            "timestamp_utc",
            pl.col("lat").alias("lat_mlat"),
            pl.col("lon").alias("lon_mlat"),
        )
        .sort(["aircraft_key", "timestamp_utc"])
    )
    if mlat_df.height == 0:
        return pl.DataFrame(schema=empty_schema)

    adsb_df = (
        df_clean.filter(
            pl.col("is_genuine_adsb") & (~pl.col("is_mlat")) & pl.col("aircraft_key").is_not_null()
        )
        .select("aircraft_key", "timestamp_utc", "lat", "lon")
        .sort(["aircraft_key", "timestamp_utc"])
    )
    if adsb_df.height == 0:
        return pl.DataFrame(schema=empty_schema)

    matched = adsb_df.join_asof(
        mlat_df,
        on="timestamp_utc",
        by="aircraft_key",
        strategy="nearest",
        tolerance=timedelta(seconds=max_time_diff_sec),
        check_sortedness=False,
    ).filter(pl.col("lat_mlat").is_not_null() & pl.col("lon_mlat").is_not_null())

    if matched.height == 0:
        return pl.DataFrame(schema=empty_schema)

    dist = haversine_km(
        matched["lat"].to_numpy(),
        matched["lon"].to_numpy(),
        matched["lat_mlat"].to_numpy(),
        matched["lon_mlat"].to_numpy(),
    )
    return matched.select("aircraft_key", "timestamp_utc").with_columns(
        pl.Series("mlat_dist_km", dist, dtype=pl.Float64),
        pl.Series("d4_mlat", dist > disagreement_km, dtype=pl.Boolean),
    )
