"""Downloader for ADS-B Exchange first-of-month readsb-hist sample archives."""

from __future__ import annotations

import gzip
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from typing import Any

import httpx

from gnss_adsb.config import BBoxConfig

ADSBX_BASE_URL = "https://samples.adsbexchange.com/readsb-hist"
GZIP_MAGIC = b"\x1f\x8b"


def build_snapshot_urls(
    target_date: date,
    step_seconds: int = 60,
    base_url: str = ADSBX_BASE_URL,
) -> list[tuple[str, str]]:
    """Build (filename, url) pairs for one UTC day at the requested sampling step.

    ADS-B Exchange readsb-hist archives publish snapshots every 5 seconds.
    Default ``step_seconds=60`` samples one snapshot per minute (1,440 files/day).

    Args:
        target_date: UTC calendar date to sample.
        step_seconds: Sampling cadence in seconds (must divide 86,400 and be a multiple of 5).
        base_url: Root URL for readsb-hist sample archives.

    Returns:
        Ordered list of ``(filename, url)`` tuples.
    """
    if step_seconds <= 0 or 86_400 % step_seconds != 0 or step_seconds % 5 != 0:
        raise ValueError("step_seconds must be a positive multiple of 5 that divides 86400")

    date_prefix = target_date.strftime("%Y/%m/%d")
    results: list[tuple[str, str]] = []
    for total_sec in range(0, 86_400, step_seconds):
        hour, rem = divmod(total_sec, 3600)
        minute, second = divmod(rem, 60)
        filename = f"{hour:02d}{minute:02d}{second:02d}Z.json.gz"
        results.append((filename, f"{base_url}/{date_prefix}/{filename}"))
    return results


def decode_json_payload(raw_bytes: bytes) -> dict[str, Any]:
    """Decode a readsb-hist payload whether still gzipped or already decompressed.

    CDNs and HTTP clients (including httpx) may transparently decompress responses
    served with ``Content-Encoding: gzip`` even when the URL ends in ``.json.gz``.

    Args:
        raw_bytes: Raw response or file bytes.

    Returns:
        Parsed JSON dictionary.
    """
    payload = gzip.decompress(raw_bytes) if raw_bytes[:2] == GZIP_MAGIC else raw_bytes
    data = json.loads(payload.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Expected top-level JSON object in readsb-hist snapshot")
    return data


def filter_snapshot_bbox(snapshot: dict[str, Any], bbox: BBoxConfig) -> dict[str, Any]:
    """Filter a readsb-hist snapshot's aircraft list to records inside ``bbox``.

    Args:
        snapshot: Parsed readsb-hist snapshot dictionary.
        bbox: Geographic bounding box.

    Returns:
        New snapshot dictionary with only bbox-matching aircraft entries.
    """
    aircraft = snapshot.get("aircraft", [])
    kept = [
        row
        for row in aircraft
        if isinstance(row, dict)
        and row.get("lat") is not None
        and row.get("lon") is not None
        and bbox.lat_min <= float(row["lat"]) <= bbox.lat_max
        and bbox.lon_min <= float(row["lon"]) <= bbox.lon_max
    ]
    filtered = dict(snapshot)
    filtered["aircraft"] = kept
    return filtered


def fetch_with_retry(
    client: httpx.Client,
    url: str,
    max_retries: int = 4,
    base_delay_sec: float = 1.0,
) -> tuple[bytes | None, int | None]:
    """Fetch a URL with exponential backoff retry on transient HTTP/network failures.

    Returns ``(None, None)`` on HTTP 404 (missing snapshot).

    Args:
        client: Reusable ``httpx.Client``.
        url: Snapshot URL to fetch.
        max_retries: Maximum retry attempts on transient errors.
        base_delay_sec: Base backoff duration in seconds.

    Returns:
        Tuple of ``(response_bytes, raw_wire_bytes)`` or ``(None, None)`` if 404.
    """
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            response = client.get(url)
            if response.status_code == 404:
                return None, None
            if response.status_code == 200:
                content_len_hdr = response.headers.get("content-length")
                wire_bytes = (
                    int(content_len_hdr)
                    if content_len_hdr is not None and content_len_hdr.isdigit()
                    else len(response.content)
                )
                return response.content, wire_bytes
            if response.status_code in {429, 500, 502, 503, 504}:
                last_exc = httpx.HTTPStatusError(
                    f"Transient HTTP {response.status_code}",
                    request=response.request,
                    response=response,
                )
            else:
                response.raise_for_status()
        except httpx.HTTPError as exc:
            last_exc = exc

        if attempt < max_retries:
            time.sleep(base_delay_sec * (2**attempt))

    assert last_exc is not None
    raise last_exc


def _download_one_snapshot(
    client: httpx.Client,
    filename: str,
    url: str,
    day_dir: Path,
    bbox: BBoxConfig | None,
    max_retries: int,
    base_delay_sec: float,
) -> dict[str, Any]:
    """Download, optionally bbox-filter, and cache a single snapshot file."""
    target_path = day_dir / filename
    if target_path.exists() and target_path.stat().st_size > 0:
        cached = decode_json_payload(target_path.read_bytes())
        ac = cached.get("aircraft", [])
        return {
            "filename": filename,
            "status": "cached",
            "raw_wire_bytes": None,
            "raw_uncompressed_bytes": None,
            "cached_bytes": target_path.stat().st_size,
            "global_aircraft": None,
            "kept_aircraft": len(ac),
            "top_keys": list(cached.keys()),
            "aircraft_keys": sorted({k for row in ac if isinstance(row, dict) for k in row}),
        }

    raw_bytes, wire_bytes = fetch_with_retry(
        client=client,
        url=url,
        max_retries=max_retries,
        base_delay_sec=base_delay_sec,
    )
    if raw_bytes is None:
        return {"filename": filename, "status": "missing"}

    snapshot = decode_json_payload(raw_bytes)
    global_aircraft = snapshot.get("aircraft", [])
    observed_ac_keys = sorted({k for row in global_aircraft if isinstance(row, dict) for k in row})
    to_save = filter_snapshot_bbox(snapshot, bbox) if bbox is not None else snapshot

    encoded = json.dumps(to_save, separators=(",", ":")).encode("utf-8")
    compressed = gzip.compress(encoded, compresslevel=6)
    tmp_path = target_path.with_suffix(".tmp")
    tmp_path.write_bytes(compressed)
    tmp_path.replace(target_path)

    return {
        "filename": filename,
        "status": "downloaded",
        "raw_wire_bytes": wire_bytes,
        "raw_uncompressed_bytes": len(raw_bytes),
        "cached_bytes": len(compressed),
        "global_aircraft": len(global_aircraft),
        "kept_aircraft": len(to_save.get("aircraft", [])),
        "top_keys": list(snapshot.keys()),
        "aircraft_keys": observed_ac_keys,
    }


def download_day(
    target_date: date,
    out_root: Path,
    bbox: BBoxConfig | None = None,
    step_seconds: int = 60,
    max_workers: int = 8,
    max_retries: int = 4,
    base_delay_sec: float = 1.0,
    timeout_sec: float = 30.0,
) -> dict[str, Any]:
    """Download one day of readsb-hist snapshots with caching and optional bbox filtering.

    Writes a ``manifest.json`` summary alongside cached ``.json.gz`` files.

    Args:
        target_date: UTC date to download.
        out_root: Base directory (e.g. ``data/raw/adsbx_samples``).
        bbox: Optional geographic bounding box to filter at download time.
        step_seconds: Sampling cadence in seconds (default 60 = 1/min).
        max_workers: Concurrent HTTP download threads.
        max_retries: Max retry attempts per snapshot.
        base_delay_sec: Exponential backoff base delay.
        timeout_sec: Per-request HTTP timeout.

    Returns:
        Manifest dictionary with counts, byte sizes, and observed field names.
    """
    day_dir = (
        out_root
        / target_date.strftime("%Y")
        / target_date.strftime("%m")
        / target_date.strftime("%d")
    )
    day_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = day_dir / "manifest.json"

    urls = build_snapshot_urls(target_date=target_date, step_seconds=step_seconds)
    prev_manifest: dict[str, Any] = {}
    if manifest_path.exists():
        prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Fast path if every snapshot is already cached and a manifest exists
    if prev_manifest and all((day_dir / fname).exists() for fname, _ in urls):
        return prev_manifest

    top_keys: set[str] = set(prev_manifest.get("observed_top_keys", []))
    ac_keys: set[str] = set(prev_manifest.get("observed_aircraft_keys", []))
    downloaded_count = 0
    cached_count = 0
    missing_count = 0
    raw_wire_bytes_total = int(prev_manifest.get("raw_wire_bytes_total", 0))
    raw_wire_bytes_samples = int(prev_manifest.get("raw_wire_bytes_samples", 0))
    cached_bytes_total = 0
    kept_rows_total = 0

    limits = httpx.Limits(max_connections=max_workers * 2, max_keepalive_connections=max_workers)
    with (
        httpx.Client(timeout=timeout_sec, follow_redirects=True, limits=limits) as client,
        ThreadPoolExecutor(max_workers=max_workers) as pool,
    ):
        futures = [
            pool.submit(
                _download_one_snapshot,
                client,
                fname,
                url,
                day_dir,
                bbox,
                max_retries,
                base_delay_sec,
            )
            for fname, url in urls
        ]
        for fut in as_completed(futures):
            res = fut.result()
            status = res["status"]
            if status == "missing":
                missing_count += 1
                continue
            if status == "downloaded":
                downloaded_count += 1
                if res["raw_wire_bytes"] is not None:
                    raw_wire_bytes_total += int(res["raw_wire_bytes"])
                    raw_wire_bytes_samples += 1
            else:
                cached_count += 1
            cached_bytes_total += int(res["cached_bytes"])
            kept_rows_total += int(res["kept_aircraft"])
            top_keys.update(res["top_keys"])
            ac_keys.update(res["aircraft_keys"])

    manifest = {
        "source": "adsbx_readsb_hist",
        "date": target_date.isoformat(),
        "step_seconds": step_seconds,
        "bbox_filtered": bbox is not None,
        "snapshots_expected": len(urls),
        "snapshots_ok": downloaded_count + cached_count,
        "snapshots_downloaded_this_run": downloaded_count,
        "snapshots_cached_this_run": cached_count,
        "snapshots_missing": missing_count,
        "raw_wire_bytes_total": raw_wire_bytes_total,
        "raw_wire_bytes_samples": raw_wire_bytes_samples,
        "cached_bytes_total": cached_bytes_total,
        "kept_rows_total": kept_rows_total,
        "observed_top_keys": sorted(top_keys),
        "observed_aircraft_keys": sorted(ac_keys),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
