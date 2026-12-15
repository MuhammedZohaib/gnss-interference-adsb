"""Downloader and streaming tar extractor for adsb.lol globe_history GitHub releases."""

from __future__ import annotations

import gzip
import io
import json
import sys
import tarfile
import time
from datetime import date
from pathlib import Path
from typing import Any

import httpx

from gnss_adsb.config import BBoxConfig

GZIP_MAGIC = b"\x1f\x8b"
GITHUB_API_BASE = "https://api.github.com"


class MultiPartReader(io.RawIOBase):
    """Stream multiple split archive files sequentially as one readable byte stream.

    Equivalent to ``cat part.aa part.ab ...`` piped into ``tar``, without writing
    a duplicate joined archive to disk or loading archives into memory.
    """

    def __init__(self, paths: list[Path]) -> None:
        if not paths:
            raise ValueError("paths must contain at least one archive part")
        self._paths = list(paths)
        self._index = 0
        self._current = self._paths[0].open("rb")

    def readable(self) -> bool:
        """Return True to indicate this stream supports reading."""
        return True

    def readinto(self, buffer: bytearray | memoryview) -> int:
        """Read bytes into ``buffer``, advancing across part boundaries seamlessly."""
        if self._current is None:
            return 0
        while True:
            n_read = self._current.readinto(buffer)
            if n_read is not None and n_read > 0:
                return n_read
            self._current.close()
            self._index += 1
            if self._index >= len(self._paths):
                self._current = None
                return 0
            self._current = self._paths[self._index].open("rb")

    def close(self) -> None:
        """Close any currently open part handle."""
        if self._current is not None:
            self._current.close()
            self._current = None
        super().close()


def release_repo_and_tag(
    target_date: date,
    variant: str = "planes-readsb-prod-0",
) -> tuple[str, str]:
    """Return ``(github_repo, release_tag)`` for a given UTC date."""
    repo = f"adsblol/globe_history_{target_date.year}"
    tag = f"v{target_date.strftime('%Y.%m.%d')}-{variant}"
    return repo, tag


def fetch_release_assets(
    target_date: date,
    variant: str = "planes-readsb-prod-0",
    timeout_sec: float = 30.0,
    max_retries: int = 4,
    base_delay_sec: float = 2.0,
) -> list[dict[str, Any]]:
    """Query GitHub releases API for split tar assets of an adsb.lol daily release.

    Args:
        target_date: UTC date of the release.
        variant: Release variant suffix (default ``planes-readsb-prod-0``).
        timeout_sec: HTTP timeout in seconds.
        max_retries: Retry attempts on transient HTTP or DNS errors.
        base_delay_sec: Base exponential backoff delay in seconds.

    Returns:
        Sorted list of asset metadata dicts (``name``, ``size``, ``download_url``).
    """
    repo, tag = release_repo_and_tag(target_date, variant=variant)
    url = f"{GITHUB_API_BASE}/repos/{repo}/releases/tags/{tag}"
    headers = {"Accept": "application/vnd.github+json"}
    last_exc: Exception | None = None
    release: dict[str, Any] | None = None
    with httpx.Client(timeout=timeout_sec, follow_redirects=True) as client:
        for attempt in range(max_retries + 1):
            try:
                resp = client.get(url, headers=headers)
                resp.raise_for_status()
                release = resp.json()
                break
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < max_retries:
                    time.sleep(base_delay_sec * (2**attempt))

    if release is None:
        assert last_exc is not None
        raise last_exc

    assets = [
        {
            "name": asset["name"],
            "size": int(asset["size"]),
            "download_url": asset["browser_download_url"],
        }
        for asset in release.get("assets", [])
    ]
    assets.sort(key=lambda item: item["name"])
    if not assets:
        raise ValueError(f"No assets found for {repo} release tag {tag}")
    return assets


def download_release_parts(
    target_date: date,
    out_root: Path,
    variant: str = "planes-readsb-prod-0",
    chunk_bytes: int = 256 * 1024,
    max_retries: int = 15,
    timeout_sec: float = 30.0,
) -> tuple[list[Path], list[dict[str, Any]]]:
    """Download split tar parts for one day, resuming or skipping verified cached parts.

    Args:
        target_date: UTC date to download.
        out_root: Base directory (e.g. ``data/raw/adsblol``).
        variant: Release variant suffix.
        chunk_bytes: Streaming download chunk size in bytes.
        max_retries: Retry count per part on transient errors or stalls.
        timeout_sec: Per-chunk socket read timeout in seconds.

    Returns:
        Tuple of ``(local_part_paths, asset_metadata)``.
    """
    day_dir = out_root / target_date.isoformat()
    day_dir.mkdir(parents=True, exist_ok=True)
    meta_path = day_dir / "release_assets.json"

    if meta_path.exists():
        assets = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        assets = fetch_release_assets(target_date=target_date, variant=variant)
        meta_path.write_text(json.dumps(assets, indent=2), encoding="utf-8")

    part_paths: list[Path] = []
    timeout = httpx.Timeout(connect=20.0, read=timeout_sec, write=30.0, pool=30.0)
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        for asset in assets:
            dest = day_dir / asset["name"]
            expected_size = int(asset["size"])
            if dest.exists() and dest.stat().st_size == expected_size:
                part_paths.append(dest)
                continue

            tmp = dest.with_suffix(dest.suffix + ".part")
            for attempt in range(max_retries + 1):
                try:
                    existing = tmp.stat().st_size if tmp.exists() else 0
                    if existing > expected_size:
                        tmp.unlink()
                        existing = 0
                    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
                    with client.stream("GET", asset["download_url"], headers=headers) as resp:
                        if resp.status_code == 200 and existing > 0:
                            existing = 0
                            mode = "wb"
                        elif resp.status_code in {200, 206}:
                            mode = "ab" if existing > 0 else "wb"
                        else:
                            resp.raise_for_status()
                            mode = "wb"
                        written = existing
                        next_log = ((written // (50 * 1024 * 1024)) + 1) * 50 * 1024 * 1024
                        with tmp.open(mode) as handle:
                            for chunk in resp.iter_bytes(chunk_size=chunk_bytes):
                                handle.write(chunk)
                                written += len(chunk)
                                if written >= next_log:
                                    handle.flush()
                                    print(
                                        f"[adsblol] {asset['name']}: "
                                        f"{written / 1e6:.1f} / {expected_size / 1e6:.1f} MB",
                                        file=sys.stderr,
                                        flush=True,
                                    )
                                    next_log += 50 * 1024 * 1024
                    if tmp.stat().st_size == expected_size:
                        tmp.replace(dest)
                        print(
                            f"[adsblol] completed {asset['name']} ({expected_size / 1e6:.1f} MB)",
                            file=sys.stderr,
                            flush=True,
                        )
                        break
                    raise OSError(
                        f"Incomplete download for {asset['name']}: "
                        f"got {tmp.stat().st_size}, expected {expected_size}"
                    )
                except (httpx.HTTPError, OSError) as exc:
                    if attempt >= max_retries:
                        raise
                    delay = min(30.0, 2.0 * (2 ** min(attempt, 4)))
                    print(
                        f"[adsblol] retry {attempt + 1}/{max_retries} for {asset['name']} "
                        f"after {exc.__class__.__name__}: {exc} (sleeping {delay:.0f}s)",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(delay)

            part_paths.append(dest)

    return part_paths, assets


def _decode_trace_bytes(raw_bytes: bytes) -> dict[str, Any]:
    """Decode an adsb.lol trace JSON member (handles gzipped or plain JSON)."""
    payload = gzip.decompress(raw_bytes) if raw_bytes[:2] == GZIP_MAGIC else raw_bytes
    parsed = json.loads(payload.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object in adsb.lol trace file")
    return parsed


def _trace_intersects_bbox(trace_obj: dict[str, Any], bbox: BBoxConfig) -> bool:
    """Return True if any trace point falls inside ``bbox``."""
    for pt in trace_obj.get("trace", []):
        if not isinstance(pt, list) or len(pt) < 3:
            continue
        lat, lon = pt[1], pt[2]
        if (
            isinstance(lat, (int, float))
            and isinstance(lon, (int, float))
            and bbox.lat_min <= lat <= bbox.lat_max
            and bbox.lon_min <= lon <= bbox.lon_max
        ):
            return True
    return False


def extract_bbox_traces(
    part_paths: list[Path],
    out_dir: Path,
    bbox: BBoxConfig,
) -> dict[str, Any]:
    """Stream split tar parts and cache bbox-intersecting per-aircraft traces to JSONL.GZ.

    Also records observed tar member patterns, trace top-level keys, trace point
    lengths, nested object keys, and MLAT indicator availability in ``manifest.json``.

    Args:
        part_paths: Ordered split tar part files (e.g. ``.tar.aa``, ``.tar.ab``).
        out_dir: Directory where ``bbox_traces.jsonl.gz`` and ``manifest.json`` are written.
        bbox: Geographic bounding box for early filtering.

    Returns:
        Summary manifest dictionary with observed schema and counts.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "bbox_traces.jsonl.gz"
    manifest_path = out_dir / "manifest.json"
    if cache_path.exists() and manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    total_tar_bytes = sum(p.stat().st_size for p in part_paths)
    total_members = 0
    trace_files_scanned = 0
    bbox_traces_kept = 0
    bbox_points_total = 0
    bbox_points_in_bbox = 0
    sample_member_names: list[str] = []
    trace_top_keys: set[str] = set()
    point_lengths: set[int] = set()
    point_dict_keys: set[str] = set()
    point_index_str_values: dict[str, dict[str, int]] = {}
    point_index_types: dict[str, set[str]] = {}
    gzipped_trace_members = 0
    plain_trace_members = 0

    tmp_cache = cache_path.with_suffix(".tmp")
    with (
        MultiPartReader(part_paths) as raw_stream,
        io.BufferedReader(raw_stream, buffer_size=4 * 1024 * 1024) as buffered,
        tarfile.open(fileobj=buffered, mode="r|") as tar,
        gzip.open(tmp_cache, mode="wt", encoding="utf-8") as out_fh,
    ):
        for member in tar:
            total_members += 1
            if len(sample_member_names) < 10:
                sample_member_names.append(member.name)
            if not member.isfile():
                continue
            if not (member.name.endswith(".json") or member.name.endswith(".json.gz")):
                continue
            if "trace_full_" not in member.name:
                continue

            extracted = tar.extractfile(member)
            if extracted is None:
                continue
            raw_bytes = extracted.read()
            if not raw_bytes:
                continue

            if raw_bytes[:2] == GZIP_MAGIC:
                gzipped_trace_members += 1
            else:
                plain_trace_members += 1

            trace_files_scanned += 1
            trace_obj = _decode_trace_bytes(raw_bytes)
            if trace_files_scanned <= 200:
                trace_top_keys.update(trace_obj.keys())

            if not _trace_intersects_bbox(trace_obj, bbox):
                continue

            bbox_traces_kept += 1
            trace_top_keys.update(trace_obj.keys())
            for pt in trace_obj.get("trace", []):
                if not isinstance(pt, list):
                    continue
                bbox_points_total += 1
                point_lengths.add(len(pt))
                lat = pt[1] if len(pt) > 1 else None
                lon = pt[2] if len(pt) > 2 else None
                in_bbox = (
                    isinstance(lat, (int, float))
                    and isinstance(lon, (int, float))
                    and bbox.lat_min <= lat <= bbox.lat_max
                    and bbox.lon_min <= lon <= bbox.lon_max
                )
                if in_bbox:
                    bbox_points_in_bbox += 1
                    for idx, elem in enumerate(pt):
                        idx_key = str(idx)
                        if idx_key not in point_index_types:
                            point_index_types[idx_key] = set()
                        point_index_types[idx_key].add(type(elem).__name__)
                        if isinstance(elem, dict):
                            point_dict_keys.update(elem.keys())
                        elif isinstance(elem, str):
                            bucket = point_index_str_values.setdefault(idx_key, {})
                            if len(bucket) < 30 or elem in bucket:
                                bucket[elem] = bucket.get(elem, 0) + 1

            out_fh.write(json.dumps(trace_obj, separators=(",", ":")) + "\n")

    tmp_cache.replace(cache_path)
    manifest = {
        "source": "adsblol_globe_history",
        "part_files": [p.name for p in part_paths],
        "raw_tar_bytes": total_tar_bytes,
        "cached_bbox_jsonl_gz_bytes": cache_path.stat().st_size,
        "total_tar_members": total_members,
        "sample_member_names": sample_member_names,
        "trace_files_scanned": trace_files_scanned,
        "gzipped_trace_members": gzipped_trace_members,
        "plain_trace_members": plain_trace_members,
        "bbox_traces_kept": bbox_traces_kept,
        "bbox_points_total": bbox_points_total,
        "bbox_points_in_bbox": bbox_points_in_bbox,
        "observed_trace_top_keys": sorted(trace_top_keys),
        "observed_point_lengths": sorted(point_lengths),
        "observed_point_index_types": {k: sorted(v) for k, v in sorted(point_index_types.items())},
        "observed_point_nested_dict_keys": sorted(point_dict_keys),
        "observed_point_string_values_by_index": point_index_str_values,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
