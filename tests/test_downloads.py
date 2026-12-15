"""Unit tests for M2 downloaders and feasibility summary privacy/correctness."""

from __future__ import annotations

import gzip
import io
import json
import tarfile
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import polars as pl
import pytest

from gnss_adsb.config import BBoxConfig
from gnss_adsb.download.adsblol import MultiPartReader, extract_bbox_traces, release_repo_and_tag
from gnss_adsb.download.adsbx_samples import (
    build_snapshot_urls,
    decode_json_payload,
    fetch_with_retry,
    filter_snapshot_bbox,
)
from gnss_adsb.download.feasibility import summarize_adsbx_day
from gnss_adsb.download.opensky import OpenSkyQuerySpec, download_opensky_window

SOUTH_ASIA_BBOX = BBoxConfig(lat_min=23.0, lat_max=37.5, lon_min=60.0, lon_max=80.0)


def test_build_snapshot_urls_one_per_minute() -> None:
    """1-per-minute sampling generates exactly 1,440 ordered UTC URLs."""
    urls = build_snapshot_urls(date(2025, 5, 1), step_seconds=60)
    assert len(urls) == 1440
    assert urls[0][0] == "000000Z.json.gz"
    assert urls[-1][0] == "235900Z.json.gz"
    assert urls[0][1].endswith("/2025/05/01/000000Z.json.gz")


def test_decode_json_payload_handles_gzipped_and_plain() -> None:
    """Decoder handles both gzip-compressed and already-decompressed JSON payloads."""
    sample = {"now": 1746057600.0, "messages": 100, "aircraft": [{"hex": "760001", "nic": 8}]}
    raw_plain = json.dumps(sample).encode("utf-8")
    raw_gz = gzip.compress(raw_plain)

    assert decode_json_payload(raw_plain) == sample
    assert decode_json_payload(raw_gz) == sample


def test_filter_snapshot_bbox_excludes_outside_points() -> None:
    """Bounding box filter keeps only aircraft with lat/lon inside South Asia."""
    snapshot = {
        "now": 1746057600.0,
        "aircraft": [
            {"hex": "760001", "lat": 31.5, "lon": 74.3, "nic": 8},
            {"hex": "a00001", "lat": 40.7, "lon": -74.0, "nic": 8},
            {"hex": "760002", "lat": None, "lon": 74.3, "nic": 0},
        ],
    }
    filtered = filter_snapshot_bbox(snapshot, SOUTH_ASIA_BBOX)
    assert len(filtered["aircraft"]) == 1
    assert filtered["aircraft"][0]["hex"] == "760001"


def test_fetch_with_retry_handles_transient_503_and_404() -> None:
    """Transient HTTP 503 retries and succeeds; HTTP 404 returns (None, None)."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("missing.json.gz"):
            return httpx.Response(404)
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503)
        return httpx.Response(200, content=b'{"now": 1, "aircraft": []}')

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        data, wire = fetch_with_retry(client, "https://example.test/ok.json.gz", base_delay_sec=0.0)
        assert data is not None and wire is not None
        assert calls["n"] == 2

        missing_data, missing_wire = fetch_with_retry(
            client, "https://example.test/missing.json.gz", base_delay_sec=0.0
        )
        assert missing_data is None and missing_wire is None


def test_adsblol_multipart_reader_and_extract_bbox_traces(tmp_path: Path) -> None:
    """Split tar parts stream cleanly and keep only bbox-intersecting traces."""
    repo, tag = release_repo_and_tag(date(2025, 5, 1))
    assert repo == "adsblol/globe_history_2025"
    assert tag == "v2025.05.01-planes-readsb-prod-0"

    in_bbox_trace = {
        "icao": "7600aa",
        "timestamp": 1746057600.0,
        "trace": [[0.0, 31.55, 74.36, 32000, 450.0, 90.0, 0, 0, {"type": "adsb_icao", "nic": 8}]],
    }
    out_bbox_trace = {
        "icao": "a12345",
        "timestamp": 1746057600.0,
        "trace": [[0.0, 51.5, -0.12, 30000, 440.0, 180.0, 0, 0, {"type": "adsb_icao", "nic": 8}]],
    }

    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w") as tf:
        for name, payload, compress in [
            ("traces/aa/trace_full_7600aa.json", in_bbox_trace, True),
            ("traces/45/trace_full_a12345.json", out_bbox_trace, False),
        ]:
            raw = json.dumps(payload).encode("utf-8")
            if compress:
                raw = gzip.compress(raw)
            info = tarfile.TarInfo(name=name)
            info.size = len(raw)
            tf.addfile(info, io.BytesIO(raw))

    full_bytes = tar_buf.getvalue()
    midpoint = len(full_bytes) // 2
    part_aa = tmp_path / "sample.tar.aa"
    part_ab = tmp_path / "sample.tar.ab"
    part_aa.write_bytes(full_bytes[:midpoint])
    part_ab.write_bytes(full_bytes[midpoint:])

    # Verify MultiPartReader reassembles exact byte stream
    with MultiPartReader([part_aa, part_ab]) as reader:
        assert reader.read() == full_bytes

    out_dir = tmp_path / "extracted"
    manifest = extract_bbox_traces([part_aa, part_ab], out_dir=out_dir, bbox=SOUTH_ASIA_BBOX)
    assert manifest["trace_files_scanned"] == 2
    assert manifest["bbox_traces_kept"] == 1
    assert manifest["bbox_points_in_bbox"] == 1
    assert manifest["gzipped_trace_members"] == 1
    assert manifest["plain_trace_members"] == 1
    assert "nic" in manifest["observed_point_nested_dict_keys"]


def test_opensky_downloader_uses_west_south_east_north_bounds(tmp_path: Path) -> None:
    """OpenSky Trino client receives (lon_min, lat_min, lon_max, lat_max) and caches Parquet."""
    recorded: dict[str, Any] = {}

    class FakeTrino:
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
            recorded["start"] = start
            recorded["stop"] = stop
            recorded["bounds"] = bounds
            recorded["selected_columns"] = selected_columns
            recorded["calls"] = recorded.get("calls", 0) + 1
            return _FakePandasFrame(
                pl.DataFrame({"time": [1746057600], "lat": [31.5], "lon": [74.3]})
            )

    class _FakePandasFrame:
        def __init__(self, frame: pl.DataFrame) -> None:
            self._frame = frame

        def to_parquet(self, path: Path, index: bool = False) -> None:
            self._frame.write_parquet(path)

    spec = OpenSkyQuerySpec(
        start_utc=datetime(2025, 5, 1, 0, 0, tzinfo=UTC),
        stop_utc=datetime(2025, 5, 1, 1, 0, tzinfo=UTC),
        bbox=SOUTH_ASIA_BBOX,
    )
    out_file = tmp_path / "opensky_sample.parquet"
    fake = FakeTrino()

    first = download_opensky_window(spec, out_file, client=fake)
    second = download_opensky_window(spec, out_file, client=fake)

    assert first == out_file and second == out_file
    assert recorded["bounds"] == (60.0, 23.0, 80.0, 37.5)
    assert recorded["calls"] == 1  # second call used cache
    assert pl.read_parquet(out_file).height == 1


def test_summarize_adsbx_day_excludes_military_and_identifiers(tmp_path: Path) -> None:
    """Summary excludes military aircraft (dbFlags & 1) and never leaks ICAO hexes or callsigns."""
    snap = {
        "now": 1746057600.0,
        "aircraft": [
            {
                "hex": "7600ab",
                "flight": "PIA301  ",
                "lat": 31.55,
                "lon": 74.36,
                "nic": 3,
                "type": "adsb_icao",
            },
            {
                "hex": "7600cd",
                "flight": "MIL001  ",
                "lat": 33.68,
                "lon": 73.05,
                "nic": 8,
                "dbFlags": 1,
                "type": "adsb_icao",
            },
        ],
    }
    (tmp_path / "000000Z.json.gz").write_bytes(gzip.compress(json.dumps(snap).encode("utf-8")))
    summary, cells = summarize_adsbx_day(tmp_path, SOUTH_ASIA_BBOX, h3_resolution=5)

    assert summary["unique_aircraft_all"] == 2
    assert summary["unique_aircraft_civil"] == 1
    assert summary["unique_aircraft_military"] == 1
    assert summary["share_nic_lt_threshold_civil_adsb_icao"] == 1.0

    serialized = json.dumps({"summary": summary, "cells": cells})
    for sensitive in ("7600ab", "7600cd", "PIA301", "MIL001"):
        assert sensitive not in serialized


def test_build_snapshot_urls_invalid_step_raises() -> None:
    """Non-5s or non-divisor sampling step raises ValueError."""
    with pytest.raises(ValueError):
        build_snapshot_urls(date(2025, 5, 1), step_seconds=7)
