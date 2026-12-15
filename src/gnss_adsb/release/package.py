"""Privacy-audited, license-clean open-science release packager for Zenodo.

Assembles strictly aggregate-only, identifier-free, ODbL-clean datasets derived
exclusively from ``adsb.lol`` (excluding ADS-B Exchange-derived tables pending
written redistribution permission), together with the identifier-free blind
reference-set labels, summary metric JSONs, and documentation into a versioned
archive (``data/release/gnss_adsb_aggregates_v0.1.0.zip``) accompanied by
``SHA256SUMS.txt`` and ``RELEASE_MANIFEST.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from gnss_adsb.clean.privacy import (
    assert_no_identifiers_df,
    audit_processed_directory,
    write_safe_json,
)
from gnss_adsb.config import StudyConfig, config_hash, load_config

RELEASE_VERSION = "0.1.0"
PUBLIC_ALLOWED_SOURCE = "adsblol_trace"

PROCESSED_PARQUETS_WITH_CSV = [
    "jamming_daily_h3_res5.parquet",
    "jamming_daily_h3_res4.parquet",
    "spoofing_events.parquet",
]

PROCESSED_PARQUETS_ONLY = [
    "jamming_hourly_h3_res5.parquet",
]

PROCESSED_JSONS = [
    "m4_qa_summary.json",
    "m5_sensitivity.json",
    "m5_baseline_comparison.json",
    "m6_spoofing_summary.json",
    "m7_sample_summary.json",
    "m7_gold_summary.json",
    "m7_kappa_summary.json",
    "m8_ml_comparison.json",
    "m9_findings.json",
    "stage1_revision_checks.json",
]

GOLD_CSVS = [
    "sample_manifest.csv",
    "labels_round1.csv",
    "labels_round2.csv",
]

DOC_FILES = [
    Path("README.md"),
    Path("LICENSE"),
    Path("LICENSE-DATA"),
    Path("CITATION.cff"),
    Path("docs/DATA_CARD.md"),
    Path("docs/LABEL_PROTOCOL.md"),
    Path("docs/FINDINGS.md"),
    Path("docs/M8_ML_COMPARISON.md"),
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _audit_csv_or_parquet(path: Path) -> None:
    if path.suffix == ".parquet":
        df = pl.read_parquet(path)
    elif path.suffix == ".csv":
        df = pl.read_csv(path)
    else:
        return
    assert_no_identifiers_df(df, context=str(path))


def _filter_odbl_only(df: pl.DataFrame, context: str) -> pl.DataFrame:
    """Restrict tabular aggregates strictly to adsb.lol-derived (ODbL 1.0) rows."""
    if "source" not in df.columns:
        raise ValueError(f"Expected 'source' column in {context} for ODbL license separation")
    filtered = df.filter(pl.col("source") == PUBLIC_ALLOWED_SOURCE)
    assert_no_identifiers_df(filtered, context=context)
    return filtered


def build_release_bundle(
    cfg: StudyConfig,
    *,
    release_dir: Path | None = None,
    version: str = RELEASE_VERSION,
) -> dict[str, Any]:
    """Audit all public artifacts and create a license-clean ODbL Zenodo release bundle."""
    proc = cfg.paths.processed_dir
    gold = cfg.paths.gold_dir
    out_dir = release_dir if release_dir is not None else Path("data/release")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Strict full-directory privacy audit before packaging anything
    audit_processed_directory(proc)

    staged: list[tuple[Path, str]] = []
    temp_files: list[Path] = []

    # 2. ODbL-only adsb.lol aggregate Parquets (+ CSV exports)
    # ADS-B Exchange-derived tables are intentionally excluded pending redistribution permission.
    for fname in PROCESSED_PARQUETS_WITH_CSV:
        p = proc / fname
        if not p.exists():
            raise FileNotFoundError(f"Required processed artifact missing: {p}")
        df = _filter_odbl_only(pl.read_parquet(p), context=str(p))

        pq_name = fname.replace(".parquet", "_adsblol_odbl.parquet")
        pq_tmp = out_dir / pq_name
        df.write_parquet(pq_tmp, compression="zstd")
        temp_files.append(pq_tmp)
        staged.append((pq_tmp, f"data/{pq_name}"))

        csv_name = fname.replace(".parquet", "_adsblol_odbl.csv")
        csv_tmp = out_dir / csv_name
        df_csv = df
        list_cols = [c for c, dt in df_csv.schema.items() if isinstance(dt, pl.List)]
        if list_cols:
            df_csv = df_csv.with_columns(
                [pl.col(c).cast(pl.List(pl.Utf8)).list.join(";") for c in list_cols]
            )
        assert_no_identifiers_df(df_csv, context=csv_name)
        df_csv.write_csv(csv_tmp)
        temp_files.append(csv_tmp)
        staged.append((csv_tmp, f"data/{csv_name}"))

    for fname in PROCESSED_PARQUETS_ONLY:
        p = proc / fname
        if p.exists():
            df = _filter_odbl_only(pl.read_parquet(p), context=str(p))
            pq_name = fname.replace(".parquet", "_adsblol_odbl.parquet")
            pq_tmp = out_dir / pq_name
            df.write_parquet(pq_tmp, compression="zstd")
            temp_files.append(pq_tmp)
            staged.append((pq_tmp, f"data/{pq_name}"))

    for fname in PROCESSED_JSONS:
        p = proc / fname
        if p.exists():
            staged.append((p, f"metrics/{fname}"))

    # 3. Identifier-free gold set manifest & blind labels
    for fname in GOLD_CSVS:
        p = gold / fname
        if p.exists():
            _audit_csv_or_parquet(p)
            staged.append((p, f"gold/{fname}"))

    # 4. Documentation (interactive ADSBX hotspot map excluded from public ODbL ZIP)
    for doc_p in DOC_FILES:
        if doc_p.exists():
            staged.append((doc_p, f"docs/{doc_p.name}"))

    # 5. Write deterministic ZIP archive
    zip_name = f"gnss_adsb_aggregates_v{version}.zip"
    zip_path = out_dir / zip_name
    entries_manifest: list[dict[str, Any]] = []

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src_path, arcname in sorted(staged, key=lambda x: x[1]):
            zf.write(src_path, arcname=arcname)
            entries_manifest.append(
                {
                    "archive_path": arcname,
                    "size_bytes": int(src_path.stat().st_size),
                    "sha256": _sha256_file(src_path),
                }
            )

    # Remove temporary staged files outside the ZIP to keep data/release clean
    for tmp in temp_files:
        if tmp.exists():
            tmp.unlink()

    zip_sha = _sha256_file(zip_path)
    zip_size = int(zip_path.stat().st_size)

    sha_lines = [f"{zip_sha}  {zip_name}"] + [
        f"{e['sha256']}  {e['archive_path']}" for e in entries_manifest
    ]
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    manifest: dict[str, Any] = {
        "project": "gnss-interference-adsb",
        "version": version,
        "generated_utc": datetime.now(UTC).isoformat(),
        "config_hash": config_hash(cfg),
        "license_code": "MIT",
        "license_data": (
            "ODbL-1.0 (adsb.lol-derived aggregates only; "
            "ADS-B Exchange tables excluded pending permission)"
        ),
        "public_tabular_source_only": PUBLIC_ALLOWED_SOURCE,
        "excluded_pending_permission": [
            "adsbx_readsb_hist tabular aggregates",
            "figures/interference_map.html (ADS-B Exchange-derived)",
        ],
        "privacy_audit": "PASS (zero ICAO hex, callsign, registration, or aircraft_key)",
        "military_excluded": True,
        "archive_filename": zip_name,
        "archive_size_bytes": zip_size,
        "archive_size_mb": round(zip_size / (1024 * 1024), 3),
        "archive_sha256": zip_sha,
        "file_count": len(entries_manifest),
        "files": entries_manifest,
    }
    write_safe_json(manifest, out_dir / "RELEASE_MANIFEST.json")
    return manifest


def main() -> None:
    """CLI entry point for open-science release packaging."""
    parser = argparse.ArgumentParser(
        description="Build privacy-audited, ODbL-clean open-science release bundle."
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    parser.add_argument("--version", type=str, default=RELEASE_VERSION, help="Release version")
    args = parser.parse_args()
    cfg = load_config(args.config)
    manifest = build_release_bundle(cfg, version=args.version)
    print(
        json.dumps(
            {
                "archive_filename": manifest["archive_filename"],
                "archive_size_mb": manifest["archive_size_mb"],
                "file_count": manifest["file_count"],
                "public_tabular_source_only": manifest["public_tabular_source_only"],
                "privacy_audit": manifest["privacy_audit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
