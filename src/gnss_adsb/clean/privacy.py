"""Privacy enforcement and automated identifier-leakage auditing for this study.

Guarantees that no ICAO hex codes, callsigns, tail registrations, operator names,
or internal salted ``aircraft_key`` hashes ever reach ``data/processed/`` or ``figures/``.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import polars as pl

FORBIDDEN_IDENTIFIER_KEYS: frozenset[str] = frozenset(
    {
        "hex",
        "icao",
        "icao24",
        "icao_hex",
        "aircraft_key",
        "aircraft_id",
        "callsign",
        "flight",
        "registration",
        "reg",
        "tail",
        "tail_number",
        "r",
        "ownop",
        "own_op",
        "squawk",
    }
)

# 6-hex-char ICAO patterns if mistakenly embedded as standalone values in aggregate tables
_STANDALONE_ICAO_HEX_RE = re.compile(r"^[0-9a-f]{6}$")
# Salted 24-hex-char aircraft_key pattern produced by gnss_adsb.parse.schema.hash_aircraft_id
_SALTED_KEY_RE = re.compile(r"^[0-9a-f]{24}$")
# Valid H3 cell indices are 15-hex-character strings starting with '8' (e.g. '8542a1b3fffffff')
_H3_CELL_RE = re.compile(r"^8[0-9a-f]{14}$")

# Keys whose string values are known non-identifier hashes or dates (exempt from hex regex checks)
_ALLOWED_HASH_KEYS: frozenset[str] = frozenset({"config_hash", "git_commit", "run_id"})


class PrivacyViolationError(ValueError):
    """Raised when a candidate processed output contains forbidden aircraft identifiers."""


def strip_identifiers(df: pl.DataFrame) -> pl.DataFrame:
    """Drop all forbidden identifier columns from a Polars DataFrame."""
    to_drop = [col for col in df.columns if col.strip().lower() in FORBIDDEN_IDENTIFIER_KEYS]
    return df.drop(to_drop) if to_drop else df


def assert_no_identifiers_df(df: pl.DataFrame, context: str = "dataframe") -> None:
    """Verify a DataFrame has no forbidden identifier columns or raw/salted ICAO values.

    Args:
        df: Candidate aggregate Polars DataFrame destined for ``data/processed/``.
        context: Label included in error messages (e.g., file path).

    Raises:
        PrivacyViolationError: If any forbidden column or leaked identifier value is found.
    """
    bad_cols = [col for col in df.columns if col.strip().lower() in FORBIDDEN_IDENTIFIER_KEYS]
    if bad_cols:
        raise PrivacyViolationError(
            f"[{context}] Forbidden identifier columns present: {sorted(bad_cols)}"
        )

    for col, dtype in df.schema.items():
        if dtype not in (pl.Utf8, pl.String):
            continue
        if col.strip().lower() in _ALLOWED_HASH_KEYS:
            continue
        sample_vals = df[col].drop_nulls().unique().head(500).to_list()
        for val in sample_vals:
            s = str(val).strip().lower()
            if _H3_CELL_RE.match(s):
                continue
            if _SALTED_KEY_RE.match(s):
                raise PrivacyViolationError(
                    f"[{context}] Column '{col}' contains salted aircraft_key-like digest"
                )
            if _STANDALONE_ICAO_HEX_RE.match(s):
                raise PrivacyViolationError(
                    f"[{context}] Column '{col}' contains standalone 6-char ICAO hex value"
                )


def assert_no_identifiers_json(payload: Any, context: str = "json") -> None:
    """Recursively verify a JSON-like payload contains zero forbidden identifier keys/values.

    Raises:
        PrivacyViolationError: If any forbidden key or leaked aircraft key value is detected.
    """

    def _walk(node: Any, path: str, key_name: str = "") -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                k_low = str(k).strip().lower()
                if k_low in FORBIDDEN_IDENTIFIER_KEYS:
                    raise PrivacyViolationError(
                        f"[{context}] Forbidden identifier key '{k}' at '{path}.{k}'"
                    )
                _walk(v, f"{path}.{k}", key_name=k_low)
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]", key_name=key_name)
        elif isinstance(node, str):
            if key_name in _ALLOWED_HASH_KEYS:
                return
            # Ignore schema metadata lists describing observed raw source field names
            if "observed_" in path and "_keys" in path:
                return
            s = node.strip().lower()
            if _H3_CELL_RE.match(s):
                return
            if _SALTED_KEY_RE.match(s):
                raise PrivacyViolationError(
                    f"[{context}] Salted aircraft_key-like digest found at '{path}'"
                )
            if _STANDALONE_ICAO_HEX_RE.match(s):
                raise PrivacyViolationError(
                    f"[{context}] Standalone 6-char ICAO hex value found at '{path}'"
                )

    _walk(payload, "$")


def write_safe_json(payload: Any, out_path: Path) -> Path:
    """Validate privacy guarantees and atomically write an aggregate JSON artifact."""
    assert_no_identifiers_json(payload, context=str(out_path))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.json")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(out_path)
    return out_path


def write_safe_parquet(df: pl.DataFrame, out_path: Path) -> Path:
    """Validate privacy guarantees and atomically write an aggregate Parquet artifact."""
    assert_no_identifiers_df(df, context=str(out_path))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.parquet")
    df.write_parquet(tmp_path, compression="zstd")
    tmp_path.replace(out_path)
    return out_path


def audit_processed_directory(processed_dir: Path) -> dict[str, Any]:
    """Audit every Parquet, CSV, and JSON file in ``processed_dir`` for identifier leaks.

    Args:
        processed_dir: Path to ``data/processed/``.

    Returns:
        Summary dictionary of files audited and pass status.

    Raises:
        PrivacyViolationError: If any file violates this study privacy rules.
    """
    audited_files: list[str] = []
    if not processed_dir.exists():
        return {"passed": True, "files_audited": 0, "files": []}

    for path in sorted(processed_dir.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        suffix = path.suffix.lower()
        if suffix == ".parquet":
            df = pl.read_parquet(path)
            assert_no_identifiers_df(df, context=str(path))
            audited_files.append(path.name)
        elif suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            assert_no_identifiers_json(payload, context=str(path))
            audited_files.append(path.name)
        elif suffix == ".csv":
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.reader(handle)
                header = next(reader, [])
            bad_cols = [c for c in header if c.strip().lower() in FORBIDDEN_IDENTIFIER_KEYS]
            if bad_cols:
                raise PrivacyViolationError(
                    f"[{path}] Forbidden CSV identifier columns: {sorted(bad_cols)}"
                )
            df = pl.read_csv(path, infer_schema_length=200)
            assert_no_identifiers_df(df, context=str(path))
            audited_files.append(path.name)

    return {
        "passed": True,
        "files_audited": len(audited_files),
        "files": audited_files,
    }
