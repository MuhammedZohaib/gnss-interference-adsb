# GNSS-ADS-B Study — Data Card

> **Rule 3 (Inspect before assuming):** Every field name, schema structure, and
> coverage number below was observed directly from downloaded sample files in M2
> (`data/processed/m2_feasibility_summary.json`, config hash `77976b9fceb9`).

## 1. Sources

| Source | Access Method | Verified Availability | Observed Coverage in Study BBox (`23–37.5°N, 60–80°E`) | Status |
| --- | --- | --- | --- | --- |
| ADS-B Exchange (`readsb-hist` samples) | Free 1st-of-month snapshots (`samples.adsbexchange.com/readsb-hist/YYYY/MM/DD/HHMMSSZ.json.gz`), sampled 1/min (1,440 files/day) | Verified HTTP 200 for `2023/01/01` through `2026/12/01` (48 monthly dates) | Strong over NW India, Lahore–Islamabad, Karachi–Sindh, and Arabian Sea (`3,030`–`3,595` H3 res-5 cells; `1,477`–`1,812` cells ≥10 civil `adsb_icao` aircraft); **near-zero over Afghanistan** | Inspected (`2025-05-01`, `2025-06-01`) |
| `adsb.lol` (`globe_history_YYYY` GitHub releases) | Daily split tar archives (`vYYYY.MM.DD-planes-readsb-prod-0.tar.aa`, `.ab`, ...), streamed via `MultiPartReader` | Verified repos `globe_history_2023` through `globe_history_2026` (`1.04`–`3.65` GB/day raw) | **Very sparse:** Delhi terminal area + Oman/UAE western edge only (`381` H3 res-5 cells; `0` points in Pakistan core, `0` in Afghanistan, `0` MLAT) | Inspected (`2025-05-01`) |
| OpenSky Network (Trino via `pyopensky`) | Authenticated academic Trino queries with `bounds=(60.0, 23.0, 80.0, 37.5)` | Downloader implemented & unit-tested; **not yet queried** | `TODO-VERIFY` (pending user confirmation of OpenSky academic Trino access) | Pending access approval |

## 2. Licences and Terms

- **`adsb.lol`:** Derived aggregate outputs are released under **ODbL 1.0** (`LICENSE-DATA`), crediting `adsb.lol`.
- **ADS-B Exchange:** Raw samples are excluded from git (`data/raw/` gitignored) and used under ADS-B Exchange sample archive terms (`TODO-VERIFY` exact terms link/citation before M11 release). Only non-identifiable regional aggregates are published.
- **OpenSky Network:** Raw data remain excluded from git and subject to OpenSky Network academic terms (`TODO-VERIFY` upon access approval).

## 3. Actual Observed Schemas

### 3.1 ADS-B Exchange `readsb-hist` (`2025-05-01` & `2025-06-01`)
- **Transport quirk observed:** Endpoint URLs end in `.json.gz` and return `Content-Encoding: gzip`, which `httpx` transparently decompresses to plain UTF-8 JSON (~5.3–6.2 MB uncompressed vs. ~0.81–0.98 MB compressed on wire). `adsbx_samples.py` handles both gzipped (`0x1f 0x8b`) and already-decompressed payloads.
- **Top-level JSON keys (3):** `now` (Unix epoch float), `messages` (int), `aircraft` (list of dicts).
- **Observed `aircraft` keys (59):**
  `acas_ra`, `alert`, `alt_baro`, `alt_geom`, `baro_rate`, `calc_track`, `category`, `dbFlags`, `emergency`, `flight`, `geom_rate`, `gpsOkBefore`, `gpsOkLat`, `gpsOkLon`, `gs`, `gva`, `hex`, `ias`, `lastPosition`, `lat`, `lon`, `mach`, `mag_heading`, `messages`, `mlat`, `nac_p`, `nac_v`, `nav_altitude_fms`, `nav_altitude_mcp`, `nav_heading`, `nav_modes`, `nav_qnh`, `nic`, `nic_baro`, `oat`, `r`, `rc`, `roll`, `rr_lat`, `rr_lon`, `rssi`, `sda`, `seen`, `seen_pos`, `sil`, `sil_type`, `spi`, `squawk`, `t`, `tas`, `tat`, `tisb`, `track`, `track_rate`, `true_heading`, `type`, `version`, `wd`, `ws`.
- **Observed `type` values inside bbox:** `adsb_icao`, `other`, `mlat`, `mode_s`, `adsb_icao_nt`, `adsb_other`.
- **Critical `type == "other"` artifact observed:** 100.0% of civil `type == "other"` rows (`26,294 / 26,294` on `2025-05-01`; `9,426 / 9,426` on `2025-06-01`) have `nic == 0`, `rc == 0`, `rssi == -49.5`, and missing `nac_p`. These represent non-1090 MHz/synthetic position feeds rather than ADS-B integrity drops and **must be excluded** from NIC-based jamming metrics (`type == "adsb_icao"` filter).
- **GPS-loss helper fields observed:** `gpsOkBefore`, `gpsOkLat`, `gpsOkLon` appear on `0.01%` (`2025-05-01`) and `0.35%` (`2025-06-01`) of bbox rows — directly useful for Detector D5.
- **Military flag (`dbFlags`):** Integer bitmask verified from `readsb`/`tar1090` documentation and observed in sample files (`{1, 4, 8}` globally): bit `0` (`dbFlags & 1 != 0`) = military, bit `1` (`2`) = interesting, bit `2` (`4`) = PIA, bit `3` (`8`) = LADD.

### 3.2 `adsb.lol` `globe_history_2025` (`v2025.05.01-planes-readsb-prod-0`)
- **Archive layout:** Split uncompressed `.tar` parts (`.tar.aa` 2,000.0 MB + `.tar.ab` 1,294.9 MB = 3,294.9 MB total; `72,842` global `traces/XX/trace_full_*.json` members, each individually gzipped inside the tar).
- **Observed trace top-level JSON keys (10):** `dbFlags`, `desc`, `icao`, `noRegData`, `ownOp`, `r`, `t`, `timestamp`, `trace`, `year`.
- **Observed `trace` point array schema:** Every point inside the bbox has length **14**:
  - `[0]` (`float`): seconds offset from `timestamp`
  - `[1]` (`float`): latitude (°N)
  - `[2]` (`float`): longitude (°E)
  - `[3]` (`int | str`): barometric altitude (`ft` or `"ground"`)
  - `[4]` (`float | None`): ground speed (kt)
  - `[5]` (`float | None`): track angle (deg)
  - `[6]` (`int`): trace bitflags
  - `[7]` (`int | None`): vertical rate (ft/min)
  - `[8]` (`dict | None`): nested readsb aircraft state snapshot (present on `21,517 / 85,981` = `25.0%` of bbox points; median spacing `18.17 s`, mean `33.24 s` vs. `3.93 s` median between all trace points); observed keys (34): `alert`, `alt_geom`, `baro_rate`, `category`, `emergency`, `flight`, `geom_rate`, `gva`, `ias`, `mach`, `mag_heading`, `nac_p`, `nac_v`, `nav_altitude_fms`, `nav_altitude_mcp`, `nav_heading`, `nav_modes`, `nav_qnh`, `nic`, `nic_baro`, `rc`, `roll`, `sda`, `sil`, `sil_type`, `spi`, `squawk`, `tas`, `track`, `track_rate`, `true_heading`, `type`, `version`, `wd`, `ws`
  - **Parser audit finding (`2026-12-08`, `D-012`):** Auditing `500` raw `adsb.lol` traces (`145,100` `pt[8]` dicts) confirmed `nic` was never omitted inside `pt[8]` (`10,785` = `7.4%` explicit `nic == 0`, of which `5,568` still carried `alt_geom`), while `nac_p` was absent on `6,966` (`4.8%`) of `pt[8]` dicts and explicit `0` on `2,791` (`1.9%`). Neither `readsb_trace.py` nor `cloud_ingest.ipynb` ever defaulted absent fields to `0` (`75.0%` `nic` null / `75.4%` `nac_p` null across `5,278,738` rows). To preserve continuity without fabricating stale values, `parse_readsb_trace_object` now carries forward each integrity field (`nic`, `nac_p`, `rc`, `sil`, `version`) independently only within **`<= 30 s`** (`config.yaml: parsing.trace_integrity_carry_forward_sec`) and leaves values strictly `null` beyond `30 s` or when absent — reducing `adsblol_trace` `nic` null share from `75.0%` to `18.6%` (`nac_p` `75.4%` → `19.6%`) while keeping `nic == 0` proportional (`0.31%` → `0.99%` of all rows, i.e., `1.21%` of non-null rows).
  - `[9]` (`str`): message source type (100% `"adsb_icao"` across all `85,981` bbox points; `0` `"mlat"`)
  - `[10]` (`int | None`): geometric altitude (`ft`)
  - `[11]` (`int | None`): geometric vertical rate (`ft/min`)
  - `[12]` (`int | None`): indicated airspeed (`ias`, kt; verified against nested state dict `[8]["ias"]` in M3)
  - `[13]` (`float | None`): roll angle (`roll`, deg rounded to 0.1; verified against nested state dict `[8]["roll"]` in M3)

### 3.3 OpenSky Network State Vectors
- `TODO-VERIFY`: Inspect real schema once user confirms OpenSky academic Trino access approval.

## 4. Coverage Statistics (M2 Feasibility Samples)

| Metric | ADS-B Exchange `2025-05-01` (1/min) | ADS-B Exchange `2025-06-01` (1/min) | `adsb.lol` `2025-05-01` (full traces) |
| --- | --- | --- | --- |
| Snapshots / global traces scanned | 1,440 / 1,440 (0 missing) | 1,440 / 1,440 (0 missing) | 72,842 global traces |
| Raw archive / wire size | 1.57 GB | 1.45 GB | 3.29 GB |
| Bbox-filtered cached size | 14.54 MB | 15.04 MB | 41.10 MB |
| Total bbox observations / points | 142,875 | 140,023 | 85,981 |
| Civil `adsb_icao` obs / points | 115,917 | 130,322 | 85,251 |
| Military obs / traces excluded (`dbFlags & 1`) | 650 obs (8 aircraft) | 251 obs (6 aircraft) | 730 pts (7 traces) |
| Unique civil aircraft / day | 1,386 | 1,319 | 1,027 (Delhi + Oman edge) |
| Snapshots/hr (mean [min–max]) | 5,953.1 [3,861–7,385] | 5,834.3 [4,157–7,927] | N/A (continuous traces) |
| Share with `nic` present | 100.0% | 100.0% | 25.0% (nested dict points only) |
| Share `nic < 5` (all civil types — raw) | 20.01% *(inflated by `other`)* | 9.04% *(inflated by `other`)* | — |
| Share `nic < 5` (civil `adsb_icao` only) | **1.86%** | **2.45%** | **0.45%** *(Delhi/Oman only)* |
| Share with `nac_p` / `alt_geom` | 80.25% / 77.38% | 91.88% / 89.21% | 25.0% nested / `[10]` present |
| MLAT points inside bbox | **0 (0.000%)** | **23 (0.016%)** | **0 (0.000%)** |
| H3 res-5 cells occupied (civil `adsb_icao`) | 3,030 | 3,595 | 381 |
| H3 res-5 cells ≥ 10 civil aircraft | 1,477 | 1,812 | 189 |
| H3 res-5 cells ≥ 10% low-NIC (`adsb_icao`) | 122 | 169 | — |
| H3 res-4 cells ≥ 10 civil aircraft | 398 | 489 | — |

## 5. Known Biases and Limitations

- **Geographic receiver gaps:** Terrestrial `adsb_icao` coverage is dense over NW India (Delhi–Amritsar–Rajasthan–Gujarat) and moderate-to-strong along eastern/southern Pakistan (Lahore, Islamabad, Karachi), but **effectively zero over Afghanistan and western Balochistan**.
- **Cross-source asymmetry & receiver-network drift:** `adsb.lol` lacks terrestrial feeders in Pakistan and Afghanistan during April–May 2025, covering mainly the Delhi hub and Oman edge until `2025-05-21`, when active H3-5 cells jumped from `188` to `643` as new coverage came online over the Punjab border. All crisis before/during/after tests in M9 therefore control for receiver-network drift using a constant-footprint subset (`n = 163` cells active `>= 15/21` pre-crisis days).
- **`adsb.lol` trace integrity carry-forward (`D-012`):** Raw `adsb.lol` trace points include nested `pt[8]` integrity dictionaries on only `25.0%` of points. The parser carries forward `nic`, `nac_p`, `rc`, `sil`, and `version` independently only within a configurable `<= 30 s` window (`parsing.trace_integrity_carry_forward_sec: 30.0`), leaving absent/stale values strictly `null` (never defaulted to `0`). This reduces `adsblol_trace` `nic` null rate from `75.0%` to `18.6%` while preserving true nulls.
- **MLAT scarcity:** Crowdsourced MLAT requires ≥4 time-synchronized receivers; MLAT coverage inside the study bbox is `0.000%` (`adsb.lol`) to `0.016%` (ADS-B Exchange).
- **Non-ADS-B `type == "other"` rows:** Always report `nic = 0` in ADS-B Exchange `readsb-hist`; failing to filter to `type == "adsb_icao"` severely overstates interference (e.g., 20.0% vs. 1.86% on `2025-05-01`, and 100% false-positive jamming over Afghanistan).
- **No direct RF measurements:** Integrity flags reflect onboard GNSS/FMS state, not ground RF spectrum captures.

## 6. Privacy Filtering and Military Exclusion

- **Identifier removal:** Salted hashes (`aircraft_key`) are used internally only for deduplication and track-level spoofing detection (`M3`–`M8`) and are stripped before any file enters `data/processed/`, `figures/`, or public releases (`src/gnss_adsb/clean/privacy.py`, verified by automated tests in M2, M4, and M11).
- **Military exclusion & QA funnel (full 117-partition Option B corpus — 60 monthly ADS-B Exchange `2022-01`–`2026-12` + 57 daily `adsb.lol` `2025-04-01`–`2025-05-27`; full breakdown in `docs/M4_QA_REPORT.md`):**
  - Total rows inspected: `13,545,036`
  - Invalid coords/timestamps excluded: `0` (`0.00%`)
  - Duplicate rows excluded: `59,214` (`0.44%`)
  - On-ground rows excluded (`on_ground == True`): `758,081` (`5.60%`)
  - Military rows excluded (`(db_flags & 1) != 0`): `74,967` (`0.55%`)
  - Civil airborne rows retained: `12,652,774` (`93.41%`), comprising `11,503,555` genuine `adsb_icao`, `1,139,725` flagged `type == "other"` (excluded from NIC metrics per `D-006`), and `4,706` MLAT rows.

## 7. Release Format

- Public dataset release (`make release`, Zenodo deposit `v0.1.0`): versioned ZIP archive (`data/release/gnss_adsb_aggregates_v0.1.0.zip`) accompanied by `data/release/SHA256SUMS.txt` and `data/release/RELEASE_MANIFEST.json`.
- Contains strictly identifier-free aggregate Parquet + CSV files keyed by H3 cell (`resolution 5` and sensitivity `resolution 4`) and UTC hour/day (`jamming_daily_h3_res5`, `jamming_daily_h3_res4`, `jamming_hourly_h3_res5`, `spoofing_events`), the identifier-free blind gold set (`sample_manifest.csv`, `labels_round1.csv`), experiment metric JSONs (`m4`–`m9`), documentation (`DATA_CARD.md`, `LABEL_PROTOCOL.md`, `FINDINGS.md`, `M8_ML_COMPARISON.md`), and the aggregate-only interactive HTML hotspot map (`figures/interference_map.html`).
- Zero ICAO hex codes, zero callsigns, zero registrations, zero `aircraft_key` hashes, and zero individual trajectories (verified automatically by `src/gnss_adsb/clean/privacy.py` and `tests/test_release.py`).
- Accompanied by `LICENSE` (MIT for code) and `LICENSE-DATA` (ODbL 1.0 crediting `adsb.lol` for `adsb.lol`-derived aggregates).
