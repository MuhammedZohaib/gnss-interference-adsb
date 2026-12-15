# GNSS-ADS-B Study — Milestone 2 Feasibility Report 🚦 (Go / No-Go Gate)

- **Date:** 2026-12-07 (Asia/Karachi)
- **Config hash:** `77976b9fceb9` (`bbox`: `23.0–37.5°N, 60.0–80.0°E`; `H3 res 5`; `NIC < 5`; `min_aircraft = 10`)
- **Reproduce command:** `make feasibility` (Windows without GNU `make`: `mingw32-make feasibility`)
- **Machine-readable output:** [`data/processed/m2_feasibility_summary.json`](../data/processed/m2_feasibility_summary.json)

## 1. Executive Recommendation: **GO WITH NARROWED SCOPE**

The project is **scientifically viable and high-value**, with clear, geographically structured civil-aviation GNSS integrity drops visible right along the Lahore–Amritsar–Islamabad corridor and southern border airways—**provided we narrow three parts of the original scope to match real empirical data availability**:

1. **Geographic scope:** Keep the full `23.0–37.5°N, 60.0–80.0°E` bounding box for transparent coverage mapping, but narrow primary empirical claims (RQ1–RQ4) to the **well-covered Pakistan–NW India aviation corridor** (Punjab/Lahore–Amritsar–Islamabad, Sindh/Karachi, Delhi–Rajasthan–Gujarat, and Arabian Sea approaches). **Afghanistan and western Balochistan have ~0 terrestrial `adsb_icao` coverage** and must be reported explicitly as uncovered.
2. **Data-source roles for RQ1 & RQ2:**
   - **ADS-B Exchange free `readsb-hist` samples (1st of every month, 2023-01 to 2026-12):** Verified strong coverage across Pakistan and NW India, ideal for the **multi-year monthly longitudinal study (RQ1)** and monthly crisis/baseline checkpoints.
   - **`adsb.lol` daily `globe_history` (2023–2026, ODbL 1.0):** On `2025-05-01`, `adsb.lol` has **zero receivers in Pakistan and Afghanistan**, covering only the **Delhi terminal area** (`57,289` points) and Oman/UAE edge spillover. Do **not** download 124+ days of `adsb.lol` expecting Pakistan coverage; use `adsb.lol` selectively for **high-resolution daily Delhi-hub spillover analysis** (and ODbL aggregate release) unless later dates show new regional feeders.
   - **OpenSky Network Trino (pending user access approval):** Needed if you want **daily** Pakistan–NW India border coverage across the full `2025-04-15` to `2025-06-15` crisis window and `2024` baseline.
3. **Spoofing detector D4 (MLAT):** Terrestrial MLAT availability inside the bbox is **0.000%** (`adsb.lol`) to **0.016%** (ADS-B Exchange). Retain `mlat_check.py` (D4) as an opportunistic confirming detector and report MLAT sparsity honestly; rely primarily on **D1 (kinematics)**, **D2 (convergence clusters)**, **D3 (`alt_geom` vs. `alt_baro`, available on 77–89% of rows)**, and **D5 (integrity-drop + offset, aided by `gpsOkBefore`/`gpsOkLat`/`gpsOkLon`)**.

---

## 2. Empirical Coverage & Signal Quality Findings

### 2.1 Source-by-Source Summary (Real Files)

| Metric | ADS-B Exchange `2025-05-01` (1/min) | ADS-B Exchange `2025-06-01` (1/min) | `adsb.lol` `2025-05-01` (full traces) |
| --- | --- | --- | --- |
| Files / global traces scanned | 1,440 / 1,440 (0 missing) | 1,440 / 1,440 (0 missing) | 72,842 global traces |
| Total bbox observations / points | 142,875 | 140,023 | 85,981 |
| Civil `adsb_icao` obs / points | 115,917 | 130,322 | 85,251 |
| Military excluded (`dbFlags & 1`) | 650 obs (8 aircraft) | 251 obs (6 aircraft) | 730 pts (7 traces) |
| Unique civil aircraft / day | 1,386 | 1,319 | 1,027 |
| Snapshots per hour (mean [min–max]) | 5,953.1 [3,861–7,385] | 5,834.3 [4,157–7,927] | Continuous traces |
| Share with `nic` present | 100.0% | 100.0% | 25.0% (nested state dicts) |
| **Share `NIC < 5` (civil `adsb_icao`)** | **1.86%** (`2,154 / 115,917`) | **2.45%** (`3,188 / 130,322`) | **0.45%** (Delhi + Oman only) |
| Share `NIC < 5` (all civil types, unfiltered) | 20.01% *(artifact — see §2.3)* | 9.04% *(artifact — see §2.3)* | — |
| Share with `nac_p` / `alt_geom` | 80.25% / 77.38% | 91.88% / 89.21% | 25.0% nested / `[10]` present |
| Share with `gpsOkBefore` | 0.01% | 0.35% *(35× jump)* | Not in trace dict |
| **MLAT observations inside bbox** | **0 (0.000%)** | **23 (0.016%)** | **0 (0.000%)** |
| H3 res-5 occupied (civil `adsb_icao`) | 3,030 | 3,595 | 381 |
| H3 res-5 cells ≥ 10 civil aircraft | 1,477 | 1,812 | 189 |
| H3 res-5 cells ≥ 10% low-NIC (`adsb_icao`) | **122** | **169** | — |
| H3 res-4 cells ≥ 10 civil aircraft | 398 | 489 | — |

### 2.2 Sub-Regional Breakdown (Civil `adsb_icao`)

| Sub-Region | ADS-B Exchange `2025-05-01` (`adsb_icao`) | ADS-B Exchange `2025-06-01` (`adsb_icao`) | `adsb.lol` `2025-05-01` |
| --- | --- | --- | --- |
| **Pakistan core** (`24–35°N, 66–75°E`) | `21,682` obs (`1.44%` `NIC < 5`) | `22,483` obs (**`3.84%`** `NIC < 5`) | **`0` points** |
| **NW India core** (`27–34°N, 74–80°E`) | `64,410` obs (`1.78%` `NIC < 5`) | `63,560` obs (`2.15%` `NIC < 5`) | `57,289` points *(Delhi island)* |
| **Afghanistan** (`29–37.5°N, 60–71°E`) | **`0` obs** | **`1` obs** | **`0` points** |

### 2.3 Critical Data-Quality Discovery (`type == "other"` Artifact)

In ADS-B Exchange `readsb-hist`, **100.0% of civil `type == "other"` rows** (`26,294 / 26,294` on `2025-05-01`; `9,426 / 9,426` on `2025-06-01`) report `nic = 0`, `rc = 0`, `rssi = -49.5`, and omit `nac_p`. These are non-1090 MHz / external position feeds (e.g., satellite/ACARS tracks) lacking genuine ADS-B NIC fields. Without filtering to `type == "adsb_icao"`, a naive NIC indicator would falsely report 20.0% interference overall and **100.0% jamming over Afghanistan** (`3,846 / 3,846` rows on `2025-05-01`). Enforcing `type == "adsb_icao"` removes this artifact completely and reveals sharp, plausible hotspots along the Lahore–Amritsar–Islamabad corridor (Decision `D-006`).

---

## 3. Coverage and Low-NIC Maps

### 3.1 Civil ADS-B Coverage (`H3 Resolution 5`, Military Excluded)

![M2 South Asia H3 Res-5 Civil ADS-B Coverage](../figures/m2_coverage_heatmap.png)

*(Vector version: [`figures/m2_coverage_heatmap.pdf`](../figures/m2_coverage_heatmap.pdf). Note the stark contrast between ADS-B Exchange's Pakistan + NW India corridor coverage and `adsb.lol`'s Delhi-only + Oman-edge footprint.)*

### 3.2 Civil `adsb_icao` Low-NIC Share (`NIC < 5`, Cells with ≥ 10 Civil Aircraft)

![M2 South Asia Low-NIC Share Heatmap](../figures/m2_low_nic_heatmap.png)

*(Vector version: [`figures/m2_low_nic_heatmap.pdf`](../figures/m2_low_nic_heatmap.pdf). Notice the elevated low-NIC concentration around Lahore–Amritsar–Islamabad and southern border airways on `2025-06-01` relative to `2025-05-01`, with `169` vs. `122` H3 res-5 cells exceeding 10% low-NIC.)*

---

## 4. Disk-Space and Bandwidth Estimates (±25%)

All projections are grounded in measured file sizes from this session (`107.5 GB` currently free on `C:`, `47.3 GB` free on `D:`):

| Archive / Study Component | Measured Unit Size | Study Count | Raw Download Transfer (±25%) | Retained Disk Size if Bbox-Filtered Immediately (±25%) |
| --- | --- | --- | --- | --- |
| **ADS-B Exchange monthly samples** (1/min, `2023-01` to `2026-12`) | `0.77–1.57 GB/day` raw (`~1.25 GB` avg); `14.5–15.0 MB/day` bbox-filtered | 48 days | **60 GB** `[45–75 GB]` | **0.72 GB** `[0.54–0.90 GB]` |
| **`adsb.lol` Crisis 2025** (`2025-04-15` to `2025-06-15`) | `3.21–3.29 GB/day` raw; `41.1 MB/day` bbox-filtered | 62 days | **201 GB** `[151–251 GB]` | **2.55 GB** `[1.91–3.19 GB]` *(streaming extract & delete raw `.tar.*`)* |
| **`adsb.lol` Baseline 2024** (`2024-04-15` to `2024-06-15`) | `1.99–2.06 GB/day` raw; `~26 MB/day` est. bbox-filtered | 62 days | **126 GB** `[95–158 GB]` | **1.61 GB** `[1.21–2.01 GB]` *(streaming extract & delete raw `.tar.*`)* |
| **`adsb.lol` Monthly samples** (`2023–2026`) | `1.04–3.65 GB/day` (`~2.4 GB` avg) | 48 days | **115 GB** `[86–144 GB]` | **1.44 GB** `[1.08–1.80 GB]` |
| **OpenSky Trino** (bbox-filtered at server, 124 crisis+baseline days) | `TODO-VERIFY` (est. ~20–50 MB/day Parquet for South Asia bbox) | 124 days | **~4.3 GB** `[2.5–6.2 GB]` | **~4.3 GB** `[2.5–6.2 GB]` |
| **Interim / Processed Parquet + Figures** | Derived from bbox-filtered cache | Full study | — | **~3–6 GB** |

### Key Storage Takeaway
- **Retaining raw global `adsb.lol` tars** for 124–172 days would require **327–442 GB** (exceeding local free disk on `C:`/`D:` and requiring an external drive) and ~30–40 hours of broadband download at the observed ~2.3 MB/s rate.
- **Early bbox filtering at ingest** (already implemented in `adsbx_samples.py` and `adsblol.py`, deleting each day's global `.tar.*` parts once `bbox_traces.jsonl.gz` + Parquet are verified) shrinks total local disk footprint to **< 15 GB** — comfortably fitting on the existing laptop drive!

---

## 5. 🚦 Decision Gate — Scope Options for Your Approval

Please choose your preferred scope (or a combination) before I start **M3 (Ingestion pipeline and unified schema)**:

- **Option A — Recommended Narrowed Scope (OpenSky + Monthly ADS-B Exchange + Targeted `adsb.lol` Delhi):**
  1. Download all **48 monthly ADS-B Exchange 1st-of-month days** (`2023-01` to `2026-12`, ~0.72 GB cached) for RQ1 multi-year South Asia mapping and baseline validation.
  2. Once your **OpenSky academic Trino access** is approved, inspect OpenSky South Asia coverage and pull the daily **2025 crisis (`2025-04-15`–`2025-06-15`) + 2024 baseline (`2024-04-15`–`2024-06-15`)** windows for RQ2–RQ4.
  3. Pull a **targeted subset of `adsb.lol` daily archives** (e.g., peak crisis weeks `2025-04-22` to `2025-05-20` + matching 2024 weeks) specifically for high-resolution Delhi-hub trajectory analysis and ODbL aggregate release (streaming extract, dropping raw global tars to keep disk < 10 GB).
  4. Narrow geographic claims to the **Pakistan–NW India corridor** (explicitly reporting Afghanistan as uncovered) and scope D4 (MLAT) as an opportunistic confirming check.

- **Option B — ADS-B Exchange Monthly + `adsb.lol` Delhi Daily Only (No OpenSky dependency):**
  - Proceed immediately without waiting for OpenSky approval, answering RQ1 with 48 monthly ADS-B Exchange dates across Pakistan–NW India and RQ2 daily crisis resolution specifically over the Delhi terminal area (`adsb.lol`) + monthly Pakistan–NW India snapshots (`Apr 1, May 1, Jun 1, Jul 1`).

- **Option C — Full Original Plan with External Drive:**
  - Point `paths.raw_data_dir` in `config/config.yaml` to an external drive (≥ 500 GB) and download full 124-day `adsb.lol` + 48 monthly ADS-B Exchange + OpenSky once approved.
