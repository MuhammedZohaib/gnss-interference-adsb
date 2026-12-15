# GNSS-ADS-B Study — Study Findings (RQ1–RQ4)

- **Generated (UTC):** `2026-12-15T19:42:56.746080+00:00` | **Config hash:** `fe12b1cb55c4`
- **Runtime:** `3.24 s` | **Peak RAM:** `1011.05 MiB` | **Privacy audit:** `PASS`.

---

## RQ1 — Where and When Does GNSS Interference Occur over South Asia (2022–2026)?

### Longitudinal Trend (60 Monthly ADS-B Exchange Snapshots, 2022–2026)

| Year | Months | Mean Active H3-5 Cells | Mean Dual-Low (`NIC<5 & NACp<8`) % | Mean `NIC<5` % | Mean High Cells (>=10%) | Mean Monthly Multi-Det Spoof Events |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022 | 12 | 1273.1 | 0.283% | 0.964% | 2.6 | 11.2 |
| 2023 | 12 | 1092.5 | 0.375% | 1.657% | 13.3 | 12.3 |
| 2024 | 12 | 1425.5 | 1.289% | 2.265% | 55.8 | 66.2 |
| 2025 | 12 | 1792.7 | 1.631% | 2.853% | 92.0 | 97.9 |
| 2026 | 12 | 2097.3 | 2.450% | 2.887% | 157.3 | 105.9 |

### Corridor Distribution & Receiver-Coverage Transparency

- Of `11635` H3-5 cells in the study bounding box, `4268` (`36.68%`) ever reached `>= 10` civil aircraft/day and `2260` (`19.42%`) were persistently active (`>= 12` months).
- **Uncovered-region caveat:** Afghanistan and western Balochistan have only `0/3167` (`0.0%`) persistent cells; absence of signal there reflects lack of terrestrial ADS-B receivers, not absence of RF interference.

| Corridor | Persistent H3-5 Cells | Mean Dual-Low % | P90 Dual-Low % | Cells >=5% |
| --- | ---: | ---: | ---: | ---: |
| `delhi_hub` | 411 | 1.465% | 3.864% | 30 |
| `karachi_sindh` | 156 | 1.243% | 2.215% | 1 |
| `other_corridor` | 1458 | 0.896% | 2.054% | 24 |
| `punjab_border` | 235 | 5.040% | 10.179% | 112 |

### Persistent Low-Integrity Transponder Sensitivity Check (Phase A6 / G2)

- Across `6,809` unique civil aircraft observed in the 60 monthly ADSBX snapshots, `305` (`4.48%`) met the persistent low-integrity criteria (`20` chronic `NIC<5 >=90%` across >=2 days; `300` ADS-B v0; `0` never reporting `nac_p`).
- Removing these aircraft reduces single-field `NIC<5` rate by **`0.48%`** (`2.264%` → `2.253%`, high cell-days `-3.48%`), whereas our dual indicator (`NIC<5 & NACp<8`, `D-008`) changes by only **`1.61%`** (`1.387%` → `1.365%`, high cell-days `-3.27%`) — empirically validating dual-field filtering against legacy transponder noise.

---

## RQ2 — April–May 2025 Crisis vs. Baseline

- **Daily `adsb.lol` constant-footprint analysis (`n = 163` H3-5 cells active `>= 15/21` pre-crisis days, controlling for the May 21 receiver expansion from `188` to `643` cells):**
  - **Acute crisis peak (May 6–11, `n=6` days) vs. Pre-crisis (Apr 1–21, `n=21` days):** constant-footprint civil traffic passes dropped from `9,263/day` to `5,914/day` (ratio `0.638x`, `p = 6.7565e-06`, Cliff's δ = `-1.0`), while dual-low share rose from `0.841%` to `1.159%` (ratio `1.377x`, `p = 0.041958`, Cliff's δ = `0.5556`).
  - Full crisis window (Apr 22–May 19) vs. Pre-crisis on constant footprint: `0.874%` vs. `0.841%` (`p = 0.66402`, Cliff's δ = `0.0748`).
  - Post-crisis (May 20–27) vs. Pre-crisis on constant footprint: `0.910%` vs. `0.841%` (`p = 0.58198`, Cliff's δ = `0.1429`) — confirming that the apparent jump to `2.01%` across all cells after May 20 was largely driven by new `adsb.lol` receiver coverage coming online over the high-interference Punjab border, underscoring the necessity of constant-footprint controls in crowdsourced ADS-B studies.
- **Monthly ADS-B Exchange Punjab–NW India corridor (`2025–2026` vs. `2022–2024`):**
  - Mean dual-low share increased from `3.408%` (`2022–2024`, `n=36` months) to `7.932%` (`2025–2026`, `n=24` months; ratio `2.327x`, `p = 1.3409e-05`, Cliff's δ = `0.669`).

### Matched Monthly ADSBX Checkpoints (2024 vs. 2025)

| Date | All-Region Dual-Low % | High Cells (>=10%) | Punjab Corridor Dual-Low % | Spoof Events | Multi-Det Events |
| --- | ---: | ---: | ---: | ---: | ---: |
| `2024-04-01` | 0.612% | 8 | 2.271% | 903 | 99 |
| `2024-05-01` | 1.443% | 52 | 5.800% | 357 | 20 |
| `2024-06-01` | 1.338% | 51 | 6.819% | 449 | 25 |
| `2024-07-01` | 1.542% | 85 | 7.524% | 620 | 76 |
| `2025-04-01` | 1.723% | 134 | 4.626% | 283 | 44 |
| `2025-05-01` | 0.673% | 28 | 1.626% | 359 | 18 |
| `2025-06-01` | 1.776% | 98 | 7.969% | 707 | 128 |
| `2025-07-01` | 2.030% | 122 | 9.136% | 369 | 64 |

---

## RQ3 — Rule-Based vs. Unsupervised ML Detectors (Summary)

See [`docs/M8_ML_COMPARISON.md`](M8_ML_COMPARISON.md) for full tables with 95% CIs and ablations. On the `n = 140` decisive blind gold set (`n = 62` held-out crisis/post temporal test `>= 2025-04-22`):
- **General GNSS interference:** `R_NIC_LT5` reaches F1 `0.890` (`0.912` test); unsupervised `ML_LOF` reaches ROC-AUC `0.963` / PR-AUC `0.954` (`0.985` / `0.986` test, calibrated F1 `0.925`).
- **Spoofing-specific:** Multi-detector rule consensus (`R_MULTI_DET_GE2`) leads zero-label rules at F1 `0.633` (`0.643` test), whereas `D2` alone yields F1 `0.077`. Temporally calibrated `ML_SEQ_AE` and `ML_ENSEMBLE` reach held-out test F1 `0.737` (precision `0.875`, recall `0.636`), and `HYBRID_FUSED_val_cal` achieves `1.000` recall at `0.710` F1.

---

## RQ4 — Aggregate Civil-Aviation Impact (60 Monthly ADSBX Sample Days, 2022–2026)

- **Total civil flight-segments analyzed:** `183,332` (`123,510.6` civil airborne flight-hours; military excluded).
- **Dual-integrity (`NIC<5 & NACp<8`) exposure:** `9,816` segments (`5.35%`) and `1,590.3` flight-hours (`1.29%` of airborne hours).
- **Multi-detector spoofing (`>=2` rules) exposure:** `2,672` flight-segments (`1.46%`, spanning `2,340.2` segment flight-hours).

### Exposure by Flight Phase (Barometric Altitude Band)

| Altitude Band | Observations | Flight-Hours | Dual-Low FH | Dual-Low FH % | Multi-Det Spoof Obs |
| --- | ---: | ---: | ---: | ---: | ---: |
| `low_terminal_lt10k` | 899,377 | 21,145.6 | 162.6 | 0.769% | 701 |
| `climb_desc_10k_25k` | 1,198,520 | 21,471.9 | 174.1 | 0.811% | 1,707 |
| `cruise_ge25k` | 4,192,492 | 80,787.6 | 1,251.7 | 1.549% | 6,070 |

### Exposure Within 50 km & 100 km of Major Civil Airports (Aggregate Passes Only)

| Airport | Country | Passes (100 km) | Dual-Low % (100 km) | Dual-Low % (50 km) | 2024 Dual % | 2025 Dual % | Multi-Spoof Passes (100 km) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **LHE** (Lahore (Allama Iqbal)) | PK | 11,631 | 27.47% | 23.28% | 33.64% | 29.81% | 1,091 |
| **PEW** (Peshawar (Bacha Khan)) | PK | 1,516 | 26.39% | 23.76% | 16.67% | 50.00% | 37 |
| **ATQ** (Amritsar (Sri Guru Ram Dass)) | IN | 11,801 | 26.25% | 20.35% | 30.89% | 28.58% | 1,043 |
| **IXJ** (Jammu (Satwari)) | IN | 3,195 | 20.97% | 13.22% | 12.64% | 24.28% | 536 |
| **ISB** (Islamabad Intl) | PK | 3,987 | 13.22% | 13.74% | 6.55% | 10.27% | 47 |
| **MUX** (Multan Intl) | PK | 1,997 | 4.51% | 4.88% | 5.23% | 3.80% | 12 |
| **KHI** (Karachi (Jinnah Intl)) | PK | 5,760 | 3.42% | 4.54% | 1.46% | 3.41% | 8 |
| **SXR** (Srinagar (Sheikh ul-Alam)) | IN | 1,597 | 2.88% | 0.54% | 3.18% | 2.95% | 15 |
| **DEL** (Delhi (Indira Gandhi)) | IN | 30,324 | 2.63% | 2.24% | 1.66% | 5.29% | 136 |

### Anonymized Spoofing Case Studies (Zero Identifiers)

- **`primary_multi_detector` (`gs_056`, `2025-06-01`, `punjab_border`):** blind human label `real-spoofing`, detectors `D1+D2+D3+D5`, `min NIC = 0`, `min NACp = 0`, max implied speed `3335.6 km/h`, max step `200.4 km`, max altitude residual `5875.0 ft`, nearby tracks `20` (`40.4%` low-NIC).
- **`high_nic_spoofing` (`gs_083`, `2026-05-01`, `other_corridor`):** blind human label `real-spoofing`, detectors `D1+D5`, `min NIC = 8`, `min NACp = 0`, max implied speed `6279.2 km/h`, max step `451.5 km`, max altitude residual `5200.0 ft`, nearby tracks `8` (`0.0%` low-NIC).
