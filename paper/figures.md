# Publication Figures and Interactive Map Index

All eight publication figures (six main-text figures and two appendix figures; vector PDF and 300 DPI PNG using the Okabe–Ito color-blind-safe palette) and the aggregate-only interactive HTML hotspot map are regenerated from processed outputs with a single command:

```bash
make figures
```

All figures contain zero aircraft identifiers (no ICAO hex codes, callsigns, registrations, or salted track keys) and exclude database-flagged military aircraft.

---

## Main-Text Figures

### Figure 1 — ADS-B Receiver Coverage and Persistent Dual-Integrity Hotspots
- **Files:** `paper/figures/coverage_hotspots.pdf`, `figures/coverage_hotspots.{pdf,png}`
- **Summary:** Active sampled days (of 60 ADS-B Exchange days, 2022–2026) per H3 resolution-5 cell (`>= 10` civil aircraft/day), marking Afghanistan and western Balochistan as uncovered (`0 / 3,167` persistent cells), alongside mean dual-low shares (`NIC < 5` and `NACp < 8`) for persistent cells (`>= 12` active days).

### Figure 2 — Footprint-Controlled Longitudinal Evolution and Normalized Candidate Event Rate (2022–2026)
- **Files:** `paper/figures/longitudinal_trend.pdf`, `figures/longitudinal_trend.{pdf,png}`
- **Summary:** (a) Constant-footprint (`n = 649` cells) dual-low share across 60 sampled days (`0.34%` in 2022 to `1.55%` in 2026, `4.6x`), May 2024 step-change fit (`0.36%` pre to `1.46%` post, Pettitt `p < 1e-9`), and uncontrolled all-cells share (`0.30%` to `2.49%`, `8.5x`); (b) Multi-detector candidate events per 1,000 civil flight-hours by year with 95% monthly bootstrap confidence intervals (constant footprint `4.1` to `20.5`, `5.0x`; all cells `7.0` to `37.5`, `5.4x`).

### Figure 3 — April–May 2025 Crisis: Constant-Footprint Daily Series and Raw Affected Pass Counts
- **Files:** `paper/figures/crisis_2025.pdf`, `figures/crisis_2025.{pdf,png}`
- **Summary:** (a) Daily `adsb.lol` series (`57` days, April 1–May 27, 2025) comparing constant-footprint (`n = 163` cells in the Delhi hub and western edge, zero Punjab border cells) dual-low share, uncontrolled all-cells share, civil traffic volume (`-36.2%` during May 6–11), and the May 21 feeder jump (`188 -> 643` cells); (b) Daily raw dual-low pass counts inside the constant footprint (`77.9/day` pre-crisis vs. `67.7/day` during May 6–11) and fixed pre-crisis cell-weighted share (`0.84%` vs. `1.04%`, block permutation `p = 0.27`).

### Figure 4 — Rule-Based vs. Machine Learning Detector Comparison on Held-Out Test Set
- **Files:** `paper/figures/detector_comparison.pdf`, `figures/detector_comparison.{pdf,png}`
- **Summary:** Held-out temporal test F1 scores (`date >= 2025-04-22`, `n = 110` decisive items) with 95% bootstrap confidence intervals for (a) Any GNSS interference (`53` positives) and (b) Spoofing-specific detection (`17` positives), separating uncalibrated rules, pre-crisis calibrated rules, uncalibrated quantile-threshold ML, and pre-crisis calibrated ML.

### Figure 5 — Identifier-Free Multi-Channel Spoofing Case Study
- **Files:** `paper/figures/case_study.pdf`, `figures/case_study.{pdf,png}`
- **Summary:** Relative-distance (`km`) trajectory of a climbing civil flight (`2,075` to `40,000 ft`, zero coordinates, zero exact date, zero identifiers) showing a `3.6 min` reception gap, a `200.4 km` (`3,336 km/h`) jump, reported ground speed collapsing to `~109 km/h`, a `5,875 ft` geometric–barometric altitude residual, fluctuating `NIC` recovery, and `40.4%` low-NIC nearby aircraft observations.

### Figure 6 — Civil Aviation Exposure by Airport Proximity and Altitude Band
- **Files:** `paper/figures/aviation_exposure.pdf`, `figures/aviation_exposure.{pdf,png}`
- **Summary:** (a) Annual dual-low pass shares within `100 km` of nine major civil airports in 2024, 2025, and 2026 (annotating Peshawar small sample counts `n = 6` in 2024 and `n = 2` in 2025, and noting `98%` pass overlap between Lahore and Amritsar); (b) Dual-low pass shares within `50 km` split between approach/departure altitudes (`<10,000 ft`) and overflights (`>=10,000 ft`).

---

## Appendix Figures

### Figure A1 — External Comparison and Persistent Low-Integrity Transponder Sensitivity
- **Files:** `paper/figures/baseline_comparison.pdf`, `figures/baseline_comparison.{pdf,png}`
- **Summary:** (a) Median daily Pearson `r`, Spearman `rho`, and high-severity (`>= 10%`) Jaccard overlap comparing this study against GPSJAM (`n = 58` days, which shares ADS-B Exchange source data) and `noise-floor` (`n = 15` days); (b) Sensitivity of 60-day weighted shares to excluding `305` (`4.5%`) persistent low-integrity civil aircraft.

### Figure A2 — Leave-One-Out Feature-Group Ablation
- **Files:** `paper/figures/feature_ablation.pdf`, `figures/feature_ablation.{pdf,png}`
- **Summary:** Change in PR-AUC with 95% paired bootstrap confidence intervals (`n = 230` decisive items) when dropping integrity, kinematic, altitude, or area-context feature groups from Isolation Forest and Local Outlier Factor models.

---

## Interactive Aggregate Map (Repository Companion)
- **File:** `figures/interference_map.html`
- **Description:** Interactive Plotly Carto Positron choropleth of persistent H3 resolution-5 dual-integrity shares (`>= 12` active days, 2022–2026) with major civil airport markers. Aggregate cell statistics only.
