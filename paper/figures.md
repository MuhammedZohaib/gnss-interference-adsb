# Publication Figures and Interactive Map Index

All eight publication figures (six main-text figures and two appendix figures; vector PDF and 300 DPI PNG at exact JOAS text width `5.59 in`, minimum text size `>= 7 pt`, using the Okabe–Ito color-blind-safe palette) and the aggregate-only interactive HTML hotspot map are regenerated from processed outputs with:

```bash
make figures
```

In a clean clone containing only the public Zenodo release archive, six figures (Figures 2, 3, 4, 6, A1, and A2) reproduce directly from the included JSON summaries and `adsb.lol` aggregates; Figure 1, Figure 5, and `figures/interference_map.html` require the ADS-B Exchange daily grid or interim per-event trajectory cache. All figures contain zero aircraft identifiers and exclude database-flagged military aircraft.

---

## Main-Text Figures

### Figure 1 — ADS-B Receiver Coverage and Persistent Dual-Integrity Hotspots
- **Files:** `paper/figures/coverage_hotspots.pdf`, `figures/coverage_hotspots.{pdf,png}`
- **Summary:** Active sampled days (of 60 ADS-B Exchange days, 2022–2026) per H3 resolution-5 cell (`>= 10` civil aircraft/day), with coastlines, approximate borders, and major airport labels including Amritsar (`ATQ`), alongside mean dual-low shares (`NIC < 5` and `NACp < 8`) for persistent cells (`>= 12` active days).

### Figure 2 — Footprint-Controlled Longitudinal Evolution and Normalized Candidate Event Rate (2022–2026)
- **Files:** `paper/figures/longitudinal_trend.pdf`, `figures/longitudinal_trend.{pdf,png}`
- **Summary:** (a) Constant-footprint (`n = 649` cells) dual-low share across 60 sampled days (`0.34%` in 2022 to `1.55%` in 2026, `4.6x`), May 2024 pooled step-change fit (`0.36%` pre to `1.46%` post, Pettitt `p < 1e-9`), and all active cells (`0.29%` to `2.49%`, `8.5x`); (b) Multi-detector candidate events per 1,000 civil flight-hours by year with 95% monthly bootstrap confidence intervals (`4.1` to `20.5`, `5.0x` on constant footprint; `7.0` to `37.5`, `5.4x` on all active cells).

### Figure 3 — April–May 2025 Crisis: 163-Cell Footprint Map, Civil Traffic, Shares, and Counts
- **Files:** `paper/figures/crisis_2025.pdf`, `figures/crisis_2025.{pdf,png}`
- **Summary:** (a) Spatial map of the `163` constant-footprint `adsb.lol` cells (45 around Delhi, 118 west of `66° E`, zero within `250 km` of the Punjab border); (b) Daily civil traffic inside those 163 cells with y-axis starting at `0` (`-36.2%` during May 6–11); (c) Daily dual-low share for constant 163 cells versus all active cells with the May 21 feeder jump (`188 -> 643` cells); (d) Daily raw dual-low pass counts (`77.9/day` pre-crisis vs. `67.7/day` during May 6–11) and fixed-weight share (`0.84%` vs. `1.04%`, block permutation `p = 0.27`).

### Figure 4 — Rule-Based vs. Machine Learning Detector Comparison on Held-Out Test Set
- **Files:** `paper/figures/detector_comparison.pdf`, `figures/detector_comparison.{pdf,png}`
- **Summary:** Held-out temporal test F1 scores (`date >= 2025-04-22`, `n = 110` decisive items) with 95% bootstrap confidence intervals—including the real bootstrap CI `[0.345, 0.750]` for the calibrated rule (`0.563`)—for (a) Any GNSS interference (`53` positives) and (b) Spoofing-specific detection (`17` positives).

### Figure 5 — Identifier-Free Multi-Channel Spoofing Case Study
- **Files:** `paper/figures/case_study.pdf`, `figures/case_study.{pdf,png}`
- **Summary:** Relative-distance (`km`) trajectory from `10` minutes before to `11` minutes after the kinematic jump (`t = 0` at the jump; zero coordinates, zero date, zero altitudes, zero identifiers), with a zoomed inset of the 12 post-jump points clustered within `< 0.8 km`, showing a `3.6 min` gap, a `200.4 km` (`3,336 km/h`) jump, post-jump reported ground speed near `109 km/h`, a `5,875 ft` altitude residual, and fluctuating `NIC` recovery.

### Figure 6 — Civil Aviation Exposure by Airport Proximity and Altitude Band
- **Files:** `paper/figures/aviation_exposure.pdf`, `figures/aviation_exposure.{pdf,png}`
- **Summary:** (a) Annual dual-low pass shares within `100 km` of nine major civil airports in 2024, 2025, and 2026, omitting bars where `n < 30` (Peshawar 2024 `n = 6` and 2025 `n = 2`) and noting `98%` Lahore–Amritsar overlap; (b) Dual-low pass shares within `50 km` split between `Below 10,000 ft` and `10,000 ft and above`, omitting Srinagar below 10,000 ft (`n = 1`).

---

## Appendix Figures

### Figure A1 — External Comparison and Persistent Low-Integrity Transponder Sensitivity
- **Files:** `paper/figures/baseline_comparison.pdf`, `figures/baseline_comparison.{pdf,png}`
- **Summary:** (a) Median daily Pearson `r`, Spearman `rho`, and high-severity (`>= 10%`) Jaccard overlap comparing this study against GPSJAM (`n = 58` days, sharing ADS-B Exchange source data) and `noise-floor` (`n = 15` days); (b) Sensitivity of 60-day weighted shares to excluding `305` (`4.5%`) persistent low-integrity civil aircraft.

### Figure A2 — Leave-One-Out Feature-Group Ablation
- **Files:** `paper/figures/feature_ablation.pdf`, `figures/feature_ablation.{pdf,png}`
- **Summary:** Change in PR-AUC with 95% paired bootstrap confidence intervals (`n = 230` decisive items) when dropping integrity, kinematic, altitude, or area-context feature groups from Isolation Forest and Local Outlier Factor models.

---

## Interactive Aggregate Map (Repository Companion)
- **File:** `figures/interference_map.html`
- **Description:** Interactive Plotly Carto Positron choropleth of persistent H3 resolution-5 dual-integrity shares (`>= 12` active days, 2022–2026) with major civil airport markers. Aggregate cell statistics only.
