# GNSS-ADS-B Study — Milestone 5 Jamming Indicator, Sensitivity & Baseline Comparison

- **Generated (UTC):** `2026-12-07T18:23:52.595256+00:00`
- **Config hash:** `b2c1e7e573ab`
- **Indicator definition:** Per-H3-cell share of unique civil airborne genuine ADS-B (`type == adsb_icao`, military excluded) aircraft reporting `NIC < threshold` (default `NIC < 5`, `H3 res 5`, `min_aircraft >= 10`).
- **Outputs (`data/processed/`, privacy-audited):** `jamming_daily_h3_res5.parquet`, `jamming_daily_h3_res4.parquet`, `jamming_hourly_h3_res5.parquet`, `m5_sensitivity.json`, `m5_baseline_comparison.json`.

## 1. Sensitivity Analysis (18-Point Parameter Grid)

Each row compares a `(H3 resolution, NIC threshold, min aircraft)` setting against the resolution-matched default (`NIC < 5`, `min_aircraft >= 10`) on shared `(date, source, cell)` keys:

| H3 Res | NIC < | Min Ac | Qualifying Cell-Days | Mod (>=2%) | High (>=10%) | Share High | Mean Low-NIC | Spearman vs. Ref | Jaccard (>=2%) | Jaccard (>=10%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 4 | 5 | 32,563 | 14,033 | 5,424 | 16.66% | 4.86% | 0.9982 | 0.9067 | 0.7613 |
| 4 | 4 | 10 | 27,953 | 12,765 | 4,156 | 14.87% | 4.58% | 0.9982 | 0.9964 | 0.9916 |
| 4 | 4 | 20 | 22,589 | 10,708 | 3,025 | 13.39% | 4.29% | 0.9984 | 0.8358 | 0.7218 |
| 4 | 5 | 5 | 32,563 | 14,082 | 5,462 | 16.77% | 4.90% | 1.0000 | 0.9097 | 0.7673 |
| 4 | 5 | 10 | 27,953 | 12,811 | 4,191 | 14.99% | 4.63% | 1.0000 | 1.0000 | 1.0000 |
| 4 | 5 | 20 | 22,589 | 10,747 | 3,054 | 13.52% | 4.34% | 1.0000 | 0.8389 | 0.7287 |
| 4 | 6 | 5 | 32,563 | 14,166 | 5,516 | 16.94% | 4.97% | 0.9975 | 0.9043 | 0.7598 |
| 4 | 6 | 10 | 27,953 | 12,890 | 4,240 | 15.17% | 4.69% | 0.9975 | 0.9939 | 0.9884 |
| 4 | 6 | 20 | 22,589 | 10,820 | 3,093 | 13.69% | 4.40% | 0.9976 | 0.8341 | 0.7220 |
| 5 | 4 | 5 | 135,196 | 37,913 | 13,694 | 10.13% | 2.89% | 0.9973 | 0.8462 | 0.5792 |
| 5 | 4 | 10 | 103,071 | 32,215 | 7,996 | 7.76% | 2.63% | 0.9973 | 0.9951 | 0.9863 |
| 5 | 4 | 20 | 69,019 | 23,234 | 4,065 | 5.89% | 2.36% | 0.9977 | 0.7177 | 0.5014 |
| 5 | 5 | 5 | 135,196 | 38,095 | 13,829 | 10.23% | 2.92% | 1.0000 | 0.8498 | 0.5862 |
| 5 | 5 | 10 | 103,071 | 32,373 | 8,107 | 7.87% | 2.66% | 1.0000 | 1.0000 | 1.0000 |
| 5 | 5 | 20 | 69,019 | 23,342 | 4,139 | 6.00% | 2.39% | 1.0000 | 0.7210 | 0.5105 |
| 5 | 6 | 5 | 135,196 | 38,434 | 14,026 | 10.37% | 2.96% | 0.9948 | 0.8423 | 0.5780 |
| 5 | 6 | 10 | 103,071 | 32,679 | 8,271 | 8.02% | 2.71% | 0.9948 | 0.9906 | 0.9802 |
| 5 | 6 | 20 | 69,019 | 23,579 | 4,239 | 6.14% | 2.43% | 0.9947 | 0.7158 | 0.5043 |

### Sensitivity Takeaway

- **NIC threshold stability (`NIC < 4` vs `5` vs `6`):** Because genuine ADS-B integrity degradation collapses overwhelmingly to `NIC == 0`, results are highly stable across `NIC < 4`, `NIC < 5`, and `NIC < 6` (Spearman rank correlation and Jaccard overlap near `1.0` at fixed `min_aircraft`).
- **Minimum-aircraft threshold (`5` vs `10` vs `20`):** Raising `min_aircraft` progressively filters sparse border/edge cells, reducing noisy small-sample spikes while preserving rank ordering (`Spearman = 1.0` on shared cells).
- **H3 resolution (`4` vs `5`):** Resolution 4 aggregates ~7x larger cells, increasing qualifying coverage across thinner Pakistani corridors while trading off finer spatial detail around Lahore–Amritsar–Delhi.

## 2. Quantitative Comparison Against Public Baselines (H3 Resolution 4)

| Comparison | Date | Shared Qual. Cells (>=10 ac) | Pearson r | Spearman rho | Jaccard (>=2%) | Jaccard (>=10%) | Coverage Jaccard |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2022-03-01 | 329 | 0.1434 | 0.0932 | 0.0091 | 0.0000 | 0.5307 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2022-03-01 | 329 | 0.1794 | 0.1676 | 0.0069 | 0.0000 | 0.5307 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2022-03-01 | 329 | 0.5179 | 0.3081 | 0.0625 | 0.0000 | 0.5307 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2022-04-01 | 351 | -0.0296 | 0.0511 | 0.0000 | 0.0000 | 0.5136 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2022-04-01 | 351 | 0.0375 | 0.0984 | 0.0065 | 0.0000 | 0.5136 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2022-04-01 | 351 | 0.0530 | 0.2756 | 0.0000 | 0.0000 | 0.5136 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2022-05-01 | 367 | — | — | 0.0000 | 0.0000 | 0.5134 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2022-05-01 | 367 | — | — | 0.0000 | 0.0000 | 0.5134 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2022-05-01 | 367 | — | — | 0.0000 | — | 0.5134 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2022-06-01 | 347 | — | — | 0.0000 | 0.0000 | 0.5316 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2022-06-01 | 347 | — | — | 0.0000 | 0.0000 | 0.5316 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2022-06-01 | 347 | — | — | 0.0000 | — | 0.5316 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2022-07-01 | 429 | 0.0051 | 0.0812 | 0.0136 | 0.0000 | 0.5930 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2022-07-01 | 429 | 0.0175 | 0.1282 | 0.0165 | 0.0000 | 0.5930 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2022-07-01 | 429 | 0.1376 | 0.2376 | 0.0526 | — | 0.5930 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2022-08-01 | 404 | -0.0124 | 0.1014 | 0.0078 | 0.0000 | 0.9367 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2022-08-01 | 404 | 0.0867 | 0.1868 | 0.0077 | 0.0000 | 0.9367 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2022-08-01 | 404 | 0.1313 | 0.3438 | 0.0000 | — | 0.9367 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2022-09-01 | 289 | -0.0021 | 0.0972 | 0.0222 | 0.0000 | 0.9407 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2022-09-01 | 289 | 0.1090 | 0.1455 | 0.0220 | 0.0000 | 0.9407 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2022-09-01 | 289 | 0.3754 | 0.2794 | 0.1333 | — | 0.9407 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2022-10-01 | 237 | — | — | 0.0000 | 0.0000 | 0.9525 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2022-10-01 | 237 | — | — | 0.0000 | 0.0000 | 0.9525 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2022-10-01 | 237 | — | — | 0.0000 | — | 0.9525 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2022-11-01 | 269 | 0.1240 | 0.1793 | 0.0441 | 0.0000 | 0.9471 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2022-11-01 | 269 | 0.1576 | 0.1703 | 0.0219 | 0.0000 | 0.9471 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2022-11-01 | 269 | 0.4899 | 0.3861 | 0.2000 | — | 0.9471 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2022-12-01 | 329 | 0.1488 | 0.2013 | 0.0915 | 0.0169 | 0.9480 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2022-12-01 | 329 | 0.5021 | 0.2773 | 0.1040 | 0.1111 | 0.9480 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2022-12-01 | 329 | 0.5990 | 0.4984 | 0.2683 | 0.5000 | 0.9480 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2023-01-01 | 334 | 0.1306 | 0.2004 | 0.0952 | 0.0645 | 0.9424 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2023-01-01 | 334 | 0.4216 | 0.2383 | 0.0680 | 0.2000 | 0.9424 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2023-01-01 | 334 | 0.6359 | 0.4342 | 0.3846 | 0.6667 | 0.9424 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2023-02-01 | 289 | 0.4592 | 0.3487 | 0.2315 | 0.1071 | 0.9315 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2023-02-01 | 289 | 0.5910 | 0.4124 | 0.1750 | 0.1579 | 0.9315 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2023-02-01 | 289 | 0.8633 | 0.7896 | 0.6216 | 0.5000 | 0.9315 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2023-03-01 | 277 | 0.4029 | 0.2598 | 0.1066 | 0.0909 | 0.9372 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2023-03-01 | 277 | 0.4647 | 0.2728 | 0.0897 | 0.1250 | 0.9372 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2023-03-01 | 277 | 0.8162 | 0.5669 | 0.4800 | 1.0000 | 0.9372 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2023-04-01 | 226 | 0.2124 | 0.2511 | 0.1386 | 0.0000 | 0.9543 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2023-04-01 | 226 | 0.4937 | 0.3164 | 0.1136 | 0.0000 | 0.9543 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2023-04-01 | 226 | 0.5178 | 0.5517 | 0.2979 | 0.0000 | 0.9543 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2023-05-01 | 291 | 0.5033 | 0.4079 | 0.2735 | 0.2667 | 0.9292 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2023-05-01 | 291 | 0.8326 | 0.4517 | 0.2042 | 0.4516 | 0.9292 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2023-05-01 | 291 | 0.9005 | 0.7977 | 0.6304 | 0.6875 | 0.9292 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2023-06-01 | 262 | 0.2941 | 0.2933 | 0.1411 | 0.0541 | 0.9384 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2023-06-01 | 262 | 0.5622 | 0.4447 | 0.1678 | 0.1379 | 0.9384 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2023-06-01 | 262 | 0.8292 | 0.6476 | 0.6061 | 0.6667 | 0.9384 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2023-07-01 | 263 | 0.2090 | 0.2444 | 0.1698 | 0.0723 | 0.9326 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2023-07-01 | 263 | 0.5865 | 0.4840 | 0.1627 | 0.1500 | 0.9326 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2023-07-01 | 263 | 0.8248 | 0.7019 | 0.5094 | 0.4545 | 0.9326 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2023-08-01 | 237 | 0.0995 | 0.0311 | 0.1742 | 0.0337 | 0.9270 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2023-08-01 | 237 | 0.6320 | 0.4638 | 0.2138 | 0.2083 | 0.9270 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2023-08-01 | 237 | 0.6516 | 0.5521 | 0.4643 | 0.3000 | 0.9270 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2023-09-01 | 256 | 0.3381 | 0.3557 | 0.1458 | 0.0694 | 0.9267 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2023-09-01 | 256 | 0.6539 | 0.4655 | 0.1522 | 0.2105 | 0.9267 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2023-09-01 | 256 | 0.8422 | 0.6707 | 0.7241 | 0.3750 | 0.9267 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2023-10-01 | 274 | 0.3516 | 0.2335 | 0.1265 | 0.0843 | 0.9444 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2023-10-01 | 274 | 0.7250 | 0.3788 | 0.1438 | 0.3500 | 0.9444 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2023-10-01 | 274 | 0.8716 | 0.5734 | 0.5405 | 0.6000 | 0.9444 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2023-11-01 | 267 | 0.4466 | 0.4090 | 0.2078 | 0.1029 | 0.9449 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2023-11-01 | 267 | 0.6922 | 0.5307 | 0.2065 | 0.2286 | 0.9449 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2023-11-01 | 267 | 0.8330 | 0.6781 | 0.5962 | 0.4118 | 0.9449 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2023-12-01 | 291 | 0.5839 | 0.3659 | 0.2409 | 0.1064 | 0.9467 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2023-12-01 | 291 | 0.8083 | 0.5255 | 0.2134 | 0.1765 | 0.9467 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2023-12-01 | 291 | 0.8705 | 0.7762 | 0.6809 | 0.3333 | 0.9467 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2024-01-01 | 367 | 0.4041 | 0.3813 | 0.2335 | 0.1167 | 0.9425 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2024-01-01 | 367 | 0.6195 | 0.4234 | 0.1696 | 0.1321 | 0.9425 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2024-01-01 | 367 | 0.5727 | 0.4980 | 0.3241 | 0.2174 | 0.9425 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2024-02-01 | 385 | 0.1856 | 0.2510 | 0.1329 | 0.0580 | 0.9286 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2024-02-01 | 385 | 0.5069 | 0.3820 | 0.1347 | 0.1333 | 0.9286 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2024-02-01 | 385 | 0.6920 | 0.4984 | 0.3750 | 0.3750 | 0.9286 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2024-03-01 | 364 | 0.2072 | 0.2401 | 0.1716 | 0.1077 | 0.9534 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2024-03-01 | 364 | 0.6936 | 0.4274 | 0.1856 | 0.2692 | 0.9534 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2024-03-01 | 364 | 0.8125 | 0.5319 | 0.4898 | 0.7778 | 0.9534 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2024-04-01 | 358 | 0.2041 | 0.2915 | 0.2171 | 0.0308 | 0.9454 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2024-04-01 | 358 | 0.5350 | 0.4102 | 0.1969 | 0.1000 | 0.9454 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2024-04-01 | 358 | 0.6909 | 0.5707 | 0.5075 | 0.2500 | 0.9454 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2024-05-01 | 311 | 0.1661 | 0.2752 | 0.1722 | 0.0351 | 0.9439 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2024-05-01 | 311 | 0.5124 | 0.4889 | 0.1871 | 0.0513 | 0.9439 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2024-05-01 | 311 | 0.5801 | 0.5306 | 0.3676 | 0.1053 | 0.9439 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2024-06-01 | 372 | 0.3891 | 0.3423 | 0.2577 | 0.1538 | 0.9416 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2024-06-01 | 372 | 0.8051 | 0.5643 | 0.2407 | 0.3514 | 0.9416 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2024-06-01 | 372 | 0.8528 | 0.6914 | 0.5000 | 0.6316 | 0.9416 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2024-07-01 | 417 | 0.6266 | 0.3672 | 0.2679 | 0.1895 | 0.9290 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2024-07-01 | 417 | 0.9255 | 0.6074 | 0.3024 | 0.4750 | 0.9290 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2024-07-01 | 417 | 0.9329 | 0.6720 | 0.4958 | 0.6667 | 0.9290 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2024-08-01 | 396 | 0.8239 | 0.5521 | 0.3562 | 0.4531 | 0.9479 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2024-08-01 | 396 | 0.8766 | 0.6348 | 0.3034 | 0.5000 | 0.9479 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2024-08-01 | 396 | 0.8994 | 0.6225 | 0.4610 | 0.6905 | 0.9479 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2024-09-01 | 393 | 0.7345 | 0.3858 | 0.2617 | 0.2317 | 0.9523 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2024-09-01 | 393 | 0.9514 | 0.6016 | 0.2984 | 0.5278 | 0.9523 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2024-09-01 | 393 | 0.9621 | 0.7334 | 0.6022 | 0.7600 | 0.9523 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2024-10-01 | 353 | 0.7853 | 0.4686 | 0.3652 | 0.2667 | 0.9481 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2024-10-01 | 353 | 0.9477 | 0.6006 | 0.3729 | 0.5682 | 0.9481 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2024-10-01 | 353 | 0.9580 | 0.6810 | 0.6238 | 0.7500 | 0.9481 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2024-11-01 | 342 | 0.6818 | 0.4874 | 0.3295 | 0.3023 | 0.9357 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2024-11-01 | 342 | 0.9373 | 0.6350 | 0.3958 | 0.6279 | 0.9357 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2024-11-01 | 342 | 0.9349 | 0.7234 | 0.5957 | 0.6842 | 0.9357 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2024-12-01 | 337 | 0.7385 | 0.4812 | 0.2850 | 0.2346 | 0.9435 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2024-12-01 | 337 | 0.9307 | 0.6063 | 0.2754 | 0.3878 | 0.9435 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2024-12-01 | 337 | 0.9381 | 0.6625 | 0.4341 | 0.4865 | 0.9435 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2025-01-01 | 315 | 0.7237 | 0.4253 | 0.2736 | 0.2190 | 0.9374 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2025-01-01 | 315 | 0.9335 | 0.6547 | 0.3232 | 0.4000 | 0.9374 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2025-01-01 | 315 | 0.9325 | 0.7055 | 0.4727 | 0.5366 | 0.9374 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2025-02-01 | 411 | 0.6660 | 0.4366 | 0.2335 | 0.1579 | 0.9280 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2025-02-01 | 411 | 0.8967 | 0.5358 | 0.2396 | 0.2449 | 0.9280 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2025-02-01 | 411 | 0.8822 | 0.5880 | 0.4545 | 0.3438 | 0.9280 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2025-03-01 | 455 | 0.6391 | 0.3871 | 0.1685 | 0.0833 | 0.9281 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2025-03-01 | 455 | 0.8797 | 0.4968 | 0.1797 | 0.1607 | 0.9281 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2025-03-01 | 455 | 0.8520 | 0.5069 | 0.2256 | 0.1628 | 0.9281 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2025-04-01 | 402 | 0.6083 | 0.1754 | 0.1000 | 0.0341 | 0.9298 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2025-04-01 | 402 | 0.7710 | 0.2746 | 0.1028 | 0.0455 | 0.9298 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2025-04-01 | 402 | 0.7107 | 0.3394 | 0.1866 | 0.0811 | 0.9298 |
| This study (ADSBX) vs. This study (adsb.lol) | 2025-04-01 | 50 | 0.3830 | 0.4439 | 0.2381 | — | 0.1397 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2025-05-01 | 389 | -0.0306 | 0.0003 | 0.0230 | 0.0000 | 0.9258 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2025-05-01 | 389 | 0.0614 | 0.1144 | 0.0432 | 0.0000 | 0.9258 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2025-05-01 | 389 | 0.1086 | 0.1774 | 0.0694 | 0.0000 | 0.9258 |
| This study (ADSBX) vs. This study (adsb.lol) | 2025-05-01 | 49 | 0.5552 | 0.7242 | 0.4783 | 0.0000 | 0.1466 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2025-06-01 | 473 | 0.7768 | 0.4163 | 0.2542 | 0.2907 | 0.9389 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2025-06-01 | 473 | 0.8672 | 0.5468 | 0.2637 | 0.3768 | 0.9389 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2025-06-01 | 473 | 0.8456 | 0.4987 | 0.3192 | 0.5227 | 0.9389 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2025-07-01 | 489 | 0.6624 | 0.3692 | 0.1338 | 0.0795 | 0.9358 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2025-07-01 | 489 | 0.8397 | 0.4607 | 0.1621 | 0.1481 | 0.9358 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2025-07-01 | 489 | 0.8063 | 0.4609 | 0.2051 | 0.1795 | 0.9358 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2025-08-01 | 475 | 0.4556 | 0.2326 | 0.1279 | 0.0522 | 0.9266 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2025-08-01 | 475 | 0.8247 | 0.4108 | 0.1726 | 0.1132 | 0.9266 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2025-08-01 | 475 | 0.7838 | 0.4535 | 0.2229 | 0.2000 | 0.9266 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2025-09-01 | 522 | 0.1752 | 0.3025 | 0.1754 | 0.1028 | 0.9355 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2025-09-01 | 522 | 0.7570 | 0.4752 | 0.2341 | 0.2292 | 0.9355 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2025-09-01 | 522 | 0.7356 | 0.5206 | 0.3046 | 0.3438 | 0.9355 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2025-10-01 | 525 | 0.6486 | 0.2911 | 0.1673 | 0.0690 | 0.9341 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2025-10-01 | 525 | 0.8764 | 0.4106 | 0.1914 | 0.1481 | 0.9341 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2025-10-01 | 525 | 0.8562 | 0.5111 | 0.3140 | 0.4000 | 0.9341 |
| This study (ADSBX) vs. noise-floor | 2025-10-01 | 184 | 0.7169 | 0.5932 | 0.5865 | 0.1429 | 0.3810 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2025-11-01 | 513 | 0.5438 | 0.3553 | 0.1944 | 0.1600 | 0.9344 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2025-11-01 | 513 | 0.8725 | 0.5460 | 0.2445 | 0.3137 | 0.9344 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2025-11-01 | 513 | 0.8347 | 0.5282 | 0.2935 | 0.4688 | 0.9344 |
| This study (ADSBX) vs. noise-floor | 2025-11-01 | 71 | 0.6870 | 0.6923 | 0.6800 | 0.2500 | 0.1818 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2025-12-01 | 542 | 0.4792 | 0.2828 | 0.1557 | 0.0521 | 0.9410 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2025-12-01 | 542 | 0.8400 | 0.4412 | 0.2091 | 0.1316 | 0.9410 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2025-12-01 | 542 | 0.8070 | 0.4466 | 0.2792 | 0.2222 | 0.9410 |
| This study (ADSBX) vs. noise-floor | 2025-12-01 | 173 | 0.7980 | 0.7561 | 0.7262 | 0.4091 | 0.3638 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2026-01-01 | 470 | 0.9074 | 0.5507 | 0.2763 | 0.5614 | 0.9318 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2026-01-01 | 470 | 0.9240 | 0.5556 | 0.2602 | 0.4648 | 0.9318 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2026-01-01 | 470 | 0.8872 | 0.5504 | 0.3024 | 0.5741 | 0.9318 |
| This study (ADSBX) vs. noise-floor | 2026-01-01 | 159 | 0.8135 | 0.8831 | 0.8120 | 0.7800 | 0.3238 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2026-02-01 | 521 | 0.8716 | 0.5261 | 0.2656 | 0.4068 | 0.9290 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2026-02-01 | 521 | 0.9265 | 0.5728 | 0.3033 | 0.4706 | 0.9290 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2026-02-01 | 521 | 0.9111 | 0.5741 | 0.4097 | 0.5714 | 0.9290 |
| This study (ADSBX) vs. noise-floor | 2026-02-01 | 144 | 0.8550 | 0.8726 | 0.7340 | 0.6596 | 0.3400 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2026-03-01 | 427 | 0.7966 | 0.3680 | 0.2159 | 0.1923 | 0.9418 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2026-03-01 | 427 | 0.8291 | 0.4455 | 0.2279 | 0.1923 | 0.9418 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2026-03-01 | 427 | 0.8184 | 0.4302 | 0.2581 | 0.2222 | 0.9418 |
| This study (ADSBX) vs. noise-floor | 2026-03-01 | 145 | 0.7300 | 0.6632 | 0.7207 | 0.3939 | 0.3276 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2026-04-01 | 413 | 0.7681 | 0.5855 | 0.3112 | 0.3077 | 0.9406 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2026-04-01 | 413 | 0.8683 | 0.5677 | 0.2773 | 0.3175 | 0.9406 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2026-04-01 | 413 | 0.7141 | 0.5724 | 0.3315 | 0.3333 | 0.9406 |
| This study (ADSBX) vs. noise-floor | 2026-04-01 | 143 | 0.8637 | 0.8461 | 0.7895 | 0.5417 | 0.3701 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2026-05-01 | 496 | 0.8971 | 0.6091 | 0.3516 | 0.3636 | 0.9396 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2026-05-01 | 496 | 0.9103 | 0.5809 | 0.2784 | 0.3333 | 0.9396 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2026-05-01 | 496 | 0.8878 | 0.6105 | 0.3776 | 0.4510 | 0.9396 |
| This study (ADSBX) vs. noise-floor | 2026-05-01 | 180 | 0.8915 | 0.8738 | 0.8095 | 0.6250 | 0.4117 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2026-06-01 | 507 | 0.7941 | 0.4994 | 0.2168 | 0.4000 | 0.9404 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2026-06-01 | 507 | 0.8109 | 0.4820 | 0.1946 | 0.3462 | 0.9404 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2026-06-01 | 507 | 0.7723 | 0.4992 | 0.2300 | 0.4186 | 0.9404 |
| This study (ADSBX) vs. noise-floor | 2026-06-01 | 82 | 0.8990 | 0.7174 | 0.5000 | 0.8667 | 0.1946 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2026-07-01 | 533 | 0.7908 | 0.5316 | 0.2926 | 0.2340 | 0.9448 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2026-07-01 | 533 | 0.7642 | 0.5253 | 0.2881 | 0.1930 | 0.9448 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2026-07-01 | 533 | 0.7690 | 0.5456 | 0.3351 | 0.2683 | 0.9448 |
| This study (ADSBX) vs. noise-floor | 2026-07-01 | 61 | 0.5250 | 0.3387 | 0.2857 | 0.0000 | 0.1399 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2026-08-01 | 528 | 0.7955 | 0.4669 | 0.2270 | 0.2545 | 0.9380 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2026-08-01 | 528 | 0.8028 | 0.4865 | 0.2345 | 0.2373 | 0.9380 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2026-08-01 | 528 | 0.7955 | 0.5041 | 0.2659 | 0.3023 | 0.9380 |
| This study (ADSBX) vs. noise-floor | 2026-08-01 | 45 | 0.6605 | 0.6884 | 0.4231 | — | 0.0944 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2026-09-01 | 586 | 0.8182 | 0.3901 | 0.1732 | 0.2826 | 0.9505 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2026-09-01 | 586 | 0.8795 | 0.4605 | 0.2104 | 0.3111 | 0.9505 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2026-09-01 | 586 | 0.8255 | 0.4404 | 0.2198 | 0.3824 | 0.9505 |
| This study (ADSBX) vs. noise-floor | 2026-09-01 | 82 | 0.6354 | 0.5612 | 0.6066 | 0.3889 | 0.1909 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2026-10-01 | 637 | 0.9137 | 0.6377 | 0.3132 | 0.5478 | 0.9409 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2026-10-01 | 637 | 0.9104 | 0.6430 | 0.3353 | 0.5250 | 0.9409 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2026-10-01 | 637 | 0.9108 | 0.6516 | 0.3746 | 0.6019 | 0.9409 |
| This study (ADSBX) vs. noise-floor | 2026-10-01 | 54 | 0.3284 | 0.5785 | 0.6129 | 0.0000 | 0.0998 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2026-11-01 | 611 | 0.9324 | 0.6838 | 0.3784 | 0.6555 | 0.9523 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2026-11-01 | 611 | 0.9496 | 0.7206 | 0.4286 | 0.6142 | 0.9523 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2026-11-01 | 611 | 0.9441 | 0.7217 | 0.4644 | 0.6937 | 0.9523 |
| This study (ADSBX) vs. noise-floor | 2026-11-01 | 136 | 0.8512 | 0.7525 | 0.7358 | 0.7407 | 0.2429 |
| This study (ADSBX, NIC<5) vs. GPSJAM | 2026-12-01 | 558 | 0.9321 | 0.6378 | 0.3165 | 0.6020 | 0.9311 |
| This study (ADSBX, NACp<8) vs. GPSJAM | 2026-12-01 | 558 | 0.9427 | 0.6681 | 0.3414 | 0.6782 | 0.9311 |
| This study (ADSBX, NIC<5 & NACp<8) vs. GPSJAM | 2026-12-01 | 558 | 0.9396 | 0.6702 | 0.3769 | 0.7024 | 0.9311 |
| This study (ADSBX) vs. noise-floor | 2026-12-01 | 160 | 0.8980 | 0.8507 | 0.7982 | 0.7429 | 0.2990 |
| noise-floor vs. GPSJAM (South Asia ref) | 2026-12-01 | 162 | 0.8758 | 0.5897 | 0.3922 | 0.5882 | 0.3173 |

## 3. Baseline Availability Notes (`noise-floor`, GPSJAM, Stanford RFI)

- **GPSJAM (`gpsjam.org/data/YYYY-MM-DD-h3_4.csv`):** Directly matched on every ingested this study date (`2025-05-01`, `2025-06-01`, and automatically on all future Colab-ingested dates). GPSJAM aggregates full-day feeds (typically including `NACp`/`NIC` cutoffs), whereas this study enforces strict civil `adsb_icao` `NIC < 5`.
- **`metacog-osint/noise-floor` (`pnt-data-YYYY-MM`):** Published daily H3-4 Parquets begin in **`2025-10`** (`pnt-data-2025-10` through `2026-12`), so `2025-05-01` and `2025-06-01` fall outside its backfill window. We verified our `noise-floor` loader and benchmarked `noise-floor` vs. GPSJAM over South Asia on `2026-12-01` (above); once the Colab `full_hybrid` bundle (`2022–2026`) is unzipped, `compare_baselines.py` automatically evaluates this study vs. `noise-floor` on all overlapping `2025-10`–`2026-12` dates.
- **Stanford RFI (`rfi.stanford.edu` / `lo2026global`):** Qualitative alignment only — automated DNS lookup to `rfi.stanford.edu` failed during M5, while `Lo et al. (ION ITM 2026, 10.33012/2026.20527)` and `Romano et al. (ION Pacific PNT 2026)` independently identify the Lahore–Amritsar–India–Pakistan border corridor as a persistent 2024–2025 hotspot, aligning with our highest-intensity H3 cells on `2025-05-01` and `2025-06-01`.
