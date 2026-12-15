# GNSS-ADS-B Study — Milestone 7 Gold-Set Summary Report

- **Human-labelled items:** `280` of `280` stratified candidates (`230` decisive + `50` `uncertain`; `0` unlabelled items left strictly unlabelled — zero fabricated labels).
- **Blinding audit (`D-010`):** `280/280` (`100.0%`) labelled with Blind Mode ON.
- **Binary targets (decisive `n = 230`):** Any GNSS interference = `108` positive / `122` negative; Spoofing-specific = `37` positive / `193` negative.
- **Intra-rater reliability (Cohen's κ):** `computed` (`n = 56` shared blind items; 6-class κ = `0.608`, binary interference κ = `0.7789`, raw agreement `71.4%`, meets `>= 0.60`: `True`).

## Label Distribution

| Label | Count | Share of Labelled (%) |
| --- | ---: | ---: |
| `real-jamming` | 71 | 25.4% |
| `real-spoofing` | 37 | 13.2% |
| `false-alarm-coverage` | 11 | 3.9% |
| `false-alarm-data-error` | 13 | 4.6% |
| `uncertain` | 50 | 17.9% |
| `clean-normal` | 98 | 35.0% |

## Stratum × Human Label Cross-Tabulation

| Sampling Stratum | `real-jamming` | `real-spoofing` | `false-alarm-coverage` | `false-alarm-data-error` | `uncertain` | `clean-normal` | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `d1_kinematic` | 11 | 3 | 4 | 2 | 11 | 9 | 40 |
| `d2_convergence` | 4 | 0 | 0 | 0 | 3 | 22 | 29 |
| `d3_altitude` | 6 | 3 | 1 | 3 | 5 | 4 | 22 |
| `d5_integrity_seq` | 15 | 3 | 0 | 0 | 1 | 7 | 26 |
| `multi_detector` | 16 | 28 | 2 | 2 | 7 | 8 | 63 |
| `pure_jamming` | 18 | 0 | 1 | 2 | 18 | 1 | 40 |
| `unflagged_control` | 1 | 0 | 3 | 4 | 5 | 47 | 60 |

## Source × Human Label Cross-Tabulation

| Source | `real-jamming` | `real-spoofing` | `false-alarm-coverage` | `false-alarm-data-error` | `uncertain` | `clean-normal` | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `adsblol_trace` | 7 | 3 | 5 | 4 | 21 | 27 | 67 |
| `adsbx_readsb_hist` | 64 | 34 | 6 | 9 | 29 | 71 | 213 |
