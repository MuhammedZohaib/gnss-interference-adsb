# GNSS-ADS-B Study — Prior-Work Map

This document surveys prior operational dashboards, peer-reviewed studies, and
regional reports on crowdsourced ADS-B monitoring of GNSS jamming and spoofing.
This study builds directly on this literature and never claims to be the first to
map GNSS interference from aviation telemetry.

## Novelty Statement

While global dashboards (GPSJAM, Stanford RFI, `noise-floor`) and prior academic
studies have mapped GNSS interference across Europe, the Middle East, and global
hotspots, no open, reproducible, longitudinal study focuses on South Asia
(Pakistan, Afghanistan, and northwest India) across 2023–2026 with a controlled
before/during/after evaluation of the April–May 2025 crisis. This study fills
this gap by producing a validated, privacy-preserving, aggregate-only dataset
(ODbL 1.0) paired with explicit receiver-coverage diagnostics, sensitivity
analyses, and quantified agreement against public baselines. Methodologically,
this study combines five complementary spoofing and integrity detectors—kinematic
impossibility, multi-aircraft convergence clusters, geometric–barometric altitude
divergence, GNSS-independent MLAT disagreement, and integrity-drop sequences—and
benchmarks them fairly against unsupervised ML detectors (Isolation Forest,
Local Outlier Factor, and an LSTM autoencoder) under a leakage-free temporal
split on a hand-verified gold set with 95% bootstrap confidence intervals.
Finally, this study quantifies aggregate civil-aviation exposure (affected flights,
flight-hours, routes, and airports) while strictly excluding military aircraft
and refraining from emitter attribution.

---

## 1. NIC/NACp-Based Jamming Maps

### 1.1 GPSJAM (`wiseman2022gpsjam`)
- **Reference:** John Wiseman, *GPSJAM — Daily Maps of GPS Interference* (`https://gpsjam.org/`, launched July 2022).
- **One-line summary:** Public daily global map visualizing likely GNSS jamming zones via hexagonal aggregation of low-NIC ADS-B reports.
- **Method:** Aggregates aircraft passing through H3 hexagonal cells and classifies each cell by the daily percentage of aircraft reporting low navigation integrity (0–2% low, 2–10% moderate, >10% high).
- **Data:** Crowdsourced terrestrial ADS-B feeds (historically ADS-B Exchange and `airplanes.live`).
- **Limitation:** Relies on integrity-drop aggregates without separating jamming from spoofing, provides no formal gold-set precision/recall validation, and does not release a reproducible multi-detector research pipeline or South Asia impact metrics.
- **How this study differs:** this study compares quantitatively against NIC-based baselines (including sensitivity to NIC thresholds, H3 resolution, and minimum aircraft counts), adds five dedicated spoofing detectors plus ML benchmarks validated on a hand-labelled gold set, and isolates civil-aviation impacts over South Asia.

### 1.2 Stanford GNSS Interference Map & Framework (`liu2022realtime`)
- **Reference:** Zixi Liu, Sherman Lo, Juan Blanch, and Todd Walter, *"Real-time Detection and Localization of GNSS Interference Source,"* ION GNSS+ 2022, pp. 3731–3742, DOI `10.33012/2022.18562` (platform: `https://rfi.stanford.edu/`).
- **One-line summary:** Stanford GPS Lab's global ADS-B interference monitoring and emitter-localization framework powering `rfi.stanford.edu`.
- **Method:** Tracks airborne ADS-B integrity degradation (NIC) and applies line-of-sight geometry and non-linear least-squares optimization to detect interference zones and localize likely RF source regions.
- **Data:** Crowdsourced global ADS-B position and integrity streams.
- **Limitation:** Emphasizes global real-time monitoring and emitter localization rather than a South Asia crisis-controlled study, aggregate civil-impact accounting, or head-to-head benchmarking of rule-based vs. ML spoofing detectors on a publicly documented gold set.
- **How this study differs:** this study uses Stanford RFI as an external qualitative baseline, deliberately refrains from emitter localization/attribution (ethics rule), and focuses on regional validation, rule-vs.-ML detector benchmarking, and civil-aviation exposure over South Asia.

### 1.3 `noise-floor` (`TODO-CITE` — `github.com/metacog-osint/noise-floor`)
- **Reference:** `metacog-osint`, *noise-floor* (`https://github.com/metacog-osint/noise-floor`; exact release metadata marked `TODO-CITE` in `paper/references_todo.md`).
- **One-line summary:** Open-source OSINT toolkit mapping GNSS degradation and contested RF spectrum anomalies from ODbL-licensed `adsb.lol` feeds.
- **Method:** Computes aggregate spatial GNSS degradation indicators from open ADS-B accuracy/integrity fields to track jamming, SBAS outages, and regional RF anomalies under an open data licence.
- **Data:** Crowdsourced `adsb.lol` ADS-B archives (ODbL 1.0).
- **Limitation:** Oriented toward general OSINT spectrum monitoring rather than peer-reviewed validation on a labelled gold set, multi-detector spoofing comparison (including MLAT cross-checks and ML models), or formal before/during/after statistical testing of the 2025 South Asia crisis.
- **How this study differs:** this study uses `noise-floor`'s published aggregates for quantitative spatial correlation and Jaccard overlap comparisons in M5, while extending `adsb.lol` analysis with multi-source ingestion, five spoofing detectors, ML benchmarks, and civil-aviation impact quantification.

---

## 2. ADS-B-Based Spoofing Detection

### 2.1 Park, Lee, & Son (2026) — Track-Consistency ADS-B RFI Monitoring (`park2026track`)
- **Reference:** Sanghyeon Park, Halim Lee, and Pyo-Woong Son, *"Track-Consistency-Based GNSS RFI Monitoring Using Crowdsourced ADS-B Sensor Networks,"* *IEEE Sensors Letters* / `arXiv:2607.09700` (2026).
- **One-line summary:** Three-stage track-consistency pipeline detecting ADS-B GNSS RFI clusters even when onboard integrity indicators remain high.
- **Method:** Screens candidate position jumps, verifies local track consistency to reject heterogeneous receiver timestamp artifacts, and clusters validated anomalies across multiple aircraft using traffic-adaptive clustering.
- **Data:** Hundreds of millions of crowdsourced 1090 MHz ADS-B reports over Northeast Asia, cross-checked against regional NOTAM validity windows.
- **Limitation:** Focuses on Northeast Asia with NOTAM-window validation rather than a per-event hand-labelled gold set, does not incorporate GNSS-independent MLAT position residuals or geometric–barometric altitude divergence, and does not benchmark unsupervised ML models against rule-based detectors.
- **How this study differs:** this study adopts track-consistency screening (D1) alongside four additional signals—convergence clustering (D2), altitude divergence (D3), MLAT disagreement (D4), and integrity-drop-plus-offset sequences (D5)—and evaluates rules vs. ML models on a hand-verified South Asia gold set.

### 2.2 Liu, Lo, Blanch, & Walter (2024) — ADS-B Spoofing Detection & Localization (`liu2024spoofing`)
- **Reference:** Zixi Liu, Sherman Lo, Juan Blanch, and Todd Walter, *"GNSS Spoofing Detection and Localization Using ADS-B Data,"* ION GNSS+ 2024, pp. 796–803, DOI `10.33012/2024.19749`.
- **One-line summary:** Uses high-altitude commercial ADS-B trajectories and integrity indicators as an opportunistic wide-area sensor network to detect and localize GNSS spoofing.
- **Method:** Analyzes abnormal airborne position trajectories and ADS-B quality indicators across aircraft within line of sight to flag spoofing episodes and estimate interference footprints.
- **Data:** Global crowdsourced ADS-B position and integrity messages.
- **Limitation:** Does not benchmark rule-based detectors against unsupervised ML anomaly detectors under a temporal train/test split, does not integrate terrestrial MLAT residuals, and targets emitter localization rather than a South Asia aggregate civil-impact dataset.
- **How this study differs:** this study combines multi-aircraft convergence and kinematic rules with MLAT cross-validation and ML benchmarks on South Asia (2023–2026), releases aggregate-only ODbL data, and explicitly avoids emitter localization/attribution.

### 2.3 Romano, Lo, Liu, Chen, & Walter (2026) — Effects of Detected Spoofing Patterns (`romano2026spoofing`)
- **Reference:** Alex Romano, Sherman Lo, Zixi Liu, Yu-Hsuan Chen, and Todd Walter, *"Analyzing the Effects of Detected Spoofing Patterns on an Aircraft,"* ION 2026 Pacific PNT Meeting, pp. 576–597, DOI `10.33012/2026.20637`.
- **One-line summary:** Catalogues ADS-B-observed spoofing trajectory geometries (including along the India–Pakistan border) and simulates their flight-control impact on fixed-wing aircraft.
- **Method:** Extracts real spoofed trajectory geometries (circles, polygons, figure-8s, false approaches) from ADS-B hotspots and runs parameterized aircraft/autopilot simulations across sensor-dependency modes.
- **Data:** Crowdsourced ADS-B spoofing episodes from Russia, Myanmar, and the India–Pakistan border region, paired with a fixed-wing aircraft simulation architecture.
- **Limitation:** Focuses on individual-aircraft control-loop simulation rather than longitudinal regional mapping, detector precision/recall evaluation on a gold set, or aggregate counts of civil flights and routes affected across South Asia.
- **How this study differs:** this study complements aircraft-level simulation with a multi-year regional empirical study of South Asia, formally comparing rule-based and ML spoofing detectors and measuring macro-level civil-aviation impact.

### 2.4 Sonnleitner (2025) — Wide-Area MLAT with Low-Cost ADS-B Receivers (`sonnleitner2025wmlat`)
- **Reference:** Clemens Sonnleitner, *"Wide-area Multilateration Airspace Surveillance with Unsynchronized Low-Cost ADS-B Receivers Using TDOA Observations,"* *NAVIGATION: Journal of the Institute of Navigation*, 2025, DOI `10.33012/navi.704`.
- **One-line summary:** Demonstrates GNSS-independent TDOA/multilateration (MLAT) aircraft positioning using unsynchronized low-cost ADS-B receivers.
- **Method:** Estimates independent aircraft positions from Time Difference of Arrival (TDOA) observations across ground receivers without relying on airborne GNSS navigation solutions.
- **Data:** Terrestrial low-cost ADS-B receiver TDOA observations.
- **Limitation:** Addresses MLAT positioning algorithm design rather than longitudinal GNSS interference mapping or combining MLAT residuals with kinematic/cluster/ML spoofing detectors in receiver-sparse South Asian airspace.
- **How this study differs:** this study operationalizes crowdsourced MLAT positions directly as an independent spoofing cross-check (detector D4: ADS-B vs. MLAT position residual), while explicitly measuring MLAT sparsity in the South Asia bounding box (M2) so detection does not fail where MLAT is absent.

---

## 3. Regional & Operational Reports

### 3.1 Lo et al. (2026) — Global Aviation Spoofing 2024–2025 (`lo2026global`)
- **Reference:** Sherman Lo, Zixi Liu, Lyla Ibrahim, Yu Hsuan Chen, Dennis Akos, and Todd Walter, *"Global Incidents of Aviation Spoofing in 2024-2025 Detected with Automatic Dependent Surveillance Broadcast,"* ION ITM 2026, DOI `10.33012/2026.20527`.
- **One-line summary:** Global survey of 2024–2025 aviation GNSS spoofing hotspots detected via ADS-B, explicitly documenting persistent spoofing along the India–Pakistan border.
- **Method:** Aggregates and characterizes ADS-B-detected spoofing incidents globally by region, persistence, and trajectory anomalies across 2024–2025.
- **Data:** Crowdsourced global ADS-B telemetry (2024–2025).
- **Limitation:** Provides a broad global overview rather than a deep South Asia crisis-controlled study with seasonal 2024 baselines, open aggregate H3 datasets, gold-set intra-rater reliability, or rule-vs.-ML detector benchmarks.
- **How this study differs:** this study drills deeply into South Asia (2023–2026), statistically tests changes across baseline, pre-crisis, April–May 2025 crisis, and post-crisis windows, validates detections with a hand-labelled gold set (Cohen's kappa), and publishes open aggregate data.

### 3.2 Secure World Foundation (2026) via *Inside GNSS* (`insidegnss2026swf`, `TODO-CITE` for full SWF report PDF)
- **Reference:** *Inside GNSS*, *"GNSS Interference Now a Constant of Modern Conflict, SWF Annual Report Finds"* (April 8, 2026, `https://insidegnss.com/gnss-interference-now-a-constant-of-modern-conflict-swf-annual-report-finds/`), summarizing Victoria Samson and Kathleen Brett (eds.), *Global Counterspace Capabilities: An Open Source Assessment* (Secure World Foundation, 2026; primary PDF metadata tracked in `paper/references_todo.md`).
- **One-line summary:** Open-source security assessment documenting persistent 2025 GNSS jamming and spoofing in global conflict zones, including spillover into civil air corridors during the 2025 India–Pakistan crisis.
- **Method:** Qualitative open-source intelligence synthesis combining regulatory advisories, aviation notices, and third-party tracking reports.
- **Data:** Secondary policy, media, regulatory (ICAO/ITU/DGCA), and open-source reporting.
- **Limitation:** Qualitative narrative synthesis without raw telemetry processing, quantitative uncertainty bounds, detector evaluation, or reproducible aggregate datasets.
- **How this study differs:** this study tests the qualitative regional narrative quantitatively using reproducible multi-source ADS-B telemetry, formal non-parametric hypothesis tests with effect sizes across crisis vs. baseline windows, and strictly neutral civil-safety framing.

### 3.3 OPSGROUP GPS Spoofing Workgroup (2024) (`opsgroup2024final`)
- **Reference:** OPSGROUP GPS Spoofing Workgroup, *GPS Spoofing Workgroup Final Report*, September 6, 2024 (`https://ops.group/dashboard/wp-content/uploads/2024/09/GPS-Spoofing-Final-Report-OPSGROUP-WG-OG24.pdf`).
- **One-line summary:** Industry safety report synthesizing flight-crew reports on civil-aviation avionics failures caused by GNSS spoofing.
- **Method:** Structured working-group synthesis of pilot incident reports, avionics failure modes (IRS/FMS shifts, false EGPWS terrain alerts, clock jumps), and operational mitigations.
- **Data:** Voluntary flight-crew and operator incident submissions worldwide (2023–2024).
- **Limitation:** Self-reported incident samples suffer from reporting bias, lack continuous spatiotemporal denominator counts (total flights exposed), and do not cover the 2025–2026 South Asia period.
- **How this study differs:** this study provides continuous, denominator-normalized civil-aviation exposure counts (affected flights, flight-hours, airports, and routes) derived systematically from crowdsourced ADS-B over South Asia (2023–2026).

---

## 4. Eastern Europe and Baltic Studies

### 4.1 Figuet, Waltert, Felux, & Olive (2022) — Eastern Europe Jamming (`figuet2022eastern`)
- **Reference:** Benoit Figuet, Manuel Waltert, Michael Felux, and Xavier Olive, *"GNSS Jamming and Its Effect on Air Traffic in Eastern Europe,"* 10th OpenSky Symposium, *Engineering Proceedings* (MDPI), Vol. 28, Art. 12, 2022, DOI `10.3390/engproc2022028012`.
- **One-line summary:** Seminal OpenSky study mapping 2022 Eastern European and Baltic GNSS jamming via ADS-B integrity drops and evaluating operational air-traffic impact.
- **Method:** Tracks drops in ADS-B integrity/accuracy indicators (NIC/NACp) across flight trajectories and altitudes to map jamming hotspots and measure affected traffic flows.
- **Data:** Historical ADS-B trajectory archive from the OpenSky Network over Eastern Europe and the Baltic region (2022).
- **Limitation:** Focuses on NIC/NACp jamming in Eastern Europe (where OpenSky receiver density is high), predates the large-scale civil aviation spoofing surge of 2023–2025, and does not include ML detector benchmarks or South Asian airspace.
- **How this study differs:** this study adapts OpenSky-style integrity mapping to receiver-sparser South Asian airspace across three data sources (`adsb.lol`, ADS-B Exchange samples, OpenSky), adds dedicated spoofing detection (D1–D5 + ML), and evaluates sensitivity to coverage thresholds.

### 4.2 Felux, Fol, Figuet, Waltert, & Olive (2024) — Impacts of GNSS Jamming on Aviation (`felux2024impacts`)
- **Reference:** Michael Felux, Patric Fol, Benoit Figuet, Manuel Waltert, and Xavier Olive, *"Impacts of Global Navigation Satellite System Jamming on Aviation,"* *NAVIGATION: Journal of the Institute of Navigation*, Vol. 71, Issue 3, 2024, DOI `10.33012/navi.657`.
- **One-line summary:** Journal-length quantitative study of European/Eastern European GNSS jamming patterns and aviation safety/operational impacts using OpenSky ADS-B data.
- **Method:** Evaluates transmitted ADS-B NIC and NACp degradation over time, altitude, and airspace regions to quantify how frequently civil flights lose GNSS integrity.
- **Data:** Multi-month OpenSky Network ADS-B datasets over European and Eastern European airspace.
- **Limitation:** Explicitly scopes out the post-late-2023 spoofing wave to focus primarily on jamming, covers European airspace rather than South Asia, and does not compare rule-based vs. ML spoofing detectors on a labelled gold set.
- **How this study differs:** this study addresses both jamming and spoofing simultaneously over South Asia (2023–2026), validates detectors on a hand-labelled gold set with bootstrap confidence intervals, and releases an open aggregate dataset.

### 4.3 Felux, Lenders, Strohmeier, Figuet, & Monstein (2025) — GNSS Risks in Conflict Zones (`felux2025turbulence`)
- **Reference:** Michael Felux, Vincent Lenders, Martin Strohmeier, Benoit Figuet, and Raphael Monstein, *"Navigating Turbulence: Understanding New GNSS Risks in Conflict Zones,"* 17th International Conference on Cyber Conflict (CyCon), NATO CCDCOE, 2025, DOI `10.23919/CyCon65856.2025.11103718`.
- **One-line summary:** Tracks the 2024 surge in both GNSS jamming and spoofing across major conflict zones—including the Black Sea, Eastern Mediterranean, and the India–Pakistan border—using OpenSky data.
- **Method:** Applies an OpenSky-based ADS-B interference monitoring pipeline to detect and compare 2024 jamming and spoofing activity across multiple conflict-adjacent airspaces.
- **Data:** 2024 OpenSky Network ADS-B telemetry across European, Middle Eastern, and South Asian conflict-adjacent regions.
- **Limitation:** Ends with 2024 data (prior to the April–May 2025 India–Pakistan crisis), treats South Asia as one of several global vignettes rather than a dedicated study, and does not release a validated regional dataset or ML detector benchmark.
- **How this study differs:** this study extends through 2025–2026 to capture the April–May 2025 crisis against a controlled 2024 baseline, fuses multiple open ADS-B/MLAT sources to mitigate OpenSky sparsity in South Asia, and benchmarks rules vs. ML on a gold set.

---

## 5. Machine Learning for GNSS Interference and ADS-B Anomalies

### 5.1 Habler & Shabtai (2018) — LSTM Autoencoder for ADS-B Anomalies (`habler2018lstm`)
- **Reference:** Edan Habler and Asaf Shabtai, *"Using LSTM encoder-decoder algorithm for detecting anomalous ADS-B messages,"* *Computers & Security*, Vol. 78, pp. 155–173, 2018, DOI `10.1016/j.cose.2018.07.004`.
- **One-line summary:** Foundational unsupervised deep-learning method using an LSTM encoder–decoder reconstruction error to detect spoofed or manipulated ADS-B trajectory sequences.
- **Method:** Trains an LSTM autoencoder on normal flight trajectory windows and flags incoming ADS-B message sequences whose reconstruction error exceeds a threshold.
- **Data:** Flight trajectory ADS-B streams augmented with simulated/injected message manipulation attacks.
- **Limitation:** Evaluated primarily on synthetic ADS-B protocol-injection anomalies rather than real-world wide-area GNSS jamming/spoofing campaigns, lacks multi-aircraft spatial context or MLAT cross-checks, and does not compare against domain-specific physical rules on real interference events.
- **How this study differs:** this study includes an LSTM autoencoder alongside Isolation Forest and LOF in M8, enriches inputs with integrity (NIC/NACp), altitude-divergence, MLAT-residual, and neighbouring-aircraft features, and tests fairly against simple physical rules (D1–D5) on real, hand-verified South Asian events using a temporal split.

### 5.2 Frangakis et al. (2025) — Unsupervised ML Models for ADS-B GPS Spoofing (`frangakis2025unsupervised`)
- **Reference:** Helena Gico Lima Frangakis, Pedro Henrique Valença da Rocha, Emilly Yadah Gomes de Oliveira, and Kaylanne Roberta de Lima Gonçalves, *"GPS Spoofing Detection in ADS-B Using Unsupervised Anomaly Detection Models,"* III Congresso Aeroespacial Brasileiro, 2025, DOI `10.29327/9786527220794.1443258`.
- **One-line summary:** Compares unsupervised anomaly detectors (Isolation Forest, Local Outlier Factor, One-Class SVM, and Autoencoders) for flagging GPS spoofing in ADS-B trajectories.
- **Method:** Extracts trajectory-level kinematic/positional features from ADS-B messages and evaluates four unsupervised outlier models without requiring labelled attack training sets.
- **Data:** ADS-B trajectory datasets with anomalous/spoofed flight segments.
- **Limitation:** Does not benchmark unsupervised ML against structured domain rules (convergence clusters, MLAT disagreement, integrity-drop sequences), does not report false alarms per 1,000 flight-hours with bootstrap confidence intervals on an intra-rater-validated regional gold set, and does not study South Asia.
- **How this study differs:** this study directly compares Isolation Forest, LOF, and LSTM autoencoders against five transparent rule-based detectors (individually and combined), enforces a strict temporal train/test split to prevent leakage, reports PR-AUC, F1, and false alarms per 1,000 flight-hours with 95% bootstrap CIs, and conducts feature ablations.

### 5.3 Mohanty & Gao (2024) & Ghanbarzade & Soleimani (2025) — ML Surveys & Signal-Level Detection (`mohanty2024survey`, `ghanbarzade2025gnss`)
- **Reference:** Adyasha Mohanty and Grace Xingxin Gao, *"A survey of machine learning techniques for improving Global Navigation Satellite Systems,"* *EURASIP Journal on Advances in Signal Processing*, 2024, DOI `10.1186/s13634-024-01167-7`; and Ali Ghanbarzade and Hossein Soleimani, *"GNSS/GPS Spoofing and Jamming Identification Using Machine Learning and Deep Learning,"* `arXiv:2501.02352`, 2025, DOI `10.48550/arXiv.2501.02352`.
- **One-line summary:** Comprehensive ML-for-GNSS survey and recent deep-learning signal-classification study demonstrating high accuracy on RF/receiver-level jamming and spoofing detection.
- **Method:** Reviews and applies classical ML (Random Forest, SVM, Isolation Forest) and deep learning (CNN/spectrogram STFT classifiers) to GNSS receiver observables and raw IQ RF samples.
- **Data:** Direct GNSS receiver observables and raw RF IQ datasets rather than crowdsourced civil aviation ADS-B streams.
- **Limitation:** Requires direct receiver-level observables or raw IQ RF captures that are unavailable across wide geographic regions like South Asia without dedicated ground monitoring hardware.
- **How this study differs:** this study operates purely on open, crowdsourced airborne ADS-B and MLAT telemetry—making multi-year regional monitoring feasible without specialized RF hardware—while explicitly acknowledging the lack of direct RF measurements as a core limitation.

---

## Summary Comparison Matrix

| # | Work | Category | Region / Period | Spoofing? | ML vs. Rules? | Hand-Verified Gold Set? | Open Aggregate Data? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | GPSJAM (2022–) | Jamming map | Global (2022–) | Indirect (NIC) | No | No | Map tiles / CSV |
| 2 | Stanford RFI / Liu et al. (2022) | Jamming map | Global (2022–) | Separate (2024) | No | No | JSON tools |
| 3 | `noise-floor` (`TODO-CITE`) | Jamming map | Global | Indirect | No | No | Yes (ODbL) |
| 4 | Park et al. (2026) | ADS-B spoofing | NE Asia | Yes | No | NOTAM windows | No |
| 5 | Liu et al. (2024) | ADS-B spoofing | Global | Yes | No | No | No |
| 6 | Romano et al. (2026) | ADS-B spoofing | Hotspots + sim | Yes | No | No | No |
| 7 | Sonnleitner (2025) | MLAT / ADS-B | Regional TDOA | Enabler | No | No | No |
| 8 | Lo et al. (2026) | Regional / global | Global (2024–25) | Yes | No | No | No |
| 9 | SWF / *Inside GNSS* (2026) | Regional report | Global / S. Asia | Qualitative | No | No | No |
| 10 | OPSGROUP (2024) | Operational report | Global (2023–24) | Pilot reports | No | No | Summary report |
| 11 | Figuet et al. (2022) | Eastern Europe | E. Europe (2022) | No (jamming) | No | No | No |
| 12 | Felux et al. (2024) | Eastern Europe | Europe (2022–23) | No (jamming) | No | No | No |
| 13 | Felux et al. (2025) | Conflict zones | Global (2024) | Yes | No | No | No |
| 14 | Habler & Shabtai (2018) | ML / ADS-B | Synthetic/ADS-B | Protocol/pos | LSTM-AE only | Synthetic | No |
| 15 | Frangakis et al. (2025) | ML / ADS-B | ADS-B tracks | Yes | ML only | No kappa/CIs | No |
| 16 | Mohanty & Gao (2024); Ghanbarzade & Soleimani (2025) | ML / GNSS RF | Receiver/IQ | Yes | RF-level | RF datasets | Benchmarks |
| — | **this study (ours)** | **All 5 combined** | **South Asia (2023–26)** | **Yes (D1–D5 + ML)** | **Yes (temporal split, CIs)** | **Yes (250–300, kappa)** | **Yes (ODbL 1.0)** |
