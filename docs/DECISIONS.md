# GNSS-ADS-B Study — Decision Records

Record every methodological, architectural, and parameter decision using the
standard format: ID, date, decision, alternatives considered, reason, consequences.

---

## D-001 — Study Area Bounding Box
- **Date:** 2026-12-07
- **Decision:** Define the default study bounding box as latitude `23.0` to `37.5` N and longitude `60.0` to `80.0` E in `config/config.yaml`.
- **Alternatives considered:** Narrower box covering only the India–Pakistan border; wider South Asia box including southern India and Iran.
- **Reason:** Captures Pakistan, Afghanistan, and northwest India (RQ1/RQ2 focus) while bounding raw data volume for laptop-scale processing.
- **Consequences:** All parsers must filter to this bounding box at read time; scope remains subject to review at the M2 feasibility gate.

## D-002 — Spatial Aggregation Grid (H3 Resolution)
- **Date:** 2026-12-07
- **Decision:** Use H3 resolution `5` as the primary spatial grid, with resolution `4` included in sensitivity checks.
- **Alternatives considered:** Regular lat/lon grid; H3 resolution `4` only; H3 resolution `6`.
- **Reason:** H3 hexagonal cells provide approximately equal-area spatial binning, align with common crowdsourced GNSS interference mapping conventions, and balance spatial detail against thin receiver coverage.
- **Consequences:** Sensitivity across H3 resolutions `4` and `5` will be evaluated quantitatively in M5.

## D-003 — Baseline Jamming Indicator Thresholds
- **Date:** 2026-12-07
- **Decision:** Define low-integrity position reports initially as `NIC < 5` with a minimum of `10` unique aircraft per H3 cell per time bin; test sensitivity across `NIC < {4, 5, 6}` and minimum aircraft `{5, 10, 20}`.
- **Alternatives considered:** `NIC == 0` only; `NIC < 7`; lower minimum aircraft cutoff (`3` or `5`).
- **Reason:** Matches common ADS-B navigation integrity thresholds while filtering out sparse-traffic noise cells.
- **Consequences:** Exact field availability and empirical NIC distributions will be inspected in M2/M4 before finalising thresholds.

## D-004 — Study Time Windows (Crisis and Baselines)
- **Date:** 2026-12-07
- **Decision:** Set the primary crisis analysis window to `2025-04-15` through `2025-06-15`, paired with the matching calendar baseline window in 2024 (`2024-04-15` through `2024-06-15`) and monthly samples starting `2023-01-01` through latest available.
- **Alternatives considered:** Single-week crisis window; continuous multi-year daily download across all years.
- **Reason:** Balances temporal coverage for RQ1/RQ2 (including seasonal control via the 2024 calendar window) against disk and compute constraints.
- **Consequences:** Final date coverage will be confirmed after disk/coverage estimates in M2.

## D-005 — Laptop-Friendly Tooling Stack and Python Version
- **Date:** 2026-12-07
- **Decision:** Pin Python `3.12` via `.python-version`, manage dependencies with `uv` (`pyproject.toml` + `uv.lock`), use Polars + DuckDB + Parquet for streaming/chunked analytics, `ruff` for lint/format, and `pytest` for testing.
- **Alternatives considered:** Pandas + CSV; Spark/Dask cluster stack; Python 3.13.
- **Reason:** 8–16 GB RAM laptop constraint requires low-memory columnar processing; Python 3.12 ensures broad prebuilt wheel availability for geospatial and scientific libraries; `uv` provides fast, reproducible lockfiles.
- **Consequences:** Optional heavy dependencies (`pyopensky`, `folium`, `streamlit`, `torch`) are isolated as optional dependency groups in `pyproject.toml` so base `make setup` stays fast.

## D-006 — Restrict NIC Jamming Metrics to Genuine ADS-B (`type == "adsb_icao"`)
- **Date:** 2026-12-07
- **Decision:** Compute NIC-based jamming indicators and spatial coverage maps strictly on civil `type == "adsb_icao"` rows (`(dbFlags & 1) == 0`), excluding `type == "other"` and `mode_s` rows.
- **Alternatives considered:** Include all rows with non-null `nic` regardless of `type`.
- **Reason:** M2 inspection of real ADS-B Exchange `readsb-hist` samples (`2025-05-01`, `2025-06-01`) revealed that 100.0% of civil `type == "other"` rows (`26,294/26,294` and `9,426/9,426`, all with `rssi = -49.5` and missing `nac_p`) emit hardcoded `nic = 0`. Including them inflated overall low-NIC share from `1.86%` to `20.01%` on `2025-05-01` and created 100% false-positive jamming over otherwise uncovered Afghanistan.
- **Consequences:** All downstream parsers (`M3`), QA filters (`M4`), and jamming indicators (`M5`) will preserve `source_msg_type` (`type`) and filter NIC metrics to genuine ADS-B reports while logging excluded `type == "other"` row counts in `docs/DATA_CARD.md`.

## D-007 — M2 Go/No-Go Gate Decision: Option B (Narrowed Scope Without OpenSky Dependency)
- **Date:** 2026-12-07
- **Decision:** Proceed under **Option B** from `docs/M2_FEASIBILITY.md`:
  1. Narrow primary geographic claims to the well-covered **Pakistan–NW India aviation corridor** (Punjab/Lahore–Amritsar–Islamabad, Sindh/Karachi, Delhi–Rajasthan–Gujarat, and Arabian Sea approaches); keep full `23.0–37.5°N, 60.0–80.0°E` bounding box for transparent coverage mapping and report Afghanistan and western Balochistan explicitly as receiver-uncovered.
  2. Use **ADS-B Exchange 1st-of-month `readsb-hist` samples** (`2023-01` through `2026-12`, up to 48 monthly dates, bbox-filtered at download) for multi-year longitudinal South Asia mapping (RQ1) and monthly crisis/baseline checkpoints.
  3. Use **`adsb.lol` daily `globe_history`** archives selectively for high-resolution daily **Delhi-hub** trajectory/crisis-window analysis (RQ2/RQ3) and ODbL aggregate release, streaming extraction and deleting global `.tar.*` parts once bbox Parquet partitions are verified.
  4. Scope Detector **D4 (MLAT disagreement)** as an opportunistic confirming check (reporting terrestrial MLAT sparsity of `0.000%`–`0.016%` transparently), while D1 (kinematics), D2 (convergence clusters), D3 (`alt_geom` vs. `alt_baro`), and D5 (integrity-drop + `gpsOkBefore`) carry primary spoofing detection.
  5. Keep `opensky.py` download/parse code implemented and fixture-tested for future extensibility without blocking on OpenSky Trino approval.
- **Alternatives considered:** Option A (wait for OpenSky academic Trino approval for daily Pakistan coverage); Option C (full 124+ day raw global `adsb.lol` retention on external drive).
- **Reason:** User approved Option B at the M2 🚦 gate to proceed immediately within laptop disk/bandwidth budgets while keeping claims strictly honest to verified terrestrial coverage.
- **Consequences:** RQ2 daily resolution applies specifically to the Delhi terminal area (`adsb.lol`), complemented by monthly Pakistan–NW India checkpoints (`Apr 1, May 1, Jun 1, Jul 1` in 2024 & 2025 from ADS-B Exchange); limitations will be stated clearly next to every finding in M9 and the paper.

## D-008 — Compute Dual-Integrity (`NIC < 5 & NACp < 8`) Alongside `NIC < 5`
- **Date:** 2026-12-07
- **Decision:** Retain `NIC < 5` as the configured primary jamming indicator while computing `NACp < 8` and dual-integrity (`NIC < 5 & NACp < 8`) columns alongside it in `jamming_daily_h3_*.parquet` and `jamming_hourly_h3_res5.parquet`.
- **Alternatives considered:** Report `NIC < 5` alone; replace `NIC < 5` with `NACp < 8`.
- **Reason:** M5 baseline diagnostics against GPSJAM showed that on quiet `2025-05-01`, `43.2%` (`841/1,945`) of civil `adsb_icao` `NIC < 5` rows still carried `NACp >= 8` (routine transponder `NIC = 0` noise), inflating high-interference H3-4 cells from `6` to `70` (GPSJAM flagged `0`). On active `2025-06-01`, requiring `NIC < 5 & NACp < 8` lifted GPSJAM high-cell Jaccard overlap from `0.2907` to `0.5227` (`Pearson r = 0.8456`, `p = 1.8e-130`), while `NACp < 8` reached `r = 0.8672`.
- **Consequences:** Downstream temporal and spatial analyses (`M9`) can report primary `NIC < 5` alongside dual-integrity (`NIC < 5 & NACp < 8`) as a high-specificity robustness check against transponder-version noise.

## D-009 — Spoofing Detector Calibration (D1 Jitter Guard, D2 Cruise/Inconsistency Filter, D3 ISA Band Detrending)
- **Date:** 2026-12-07
- **Decision:**
  1. **D1 (Kinematic impossibility):** Guard implied velocity with `dt >= 2.0 s` (except teleport jumps `>= 25 km` in `<= 60 s`) and require `step_dist_km >= 3.0 km` on reported-vs.-implied speed mismatch (`> 250 km/h`), strictly within `(aircraft_key, segment_id)`.
  2. **D2 (DBSCAN convergence):** Run Haversine DBSCAN across overlapping `120 s` windows on cruise (`alt_baro >= 10,000 ft`) or anomaly-flagged points, requiring `>= 3` distinct aircraft plus parameter inconsistency (tight collapse `<= 5 km` with track dispersion `>= 45 deg` / altitude spread `>= 3,000 ft` / speed spread `>= 100 kt`, OR `>= 2` aircraft with co-occurring NIC/D1/D3 flags).
  3. **D3 (Altitude divergence):** Subtract the per-5,000-ft barometric altitude-band median of `alt_geom - alt_baro` before applying the `2,500 ft` threshold (`alt_baro >= 5,000 ft`).
- **Alternatives considered:** Raw un-detrended `|alt_geom - alt_baro| > 2,500 ft`; unconstrained DBSCAN including low-altitude airport terminal traffic.
- **Reason:** M6 inspection on real `2025-06-01` data showed South Asian summer ISA heat naturally shifts median `alt_geom - alt_baro` to `+2,000 ft` (`p95 = +2,700 ft`), which would cause `23,021` false D3 alerts (`18.8%` of the day) without band detrending; band detrending isolated `295` genuine vertical anomalies (`~3,700–5,875 ft` residual) that co-occur cleanly with D1/D2/D5 spoofing events.
- **Consequences:** All five detectors achieve `>= 0.9` recall (observed `1.0`) with `0` false alarms on synthetic-injection benchmarks while surfacing sharp multi-detector real events.

## D-010 — Strict Blind Mode (Default ON), Anti-Bias UI, and Dash + Plotly Labelling Architecture
- **Date:** 2026-12-08
- **Decision:** Rebuild the M7 manual labelling interface (`src/gnss_adsb/label/labeling_app.py`) as an interactive **Dash + Plotly** app backed by per-event **Parquet** caches (`data/interim/gold_viz_cache/<sample_id>.parquet`), enforcing strict **Blind Mode ON by default** and disciplined visual noise limits:
  1. **Strict Blind Mode (default ON):** Hide all detector names (`D1`–`D5`), stratum tags (`multi_detector`, `pure_jamming`, `unflagged_control`), automated verdict text, "objective clues", and summary metric cards from the labelling workspace; isolate the Decision Guide & Glossary strictly in a separate tab. Record `blind_mode` (`true`/`false`) alongside every saved label in `data/gold/labels_round{1,2}.csv`.
  2. **Interactive linked layout:** Large real Carto Positron map (`go.Scattermap`, no token) on the left paired with three stacked shared-x time strips on the right (Integrity, Speed, Altitude Residual) with synchronized hover/click cursors.
  3. **Visual noise discipline:** `NIC`/`NACp` as step lines (`line_shape="hv"`), all lines broken across time gaps `> 2 min` (`None`), implied speed as dots only for consecutive points `< 2 min` apart (y-axis capped at `2,500 km/h`), altitude residual in its own strip with no twin axes, nearby aircraft bounded to `±10 min` and `<= 150 km` (faded grey; low-NIC neighbours in one accent colour), only grey gap shading plus a thin event-window bar, max 4 chromatic colours, and one legend. Reserve `matplotlib` strictly for publication paper figures (`src/gnss_adsb/viz/figures.py`).
- **Alternatives considered:** Static Matplotlib PNGs with inline automated clue cards and metric badges on the labelling screen; leaving blind mode unrecorded in the label CSV.
- **Reason:** Because Milestone 8 (RQ3) evaluates rule-based detectors (`D1`–`D5`) against ML models on this gold set, surfacing detector tags, derived heuristic clues, or threshold-coloured metric verdicts directly beside the plot introduces circular confirmation bias (Risk `R-06`), artificially inflating rule-detector precision/recall. Showing clean raw trajectory and telemetry visuals on a real interactive basemap with linked map–time cursors lets the human expert judge physical reality directly while recording `blind_mode` per row for full auditability in the paper.
- **Consequences:** Automated unit tests (`tests/test_labeling.py`) verify that zero detector names or verdict text render in the labelling tab when blind mode is ON; pre-cached per-event Parquets make switching across all `280` events near-instantaneous; any label made with blind mode toggled OFF is transparently flagged in `labels_round{1,2}.csv` for sensitivity reporting.

## D-011 — Okabe–Ito Dual-Theme Colour System (`Dusk` / `Paper`) & WCAG AA Contrast Audit (Phase 0)
- **Date:** 2026-12-08
- **Decision:** Centralize all labelling UI and Plotly chart colours in a single token module (`src/gnss_adsb/label/theme.py`) providing two Okabe–Ito colour-blind-safe themes — **`Dusk`** (default, soft dark slate `#1B1F27` / `#232833`, `carto-darkmatter`) and **`Paper`** (warm off-white `#F4F1EA` / `#FBF9F4`, `carto-positron`, used for daytime sessions and future casebook PNG exports) — toggled in the top bar and persisted via `dcc.Store(storage_type="local")`. Register `gnss_adsb_dusk` and `gnss_adsb_paper` in `plotly.io.templates`, drive Dash CSS strictly via CSS custom properties, prohibit `#FFFFFF`/`#000000` everywhere, enforce zero hard-coded hex/rgb literals outside `theme.py` via unit test, and pair every semantic colour with a redundant non-colour cue (filled circle vs. vector triangle, solid vs. dotted step lines, dashed jump segment + `▲` markers, vector hollow diamond for MLAT, subtle left-border + `✓` on selected label button).
- **Alternatives considered:** Hard-coded light-only colours across layout and plots; relying on colour alone to differentiate healthy vs. degraded points and MLAT vs. ADS-B.
- **Reason:** Multi-hour manual gold-set annotation causes visual fatigue on pure-white surfaces, while encoding evidence channels by colour (blue = healthy, vermillion = integrity, reddish purple = motion/altitude, amber = nearby context, bluish green = MLAT, neutral grey = missing data) plus redundant shape/line-style cues ensures consistent discrimination under deuteranopia and protanopia without exposing detector verdicts in Blind Mode.
- **Verified WCAG AA Contrast Audit (`uv run python -m gnss_adsb.label.theme --check-contrast`, threshold ≥ 4.5:1):**
  - **Dusk:** `text_primary (#E6E8EC)` on `bg (#1B1F27)` = **`13.46:1`**, on `surface (#232833)` = **`12.03:1`**, on `surface_2 (#2B3140)` = **`10.59:1`**; `text_secondary (#A9B0BC)` on `bg` = **`7.57:1`**, on `surface` = **`6.76:1`**, on `surface_2` = **`5.95:1`** (6/6 PASS).
  - **Paper:** `text_primary (#2B2A28)` on `bg (#F4F1EA)` = **`12.71:1`**, on `surface (#FBF9F4)` = **`13.63:1`**, on `surface_2 (#EFEBE2)` = **`12.05:1`**; `text_secondary (#6B675F)` on `bg` = **`4.99:1`**, on `surface` = **`5.35:1`**, on `surface_2` = **`4.73:1`** (6/6 PASS).
- **Consequences:** All subsequent labelling app phases (Phases A–H) import colours strictly from `src/gnss_adsb/label/theme.py` and inherit both Dusk and Paper themes automatically; colour-blind simulation screenshots (`deuteranopia` & `protanopia` via Viénot 1999) for `gs_006` and `gs_010` are archived in `docs/theme_check/`.

## D-012 — `adsb.lol` Trace Integrity Bounded Carry-Forward (`≤ 30 s`), Missing-Value Hatching, & GPS-Altitude Consistency Rule
- **Date:** 2026-12-08
- **Decision:**
  1. **Bounded `≤ 30 s` carry-forward in `readsb_trace.py` (configurable via `config.yaml: parsing.trace_integrity_carry_forward_sec: 30.0`):** Never default absent `nic`, `nac_p`, `rc`, `sil`, or `version` fields to `0`. Carry forward each field independently from its most recent non-null `pt[8]` observation only when `0 <= dt <= 30.0 s`; leave strictly `null` beyond `30 s` or when never observed. Mirror the identical rule in `notebooks/cloud_ingest.ipynb` and backfill all `57` `adsblol_trace` Parquet partitions.
  2. **Integrity strip missing-value distinction:** Keep Integrity strip y-range fixed at `[-0.5, 11.5]` with a visible zero baseline so solid vermillion lines at `NIC = 0` are unmistakable, and render `nic is None` intervals as grey diagonally hatched polygons (`fillpattern.shape = "/"`), clearly distinct from `NIC = 0`.
  3. **Full `±15 min` context:** Raise target cache point limit to `2,000` and stitch adjacent UTC-day partitions when `[start_ms - 15 min, end_ms + 15 min]` crosses midnight.
  4. **Decision Guide rule:** Add explicit rule to both the Decision Guide tab and `docs/LABEL_PROTOCOL.md`: *"GPS altitude still reported and consistent while NIC/NACp = 0 → the GPS is probably working; suspect reporting/data issue, not jamming."*
- **Alternatives considered:** Leaving 75% of `adsblol_trace` rows `null` with no carry-forward; carrying forward indefinitely across gaps; defaulting absent fields to `0`.
- **Reason:** Auditing `500` raw `adsb.lol` traces (`145,100` `pt[8]` dicts) confirmed `readsb` only writes `pt[8]` on ~25% of points (median `18.17 s` spacing), and neither parser ever defaulted absent fields to `0`. Without short-window carry-forward, 75% `null` rates broke Integrity step lines and produced `34` fragmented `adsblol_trace` spoofing events (`2,326` → `2,292`). Carrying forward strictly within `<= 30 s` reduced `adsblol_trace` `nic` nulls from `75.0%` to `18.6%` (`nac_p` `75.4%` → `19.6%`) while preserving genuine `> 30 s` missing spans as hatched gaps and preventing false zero-inflation (`nic == 0`: `0.31%` → `0.99%`, proportional to non-null coverage).
- **Consequences:** All `67` `adsblol_trace` gold-set items retain valid `source_event_id`s (`0` dropped), `66/67` now display continuous `≤ 30 s` integrity traces with grey hatched missing intervals beyond `30 s`, and `14` raw `all-NIC-0` `adsblol_trace` candidates have been audited and documented for optional re-sampling (including `5` very short 5–8 pt edge snippets).

## D-013 — Per-Segment Nearby Aircraft Colouring, Track Low-NIC Share Hover, & Dashed Persistent-Low Style
- **Date:** 2026-12-08
- **Decision:** In `build_map_figure()` (`src/gnss_adsb/label/labeling_app.py`), colour nearby aircraft tracks **per consecutive segment** rather than colouring the entire neighbour track whenever any single point had `NIC < 5`:
  1. **Healthy segments** (both endpoints `NIC >= 5` or `null`): thin faded grey (`nearby_normal_rgba`).
  2. **Degraded segments** (either endpoint `NIC < 5`) on non-persistent neighbours: solid amber (`nearby_low_nic`).
  3. **Degraded segments** on neighbours flagged `persistent_low_integrity` (Phase A6): **dashed amber** (subdivided polylines via `_dashed_map_segment` in a dedicated fixed trace slot `Nearby persistent low-NIC (dashed)`) so chronically low-NIC transponders read visually as weak corroboration.
  4. **Neighbour hover tooltip (`Nearby points`):** Include `"low-NIC share of this track: X%"` (plus time offset, distance km, point NIC, and a persistent-low note if flagged), strictly without aircraft identifiers.
- **Alternatives considered:** Colouring an entire nearby track amber if it had even one low-NIC point; omitting persistent-low neighbours completely from the map.
- **Reason:** Colouring a neighbour's whole 150 km path amber for a single low-NIC sample (or for a transponder that broadcasts `NIC = 0` all day regardless of location) visually exaggerates regional RF corroboration and biases annotators toward `real-jamming`. Per-segment amber highlights the exact geographic zone where the neighbour degraded, the track low-NIC share immediately distinguishes localized drops (e.g. `15%`) from chronic 100%-low transponders, and dashed amber preserves transparency while demoting persistent-low aircraft to weak evidence.
- **Consequences:** `build_map_figure()` now uses `14` fixed `go.Scattermap` trace slots (preserving the zero-layer-diff MapLibre freeze fix); forward-compatible with Phase A6's `persistent_low_integrity` cache column and verified by unit tests (`test_nearby_per_segment_coloring_hover_share_and_persistent_dashed`).

## D-014 — M7 Gold-Set Finalization (`n = 169` Blind Human Labels, Zero Fabrication, Deferred Round-2 κ)
- **Date:** 2026-12-16
- **Decision:** Finalize Milestone 7 using the exact **`169` human-annotated, 100% blind (`blind_mode = true`) items** in `data/gold/labels_round1.csv` (`140` decisive: `41` `real-jamming`, `25` `real-spoofing`, `60` `clean-normal`, `7` `false-alarm-data-error`, `7` `false-alarm-coverage`; plus `29` `uncertain`). Leave the remaining `111` sampled items strictly unlabelled (never auto-fill or fabricate human labels) and record delayed Round-2 intra-rater κ (`labels_round2.csv`) transparently as `deferred_not_yet_collected` (`TODO-VERIFY`) rather than fabricating an agreement score.
- **Alternatives considered:** Auto-labelling the remaining 111 items using rule heuristics or an LLM; blocking M8–M13 indefinitely awaiting Round 2.
- **Reason:** Rule 2 (`CLAUDE.md`) strictly forbids fabricating human ground-truth labels or reliability statistics. The `169` genuinely blind human labels already cover all `7` strata (`13`–`39` items per stratum), all `4` study periods, all `4` corridors, and both data sources (`125` ADSBX + `44` `adsb.lol`), yielding a well-balanced binary evaluation set (`66` interference positives vs. `74` negatives; `25` spoofing positives vs. `115` non-spoofing).
- **Consequences:** M8 reports 95% stratified bootstrap confidence intervals on the exact `n = 140` decisive set (plus sensitivity checks including all `29` `uncertain` items). **Addendum (2026-12-16):** The author subsequently completed delayed Round-2 blind relabelling (`data/gold/labels_round2.csv`, `56/56` items `100%` Blind Mode ON, 8-day separation); across `n = 34` shared items, 6-class Cohen's $\kappa = 0.6291$ (**PASS** `>= 0.60`), binary interference $\kappa = 0.6996$, and decisive-pair binary agreement was `24/24` (`100.0%`, $\kappa = 1.000$).

---

### D-015: Unsupervised ML Model Families, Temporal Split, and Leakage-Free Thresholding (M8)

- **Date:** 2026-12-16
- **Context:** RQ3 requires a fair head-to-head comparison of rule-based detectors (`NIC<5`, dual `NIC<5 & NACp<8`, `D1–D5`, multi-detector consensus) against unsupervised ML anomaly detectors without label leakage or heavy GPU dependencies on laptop hardware.
- **Options considered:**
  1. Fit ML models on labelled gold items using k-fold CV (risks temporal leakage across crisis days and turns unsupervised detectors into semi-supervised/supervised baselines).
  2. Install PyTorch (`~250 MB` wheel) for an LSTM autoencoder alongside sklearn IF/LOF.
  3. Train three strictly unsupervised sklearn model families—Isolation Forest (`ML_IF`), novelty Local Outlier Factor (`ML_LOF`), and a Windowed Sequence Autoencoder (`ML_SEQ_AE`, bottleneck `MLPRegressor` `96→48→12→48→96` over `T=16 × 6`-channel resampled track sequences)—exclusively on `2,000` clean-regime pre-crisis track windows (`date < 2025-04-22`, excluding gold-set `(date, h3_cell)` pairs), and evaluate both zero-label (`q95`) and temporally calibrated (`< 2025-04-22` val → `>= 2025-04-22` held-out test) operating points with `B = 1,000` stratified bootstrap 95% CIs.
- **Decision:** Adopt Option 3. Name `ML_SEQ_AE` transparently as a **Windowed Sequence Autoencoder (Bottleneck MLP-AE)** in code, docs, and manuscript (never claiming an LSTM architecture when using a windowed MLP bottleneck). All parameters live in `config/config.yaml` (`ml:` block).
- **Consequences:** Full M8 benchmark runs deterministically (`seed=42`) in `12.6 s` with `550.5 MiB` peak RAM and zero extra dependencies; temporal split (`n=78` pre-crisis vs `n=62` held-out crisis/post-crisis) provides strictly out-of-sample threshold calibration and reveals complementary strengths (simple `NIC<5` and `ML_LOF` excel at general interference; `R_MULTI_DET_GE2` leads zero-label spoofing F1 at `0.633`, while temporally calibrated `ML_SEQ_AE`/`ML_ENSEMBLE` reach `0.737` F1 on held-out crisis/post-crisis spoofing, and feature ablations confirm kinematics drive spoofing separation while integrity drives general interference detection).
