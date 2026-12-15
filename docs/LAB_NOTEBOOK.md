# GNSS-ADS-B Study — Lab Notebook

> **Append-only log.** Never delete or rewrite prior entries. All timestamps use
> Asia/Karachi time (PKT, UTC+05:00).

---

## 2026-12-07 02:15 PKT — M0: Project scaffolding and environment verification

- **Tried:** Initialised the this study repository structure in `c:\work\Research\RSP-01`, created `CLAUDE.md` with all 10 non-negotiable rules and the session-start routine, created all tracking documents (`PROGRESS.md`, `docs/LAB_NOTEBOOK.md`, `docs/DECISIONS.md`, `docs/RESULTS_LOG.md`, `docs/RISKS.md`, `docs/DATA_CARD.md`, `docs/PAPER_GUIDE.md`, `CHANGELOG.md`, `paper/references.bib`, `paper/references_todo.md`), configured `config/config.yaml` with M0 defaults, and set up `pyproject.toml`, `Makefile`, `src/gnss_adsb/config.py`, and `tests/test_config.py`.
- **Environment observed:** Windows OS; `git 2.55.0.windows.5`, `uv 0.10.6`, `cpython-3.12.12` (pinned via `.python-version`), `mingw32-make.exe` available on PATH (no POSIX `make` binary in default PowerShell PATH).
- **Verification results:** Pending execution in this session (will append verified command output before committing M0).
- **Changed:** Created initial project skeleton and configuration baseline.

---

## 2026-12-07 02:21 PKT — M0: Verification pass and lockfile generation

- **Tried:** Ran `uv sync --dev`, `mingw32-make setup`, `mingw32-make lint`, `uv run ruff format --check src tests`, and `mingw32-make test`.
- **Observed:**
  - `uv sync --dev`: resolved 112 packages, built `gnss_adsb==0.1.0`, installed 41 packages into `.venv` on `CPython 3.12.12` (including `polars==2.2.0`, `duckdb==2.0.1`, `h3==4.5.1`, `pyarrow==26.0.1`, `pydantic==2.14.4`, `scikit-learn==1.9.1`, `scipy==1.18.1`, `matplotlib==3.11.2`, `ruff==0.17.6`, `pytest==9.2.0`), generated `uv.lock`.
  - `mingw32-make setup` (`uv sync --frozen --dev || uv sync --dev`): exited 0 (`Audited 41 packages in 3ms`).
  - `mingw32-make lint` (`uv run ruff check src tests`): `All checks passed!`.
  - `uv run ruff format --check src tests`: `12 files already formatted`.
  - `mingw32-make test` (`uv run pytest`): `4 passed in 0.42s`.
- **Changed:** Marked M0 `✅ done` in `PROGRESS.md`; ready to initialize git, commit, and tag `m0-complete`.

---

## 2026-12-07 02:27 PKT — M1: Prior-work map and verified bibliography

- **Tried:** Conducted primary-source bibliographic verification across all five required M1 literature categories (NIC/NACp jamming maps, ADS-B spoofing detection, South Asia regional & operational reports, Eastern Europe & Baltic studies, and ML for GNSS interference/ADS-B anomalies). Wrote `docs/RELATED_WORK.md`, populated `paper/references.bib` with verified entries only, and logged incomplete metadata items in `paper/references_todo.md` and `PROGRESS.md`.
- **Observed:**
  - Verified 16 prior-work entries across the 5 categories, including `park2026track` (`arXiv:2607.09700`, Park/Lee/Son, *IEEE Sensors Letters* 2026), `liu2024spoofing` (ION GNSS+ 2024, DOI `10.33012/2024.19749`), `lo2026global` (ION ITM 2026, DOI `10.33012/2026.20527`), `romano2026spoofing` (ION Pacific PNT 2026, DOI `10.33012/2026.20637`), `insidegnss2026swf` (*Inside GNSS* April 8, 2026 summarizing SWF *Global Counterspace Capabilities*), `figuet2022eastern` (10th OpenSky Symposium, DOI `10.3390/engproc2022028012`), `felux2024impacts` (*NAVIGATION*, DOI `10.33012/navi.657`), `felux2025turbulence` (CyCon 2025, DOI `10.23919/CyCon65856.2025.11103718`), `habler2018lstm`, `frangakis2025unsupervised`, `mohanty2024survey`, and `ghanbarzade2025gnss`.
  - Kept 4 partially verified items (`metacog-osint/noise-floor`, SWF primary PDF metadata, Felux 2023 full author list, and `park2026track` IEEE volume/DOI) out of `paper/references.bib` (or tracked as `TODO-CITE`/`TODO-VERIFY` in `paper/references_todo.md`).
  - Drafted a 4-sentence novelty statement (within the <=5-sentence limit) without overclaiming.
- **Changed:** Added `docs/RELATED_WORK.md`, updated `paper/references.bib`, `paper/references_todo.md`, `PROGRESS.md`, and `CHANGELOG.md`.

---

## 2026-12-07 04:02 PKT — M2: Data access, real schema inspection, and coverage feasibility

- **Tried:** Built `adsbx_samples.py`, `adsblol.py`, `opensky.py` (unexecuted pending access approval), and `feasibility.py` (`make feasibility`). Downloaded ADS-B Exchange `readsb-hist` samples for `2025-05-01` and `2025-06-01` (1,440 1-min snapshots each, 0 missing) and `adsb.lol` `v2025.05.01-planes-readsb-prod-0` (`3.29 GB`, 2 split tar parts, `72,842` global traces). Added `30s` read-timeout + `Range`-resume retry to `adsblol.py` after an initial CDN stall at 52 MB.
- **Observed:**
  - **Transport & schema:** ADS-B Exchange `.json.gz` returns `Content-Encoding: gzip` (auto-decompressed by `httpx`); 59 aircraft keys observed including `nic`, `nac_p`, `alt_geom`, `dbFlags`, `gpsOkBefore/Lat/Lon`. `adsb.lol` traces have 14-element point arrays (`[8]` nested dict on 25.0% of points; `[9]` = `"adsb_icao"` on 100% of bbox points).
  - **`type == "other"` artifact (`D-006`):** 100% of civil `type == "other"` rows (`26,294` on May 1; `9,426` on June 1; all `rssi = -49.5`, no `nac_p`) emit `nic = 0`. Filtering to civil `adsb_icao` yields `1.86%` (`2025-05-01`) and `2.45%` (`2025-06-01`) `NIC < 5`, with Pakistan core rising from `1.44%` to `3.84%` and H3 res-5 cells ≥10% low-NIC rising from `122` to `169`.
  - **Coverage & MLAT reality:** ADS-B Exchange covers Pakistan + NW India well (`1,477`–`1,812` H3 res-5 cells ≥10 civil `adsb_icao` aircraft) but Afghanistan has `0`–`1` `adsb_icao` obs. `adsb.lol` has `0` points in Pakistan core and Afghanistan (only Delhi island + Oman edge; `381` H3 cells). MLAT is `0` in `adsb.lol` and `0`–`23` (`0.016%`) in ADS-B Exchange.
  - **Storage:** Early bbox filtering shrinks ADS-B Exchange from `1.45–1.57 GB/day` raw to `14.5–15.0 MB/day` cached, and `adsb.lol` from `3.29 GB/day` raw to `41.1 MB/day` cached.
- **Changed:** Documented real schemas in `docs/DATA_CARD.md`, wrote `docs/M2_FEASIBILITY.md` recommending `GO WITH NARROWED SCOPE`, logged `D-006` and `run-m2-01`, and generated `figures/m2_coverage_heatmap.{pdf,png}` and `figures/m2_low_nic_heatmap.{pdf,png}`. Stopping at 🚦 Go/No-Go gate for user scope decision.

---

## 2026-12-07 04:31 PKT — M3: Unified ingestion pipeline and laptop RAM/time benchmark

- **Tried:** Recorded user's Option B scope decision (`D-007`), updated `config/config.yaml` (`monthly_samples.end = 2026-12-01`), verified non-null `adsb.lol` trace indices `[12]` (`ias`) and `[13]` (`roll`) plus `"ground"` altitude handling (`45,589` in `adsb.lol`, `8,300` in `readsb-hist`). Implemented unified 21-column Polars Parquet schema (`parse/schema.py`), parsers (`parse/readsb_hist.py`, `parse/readsb_trace.py`, `parse/opensky.py`), idempotent date-partitioned orchestrator (`parse/pipeline.py`, wired to `make process`), synthetic fixtures in `tests/fixtures/`, and unit tests (`tests/test_parsers.py`).
- **Observed:**
  - Initially caught `get_peak_ram_mb()` returning `0.0` on 64-bit Windows due to missing `ctypes` `restype`/`argtypes`; fixed and verified via unit test.
  - Real ingestion benchmark (`--overwrite`):
    - `adsbx_readsb_hist` `2025-05-01`: `142,875` rows in `2.41s`, `4.10 MB` zstd Parquet, peak RAM `194.0 MiB`.
    - `adsbx_readsb_hist` `2025-06-01`: `140,023` rows in `2.42s`, `4.04 MB` zstd Parquet, peak RAM `253.48 MiB`.
    - `adsblol_trace` `2025-05-01`: `85,981` rows in `4.82s`, `1.58 MB` zstd Parquet, peak RAM `253.48 MiB`.
  - Idempotent re-run skipped all 3 partitions in `0.023s`; DuckDB Hive-partition scan (`date=*/*.parquet`) verified exact row counts (`368,879` total).
  - All 16 pytest tests and `ruff check`/`ruff format --check` pass cleanly.
- **Changed:** Added `src/gnss_adsb/parse/{schema,readsb_hist,readsb_trace,opensky,pipeline}.py`, fixtures in `tests/fixtures/`, `tests/test_parsers.py`, `data/processed/m3_ingest_log.json`, and updated `Makefile`, `config/config.yaml`, and tracking docs.

---

## 2026-12-07 05:05 PKT — M4: Cleaning, QA, privacy enforcement, and Colab cloud-ingest notebook

- **Tried:** Implemented `src/gnss_adsb/clean/privacy.py` (identifier stripping, strict DataFrame/JSON assertions, full `data/processed/` auditing), `src/gnss_adsb/clean/qa.py` (deduplication, invalid coord/timestamp filtering, on-ground removal, `(db_flags & 1)` military exclusion, `is_genuine_adsb` tagging, per-aircraft gap segmentation `dt_prev_sec` / `segment_id`, QA metrics, and `docs/M4_QA_REPORT.md` generator), `tests/test_clean_and_privacy.py`, and self-contained Google Colab notebook `notebooks/cloud_ingest.ipynb` (presets `crisis_lean`, `full_hybrid`, `monthly_2022_2026`) so full multi-year/crisis data can be pre-filtered on cloud fiber with ~135–330 MB home bandwidth.
- **Observed:**
  - `mingw32-make process` cleaned all `368,879` rows across 3 partitions in `0.23s` total (`463.93 MiB` peak RAM): dropped `0` invalid, `104` duplicates, `19,289` on-ground, `1,547` military → retained `347,939` civil airborne rows (`314,859` genuine `adsb_icao`, `33,047` flagged `other`, `17` MLAT).
  - Civil airborne `adsb_icao` `NIC < 5`: `1.83%` (`2025-05-01`) → `2.38%` (`2025-06-01`); `NACp == 0` rose from `632` (`0.60%`) to `2,121` (`1.74%`).
  - Privacy audit passed on all 3 files in `data/processed/`; `mingw32-make test` passed `19/19` tests in `1.16s`; `ruff check` and `ruff format --check` clean; `notebooks/cloud_ingest.ipynb` AST-validated (6 cells).
- **Changed:** Added `src/gnss_adsb/clean/{privacy,qa}.py`, `tests/test_clean_and_privacy.py`, `docs/M4_QA_REPORT.md`, `data/processed/m4_qa_summary.json`, `notebooks/cloud_ingest.ipynb`, wired M4 into `Makefile`, and updated `DATA_CARD.md`, `RESULTS_LOG.md`, `PROGRESS.md`, and `CHANGELOG.md`.

---

## 2026-12-07 05:15 PKT — M5: Jamming indicator, 18-point sensitivity grid, and baseline comparisons

- **Tried:** Inspected live public baseline formats (`gpsjam.org/data/YYYY-MM-DD-h3_4.csv`, `metacog-osint/noise-floor` GitHub releases `pnt-data-YYYY-MM`, and Stanford RFI). Implemented `src/gnss_adsb/detect/jamming.py` (daily & hourly H3 res-4/5 aggregates + 18-point sensitivity grid across `NIC < {4,5,6}`, `H3 {4,5}`, `min_aircraft {5,10,20}`), `src/gnss_adsb/analyze/compare_baselines.py` (Pearson/Spearman/Jaccard against GPSJAM, `noise-floor`, and cross-source ADSBX vs `adsb.lol`), and unit tests (`tests/test_jamming_and_baselines.py`). Wired `make detect`.
- **Observed:**
  - **Sensitivity stability:** Varying `NIC` across `{4, 5, 6}` at fixed `min_aircraft=10` yields `Spearman >= 0.9961` and `Jaccard (>=10%) >= 0.9764` at both H3 res 4 and 5 (integrity drops collapse overwhelmingly to `NIC == 0`).
  - **`NIC = 0, NACp >= 8` avionics noise discovery (`D-008`):** On `2025-06-01`, `NIC < 5` correlated strongly with GPSJAM (`r = 0.7768`, `p = 1.2e-96`; `NACp < 8` reached `r = 0.8672`), and dual (`NIC < 5 & NACp < 8`) achieved `r = 0.8456` and `Jaccard (>=10%) = 0.5227`. On quieter `2025-05-01` (where GPSJAM flagged `0` high cells), `43.2%` (`841/1,945`) of `NIC < 5` rows still had `NACp >= 8`; adding `NACp < 8` reduced false-high cells from `70` down to `6`.
  - **Cross-source & `noise-floor`:** `2025-05-01` ADSBX vs `adsb.lol` achieved `Spearman rho = 0.7242` (`p = 4.1e-9`) across 49 shared H3-4 cells. `noise-floor` releases start `2025-10`; verified `noise-floor` vs GPSJAM over South Asia on `2026-12-01` (`r = 0.8758`, `Jaccard >= 10% = 0.5882`) and verified repo metadata to promote `metacog2026noisefloor` into `paper/references.bib`.
  - All 22 pytest tests pass (`2.09s`), `ruff check` clean, privacy audit passed on all 8 files in `data/processed/`.
- **Changed:** Added `src/gnss_adsb/detect/jamming.py`, `src/gnss_adsb/analyze/compare_baselines.py`, `tests/test_jamming_and_baselines.py`, `docs/M5_JAMMING_REPORT.md`, processed Parquet/JSON outputs, `D-008`, `metacog2026noisefloor` in `paper/references.bib`, and updated tracking docs.

---

## 2026-12-07 05:26 PKT — M6: Spoofing detectors (D1–D5), synthetic benchmarks, and real candidate events

- **Tried:** Inspected empirical `alt_geom - alt_baro` distributions on cleaned `2025-05-01` and `2025-06-01` partitions. Implemented `src/gnss_adsb/detect/mlat_check.py` (D4) and `src/gnss_adsb/detect/spoofing.py` (D1 kinematic impossibility, D2 overlapping-window Haversine DBSCAN convergence clusters, D3 5,000-ft band-detrended altitude divergence, D4 MLAT hook, D5 dead-reckoned integrity-drop recovery offset, and identifier-free union-find event aggregator). Built synthetic-injection tests for every detector in `tests/test_spoofing.py` and wired `spoofing` into `make detect`.
- **Observed:**
  - **Summer ISA calibration (`D-009`):** Raw `|alt_geom - alt_baro| > 2,500 ft` triggered `23,021` false alarms on `2025-06-01` due to `+2,000 ft` summer median offset (`p95 = +2,700 ft`); per-5,000-ft band detrending dropped this to `295` sharp vertical anomalies (`0` on `adsb.lol`, `13` on `2025-05-01` ADSBX).
  - **Synthetic injection recall:** All five detectors (D1, D2, D3, D4, D5) achieved `1.0` recall (`>= 0.9` target) with `0` false alarms on clean controls.
  - **Real events (`1,085` total in `9.9s`, peak RAM `500.01 MiB`):** `2025-05-01` ADSBX `359` events (`9` high), `2025-06-01` ADSBX `707` events (`26` high, 2.9× jump), `2025-05-01` `adsb.lol` `19` events (`0` high). Multi-detector events (`D1+D2+D3+D5` and `D1+D3+D5`) align cleanly along the Punjab–Jammu corridor (e.g., `evt_fef3ef310408fa59`: 12 aircraft, `8,828 km/h`, `5,875 ft` residual, `309.6 km` offset; `evt_6b40c24361d9c621`: 6 aircraft, `11,451 km/h`, `5,650 ft`, `361.9 km`).
  - Privacy audit passed across all 10 files in `data/processed/`.
- **Changed:** Added `src/gnss_adsb/detect/{mlat_check,spoofing}.py`, `tests/test_spoofing.py`, `data/processed/spoofing_events.parquet`, `data/processed/m6_spoofing_summary.json`, `docs/M6_SPOOFING_REPORT.md`, `D-009`, `run-m6-01`, and updated `Makefile`, `PROGRESS.md`, and `CHANGELOG.md`.

---

## 2026-12-07 23:33 PKT — Full 117-partition M4–M6 refresh & M7 gold-set tool readiness (🚦 STOP GATE)

- **Tried:** Verified 117 Colab-ingested Parquet partitions (`13,545,036` rows, `332.8 MB`, 0 schema errors: 60 monthly ADS-B Exchange `2022-01`–`2026-12` + 57 daily `adsb.lol` `2025-04-01`–`2025-05-27`). Refactored `jamming.py` to stream partitions one-by-one and guarded `compare_baselines.py` against pre-`2025-10` `noise-floor` GitHub API 404s. Re-ran M4 (`clean.qa`), M5 (`jamming`, `compare_baselines`), and M6 (`spoofing`) across all 117 partitions. Built Milestone 7 artifacts: `docs/LABEL_PROTOCOL.md`, `src/gnss_adsb/label/sampler.py`, `src/gnss_adsb/label/labeling_app.py`, and `tests/test_labeling.py`; generated `280`-item stratified sample + `56`-item 20% intra-rater subset.
- **Observed:**
  - **M4 full dataset (`1,269 MiB` peak RAM):** `13,545,036` input → dropped `59,214` duplicates, `758,081` on-ground, `74,967` military → retained `12,652,774` civil airborne (`11,503,555` genuine `adsb_icao`, `1,139,725` `other`, `4,706` MLAT).
  - **M5 full dataset (`1,974 MiB` peak RAM):** `205,065` daily res-5 / `1,921,862` hourly res-5 rows. Across `58` monthly GPSJAM dates (`2022–2026`), dual `NIC<5 & NACp<8` achieved median `r = 0.8248`, `rho = 0.5504`, `Jaccard >= 10% = 0.4186` (vs. `NIC<5` alone: `r = 0.5033`, `J10 = 0.1028`). Direct comparison with `metacog-osint/noise-floor` across all `15` overlapping dates (`2025-10`–`2026-12`) achieved median `r = 0.7980`, `rho = 0.7174`, `Jaccard >= 10% = 0.4754`.
  - **M6 full dataset (`938 MiB` peak RAM):** `30,296` identifier-free spoofing events (`D1=20,516`, `D2=2,906`, `D3=2,142`, `D4=6` real 2026 MLAT disagreements, `D5=9,648`); sharp escalation from 2022 (`1–12` high events/day) to 2025–2026 (`52–75` high events/day).
  - **M7 sample & tests:** `280` balanced items (`220` flagged + `60` unflagged controls) + `56`-item 20% intra-rater subset + 280 anonymized viz JSON caches; all `31` pytest tests pass (`4.62s`), `ruff check` clean, `data/processed/` total `8.90 MB` (privacy audit passed across all 11 files).
- **Changed:** Updated `DATA_CARD.md`, `M4_QA_REPORT.md`, `M5_JAMMING_REPORT.md`, `M6_SPOOFING_REPORT.md`, `RESULTS_LOG.md`, `PROGRESS.md`, `CHANGELOG.md`; added `docs/LABEL_PROTOCOL.md`, `src/gnss_adsb/label/{sampler,labeling_app}.py`, `tests/test_labeling.py`, `data/gold/{sample_manifest,intra_rater_subset}.csv`. **🚦 STOPPED at M7 labelling gate for user manual labelling.**

---

## 2026-12-08 00:18 PKT — M7: Labelling workstation upgrade (4-panel diagnostics, blind-safe evidence, domain guide & 6-class practice trainer)

- **Tried:** Upgraded `src/gnss_adsb/label/sampler.py` (`compute_evidence_summary`, uncropped target trajectory extraction, proximity-ranked nearby tracks with `nic`/`nac_p`, `--refresh-viz` mode preserving `sample_manifest.csv`) and `src/gnss_adsb/label/labeling_app.py` + `src/gnss_adsb/label/workstation.html` (2×2 4-panel diagnostic charts with adaptive zoom, magenta nearby low-NIC tracks, `>1,200 km/h` jump highlights, hatched `Gap > 2 min` bands, dual baro/geom altitude + residual; 8 blind-safe objective KPI tiles; 3-tab Decision Guide / Plain-English Glossary / 6-Class Signatures sidebar; fullscreen lightbox; item filter/jumper; and an isolated 6-example Practice & Calibration Trainer). Expanded `docs/LABEL_PROTOCOL.md` (Section 6) and `tests/test_labeling.py`.
- **Observed:**
  - Visual inspection of rendered real PNGs (`gs_002`, `gs_013`, `cal_01`) caught and resolved three subtle issues: (1) `±1.6°` pre-filtering had cropped jamming endpoints on long 70-minute flights (fixed by extracting full target tracks in time before nearby spatial filtering — verified `40/40` `pure_jamming` items now preserve `>= 2` dual-low points); (2) normal 2–3 min cruise steps over 25 km were falsely drawn in red dashed (fixed to highlight strictly `implied_kmh > 1,200 km/h`); (3) Panel D top badge overlapped high-altitude `alt_geom` lines (fixed by adding 34% vertical headroom).
  - Rebuilt all `280` anonymized viz JSON caches (`0` empty tracks, all passing `assert_no_identifiers_json`).
  - Verification: `mingw32-make lint` (`All checks passed!`), `uv run ruff format --check src tests` (`35 files already formatted`), `mingw32-make test` (`31 passed in 5.67s`).
- **Changed:** Updated `src/gnss_adsb/label/sampler.py`, `src/gnss_adsb/label/labeling_app.py`, `src/gnss_adsb/label/workstation.html`, `docs/LABEL_PROTOCOL.md`, `tests/test_labeling.py`, and `CHANGELOG.md`. Remaining paused at **🚦 M7 labelling gate** for user practice + Round 1 labelling.

---

## 2026-12-08 00:27 PKT — M7: Rebuild labelling app as Dash + Plotly with Parquet pre-caching & strict Blind Mode (`D-010`)

- **Tried:** Rebuilt `src/gnss_adsb/label/labeling_app.py` as an interactive **Dash (`4.5.2`) + Plotly (`7.2.0`)** app (removing `matplotlib` and `workstation.html` from `src/gnss_adsb/label/`, adding `dash` and `plotly` to `pyproject.toml`/`uv.lock`). Updated `src/gnss_adsb/label/sampler.py` to pre-cache all `280` events to identifier-free **Parquet** files (`data/interim/gold_viz_cache/<sample_id>.parquet`, enforcing `±10 min` and `<= 150 km` on nearby aircraft and removing legacy JSON caches). Implemented left-hand `go.Scattermap` (`carto-positron`, no token) + right-hand 3 stacked shared-x strips (Integrity `line_shape="hv"`, Speed with `<2 min` implied-speed dots capped at `2,500 km/h`, Altitude Residual in its own strip with no twin axes), linked hover/click cursors via `dash.Patch()`, strict 4-colour / 1-legend / `>2 min` gap-break rules, keyboard shortcuts (`1–6`, `N`, `U`), separate Decision Guide tab, and strict Blind Mode (default ON, persisted in `blind_mode` column of `labels_round{1,2}.csv`). Added unit tests verifying gap breaks, noise rules, and zero detector/verdict leakage in Blind Mode.
- **Observed:**
  - `uv run python -m gnss_adsb.label.sampler --refresh-viz`: pre-cached `280/280` Parquet events (`0` empty targets, `280` legacy JSONs removed, all passing `assert_no_identifiers_df`).
  - Full-corpus render smoke test: rendered both map + 3-strip figures across all `280` real Parquet events in `16.94s` (`60.5 ms/event`).
  - Verification: `mingw32-make lint` (`All checks passed!`), `uv run ruff format --check src tests` (`35 files already formatted`), `mingw32-make test` (`33 passed in 3.83s`, including `test_blind_mode_hides_detector_verdict_and_persists_mode` on both layout tree and live `/_dash-layout` JSON).
- **Changed:** Rebuilt `src/gnss_adsb/label/{labeling_app,sampler}.py`, removed `src/gnss_adsb/label/workstation.html`, updated `pyproject.toml`, `uv.lock`, `tests/test_labeling.py`, `docs/DECISIONS.md` (`D-010`), `docs/LABEL_PROTOCOL.md`, `PROGRESS.md`, and `CHANGELOG.md`. Remaining paused at **🚦 M7 labelling gate** for user manual labelling.

---

## 2026-12-08 01:36 PKT — M7 Phase 0: Okabe–Ito Dual-Theme Colour System (`Dusk` / `Paper`) & Colour-Blind Verification (`D-011`)

- **Tried:** Created `src/gnss_adsb/label/theme.py` as the single source of truth for all Dusk (default, `carto-darkmatter`) and Paper (`carto-positron`, daytime/casebook) colour tokens, zero pure `#FFFFFF`/`#000000`, registered `gnss_adsb_dusk` and `gnss_adsb_paper` Plotly templates, generated CSS variables via `build_theme_css()`, added top-bar Dusk/Paper toggle persisted in `dcc.Store(storage_type="local")`, removed all hard-coded colours from `labeling_app.py`, added redundant second visual cues (filled circles vs. vector triangles on map, vector hollow diamonds for MLAT, dashed purple jump segments + `▲` markers, solid `NIC` vs. dotted `NACp` step lines, subtle coloured left-border label buttons with `2px` border + `✓` on selected), added compact `"colour = evidence type"` legend (also in Decision Guide), added WCAG AA contrast checker + grep test (`test_no_hex_colors_outside_theme_py`), and captured live Dusk/Paper + Viénot-1999 deuteranopia/protanopia screenshots of `gs_006` and `gs_010` into `docs/theme_check/`.
- **Observed:**
  - Visual screenshot inspection caught and fixed 3 real issues: (1) Dash `dcc.Checklist` label lacked explicit `var(--text-primary)` in Dusk; (2) Carto MapLibre GL fonts lacked Unicode `▲`/`◇` glyphs (replaced with crisp zero-font-dependency vector triangle/hollow-diamond polylines + ASCII `JUMP` midpoint label); (3) simultaneous `url` + `theme-store` callback trigger on initial load (fixed via `triggered_ids` priority).
  - WCAG AA contrast audit (`uv run python -m gnss_adsb.label.theme --check-contrast`): `12/12` text-on-surface pairs PASS (`Dusk`: `5.95–13.46:1`; `Paper`: `4.73–13.63:1`).
  - Visually verified `docs/theme_check/gs_006_*` and `gs_010_*` across Dusk, Paper, deuteranopia, and protanopia: healthy vs. degraded, jump vs. normal segment, and MLAT vs. ADS-B remain clearly distinguishable by both colour and shape/line-style.
  - Verification: `mingw32-make lint` (`All checks passed!`), `uv run ruff format --check src tests` (`36 files already formatted`), `mingw32-make test` (`35 passed`).
- **Changed:** Added `src/gnss_adsb/label/theme.py` and `docs/theme_check/*.png` (12 verification screenshots), refactored `src/gnss_adsb/label/labeling_app.py`, expanded `tests/test_labeling.py`, logged `D-011` in `docs/DECISIONS.md`, and updated `PROGRESS.md` and `CHANGELOG.md`. **🚦 Stopped after Phase 0 awaiting user "go" for Phase A.**

---

## 2026-12-08 01:46 PKT — Fix: Stale Plotly map after 5–10 event switches (fixed Scattermap trace slots & cursor shape index 0)

- **Tried:** Reproduced the user's bug ("after 5-10 switches plotly keep showing old plot") in headless Chrome via CDP clicking `#btn-next` 12 times. Confirmed Plotly.js `7.2.0` (`scattermap` / MapLibre GL) threw `Uncaught (in promise)` on Step 6→7 when dynamic conditional traces changed the `Scattermap` trace count/order across `Plotly.react` updates, permanently freezing `#map-graph` on `gs_008`. Refactored `build_map_figure()` to ALWAYS emit the exact same 12 fixed `go.Scattermap` trace slots in fixed order (empty `lat=[]`/`lon=[]` when unused), did the same for `build_strips_figure()` traces, and moved the linked cursor vertical line to fixed `shapes[0]` to prevent any hover+switch `Patch()` index race.
- **Observed:**
  - Headless Chrome 20-step rapid stress test (`gs_002`–`gs_021` + mid-run Dusk→Paper toggle): **`20/20` fresh map & strip updates, `0` JS exceptions**.
  - Added fixed trace-slot invariant assertion (`len(map_dusk.data) == 12` matching empty DataFrame) in `tests/test_labeling.py`.
  - Verification: `mingw32-make lint`, `uv run ruff format --check src tests`, `mingw32-make test`.
- **Changed:** Updated `src/gnss_adsb/label/labeling_app.py`, `tests/test_labeling.py`, and `CHANGELOG.md`.

---

## 2026-12-08 02:20 PKT — Urgent Parser Audit (`adsb.lol` `≤ 30 s` Carry-Forward), Integrity Hatched Gaps, `±15 min` Context & Decision Guide (`D-012`)

- **Tried:** Audited `src/gnss_adsb/parse/readsb_trace.py`, `notebooks/cloud_ingest.ipynb`, `500` raw `adsb.lol` traces (`145,100` `pt[8]` dicts), and all `57` unified `adsblol_trace` partitions (`5,278,738` rows). Added configurable `parsing.trace_integrity_carry_forward_sec: 30.0` (`config/config.yaml` + `config.py`), implemented per-field `<= 30 s` carry-forward (keeping absent / `> 30 s` fields strictly `null`, never `0`) in `readsb_trace.py` and `cloud_ingest.ipynb`, added absent-fields fixture (`tests/fixtures/adsblol_traces_absent_fields.jsonl.gz`) and test (`test_readsb_trace_absent_fields_never_default_to_zero`). Re-parsed local `2025-05-01` from raw `bbox_traces.jsonl.gz`, applied exact `<= 30 s` carry-forward to all `57` `adsblol_trace` partitions, re-ran M4 (`clean.qa`), M5 (`detect.jamming`), M6 (`detect.spoofing`), and `sampler --refresh-viz` (with `max_pts=2000` + UTC-midnight `±15 min` stitching). Updated Integrity strip in `labeling_app.py` (`y=-0.5..11.5`, zero baseline, grey hatched missing-NIC polygons via `fillpattern.shape="/"`) and added GPS-altitude consistency rule to Decision Guide and `docs/LABEL_PROTOCOL.md`.
- **Observed:**
  - **Parser audit:** Confirmed zero default-to-0 bug existed (`75.0%` `nic` null / `75.4%` `nac_p` null previously). Bounded `<= 30 s` carry-forward reduced `adsblol_trace` `nic` nulls from `75.0%` → `18.6%` (`nac_p`/`sil` `75.4%` → `19.6%`, `version` `75.0%` → `18.6%`) while keeping `nic == 0` proportional (`0.31%` → `0.99%` of all rows).
  - **Downstream & gold-set impact:** M6 spoofing events went `30,296` → `30,262` (`-34`, all `adsblol_trace`: `2,326` → `2,292`). Across the `67` `adsblol_trace` gold items (`280` total): `66/67` updated integrity continuity, `0` sampled `event_id`s dropped, `0/280` items missed available `±15 min` trigger points. All `14` `all-NIC-0` `adsblol_trace` items had genuine raw `nic == 0` in `pt[8]`; flagged `5` very short edge snippets (`5–8` pts: `gs_053, gs_080, gs_102, gs_127, gs_136`) and `7` consistent-`alt_geom` / chronic-`NIC=0` items (`gs_062` with `nac_p=9`, plus `gs_058, gs_075, gs_084, gs_091, gs_153, gs_170`) for user review/optional re-sampling.
  - **Verification:** `mingw32-make lint` (`All checks passed!`), `uv run ruff format --check src tests` (`36 files already formatted`), `mingw32-make test` (`36 passed`).
- **Changed:** Updated `config/config.yaml`, `src/gnss_adsb/config.py`, `src/gnss_adsb/parse/{readsb_trace,pipeline}.py`, `notebooks/cloud_ingest.ipynb`, `src/gnss_adsb/label/{sampler,labeling_app}.py`, `tests/fixtures/adsblol_traces_absent_fields.jsonl.gz`, `tests/{test_parsers,test_labeling}.py`, `docs/{DATA_CARD,DECISIONS,LABEL_PROTOCOL,LAB_NOTEBOOK}.md`, and `CHANGELOG.md`.

---

## 2026-12-08 05:49 PKT — Map: Per-Segment Nearby Colouring, Low-NIC Share Hover & Dashed Persistent-Low Style (`D-013`)

- **Tried:** Updated `build_map_figure()` in `src/gnss_adsb/label/labeling_app.py` to colour nearby aircraft segments individually (faded grey where healthy, solid amber only where `NIC < 5`, dashed amber via `_dashed_map_segment` in fixed slot `Nearby persistent low-NIC (dashed)` when `persistent_low_integrity` is True), and added fixed `Nearby points` hover tooltips showing `low-NIC share of this track: X%` (zero identifiers). Expanded `tests/test_labeling.py` with `test_nearby_per_segment_coloring_hover_share_and_persistent_dashed` and logged `D-013` in `docs/DECISIONS.md`.
- **Observed:** `mingw32-make lint` (`All checks passed!`), `uv run ruff format --check src tests`, `mingw32-make test` (`37 passed`), fixed 14-slot `Scattermap` invariant verified, zero hex colours outside `theme.py`.
- **Changed:** Updated `src/gnss_adsb/label/labeling_app.py`, `tests/test_labeling.py`, `docs/DECISIONS.md`, `docs/LAB_NOTEBOOK.md`, and `CHANGELOG.md`.

---

## 2026-12-16 00:30 PKT — M7 Finalization: `169` Blind Human Labels Verified & Tagged `m7-complete` (`D-014`)

- **Tried:** Audited `data/gold/labels_round1.csv` completed by the user, added `summarize_gold_labels()` and `--summarize` CLI option to `src/gnss_adsb/label/sampler.py`, generated `data/processed/m7_gold_summary.json` and `docs/M7_GOLD_REPORT.md`, added unit test coverage, and logged `D-014` and `run-m7-gold`.
- **Observed:**
  - `169/280` items human-labelled, `169/169` (`100.0%`) in Blind Mode (`140` decisive + `29` `uncertain`; `111` unlabelled items left strictly untouched — zero fabricated labels).
  - Class counts: `41` `real-jamming`, `25` `real-spoofing`, `60` `clean-normal`, `7` `false-alarm-data-error`, `7` `false-alarm-coverage`, `29` `uncertain`. Binary targets: `66` pos / `74` neg (any interference), `25` pos / `115` neg (spoofing only).
  - Strong empirical separation: `multi_detector` captured `19/25` (`76%`) of verified spoofing (`29/35` decisive interference), `unflagged_control` had `26/29` clean (`0` spoofing), and single-detector `d2_convergence` alone yielded `0/20` spoofing (`14/20` clean).
  - Delayed Round-2 κ (`labels_round2.csv`) not yet collected; recorded honestly as `deferred_not_yet_collected` (`TODO-VERIFY`).
- **Changed:** Committed `data/gold/labels_round1.csv`, `data/processed/m7_gold_summary.json`, `docs/M7_GOLD_REPORT.md`, `src/gnss_adsb/label/sampler.py`, `tests/test_labeling.py`, and tracking docs; tagged `m7-complete`.

---

## 2026-12-16 00:40 PKT — Milestone 8: Unsupervised ML Detectors & Fair Rule Comparison (`D-015`, `m8-complete`)

- **Tried:** Built `src/gnss_adsb/detect/ml_detectors.py` and `tests/test_ml_detectors.py`, added `ml:` config section in `config/config.yaml` and `MLConfig` in `src/gnss_adsb/config.py`, wired `make ml` / `make detect` in `Makefile`, and ran the full leakage-free M8 comparison (`2,000` clean pre-crisis `< 2025-04-22` track windows, zero human labels in training, `B = 1,000` stratified bootstrap CIs, temporal split `< 2025-04-22` `n = 78` vs. `>= 2025-04-22` `n = 62`, plus feature-group, `uncertain`-mapping, and source ablations). Also fixed test isolation in `tests/test_labeling.py` (`tmp_path` `processed_dir`) and line wrapping in `sampler.py`.
- **Observed:**
  - **Runtime & memory:** `12.56 s`, peak RAM `550.52 MiB`, privacy audit `PASS`.
  - **Task A (Any GNSS interference, `n=140` / test `n=62`):** Simple `R_NIC_LT5` achieves F1 `0.890` (`0.912` test); unsupervised `ML_LOF` achieves ROC-AUC `0.963` / PR-AUC `0.954` (`0.985` / `0.986` test, calibrated F1 `0.925`); `ML_IF` ROC-AUC `0.931` (`0.955` test); `ML_SEQ_AE` ROC-AUC `0.928` (`0.923` test, calibrated F1 `0.895`).
  - **Task B (Spoofing-specific, `25` pos / `11` test pos):** Zero-label `R_MULTI_DET_GE2` leads rules at F1 `0.633` (`0.643` test) vs. `D2` alone `0.077`. Unsupervised `ML_ENSEMBLE` reaches PR-AUC `0.884` (`ML_IF` test PR-AUC `0.929`), and temporally calibrated `ML_SEQ_AE`/`ML_ENSEMBLE` reach held-out test F1 `0.737` (precision `0.875`, recall `0.636`); `HYBRID_FUSED_val_cal` achieves `1.000` recall / `0.710` F1 on held-out crisis/post-crisis spoofing.
  - **Feature ablation:** Removing integrity features (`-integrity`) drops general-interference ROC-AUC (`0.931→0.832`) while *increasing* spoofing PR-AUC (`0.857→0.909`), whereas removing kinematics (`-kinematics`) drops spoofing PR-AUC to `0.669` (`LOF` spoof ROC `0.959→0.681`).
- **Changed:** Added `src/gnss_adsb/detect/ml_detectors.py`, `tests/test_ml_detectors.py`, `data/processed/m8_ml_comparison.json`, `docs/M8_ML_COMPARISON.md`; updated `config/config.yaml`, `src/gnss_adsb/config.py`, `Makefile`, `docs/DECISIONS.md` (`D-015`), `docs/RESULTS_LOG.md`, `PROGRESS.md`, `CHANGELOG.md`; tagged `m8-complete`.

---

## 2026-12-16 00:46 PKT — Milestone 9: Full RQ1–RQ4 Study Analysis (`m9-complete`)

- **Tried:** Built `src/gnss_adsb/analyze/study_analysis.py` and `tests/test_analysis.py`, wired `make analyze`, and ran full RQ1–RQ4 analyses streaming across all 60 monthly ADSBX partitions (`2022–2026`) and 57 daily `adsb.lol` crisis partitions (`2025-04-01`–`2025-05-27`).
- **Observed:**
  - **Caught & fixed two subtle data pitfalls during inspection:** (1) readsb briefly emits `version=0` before operational-status frames arrive on normal v2 aircraft — switching to `max(version) == 0` reduced flagged persistent-low-integrity aircraft from a spurious `81%` to the true `305/6,809` (`4.48%`); (2) `adsb.lol` active H3-5 cells jumped from `188` to `643` starting `2025-05-21` due to a new feeder covering the Punjab border — adding a constant-footprint control (`n=163` pre-crisis cells) cleanly separated true May 6–11 acute crisis impact (`-36.2%` traffic, `p=6.76e-6`, `δ=-1.00`; `+37.7%` dual-low share, `p=0.042`, `δ=+0.556`) from receiver-footprint confounding (`May 20–27` constant-footprint `p=0.582`).
  - **RQ1 longitudinal surge:** ADSBX dual-low rose `8.7x` (`0.283%` in 2022 → `2.450%` in 2026); multi-detector spoofing rose `9.5x` (`11.2→105.9/mo`); Punjab border corridor averaged `5.04%` (`2025–2026` `7.93%` vs. `2022–2024` `3.41%`, `p=1.34e-5`, `δ=+0.669`); Afghanistan & W. Balochistan had `0/3,167` (`0.0%`) persistent coverage.
  - **RQ4 civil aviation impact (`60` monthly days, military excluded):** `183,332` flight-segments (`123,510.6` FH): `9,816` (`5.35%`) dual-low (`1,590.3` FH; cruise `1.549%` vs. terminal `0.769%`), `2,672` (`1.46%`) multi-detector spoofing. Top exposed airports (100 km): `LHE` (`27.47%`), `PEW` (`26.39%`), `ATQ` (`26.25%`), `IXJ` (`20.97%`), `ISB` (`13.22%`), vs. `DEL` (`2.63%`, `5.29%` in 2025) and `KHI` (`3.42%`).
  - **Runtime & privacy:** `3.24 s`, `1,011 MiB` peak RAM, `audit_processed_directory` `PASS`.
- **Changed:** Added `src/gnss_adsb/analyze/study_analysis.py`, `tests/test_analysis.py`, `data/processed/m9_findings.json`, `docs/FINDINGS.md`; updated `Makefile`, `docs/RESULTS_LOG.md`, `PROGRESS.md`, `CHANGELOG.md`; tagged `m9-complete`.

---

## 2026-12-16 00:54 PKT — Milestone 10: Publication Figures & Interactive Map (`m10-complete`)

- **Tried:** Built `src/gnss_adsb/viz/figures.py` (7 Matplotlib vector PDF + 300 DPI PNG figures using colour-blind-safe Okabe–Ito Paper tokens), `src/gnss_adsb/viz/interactive_map.py` (Plotly Carto Positron aggregate H3-5 hotspot map `figures/interference_map.html`), `paper/figures.md` (self-contained IEEE captions), and `tests/test_figures.py`; wired `make figures`.
- **Observed:** Visually inspected all 7 PNG figures via `read_file`; caught and fixed minor legend/label overlaps on `fig1` (`PEW`/`ISB` spacing), `fig3a` (legend headroom above daily traffic curve), and `fig6` (legends above bars). Re-verified crisp zero-overlap rendering across all 7 figures and confirmed zero aircraft identifiers in the interactive HTML map.
- **Changed:** Added `src/gnss_adsb/viz/figures.py`, `src/gnss_adsb/viz/interactive_map.py`, `paper/figures.md`, `tests/test_figures.py`, `figures/fig{1..7}_*.{pdf,png}`, `figures/interference_map.html`; updated `Makefile`, `docs/RESULTS_LOG.md`, `PROGRESS.md`, `CHANGELOG.md`; tagged `m10-complete`.

---

## 2026-12-16 01:02 PKT — Milestone 11: Open Release Package (`m11-complete`)

- **Tried:** Built `src/gnss_adsb/release/package.py` and `tests/test_release.py`, wired `make release`, finalized `README.md`, `docs/DATA_CARD.md` (adding May 21 `adsb.lol` receiver expansion note, `<= 30 s` carry-forward documentation, and release bundle schema), updated `CITATION.cff` release date (keeping `orcid: "TODO-VERIFY"` transparently), and ran `make release`.
- **Observed:** Built `data/release/gnss_adsb_aggregates_v0.1.0.zip` (`12.63 MB`, `26` audited files) alongside `data/release/SHA256SUMS.txt` and `data/release/RELEASE_MANIFEST.json`. Privacy audit passed across all processed Parquets, CSV exports, gold CSVs, and interactive HTML map; synthetic identifier-leak test verified immediate rejection.
- **Changed:** Added `src/gnss_adsb/release/{__init__,package}.py`, `tests/test_release.py`, `data/release/{RELEASE_MANIFEST.json,SHA256SUMS.txt}`; updated `.gitignore`, `Makefile`, `README.md`, `CITATION.cff`, `docs/DATA_CARD.md`, `docs/RESULTS_LOG.md`, `PROGRESS.md`, `CHANGELOG.md`; tagged `m11-complete`.

---

## 2026-12-16 01:12 PKT — Milestone 12: IEEEtran LaTeX Manuscript (`m12-complete`)

- **Tried:** Authored the complete modular IEEEtran LaTeX manuscript (`paper/main.tex` + `paper/sections/00_abstract.tex` through `10_conclusion_availability.tex`) strictly following `docs/PAPER_GUIDE.md` A–Z rules, built `src/gnss_adsb/release/check_paper.py` + `tests/test_paper.py`, wired `make paper`, and ran full static verification.
- **Observed:** `make paper` returned `PASS`: `11` sections (`00_abstract` + 10 IMRaD sections), `17/17` verified `paper/references.bib` entries cited (`0` missing/unverified), `7/7` publication PDF figures linked, `19` internal `\ref`s resolved (`0` missing), abstract `239` words with `0` citations, `0` unbalanced braces, `0` hype words. Local `pdflatex` is not installed on Windows PATH (compile-ready on Overleaf or TeX Live).
- **Changed:** Added `paper/main.tex`, `paper/sections/{00..10}_*.tex`, `src/gnss_adsb/release/check_paper.py`, `tests/test_paper.py`; updated `Makefile`, `docs/RESULTS_LOG.md`, `PROGRESS.md`, `CHANGELOG.md`; tagged `m12-complete`.

---

## 2026-12-16 01:18 PKT — Milestone 13: Internal 3-Reviewer Self-Review & Submission Package (🚦 FINAL GATE)

- **Tried:** Completed 3-reviewer adversarial peer review (`docs/SELF_REVIEW.md`) plus Paper Guide checklist, authored `zenodo.json` deposit metadata, journal submission `paper/cover_letter.md`, and ranked target venues (`docs/SUBMISSION_VENUES.md`), and ran full end-to-end verification (`make lint`, `ruff format --check`, `make test`, `make paper`).
- **Observed:** All `47/47` tests pass, `ruff check` & `ruff format --check` pass (`0` issues), `make paper` passes (`17/17` verified cites, `7/7` PDF figures, `19/19` refs resolved, `239`-word abstract), and `make release` privacy audit passes (`26` files, `12.63 MB`, `0` identifiers). Five concise author action items (optional ~25-min Round-2 κ, ORCID, verbatim ODbL text, Overleaf PDF compile, Zenodo DOI minting) are listed clearly in `docs/SELF_REVIEW.md` and `PROGRESS.md`.
- **Changed:** Added `docs/SELF_REVIEW.md`, `zenodo.json`, `paper/cover_letter.md`, `docs/SUBMISSION_VENUES.md`; updated `PROGRESS.md`, `CHANGELOG.md`, and `docs/LAB_NOTEBOOK.md`. **🚦 Stopped cleanly at the M13 submission gate awaiting author review.**

---

## 2026-12-16 01:15 PKT — Verified Round-2 Cohen's κ (`0.6291` / `0.6996`), ORCID (`0009-0008-7059-5595`), & PDF Compilation (`paper/main.pdf`)

- **Tried:** Audited user-completed `data/gold/labels_round2.csv` (`56` items, `100%` Blind Mode ON, 8-day separation), ran `sampler --kappa` and `sampler --summarize`, inserted confirmed ORCID (`0009-0008-7059-5595`) across `CITATION.cff`, `zenodo.json`, `paper/main.tex`, and `paper/cover_letter.md`, updated manuscript sections (`00_abstract`, `01_introduction`, `05_methods`, `08_limitations`) and `docs/SELF_REVIEW.md`, installed Tectonic `0.17.0` into `.venv/Scripts/tectonic.exe`, compiled `paper/main.pdf`, and refreshed `make release`.
- **Observed:**
  - **Intra-rater reliability (PASS `>= 0.60`):** Across `n = 34` shared blind items: 6-class Cohen's κ = **`0.6291`**, binary interference κ = **`0.6996`**, raw agreement `73.53%` (`25/34`), and among `n = 24` decisive pairs rated non-`uncertain` in both rounds: **`24/24` (`100.0%`, κ = `1.000`)** binary interference agreement (`22/24` exact 6-class; `0` clean-vs-interference flips).
  - **PDF compilation:** `tectonic -X compile paper/main.tex` compiled `paper/main.pdf` cleanly with all 7 embedded vector figures and 17 IEEEtran BibTeX references.
- **Changed:** Committed `data/gold/labels_round2.csv`, updated `data/processed/m7_gold_summary.json`, `docs/M7_GOLD_REPORT.md`, `CITATION.cff`, `zenodo.json`, `paper/main.tex`, `paper/sections/*.tex`, `paper/main.pdf`, `paper/cover_letter.md`, `src/gnss_adsb/release/{package,check_paper}.py`, `data/release/*`, and tracking docs.
