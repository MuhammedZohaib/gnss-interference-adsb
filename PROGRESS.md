# GNSS-ADS-B Study — Project Progress

| Milestone | Status | Date | Notes |
| --- | --- | --- | --- |
| M0 — Scaffolding and tracking | ✅ done | 2026-12-07 | Repo structure, `CLAUDE.md`, tracking docs, `config.yaml`, `uv`/`ruff`/`pytest` verified; tagged `m0-complete` |
| M1 — Prior-work map | ✅ done | 2026-12-07 | `docs/RELATED_WORK.md` (16 entries, 4-sentence novelty statement); 16 verified entries in `paper/references.bib`; 4 `TODO-CITE`/`TODO-VERIFY` items in `paper/references_todo.md`; tagged `m1-complete` |
| M2 — Data access and coverage feasibility 🚦 | ✅ done | 2026-12-07 | Downloaders + `make feasibility` verified on real files (`DATA_CARD.md`, `M2_FEASIBILITY.md`, heatmaps); recommends **GO WITH NARROWED SCOPE**; awaiting user 🚦 scope decision |
| M3 — Ingestion pipeline and unified schema | ✅ done | 2026-12-07 | Option B recorded (`D-007`); unified 21-col Parquet schema + 3 parsers + fixtures/tests (16 pass); `368,879` rows in `<5s/day`, peak RAM `253.48 MiB`; tagged `m3-complete` |
| M4 — Cleaning, QA and privacy | ✅ done | 2026-12-07 | `clean/qa.py` + `clean/privacy.py`, `docs/M4_QA_REPORT.md`, `DATA_CARD.md` exclusions, 19 tests passing (incl. no-identifier audit), plus `notebooks/cloud_ingest.ipynb` for Colab; tagged `m4-complete` |
| M5 — Jamming indicator and baseline comparison | ✅ done | 2026-12-07 | Daily/hourly H3 res-4/5 indicators (`NIC<5`, `NACp<8`, dual `D-008`), 18-pt sensitivity grid, GPSJAM/`noise-floor`/cross-source quantified (`docs/M5_JAMMING_REPORT.md`), 22 tests pass; tagged `m5-complete` |
| M6 — Spoofing detection (core novelty) | ✅ done | 2026-12-07 | D1–D5 detectors + event aggregator (`spoofing.py`, `mlat_check.py`), `1.0` synthetic recall (>=0.9) on all 5, `1,085` identifier-free events (`docs/M6_SPOOFING_REPORT.md`), 28 tests pass; tagged `m6-complete` |
| M7 — Gold set and labelling protocol 🚦 | ✅ done | 2026-12-16 | `169` 100%-blind R1 labels (`140` decisive + `29` uncertain; `66` interference / `25` spoofing) + `56` 100%-blind R2 relabels (`n=34` shared: 6-class κ=`0.6291`, binary κ=`0.6996`, `24/24` decisive binary agree, **PASS** `>=0.60`), Dash+Plotly Okabe–Ito app (`D-010`–`D-014`); tagged `m7-complete` |
| M8 — ML detectors and fair comparison | ✅ done | 2026-12-16 | `ML_IF`, `ML_LOF`, `ML_SEQ_AE`, `ML_ENSEMBLE` vs rules (`D1–D5`, `MULTI_DET`, `NIC<5`) on `n=140` decisive blind gold set + temporal split `>= 2025-04-22` (`n=62` test, `B=1000` 95% CIs, ablations); `docs/M8_ML_COMPARISON.md`; tagged `m8-complete` |
| M9 — Analysis (answer RQ1–RQ4) | ✅ done | 2026-12-16 | Full RQ1–RQ4 analysis (`src/gnss_adsb/analyze/study_analysis.py`, `data/processed/m9_findings.json`, `docs/FINDINGS.md`), constant-footprint crisis control, persistent-low-NIC sensitivity, civil-impact counts (`183,332` segments); tagged `m9-complete` |
| M10 — Figures and interactive map | ✅ done | 2026-12-16 | 7 Okabe–Ito vector PDF + 300 DPI PNG publication figures (`src/gnss_adsb/viz/figures.py`), visually verified, + aggregate interactive HTML map (`figures/interference_map.html`) + `paper/figures.md`; tagged `m10-complete` |
| M11 — Open release package | ✅ done | 2026-12-16 | Finalized `README.md`, `docs/DATA_CARD.md`, `CITATION.cff`, `src/gnss_adsb/release/package.py` (`make release` → `gnss_adsb_aggregates_v0.1.0.zip`, `12.63 MB`, `26` files, privacy audit `PASS`), `data/release/RELEASE_MANIFEST.json`, `SHA256SUMS.txt`; tagged `m11-complete` |
| M12 — Paper writing | ✅ done | 2026-12-16 | Complete IEEEtran LaTeX manuscript (`paper/main.tex` + `00_abstract` + 10 sections, `17/17` verified BibTeX cites, `7/7` PDF figures, 3 `booktabs` tables, `make paper` audit `PASS`); tagged `m12-complete` |
| M13 — Internal review and submission prep 🚦 | ✅ done | 2026-12-16 | Renamed project to `gnss_adsb`; finalized `280/280` blind gold set (`230` decisive, `56/56` R2 κ=`0.608`/`0.779`); regenerated 8 JOAS figures + ODbL-only `adsb.lol` ZIP (`1.56 MB`); migrated to official single-file JOAS template (`paper/main.tex`, `paper/reference.bib`, `paper/main.pdf`, `0` errors, `0` overfull `>5 pt`) |

Legend: ⬜ todo / 🟨 in progress / ✅ done / ⛔ blocked

## Current focus

**JOAS Final Manuscript Ready.** Package renamed cleanly to `gnss_adsb` (`config_hash = 0f4004a03d75`), complete `280/280` blind gold set integrated, ODbL-only `adsb.lol` release bundle built (`data/release/gnss_adsb_aggregates_v0.1.0.zip`), and single-file JOAS `paper/main.pdf` compiled with Tectonic + Biber 2.17 (`0` errors, `0` undefined refs/cites, `0` overfull boxes `> 5 pt`).

## Next step

Before uploading to JOAS: fill the 3 red `[CHECK]` placeholders in `paper/main.tex` (AI-use disclosure statement, Zenodo DOI upon deposit, public GitHub URL), replace the `LICENSE-DATA` summary with verbatim ODbL 1.0 text, and finalize the AI-use statement in `paper/cover_letter.md`.

## Open items (TODO-VERIFY / TODO-CITE)

- `TODO-VERIFY` (`LICENSE-DATA`): Replace placeholder ODbL 1.0 summary with the verbatim official Open Database License v1.0 legal text prior to public dataset release.
- `TODO-VERIFY` (`Zenodo DOI`): Upload `data/release/gnss_adsb_aggregates_v0.1.0.zip` to Zenodo with `zenodo.json` to mint permanent DOI and insert into `paper/main.tex` and `paper/sections/10_conclusion_availability.tex`.
- `TODO-VERIFY` (`docs/DATA_CARD.md`): Verify ADS-B Exchange sample archive terms wording before public release (OpenSky currently out of scope under Option B `D-007`).
- `TODO-CITE` (`paper/references_todo.md`): Verify direct canonical PDF URL, publication month, and exact page/chapter citation for the Secure World Foundation *Global Counterspace Capabilities* (2025/2026) report from `swfound.org`.
- `TODO-CITE` (`paper/references_todo.md`): Verify full co-author list and page range for Felux et al. ION ITM 2023 (`10.33012/2023.18626`) if cited later.
- `TODO-VERIFY` (`paper/references_todo.md`): Check final *IEEE Sensors Letters* volume/issue/DOI for `park2026track` (`arXiv:2607.09700`).

## Blockers

- None (M7 R1 + R2 κ verified at `0.6291`/`0.6996`, ORCID `0009-0008-7059-5595` inserted, and `paper/main.pdf` compiled).
