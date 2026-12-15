# CLAUDE.md — this study Research Engineering Rules

## Project Overview

- **Project:** this study
- **Working Paper Title:** *"GNSS-ADS-B Study: An Open, Validated Study of GNSS Jamming and Spoofing over South Asia (2023–2026) Using Crowdsourced ADS-B Data"*
- **Author:** Independent researcher, Pakistan (ORCID / Zenodo)
- **Research Questions:**
  - **RQ1:** Where and when does GNSS interference (jamming and spoofing) affect civil aircraft over Pakistan, Afghanistan, and northwest India, 2023–2026?
  - **RQ2:** How did interference change before, during, and after the April–May 2025 India–Pakistan crisis, compared with a baseline period?
  - **RQ3:** How well do simple rule-based detectors compare with ML anomaly detectors at finding jamming and especially spoofing, measured on a hand-verified gold set?
  - **RQ4:** What is the measurable impact on civil aviation (flights, routes, airports affected)?
- **Prior work to compare against (never ignore, never claim to be the first to map GNSS interference):** GPSJAM (`gpsjam.org`), Stanford RFI maps (`rfi.stanford.edu`), and `noise-floor` (`github.com/metacog-osint/noise-floor`).

---

## Session-Start Routine (Mandatory)

At the start of every session:
1. Read `CLAUDE.md`.
2. Read `PROGRESS.md`.
3. Read the last 3 entries of `docs/LAB_NOTEBOOK.md`.
4. Tell the user in **3 lines** where the project stands before taking action.

---

## Non-Negotiable Rules

1. **One milestone at a time.** Finish it, verify its success criteria, update the
   tracking files, commit, then STOP. Give the user a short report and wait for their
   "go". Never start the next milestone on your own.
2. **Never fabricate.** Do not invent data, results, numbers, figures, field names,
   citations, DOIs, URLs or quotes. If you don't know something, write `TODO-VERIFY`
   or `TODO-CITE` and list it in `PROGRESS.md` under "Open items".
3. **Inspect before assuming.** Before parsing any data source, download one small
   sample, print its real structure, and record the actual field names in
   `docs/DATA_CARD.md`. Code must match what you observed, not what you expect.
4. **Ethics and privacy:**
   - Released data is aggregates only (per H3 cell, per hour or day). It contains no
     ICAO hex codes, callsigns or registrations, and no individual trajectories.
   - Exclude military aircraft from all analysis outputs (use readsb `dbFlags` or
     equivalent once verified).
   - Never try to attribute interference to a specific emitter, unit or location.
     Report effects, not perpetrators.
   - Write neutrally, with no political or nationalistic language.
5. **Licensing:**
   - Data derived from adsb.lol is released under ODbL 1.0, crediting adsb.lol.
   - Respect the terms of ADS-B Exchange and OpenSky. Keep raw data out of git.
   - Code is released under the MIT licence.
6. **Reproducibility:**
   - All parameters live in `config/config.yaml`: bounding box, dates, thresholds,
     H3 resolution, seeds.
   - Pin dependencies with `uv` (`pyproject.toml` plus `uv.lock`).
   - Fix random seeds.
   - Every figure and table must be regenerable from a single command.
7. **Laptop constraints:**
   - Assume 8–16 GB RAM. Use Polars, DuckDB and Parquet.
   - Stream and chunk. Never load a full day of global data into memory.
   - Filter to the bounding box as early as possible.
   - Raw data path is configurable (external drive), set in `config/config.yaml`.
8. **Code quality:**
   - Type hints and docstrings.
   - `ruff` for lint and formatting.
   - `pytest`, with tests for every parser and detector, using small fixtures in
     `tests/fixtures/`.
9. **Git:**
   - Conventional commits (`feat:`, `fix:`, `docs:`, `data:`, `exp:`).
   - Tag each milestone (e.g. `m0-complete`, `m1-complete`, `m3-complete`).
10. **Ask, don't guess, at decision gates** (marked 🚦 in the milestone plan: M2
    Go/No-Go scope gate, M7 manual labelling gate, M13 submission gate).

---

## Tracking Files to Maintain Every Session

- `PROGRESS.md` — milestone status table, current focus, next step, open items, blockers.
- `docs/LAB_NOTEBOOK.md` — append-only dated entries in Asia/Karachi time (PKT, UTC+05:00).
- `docs/DECISIONS.md` — architectural and methodological decision records.
- `docs/RESULTS_LOG.md` — experiment runs with run ID, config hash, git commit, metrics, figures.
- `docs/RISKS.md` — project risks, likelihood, impact, and mitigations.
- `docs/DATA_CARD.md` — sources, licences, observed schemas, coverage, biases, privacy, release format.
- `docs/PAPER_GUIDE.md` — A–Z writing guide and per-section checklist.
- `paper/references.bib` (verified only) and `paper/references_todo.md` (unverified).
- `CHANGELOG.md` — one line per merged change.
