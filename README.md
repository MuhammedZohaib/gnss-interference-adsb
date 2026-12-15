# this study

**Paper Title:** *GNSS-ADS-B Study: An Open, Validated Study of GNSS Jamming and Spoofing over South Asia (2022–2026) Using Crowdsourced ADS-B Data*

this study is an open, reproducible research pipeline, dataset, and empirical study investigating GNSS jamming and spoofing affecting civil aviation over South Asia (Pakistan, Afghanistan, and northwest India) across **117 daily/monthly crowdsourced ADS-B partitions (`13.55 M` raw → `12.65 M` civil airborne observations; military excluded)**.

---

## Research Questions & Headline Findings

- **RQ1 (Where & When, 2022–2026):** Across 60 monthly ADS-B Exchange snapshots, regional dual-integrity degradation (`NIC < 5` & `NACp < 8`) rose **`8.7×`** (`0.283%` in 2022 → `2.450%` in 2026) and multi-detector spoofing events (`>= 2` of D1–D5) rose **`9.5×`** (`11.2/mo` → `105.9/mo`), concentrated along the Punjab–northwest India corridor (`5.04%` mean dual-low across `235` persistent H3-5 cells). Afghanistan and western Balochistan have `0 / 3,167` persistent cells and are reported transparently as receiver-uncovered. Excluding `305` (`4.48%`) persistent low-integrity transponders shifts dual-low rates by only `-1.61%` (`-3.27%` high cell-days).
- **RQ2 (April–May 2025 Crisis vs. Baseline):** Controlling for the May 21 `adsb.lol` feeder expansion (`188 → 643` cells) via a constant-footprint subset (`n = 163` pre-crisis cells), acute hostilities (May 6–11) saw a **`36.2%` drop** in civil traffic (`9,263 → 5,914` passes/day, `p = 6.76 × 10⁻⁶`, Cliff's `δ = -1.00`) alongside a **`1.38×` rise** in dual-low share (`0.841% → 1.159%`, `p = 0.042`, `δ = +0.556`). Across the Punjab corridor, 2025–2026 ADS-B Exchange dual-low share averaged **`2.33×`** 2022–2024 (`7.93%` vs. `3.41%`, `p = 1.34 × 10⁻⁵`, `δ = +0.669`).
- **RQ3 (Rules vs. Unsupervised ML on Blind Gold Set, `n = 169` total / `140` decisive; Round-2 intra-rater κ = `0.629` 6-class / `0.700` binary across `n = 34` shared blind items, `24/24` decisive binary agree):** On general GNSS interference, simple `NIC < 5` reaches `F1 = 0.890` (`0.912` on held-out crisis/post test `>= 2025-04-22`, `n = 62`) and unsupervised `ML_LOF` reaches `ROC-AUC = 0.963` (`0.985` test, calibrated `F1 = 0.925`). On spoofing, multi-detector consensus (`>= 2` rules) leads zero-label rules (`F1 = 0.633`, `0.643` test vs. `D2` alone `0.077`), while temporally calibrated `ML_SEQ_AE` and `ML_ENSEMBLE` reach `F1 = 0.737` (`precision = 0.875`) and `HYBRID_FUSED` achieves `1.000` recall (`F1 = 0.710`).
- **RQ4 (Civil Aviation Impact, 60 Monthly Sample Days):** Across `183,332` civil flight-segments (`123,510.6` flight-hours), `9,816` segments (`5.35%`; `1,590.3` FH) experienced dual-integrity degradation and `2,672` (`1.46%`) experienced multi-detector spoofing. Cruise flight-hours (`>= 25,000 ft`, `1.55%`) experienced twice the exposure rate of low/terminal airspace (`< 10,000 ft`, `0.77%`). Within `100 km`, border-adjacent airports (`LHE` `27.5%`, `PEW` `26.4%`, `ATQ` `26.3%`, `IXJ` `21.0%`, `ISB` `13.2%`) experienced far higher exposure than `DEL` (`2.6%`) or `KHI` (`3.4%`).

---

## Reproducible One-Command Workflow

Requirements: Python 3.12+ and [`uv`](https://docs.astral.sh/uv/). All configurable parameters live in [`config/config.yaml`](config/config.yaml) with fixed seed `42`.

```bash
make setup        # Install pinned environment via uv (Windows PowerShell: mingw32-make setup)
make lint         # Ruff static checks
make test         # Full pytest verification suite
make process      # Parse raw archives -> unified Parquet -> clean civil airborne QA
make detect       # Jamming aggregates, GPSJAM/noise-floor baselines, D1-D5 spoofing, M8 ML
make analyze      # Full RQ1-RQ4 study analysis -> data/processed/m9_findings.json & docs/FINDINGS.md
make figures      # Regenerate 7 vector PDF+PNG publication figures & interactive HTML map
make release      # Privacy-audit & assemble Zenodo archive in data/release/
```

Interactive blind labelling UI (Dash + Plotly, Okabe–Ito Dusk/Paper themes):

```bash
uv run python -m gnss_adsb.label.labeling_app --round 1
```

---

## Repository Structure

- `config/config.yaml` — Single source of truth for bbox, H3 resolutions, detector thresholds, ML split, and privacy settings.
- `src/gnss_adsb/` — Modular Python package (`download/`, `parse/`, `clean/`, `detect/`, `label/`, `analyze/`, `viz/`, `release/`).
- `data/processed/` — Strictly identifier-free H3-4/5 aggregate Parquets, `spoofing_events.parquet`, and experiment metric JSONs (`m2`–`m9`).
- `data/gold/` — Identifier-free stratified gold-set manifest (`sample_manifest.csv`) and `169` blind human labels (`labels_round1.csv`).
- `data/release/` — Privacy-audited Zenodo release manifest (`RELEASE_MANIFEST.json`) and `SHA256SUMS.txt` (`make release` writes `gnss_adsb_aggregates_v0.1.0.zip`).
- `figures/` — 7 publication vector PDF + 300 DPI PNG figures ([`paper/figures.md`](paper/figures.md)) and aggregate interactive hotspot map (`figures/interference_map.html`).
- `paper/` — IEEE LaTeX manuscript (`paper/main.tex`, `paper/sections/*.tex`, verified `paper/references.bib`).
- `docs/` — [`DATA_CARD.md`](docs/DATA_CARD.md), [`FINDINGS.md`](docs/FINDINGS.md), [`M8_ML_COMPARISON.md`](docs/M8_ML_COMPARISON.md), [`LABEL_PROTOCOL.md`](docs/LABEL_PROTOCOL.md), [`DECISIONS.md`](docs/DECISIONS.md), [`RESULTS_LOG.md`](docs/RESULTS_LOG.md), [`LAB_NOTEBOOK.md`](docs/LAB_NOTEBOOK.md).

---

## Ethics, Privacy & Neutrality

- **Aggregate-only release:** Released datasets and interactive maps contain aggregate H3 cell counts/rates and identifier-free event statistics only — zero ICAO hex codes, callsigns, registrations, `aircraft_key` hashes, or individual trajectories (enforced by automated tests in `src/gnss_adsb/clean/privacy.py`).
- **Military exclusion:** Military aircraft (`(db_flags & 1) != 0`) are excluded from all analysis outputs.
- **No emitter attribution:** This study measures civil-aviation effects only and makes no attempt to attribute interference to specific emitters, units, or locations.

## Licences & Citation

- **Code:** MIT License ([`LICENSE`](LICENSE)).
- **Derived Aggregate Data:** Open Database License (ODbL) 1.0, crediting `adsb.lol` for `adsb.lol`-derived aggregates ([`LICENSE-DATA`](LICENSE-DATA)). Raw data from ADS-B Exchange and `adsb.lol` are excluded from version control and remain subject to their upstream terms.
- **Citation:** See [`CITATION.cff`](CITATION.cff).
