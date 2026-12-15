# GNSS-ADS-B Study — Gold-Set Labelling Protocol (Milestone 7)

This protocol governs manual expert labelling of the this study validation gold
set (`280` stratified items across 2022–2026 and the April–May 2025 South Asia
crisis). Strict adherence ensures reproducible, unbiased ground-truth labels for
evaluating rule-based detectors (D1–D5) against unsupervised ML detectors in
Milestone 8 (RQ3).

---

## 1. Label Definitions

Assign **exactly one** primary label to each sampled item (`gs_001`–`gs_280`):

| Hotkey | Label | Operational Definition | Typical Visual Signatures |
| :---: | --- | --- | --- |
| `1` | **`real-jamming`** | Genuine GNSS signal degradation/denial affecting airborne civil navigation **without** evidence of false-position spoofing. | Sustained drop in `NIC` (`< 5`, typically `0`) and/or `NACp` (`< 8`, typically `0`) across one or more aircraft in a coherent corridor; track remains kinematically smooth (dead-reckoned/INS) or drops cleanly without impossible teleports, convergence points, or large post-recovery position jumps. |
| `2` | **`real-spoofing`** | Genuine GNSS false-position or false-time/altitude manipulation affecting airborne civil navigation. | One or more of: (a) impossible kinematic jump / teleport inconsistent with receiver noise (e.g., `> 1,200 km/h` jump to a distant coordinate and back), (b) multiple unrelated aircraft snapping/converging onto the same false point or circle, (c) abrupt `alt_geom − alt_baro` step (`> 2,500 ft` beyond band median) coinciding with track/integrity disruption, (d) large ADS-B vs. MLAT divergence (`> 5 km`), or (e) integrity drop followed by recovery displaced `> 10 km` from dead-reckoned trajectory. |
| `3` | **`false-alarm-coverage`** | Apparent anomaly caused by terrestrial ADS-B receiver coverage gaps, terrain/horizon shadowing, or bbox-edge entry/exit rather than GNSS interference. | Track enters/exits uncovered regions (e.g., western Balochistan, Afghanistan border, low-altitude terrain shadow), exhibits a benign reacquisition after a long coverage gap with consistent heading/altitude, or shows sparse single-receiver dropout with no correlated nearby degradation. |
| `4` | **`false-alarm-data-error`** | Benign avionics, transponder, receiver-timestamp, or traffic-pattern artifact unrelated to RF interference. | Single-aircraft transponder emitting `NIC = 0` with steady `NACp >= 8` and smooth trajectory; isolated 1-point coordinate decode glitch returning immediately to normal; timestamp jitter causing a brief speed spike over a short interval; or normal airport approach/holding-stack congestion near Delhi/Karachi/Lahore with consistent headings and healthy `NIC`/`NACp`. |
| `5` | **`uncertain`** | Insufficient visual or contextual evidence to decide confidently between real interference and a coverage/data artifact. | Ambiguous single-aircraft dip near a coverage boundary with no corroborating nearby aircraft, conflicting indicators, or partial track cut off at the start/end of the UTC day. |
| `6` | **`clean-normal`** | Unflagged normal flight segment showing healthy navigation and physically consistent kinematics (primarily used for random negative control segments). | Steady `NIC >= 7`, `NACp >= 8`, smooth trajectory matching reported ground speed, normal `alt_geom − alt_baro` offset, and no anomalous nearby convergence. *(If a random unflagged control segment actually exhibits missed jamming or spoofing, label it `real-jamming` or `real-spoofing` — NOT `clean-normal`!)* |

---

## 2. Decision Tie-Breakers

1. **`real-spoofing` vs. `real-jamming`:** If an event exhibits **both** integrity degradation (`NIC`/`NACp` drop) **and** clear false-position evidence (teleport, convergence onto a false point, large recovery offset, or large vertical `alt_geom` step), assign **`real-spoofing`**. Reserve `real-jamming` for integrity loss without false-position injection.
2. **Single-aircraft vs. multi-aircraft corroboration:** Multi-aircraft co-located anomalies are strong evidence of `real-spoofing` or `real-jamming`. A single aircraft with an isolated 1-point jump and healthy `NIC`/`NACp` while nearby aircraft are unaffected should default to `false-alarm-data-error` unless the track exhibits an unmistakable spoofing trajectory (e.g., circular spoof track or sustained displacement).
3. **When in doubt:** Choose `uncertain` rather than guessing; `uncertain` items are tracked transparently and excluded (with sensitivity reporting) from primary binary precision/recall calculations in M8.
4. **Consistent GPS altitude with `NIC/NACp = 0`:** GPS altitude still reported and consistent while `NIC/NACp = 0` → the GPS is probably working; suspect reporting/data issue (`false-alarm-data-error`), not jamming.

---

## 3. Mapping Labels to Binary Evaluation Targets (Milestone 8)

- **Any GNSS interference (`y_any = 1`):** `real-jamming` OR `real-spoofing`.
- **Spoofing-specific (`y_spoof = 1`):** `real-spoofing` only.
- **Negative (`y = 0`):** `false-alarm-coverage`, `false-alarm-data-error`, `clean-normal`.
- **Excluded (sensitivity-checked):** `uncertain`.

---

## 4. Stratified Sampling Design (`280` Total Items, Seed `42`)

Generated deterministically by `src/gnss_adsb/label/sampler.py`:
- **~220 Flagged Candidates** stratified across:
  - Detector strata: multi-detector high-severity (`>= 2` detectors), `D1`-kinematic, `D2`-convergence, `D3`-altitude, `D5`-integrity-sequence, and pure-jamming low-NIC segments (`NIC < 5 & NACp < 8` with no spoofing flag).
  - Periods: `baseline_2022_2024`, `pre_crisis_2025`, `crisis_2025` (`2025-04-22`–`2025-05-19`), and `post_crisis_2025_2026`.
  - Regions: `punjab_border` (Lahore–Amritsar–Jammu), `delhi_hub`, `karachi_sindh`, and `other_corridor`.
- **~60 Unflagged Negative Controls** randomly sampled across the same periods and regions from tracks with no spoofing flags and healthy `NIC`/`NACp`, enabling unbiased recall and false-negative estimation.

---

## 5. Blinding & Intra-Rater Reliability Check (Cohen's Kappa)

1. **Strict Blinding (Risk `R-06`, Decision `D-010`):** The Dash + Plotly labelling app (`src/gnss_adsb/label/labeling_app.py`) launches with **Blind Mode ON** by default, hiding detector names (`D1`–`D5`), stratum tags, verdict text, objective clues, and metric cards on the labelling workspace. Only raw trajectory, nearby traffic (`±10 min`, `≤ 150 km`), MLAT overlay, `NIC`/`NACp`, speed, altitude residual, UTC timestamp, and neutral region metadata are shown. The **Decision Guide & Glossary** is placed strictly in a separate tab. Every saved label records its `blind_mode` (`true`/`false`) column in `data/gold/labels_round{1,2}.csv`.
2. **Round 1:** Label all `280` items into `data/gold/labels_round1.csv` (keyboard: `1`–`6` assign labels, `N` next, `U` uncertain).
3. **Delayed Round 2 (≥ 7 days later):** Launch `uv run python -m gnss_adsb.label.labeling_app --round 2` to relabel the shuffled **20% intra-rater subset** (`56` items listed in `data/gold/intra_rater_subset.csv`), blinded to Round 1 labels, saving to `data/gold/labels_round2.csv`.
4. **Kappa verification:** Run `uv run python -m gnss_adsb.label.sampler --kappa` to compute multi-class and binary Cohen's kappa. Target: **κ ≥ 0.6**; if κ < 0.6, analyze disagreements and document revisions in `docs/LAB_NOTEBOOK.md`.
5. **Privacy:** Zero ICAO hex codes, callsigns, registrations, or `aircraft_key` hashes appear in `data/gold/`, `data/interim/gold_viz_cache/*.parquet`, or the labelling UI.

---

## 6. Reading the Dash + Plotly Labelling Interface

Launch via `uv run python -m gnss_adsb.label.labeling_app` (backed by pre-cached per-event Parquets in `data/interim/gold_viz_cache/` for instant switching).

- **Left Pane — Real Map (`Carto Positron`, no token):** Target track in blue (`NIC >= 5`) with red markers (`NIC < 5`); nearby aircraft strictly within `±10 min` and `≤ 150 km` in thin faded grey with low-NIC neighbours highlighted in amber; independent MLAT points in teal. Clicking or selecting a point on the map moves the vertical cursor line on all three time strips.
- **Right Pane — Three Stacked Shared-X Time Strips (one legend, max 4 colours, no twin axes):**
  1. **Integrity:** `NIC` (red) and `NACp` (blue dotted) as step lines (`hv`), broken across time gaps `> 2 min`.
  2. **Speed:** Reported `GS` (blue line, broken across `> 2 min` gaps) and Implied Speed (red dots strictly for consecutive points `< 2 min` apart; y-axis capped at `2,500 km/h`, hover for exact value).
  3. **Altitude Residual:** Band-detrended `|alt_geom - alt_baro|` in feet in its own strip (dashed reference at `2,500 ft`).
  - Grey shaded vertical bands mark time gaps `> 2 min`; a thin amber bar along the top marks the `[0, duration]` event window. Hovering or clicking any timestamp on any strip moves the amber cursor marker on the map and vertical cursor line across all strips.
- **Separate Tab — Decision Guide & Glossary:** Switch to the *Decision Guide & Glossary* tab whenever you need a refresher on the 5-step decision order or plain-English definitions of `NIC`, `NACp`, `D-008` (`NIC=0/NACp>=8`), `D-009` altitude residual, or `MLAT`.
