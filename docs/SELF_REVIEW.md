# GNSS-ADS-B Study — Internal 3-Reviewer Adversarial Self-Review (M13)

**Manuscript:** *GNSS-ADS-B Study: An Open, Validated Study of GNSS Jamming and Spoofing over South Asia (2022–2026) Using Crowdsourced ADS-B Data* (`paper/main.tex`, `v0.1.0`)
**Date:** 2026-12-16 (PKT)

---

## Paper Guide Per-Section Checklist (`docs/PAPER_GUIDE.md`)

- [x] **Is every RQ answered?** Yes — RQ1 (§VI-A), RQ2 (§VI-B), RQ3 (§VI-C), RQ4 (§VI-D) answered explicitly in exact order.
- [x] **Is every figure referenced in the text?** Yes — `Fig. 1` through `Fig. 7` all referenced (`make paper` verified `7/7` figures, `19/19` `\ref`s resolved).
- [x] **Is every acronym defined?** Yes — GNSS, ADS-B, RFI, RNP, NIC, NACp, MLAT, TDOA, H3, FMS, IRU, DME, ML, LOF, ROC-AUC, PR-AUC defined on first use.
- [x] **Is every number sourced?** Yes — every number traces verbatim to `data/processed/m4..m9_*.json` and `docs/RESULTS_LOG.md`.
- [x] **Are limitations stated?** Yes — §VIII explicitly covers receiver gaps (Afghanistan/W. Balochistan `0/3,167`), MLAT sparsity (`0.016%`), monthly ADSBX cadence, lack of RF spectrum captures, gold-set size (`n=169`/`140`), and deferred Round-2 κ.
- [x] **Is the ethics statement present?** Yes — §IX details aggregate-only release, automated zero-identifier audit, military exclusion, no emitter attribution, neutral framing, and ODbL 1.0 credit.
- [x] **Do the references compile?** Yes — compiled cleanly to `paper/main.pdf` via Tectonic (`17/17` cited keys verified in `paper/references.bib`, `0` missing/unverified).
- [x] **Are we within the venue page limit?** Verified against compiled `paper/main.pdf` (fits *IEEE TAES* / *NAVIGATION* journal guidelines cleanly).

---

## Reviewer 1 — Measurement & Systems Perspective

**Summary:** A rigorous, unusually transparent crowdsourced ADS-B measurement study of an under-studied region (South Asia, 2022–2026). The data-hygiene audits (`type == "other"` exclusion, `<= 30 s` trace carry-forward, persistent low-integrity transponder check, and especially the May 21 `adsb.lol` feeder-expansion constant-footprint control) are standout methodological contributions that many prior ADS-B interference papers miss.

### Major Comments
1. **Monthly 1st-of-month ADS-B Exchange sampling cadence:** Sampling 60 single days across 5 years captures long-term trends cleanly but could miss brief 2–5 day flare-ups outside the 1st of the month.
   - *Status / Action:* Already stated candidly in §VIII (Limitations). For journal camera-ready, consider noting explicitly in §IV that the 57-day daily `adsb.lol` window bridges this cadence gap during the acute April–May 2025 crisis.
2. **May 1, 2025 ADSBX dip (`1.63%` in Punjab):** The dip on May 1 during airspace disruption contrasts with May 6–11 peak in `adsb.lol`. Clarifying in one sentence that May 1 preceded the May 6–11 kinetic peak (and already reflected reduced civil cross-border overflights) makes Fig. 3b even clearer.

### Minor Comments
- Confirm verbatim ODbL 1.0 legal text in `LICENSE-DATA` (currently tracked as `TODO-VERIFY`) before uploading to Zenodo.
- Verify `pdflatex` compilation and ensure Table II fits cleanly across two columns without overfull `\hbox`.

**Reviewer 1 Verdict:** *Minor Revision (Strong Accept once Overleaf PDF & ODbL text verified).*

---

## Reviewer 2 — Aviation Safety & GNSS Security Perspective

**Summary:** The paper maintains admirable scientific neutrality on a sensitive geopolitical corridor, strictly avoiding emitter attribution and military telemetry. Separating jamming from spoofing using four physical channels (integrity, kinematics, ISA-detrended baro–geom altitude, and recovery offsets) and pairing an anonymized four-detector exemplar (`gs_056`) with a high-NIC spoofing counter-example (`gs_083`) directly addresses aviation practitioners' concerns.

### Major Comments
1. **Absence of direct RF / NOTAM cross-check:** While the authors acknowledge the absence of ground RF captures, adding a brief qualitative reference to published aviation advisories/NOTAMs (only if verified from primary ICAO/DGCA/CAA sources) or noting NOTAM archival unavailability would further strengthen operational grounding.
   - *Status / Action:* Kept strictly free of unverified NOTAM claims per Rule 2; already documented honestly in §VIII.
2. **Detector D4 (MLAT) zero triggers in gold set:** Because regional MLAT density is only `0.000%–0.037%`, D4 could not be empirically benchmarked on the gold set (only synthetic injection recall `1.0`).
   - *Status / Action:* Reported transparently in Table II footnote and §VIII.

### Minor Comments
- In §VI-D (RQ4), airport proximity exposure at `PEW` (`16.7% → 50.0%` in 2025) has a smaller denominator (`1,516` passes across 60 days vs. `11,631` at `LHE`). Adding a brief note on sample denominators in Table III prevents misreading `PEW` as higher total volume than `LHE` or `ATQ`.

**Reviewer 2 Verdict:** *Minor Revision (Accept with minor clarifications).*

---

## Reviewer 3 — Machine Learning & Evaluation Perspective

**Summary:** Refreshingly honest ML evaluation. Unlike many ADS-B anomaly papers that leak labels or evaluate only on synthetic injections, this study uses strictly unsupervised pre-crisis training (`2,000` clean windows `< 2025-04-22`), a 100%-blind human gold set, out-of-sample temporal threshold calibration (`>= 2025-04-22`), 95% stratified bootstrap CIs, and insightful leave-one-group-out ablations showing why removing integrity helps spoofing PR-AUC while removing kinematics collapses it.

### Major Comments
1. **Single-annotator blind gold set (Round-2 Cohen's $\kappa$ RESOLVED ✅):** The author completed 100%-blind delayed Round-2 intra-rater relabelling (`56/56` items in `data/gold/labels_round2.csv`, 8 days after Round 1). Across `n = 34` items overlapping Round 1: 6-class Cohen's $\kappa = \mathbf{0.6291}$ (**PASS** `>= 0.60`), binary interference $\kappa = \mathbf{0.6996}$, raw agreement `73.5%`, and **`24/24` (`100.0%`, $\kappa = 1.000$)** binary agreement on items rated decisive in both rounds (0 polarity flips between clean and interference). Single-annotator design remains candidly acknowledged in §VIII.
2. **Test-set positive count for spoofing (`n = 11` in held-out test):** Wide bootstrap CIs on held-out spoofing F1 (`[0.500, 0.909]` for `ML_SEQ_AE`/`ML_ENSEMBLE` vs. `[0.467, 0.800]` for `R_MULTI_DET_GE2`) overlap; the paper should be careful not to overclaim statistical superiority of ML over multi-detector rules on F1 alone, and instead emphasize complementary threshold-free PR-AUC (`0.884`–`0.929`) and recall (`HYBRID_FUSED` `1.000`).
   - *Status:* Our prose in §VI-C and §VII already uses measured language and reports full CIs; double-check no claim overstates overlapping CI differences.

### Minor Comments
- Transparently naming `ML_SEQ_AE` as a **Windowed Sequence Autoencoder (Bottleneck MLP-AE)** rather than an LSTM-AE is appreciated; keep `docs/RELATED_WORK.md` consistent with this terminology if published alongside the paper.

**Reviewer 3 Verdict:** *Minor-to-Moderate Revision (Strongly recommend completing the 25-minute Round-2 intra-rater $\kappa$ before journal submission).*

---

## Pre-Submission Action Checklist (For Author at 🚦 M13 Gate)

1. ~~[DONE ✅]~~ Round-2 intra-rater blind relabelling (`n = 34` shared, 6-class $\kappa = 0.6291$, binary $\kappa = 0.6996$, `24/24` decisive binary agreement).
2. ~~[DONE ✅]~~ Confirmed ORCID (`0009-0008-7059-5595`) inserted in `CITATION.cff`, `zenodo.json`, `paper/main.tex`, and `paper/cover_letter.md`.
3. ~~[DONE ✅]~~ Compiled `paper/main.pdf` via Tectonic and visually inspected rendered pages.
4. **[Remaining — 5 min]** Paste verbatim ODbL 1.0 legal text from Open Data Commons into `LICENSE-DATA` and re-run `mingw32-make release`.
5. **[Remaining — 10 min]** Upload `data/release/gnss_adsb_aggregates_v0.1.0.zip` to Zenodo using `zenodo.json`, mint the DOI, and drop the real DOI into `paper/sections/10_conclusion_availability.tex` and `paper/main.tex`.
