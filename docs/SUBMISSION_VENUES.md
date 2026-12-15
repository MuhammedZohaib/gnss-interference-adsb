# GNSS-ADS-B Study — Ranked Target Submission Venues (M13)

| Rank | Venue | Type | Publisher | Scope Fit | Recommended Format / Notes |
| :---: | --- | --- | --- | --- | --- |
| **1** | ***NAVIGATION: Journal of the Institute of Navigation*** | Journal (Open Access) | ION / Wiley | **Top fit.** Directly publishes landmark ADS-B GNSS jamming/spoofing & MLAT papers (`felux2024impacts`, `sonnleitner2025wmlat`). Reviewers deeply value empirical aviation safety framing, coverage honesty, and open datasets. | Full journal article (no strict 6-page cap; complete Round-2 intra-rater κ before submission). |
| **2** | ***IEEE Transactions on Aerospace and Electronic Systems (TAES)*** | Journal | IEEE AESS | **Strong fit.** Matches our `IEEEtran` LaTeX template directly; strong audience for multisensor/ML anomaly detection vs. rule-based aviation surveillance benchmarks. | Two-column `IEEEtran` journal format (~10–12 pages); emphasize RQ3 ML ablations & constant-footprint measurement rigor. |
| **3** | ***ION GNSS+*** (or ***ION ITM***) | Flagship Conference | ION | **Fastest path to community visibility.** Primary venue for Stanford RFI & global ADS-B spoofing papers (`liu2022realtime`, `liu2024spoofing`, `lo2026global`). | 10–15 page conference paper; ideal if targeting rapid dissemination before journal extension. |
| **4** | ***IEEE Sensors Journal*** | Journal | IEEE Sensors Council | **Good fit.** Directly aligns with crowdsourced ADS-B sensor-network RFI monitoring (`park2026track`). | `IEEEtran` two-column format; highlight sensor-network coverage bias and multi-channel telemetry fusion. |
| **5** | ***OpenSky Symposium*** (*Engineering Proceedings*, MDPI) | Workshop / Symposium | OpenSky / MDPI | **Strong open-science community fit.** Direct lineage from `figuet2022eastern`; welcomes reproducible ADS-B measurement & dataset papers. | Short paper + dataset spotlight; great companion venue if presenting the open Zenodo dataset early. |

### Preprint & Dataset Deposit Recommendation
- **Dataset deposit first:** Upload `data/release/gnss_adsb_aggregates_v0.1.0.zip` to **Zenodo** (using `zenodo.json`) to mint a permanent DOI before journal submission so the Availability section cites a live, verifiable DOI.
- **Preprint (optional):** Deposit the compiled PDF on **arXiv** (`cs.CR` / `eess.SP` or `cs.CY`) simultaneously with journal submission (permitted by ION *NAVIGATION* and IEEE TAES).
