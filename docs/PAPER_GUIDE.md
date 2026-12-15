# GNSS-ADS-B Study — Research Paper Writing Guide, A to Z

- **A — Abstract:** write it last. Use 150–250 words: problem, gap, method, data,
  key numbers, and why it matters. No citations and no undefined acronyms.
- **B — Baselines:** always compare against existing tools (GPSJAM, Stanford,
  noise-floor) and simple rules. A method with no baseline is not evidence.
- **C — Claims:** every claim needs a figure, table, number or citation. Delete any
  claim that can't be supported.
- **D — Data card:** describe sources, licences, coverage, biases and privacy
  filtering. Reviewers trust transparent data.
- **E — Ethics:** state the aggregate-only release, the military exclusion, that
  there is no emitter attribution, and the neutral framing.
- **F — Figures:** each figure should make one point. Use self-contained captions
  that state what to notice. Use vector format and colour-blind-safe colours.
- **G — Gap:** state precisely what is missing in prior work, in one sentence, early
  in the Introduction.
- **H — Hypotheses and research questions:** state RQ1–RQ4 explicitly and answer
  each one, in order, in Results.
- **I — Introduction:** move from context to problem to gap to contributions
  (bulleted) to paper outline. Keep it to about one page.
- **J — Jargon:** define NIC, NACp, MLAT, ADS-B, H3, jamming and spoofing on first
  use. Assume a smart reader from outside the field.
- **K — Key numbers:** put your 2–3 most important numbers in the abstract,
  introduction and conclusion, and keep them consistent everywhere.
- **L — Limitations:** be honest: coverage gaps, L1-only integrity, crowdsourced
  receiver bias, no direct RF measurements, gold-set size. Honesty increases
  acceptance.
- **M — Methods:** give enough detail for someone to reimplement the work, with
  thresholds and parameters stated and justified (link to DECISIONS.md).
- **N — Novelty:** claim only what is new: regional validated study, spoofing
  detectors, fair comparison, impact. Never say "first" unless you have verified it.
- **O — Open science:** link the DOI-versioned code and data, and provide a
  one-command reproduction.
- **P — Precision of language:** say "consistent with", not "proves". Report
  uncertainty and confidence intervals, and use measured verbs.
- **Q — Quantify uncertainty:** use bootstrap confidence intervals, sensitivity
  analyses and effect sizes, not just p-values.
- **R — Related work:** organise it by theme, not as a list. End each theme with how
  this study differs.
- **S — Structure:** use IMRaD: Introduction, Background, Related Work, Data,
  Methods, Results, Discussion, Limitations, Ethics, Conclusion, Availability.
- **T — Tables:** use them for exact comparisons (detector metrics with confidence
  intervals). Bold the best result only when the difference is meaningful.
- **U — Units and consistency:** use UTC timestamps, SI units (or aviation units
  stated once), consistent terminology, and consistent decimal places.
- **V — Verification:** check every citation against its source, and every number
  against RESULTS_LOG. Never include an unverified reference.
- **W — Writing style:** use short sentences, active voice, one idea per paragraph,
  and a topic sentence first. Avoid hype words ("novel", "groundbreaking").
- **X — eXamples:** include one clear, anonymised example of a spoofing event. A
  concrete case convinces reviewers.
- **Y — Your reviewers:** anticipate their objections ("Is this just coverage loss?"
  "How do you know it's spoofing?") and answer them in the text.
- **Z — Zero ambiguity in availability:** give the exact DOI, licence, version and
  a reproduce command, so nobody has to email you.

## Per-Section Checklist

- [ ] Is every RQ answered?
- [ ] Is every figure referenced in the text?
- [ ] Is every acronym defined?
- [ ] Is every number sourced?
- [ ] Are limitations stated?
- [ ] Is the ethics statement present?
- [ ] Do the references compile?
- [ ] Are we within the venue page limit?
