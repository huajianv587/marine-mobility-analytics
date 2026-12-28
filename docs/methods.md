# Methods and measurement design

This document explains *how* the numbers in the README and
`results/` are produced, and what each number is allowed to mean.
The one-sentence version: **real AIS has no anomaly ground truth, so
the project never reports real-world precision/recall; it reports
descriptive flag rates on real segments and labelled recall/AUC only
on faults injected into real tracks.**

## Data

- Source: Danish Maritime Authority / Danish Emergency Management
  Agency historical AIS, free download, re-use under the Danish PSI
  Act (cite DMA). Daily archives at `http://aisdata.ais.dk/`.
- Three sampled days, same region (Danish waters / western Baltic /
  Skagerrak approaches as received by DMA shore stations) and the
  same deterministic vessel subsample (`hash(MMSI) % 25 == 0`, about
  4% of vessels, full-day tracks):
  - A: 2024-06-15 (summer)
  - B: 2024-12-15 (winter)
  - C: 2024-09-15 (autumn, added in v1.2.0)
- `download_ais_sample.py` streams and inflates the ~550–675 MB daily
  zip incrementally; the archive is never stored. Sampled CSVs live in
  `data/` and are **not committed**; only aggregate results are.
- Pre-processing (`ais_real.py`): keep Class A/B rows, downsample to
  at most one ping per 60 s per vessel, drop vessels with fewer than
  5 pings, build trajectory segments between consecutive pings
  (segments longer than 6 h are dropped).

## Segments and features

A *segment* is one pair of consecutive downsampled pings of one
vessel, with duration, haversine distance, implied speed, reported
SOG at both ends, course change, and reported-vs-implied mismatch.

- **6 base features** (`ais_real.segment_features`): log duration,
  implied speed, SOG, |SOG change|, course change, mismatch.
- **23 extended features** (`trajectory_features.extended_features`):
  base 6 + derived quantities (log distance, acceleration, turn rate,
  implied/reported ratio, missing-value flags) + causal rolling
  context from the previous 5 segments of the same vessel.
- **205 sequence features** (`sequence_models.sequence_features`,
  window 8): the 23 extended features (`current` group) + the raw
  13-feature vector of each of the previous 8 segments (`lags`) +
  rolling mean/std/max/EWMA of the previous 8 raw vectors and
  current-minus-context differences/z-scores (`summary`).

All context is **causal**: a segment's features use only earlier
segments of the same vessel. No future pings and no whole-track
vessel statistics are used, so featurisation is online-safe and does
not leak held-out information. A unit test
(`test_sequence_features_causal`) verifies that modifying a later
segment cannot change earlier feature rows.

## Detectors

| Family | Detectors | Training data |
|---|---|---|
| Transparent rules | gap / kinematic / speed-jump / heading-jump thresholds | none (hand-set) |
| Unsupervised | IsolationForest, LOF, One-Class SVM, robust-z, bottleneck autoencoder | clean train-vessel segments |
| Supervised on injected faults | logistic regression, HistGradientBoosting (+deep), ExtraTrees, RandomForest, MLP, rank ensembles | clean vs injected segments, **train vessels only** |
| Sequence (v1.2.0) | sequence HGB, sequence MLP | clean vs injected sequence rows, train vessels only |
| Sequence unsupervised (v1.2.0) | next-step prediction residual (HGB/ridge regressor), Markov transition surprise, constant-velocity physics score | clean train vessels (physics: no fitted parameters) |

Supervised-on-injected detectors measure detection of *the injected
fault families they were trained on*, in unseen vessels. That is
evidence about feature separability for those families, not about
real-world anomalies, spoofing, or fault types outside the benchmark.

## Matched flag budget

Every ML detector is calibrated to flag the same nominal **1% of
clean train segments** (score-quantile threshold). Comparisons
therefore differ in *which* segments are flagged, not in how many a
detector is allowed to flag. Rules keep their fixed thresholds. The
clean test flag rate then measures how the budget transfers to unseen
vessels/days — it is a review-workload number, not an error rate.

## Splits and leakage controls

- Train/test vessels are always disjoint (stratified by ship type).
- Cross-day protocols additionally exclude every test-day MMSI that
  appeared in source-day training, even though the deterministic
  subsample overlaps between days.
- Injected faults for training and evaluation use different site
  seeds and disjoint vessels.
- Calibration/conformal studies use three disjoint vessel sets:
  fit, calibration, test.
- 5-fold cross-validation (v2) is grouped by vessel.

## Injected-fault benchmark

Four fault kinds × four severities, applied at the same paired
underway sites (SOG ≥ 5 kn) so detector comparisons are paired:

| Kind | Severities |
|---|---|
| position jump | +0.02/0.05/0.10/0.20° latitude (≈2.2/5.6/11/22 km) |
| SOG spike | +3/+6/+10/+15 kn on one ping |
| course flip | +30/+60/+120/+180° on one ping |
| dropout gap | delete pings for 15/30/60/120 min |

An injection counts as detected if any touched segment is flagged.
Recall/AUC/McNemar tests refer solely to these injections.

## Statistics

- Wilson 95% intervals for per-kind recall; paired bootstrap
  (1,000 resamples) for pooled recall.
- Exact paired McNemar tests between detectors on the same
  injections, Holm-corrected within each protocol family.
- Vessel-cluster bootstrap for flag-rate intervals (segments are
  correlated within vessels, so segment-level intervals would be
  misleadingly narrow).
- Per-feature two-sample KS statistics for distribution drift
  between days (descriptive, not a detector result).

## Calibration and conformal prediction

Detector probabilities are only meaningful at a stated prevalence.
Calibration sets are constructed with **25% injected segments
(artificial; not a real-world anomaly rate)**, vessel-disjoint from
fitting. Raw, Platt-recalibrated and isotonic-recalibrated variants
are compared by ECE, Brier score and log loss, and split-conformal
prediction sets (90%/95% targets) are built on the calibration
vessels and measured on held-out and cross-day vessels. Segments
cluster within vessels, so exchangeability is approximate and
coverage can deviate from target — that deviation is reported, not
hidden.

## Error analysis

Clean flagged segments are grouped by heuristic candidate
explanations (`advanced.categorize_segment`: sharp turn, long gap,
low-speed jitter, high-speed transit, …). These are **not verified
false positives** — without labels, nobody knows which flags are
"right". Missed injections are broken down by fault kind/severity,
ship type and speed regime.

## Known limitations

- Three days, one region, ~4% vessel subsample (100–194 vessels/day).
- No anomaly labels; AIS fields are as broadcast (entry errors and
  spoofing pass through; DMA does not guarantee correctness).
- Dwell is a speed proxy without port polygons (moored/anchored/
  drifting are not distinguished).
- 60 s downsampling smooths short manoeuvres.
- Thresholds and fault families are hand-chosen; supervised detectors
  would not transfer unchanged to fault types absent from training.
- Latency numbers come from one shared cloud VM and are
  order-of-magnitude only.
- Map figures are plain longitude/latitude plots; no coastline
  basemap is bundled, and they are not charts. Do not use this
  project for navigation, safety-of-life, or enforcement.
