# Changelog

## 1.2.0
- Third DMA day (2024-09-15 autumn, 203 vessels / 94,499 segments)
  and a full 3x3 within/cross-day protocol matrix at the matched 1%
  clean-train flag budget. Sequence HGB injected recall 0.996-1.000
  in all nine protocols, but clean flag rates range 0.50-3.37%;
  autumn-trained thresholds transfer best flag-wise, summer/winter
  thresholds flag 2.0-3.4% of autumn clean segments.
- Sequence/trajectory models (`sequence_models.py`): causal
  lag/summary sequence features (205 at window 8), sequence HGB/MLP
  supervised on injected faults, unsupervised one-step-ahead
  prediction residuals (strictly-past context, held-out-row
  calibration), Markov transition detector, constant-velocity
  physics score, rank ensemble. Honest negatives: window-8 sequence
  HGB does not beat current-segment HGB (McNemar n.s. everywhere);
  window-1 ablation is best (recall 1.000 at 1.226% flag rate) and
  longer windows monotonically worsen flag rate; the rank ensemble
  is dragged below sequence HGB by its residual member.
- Window/feature-group/Markov-smoothing ablations, calibration and
  split-conformal transfer to autumn for the sequence classifiers
  (25% artificial prevalence), per-protocol error analysis, latency
  profiling, and map figures (traffic density per day,
  flagged-segment locations; plain lon/lat, no coastline basemap).
- Demo CLI (`marine-mobility demo [--synthetic] [--out flagged.csv]`),
  `notebooks/demo.ipynb`, `docs/methods.md` and
  `docs/reproducing.md`; CLI `v12` subcommand; test suite expanded
  to 149 tests. Fixed `strip_private` crashing on int dict keys.

## 1.1.0
- Cross-day generalisation: second DMA day (2024-12-15 winter, 100
  vessels / 68,101 segments) with within-day and both cross-day
  vessel-disjoint protocols; HGB injected recall 1.000 summer->winter
  and 0.999 winter->summer, but winter-calibrated clean flag rates
  inflate to 1.6-5.5% on summer traffic (seasonal recalibration
  needed). Per-feature KS drift between days.
- Stronger supervised detectors: deep HGB, ExtraTrees, RandomForest,
  MLP classifier, strong rank ensemble, all at the matched 1%
  clean-train flag budget with McNemar+Holm tests vs HGB.
- Probability calibration (reliability bins, ECE, Brier, log loss;
  Platt/isotonic recalibration on vessel-disjoint calibration vessels
  at a stated artificial 25% injected prevalence) and split-conformal
  prediction sets with same-day and cross-day coverage.
- Latency/size profiling: fit time, model size, batch-1..4096
  latency/throughput, featurisation rate, machine recorded.
- Dockerfile + .dockerignore and a CI docker job; CLI `cross-day`
  subcommand; test suite expanded to 128 tests.
- Extended causal trajectory features (23: base 6 + derived + rolling
  context), HistGradientBoosting and logistic regression supervised on
  injected faults, bottleneck-MLP autoencoder, IsolationForest on
  extended features — all at a matched 1% clean-train flag budget.
- 5-fold cross-validation by vessel (stratified group folds), exact
  McNemar tests with Holm correction, Wilson CIs, error analysis by
  fault kind/severity, ship type and speed regime, permutation
  feature importance, publication-style figures.
- Packaging (`pyproject.toml`, console script `marine-mobility`),
  unified CLI with logging and JSON config, ruff/mypy configuration,
  expanded Makefile and CI.

## 1.0.0
- Real DMA AIS pipeline, matched unsupervised baselines, injected-
  anomaly benchmark, ablations, clustering, bootstrap CIs.
