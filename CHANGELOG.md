# Changelog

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
