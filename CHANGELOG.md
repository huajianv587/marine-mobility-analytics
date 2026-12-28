# Changelog

## 1.1.0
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
