# V2 results: extended features, stronger detectors, vessel CV

> No real-world anomaly ground truth exists. Clean flag rates are
> descriptive; recall/AUC/tests refer only to faults injected
> into real tracks in held-out vessels. HGB/logistic detectors
> are supervised on injected faults from train vessels only.

Sample `data/aisdk-2024-06-15-sample-mod25.csv` (sha256 `77acb78a4e2b4c60…`), seed 42, 194 vessels, 102,736 segments.

## Final held-out-vessel split (same split as advanced analysis)

| Detector | Clean flag rate | Pooled recall [95% CI] | Severe recall | AUC |
|---|---:|---:|---:|---:|
| rules | 0.252% | 0.642 [0.622, 0.663] | 1.000 | 0.820 |
| isolation_forest_base6 | 1.220% | 0.745 [0.725, 0.762] | 0.832 | 0.988 |
| isolation_forest_ext | 0.788% | 0.447 [0.425, 0.467] | 0.560 | 0.977 |
| autoencoder | 0.268% | 0.146 [0.131, 0.162] | 0.258 | 0.967 |
| logistic_regression | 1.343% | 0.978 [0.973, 0.984] | 1.000 | 0.997 |
| hist_gradient_boosting | 1.550% | 0.997 [0.995, 0.999] | 1.000 | 0.999 |
| ensemble_rank | 1.458% | 0.989 [0.984, 0.993] | 1.000 | 0.999 |

## 5-fold cross-validation by vessel (mean ± sd across folds)

| Detector | Clean flag rate | Pooled recall | AUC |
|---|---:|---:|---:|
| rules | 0.303% ± 0.128% | 0.640 ± 0.008 | 0.818 ± 0.004 |
| isolation_forest_base6 | 0.921% ± 0.424% | 0.675 ± 0.047 | 0.987 ± 0.002 |
| isolation_forest_ext | 1.013% ± 0.515% | 0.330 ± 0.073 | 0.974 ± 0.007 |
| autoencoder | 1.499% ± 1.046% | 0.416 ± 0.110 | 0.934 ± 0.014 |
| logistic_regression | 1.036% ± 0.413% | 0.978 ± 0.014 | 0.998 ± 0.001 |
| hist_gradient_boosting | 1.120% ± 0.276% | 0.997 ± 0.005 | 1.000 ± 0.000 |
| ensemble_rank | 1.085% ± 0.314% | 0.997 ± 0.002 | 0.999 ± 0.000 |

## Paired McNemar tests (final split, Holm-corrected)

### vs rules

| Detector | Recall diff | Discordant (this/ref) | p (Holm) |
|---|---:|---:|---:|
| isolation_forest_base6 | +0.102 | 486/244 | 2.19e-19 |
| isolation_forest_ext | -0.195 | 273/735 | 3.24e-49 |
| autoencoder | -0.497 | 58/1233 | 9.3e-287 |
| logistic_regression | +0.336 | 797/2 | 5.75e-235 |
| hist_gradient_boosting | +0.355 | 839/0 | 2.73e-252 |
| ensemble_rank | +0.347 | 821/1 | 2.35e-244 |

### vs isolation forest base6

| Detector | Recall diff | Discordant (this/ref) | p (Holm) |
|---|---:|---:|---:|
| rules | -0.102 | 244/486 | 2.19e-19 |
| isolation_forest_ext | -0.298 | 12/716 | 3.04e-193 |
| autoencoder | -0.599 | 1/1418 | <1e-300 |
| logistic_regression | +0.234 | 574/21 | 8.07e-141 |
| hist_gradient_boosting | +0.252 | 599/2 | 1.74e-175 |
| ensemble_rank | +0.244 | 590/12 | 1.56e-156 |

## Recall by fault kind (final split)

| Detector | position_jump | sog_spike | course_flip | dropout_gap |
|---|---:|---:|---:|---:|
| rules | 1.000 | 0.512 | 0.525 | 0.527 |
| isolation_forest_base6 | 1.000 | 0.997 | 0.280 | 0.700 |
| isolation_forest_ext | 0.398 | 0.810 | 0.160 | 0.419 |
| autoencoder | 0.100 | 0.428 | 0.000 | 0.049 |
| logistic_regression | 0.998 | 0.990 | 0.945 | 0.981 |
| hist_gradient_boosting | 1.000 | 1.000 | 0.988 | 1.000 |
| ensemble_rank | 0.998 | 0.993 | 0.970 | 0.995 |

Full per-cell, error-analysis, threshold-sweep and feature-importance detail: `results/v2_results.json`. Figures: `figures/`.
