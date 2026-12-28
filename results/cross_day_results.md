# Cross-day generalisation, calibration and latency results

> No real-world anomaly ground truth exists. Clean flag rates are
> descriptive; recall/AUC/tests refer only to faults injected
> into real tracks. Supervised detectors are trained on injected
> faults from source-day train vessels only. Calibration
> probabilities are at a stated artificial prevalence and do not
> estimate real-world anomaly probabilities.

Day A `data/aisdk-2024-06-15-sample-mod25.csv`, day B `data/aisdk-2024-12-15-sample-mod25.csv`, seed 42.

## Protocol: within_day_a

Train vessels 96, test vessels 98, test segments 50,395, injections 2,366.

| Detector | Clean flag rate | Pooled recall [95% CI] | Severe recall | AUC |
|---|---:|---:|---:|---:|
| rules | 0.252% | 0.642 [0.622, 0.663] | 1.000 | 0.820 |
| isolation_forest_base6 | 1.220% | 0.745 [0.725, 0.762] | 0.832 | 0.988 |
| logistic_regression | 1.343% | 0.978 [0.973, 0.984] | 1.000 | 0.997 |
| hist_gradient_boosting | 1.550% | 0.997 [0.995, 0.999] | 1.000 | 0.999 |
| hist_gradient_boosting_deep | 1.526% | 0.997 [0.995, 0.999] | 1.000 | 0.999 |
| extra_trees | 2.643% | 0.998 [0.996, 1.000] | 1.000 | 1.000 |
| random_forest | 2.403% | 0.999 [0.997, 1.000] | 1.000 | 0.999 |
| mlp_classifier | 1.470% | 0.974 [0.967, 0.980] | 0.981 | 0.997 |
| ensemble_rank_strong | 1.687% | 0.990 [0.986, 0.994] | 1.000 | 0.999 |

## Protocol: within_day_b

Train vessels 48, test vessels 52, test segments 33,670, injections 2,376.

| Detector | Clean flag rate | Pooled recall [95% CI] | Severe recall | AUC |
|---|---:|---:|---:|---:|
| rules | 0.143% | 0.628 [0.608, 0.647] | 1.000 | 0.813 |
| isolation_forest_base6 | 0.478% | 0.804 [0.787, 0.819] | 0.903 | 0.994 |
| logistic_regression | 0.731% | 0.986 [0.981, 0.991] | 0.988 | 0.995 |
| hist_gradient_boosting | 0.582% | 0.999 [0.998, 1.000] | 1.000 | 1.000 |
| hist_gradient_boosting_deep | 0.609% | 1.000 [1.000, 1.000] | 1.000 | 1.000 |
| extra_trees | 2.679% | 1.000 [1.000, 1.000] | 1.000 | 1.000 |
| random_forest | 3.389% | 1.000 [1.000, 1.000] | 1.000 | 1.000 |
| mlp_classifier | 0.446% | 0.985 [0.979, 0.989] | 0.990 | 0.994 |
| ensemble_rank_strong | 0.757% | 0.988 [0.983, 0.992] | 0.988 | 0.998 |

## Protocol: cross_day_a_to_b

Train vessels 96, test vessels 67, test segments 44,215, injections 2,367.

| Detector | Clean flag rate | Pooled recall [95% CI] | Severe recall | AUC |
|---|---:|---:|---:|---:|
| rules | 0.111% | 0.626 [0.607, 0.647] | 1.000 | 0.813 |
| isolation_forest_base6 | 0.391% | 0.692 [0.674, 0.711] | 0.801 | 0.992 |
| logistic_regression | 0.595% | 0.991 [0.986, 0.994] | 1.000 | 0.998 |
| hist_gradient_boosting | 0.816% | 1.000 [1.000, 1.000] | 1.000 | 1.000 |
| hist_gradient_boosting_deep | 0.658% | 1.000 [1.000, 1.000] | 1.000 | 1.000 |
| extra_trees | 0.934% | 1.000 [1.000, 1.000] | 1.000 | 1.000 |
| random_forest | 1.205% | 1.000 [1.000, 1.000] | 1.000 | 1.000 |
| mlp_classifier | 0.563% | 0.993 [0.990, 0.996] | 0.998 | 1.000 |
| ensemble_rank_strong | 0.681% | 0.995 [0.992, 0.997] | 1.000 | 1.000 |

## Protocol: cross_day_b_to_a

Train vessels 48, test vessels 162, test segments 77,862, injections 2,359.

| Detector | Clean flag rate | Pooled recall [95% CI] | Severe recall | AUC |
|---|---:|---:|---:|---:|
| rules | 0.331% | 0.630 [0.611, 0.650] | 1.000 | 0.813 |
| isolation_forest_base6 | 2.102% | 0.747 [0.730, 0.763] | 0.842 | 0.981 |
| logistic_regression | 1.793% | 0.986 [0.981, 0.990] | 1.000 | 0.997 |
| hist_gradient_boosting | 2.531% | 0.999 [0.998, 1.000] | 1.000 | 1.000 |
| hist_gradient_boosting_deep | 2.569% | 0.999 [0.998, 1.000] | 1.000 | 1.000 |
| extra_trees | 5.435% | 1.000 [1.000, 1.000] | 1.000 | 1.000 |
| random_forest | 5.487% | 1.000 [0.999, 1.000] | 1.000 | 1.000 |
| mlp_classifier | 1.602% | 0.993 [0.989, 0.996] | 1.000 | 0.999 |
| ensemble_rank_strong | 2.293% | 0.995 [0.992, 0.997] | 1.000 | 0.999 |

## Calibration and conformal coverage

Artificial injected prevalence 25%; fit vessels 65, calibration vessels 31 (all vessel-disjoint).

| Detector | Variant | ECE A | ECE B | Brier A | Brier B | Conformal cov. A (90%) | Conformal cov. B (90%) | Mean set size B |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| logistic_regression | raw | 0.0157 | 0.0180 | 0.0186 | 0.0094 | 0.914 | 0.905 | 0.909 |
| logistic_regression | platt | 0.0244 | 0.0379 | 0.0211 | 0.0154 | 0.911 | 0.928 | 0.930 |
| logistic_regression | isotonic | 0.0028 | 0.0101 | 0.0179 | 0.0081 | 0.896 | 0.910 | 0.912 |
| hist_gradient_boosting | raw | 0.0071 | 0.0016 | 0.0083 | 0.0024 | 0.853 | 0.914 | 0.914 |
| hist_gradient_boosting | platt | 0.0027 | 0.0018 | 0.0073 | 0.0024 | 0.862 | 0.909 | 0.909 |
| hist_gradient_boosting | isotonic | 0.0031 | 0.0017 | 0.0075 | 0.0026 | 0.931 | 0.973 | 0.973 |
| extra_trees | raw | 0.0170 | 0.0086 | 0.0097 | 0.0030 | 0.893 | 0.955 | 0.955 |
| extra_trees | platt | 0.0036 | 0.0020 | 0.0078 | 0.0025 | 0.892 | 0.955 | 0.955 |
| extra_trees | isotonic | 0.0053 | 0.0028 | 0.0085 | 0.0028 | 0.903 | 0.963 | 0.963 |

## Latency (cross-day A->B detectors, day-B segments)

| Detector | Fit (s) | Model size | Batch-1 median | Batch-4096 throughput |
|---|---:|---:|---:|---:|
| rules | n/a | n/a | 0.001 ms | 330,910 seg/s |
| isolation_forest_base6 | 12.5 | 2.24 MB | 90.058 ms | 11,830 seg/s |
| logistic_regression | 5.3 | 0.00 MB | 0.531 ms | 2,456,730 seg/s |
| hist_gradient_boosting | 17.2 | 0.57 MB | 5.272 ms | 41,774 seg/s |
| hist_gradient_boosting_deep | 33.0 | 1.22 MB | 5.723 ms | 19,795 seg/s |
| extra_trees | 31.4 | 37.12 MB | 317.104 ms | 5,677 seg/s |
| random_forest | 83.9 | 12.71 MB | 316.194 ms | 6,259 seg/s |
| mlp_classifier | 202.2 | 0.28 MB | 0.320 ms | 267,016 seg/s |
| ensemble_rank_strong | 22.3 | n/a | 508.927 ms | 3,412 seg/s |

Featurisation: 2,337 segments/s (427.8 us/segment). Machine: Linux-7.0.0-58-generic-x86_64-with-glibc2.39, 4 CPUs. Timings are machine-specific.

Full per-cell, McNemar, drift, reliability-bin and latency detail: `results/cross_day_results.json`. Figures: `figures/cross_day_recall.png`, `figures/calibration_curves.png`, `figures/latency_throughput.png`.
