# Sequence models + third-day generalisation results (v1.2.0)

> No real-world anomaly ground truth exists. Clean flag rates are
> descriptive review workload; recall/AUC/tests/calibration refer
> only to faults injected into real tracks (calibration at a
> stated artificial prevalence). Supervised detectors are trained
> on injected faults from source-day train vessels only; cross-day
> test vessels exclude source-train MMSIs.

Seed 42; days: a_summer_2024-06-15, b_winter_2024-12-15, c_autumn_2024-09-15.

## Protocol: within_day_a

Train vessels 96, test vessels 98, test segments 50,395, injections 2,366.

| Detector | Clean flag rate | Pooled recall [95% CI] | Severe recall | AUC |
|---|---:|---:|---:|---:|
| rules | 0.252% | 0.642 [0.622, 0.663] | 1.000 | 0.820 |
| isolation_forest_base6 | 1.220% | 0.745 [0.725, 0.762] | 0.832 | 0.988 |
| hist_gradient_boosting | 1.550% | 0.997 [0.995, 0.999] | 1.000 | 0.999 |
| sequence_hgb | 1.675% | 0.996 [0.993, 0.998] | 1.000 | 0.999 |
| sequence_mlp | 1.550% | 0.955 [0.946, 0.963] | 0.985 | 0.994 |
| next_step_residual | 1.953% | 0.627 [0.607, 0.646] | 0.675 | 0.971 |
| next_step_residual_ridge | 1.125% | 0.603 [0.581, 0.623] | 0.648 | 0.970 |
| markov_transition | 1.639% | 0.564 [0.544, 0.584] | 0.632 | 0.768 |
| constant_velocity | 1.101% | 0.346 [0.326, 0.365] | 0.383 | 0.910 |
| ensemble_rank_sequence | 1.834% | 0.944 [0.934, 0.954] | 0.995 | 0.996 |

## Protocol: cross_day_a_to_b

Train vessels 96, test vessels 67, test segments 44,215, injections 2,367.

| Detector | Clean flag rate | Pooled recall [95% CI] | Severe recall | AUC |
|---|---:|---:|---:|---:|
| rules | 0.111% | 0.626 [0.607, 0.647] | 1.000 | 0.813 |
| isolation_forest_base6 | 0.391% | 0.692 [0.674, 0.711] | 0.801 | 0.992 |
| hist_gradient_boosting | 0.816% | 1.000 [1.000, 1.000] | 1.000 | 1.000 |
| sequence_hgb | 0.789% | 1.000 [1.000, 1.000] | 1.000 | 1.000 |
| sequence_mlp | 0.679% | 0.998 [0.997, 1.000] | 1.000 | 1.000 |
| next_step_residual | 0.369% | 0.554 [0.534, 0.574] | 0.592 | 0.980 |
| next_step_residual_ridge | 0.466% | 0.547 [0.527, 0.568] | 0.574 | 0.975 |
| markov_transition | 1.070% | 0.618 [0.598, 0.638] | 0.688 | 0.731 |
| constant_velocity | 0.443% | 0.305 [0.286, 0.323] | 0.341 | 0.893 |
| ensemble_rank_sequence | 0.622% | 0.940 [0.930, 0.950] | 1.000 | 0.999 |

## Protocol: cross_day_a_to_c

Train vessels 96, test vessels 151, test segments 63,648, injections 2,358.

| Detector | Clean flag rate | Pooled recall [95% CI] | Severe recall | AUC |
|---|---:|---:|---:|---:|
| rules | 0.481% | 0.632 [0.613, 0.652] | 1.000 | 0.814 |
| isolation_forest_base6 | 2.091% | 0.692 [0.673, 0.710] | 0.791 | 0.979 |
| hist_gradient_boosting | 2.022% | 0.998 [0.996, 1.000] | 1.000 | 0.999 |
| sequence_hgb | 2.165% | 0.997 [0.994, 0.999] | 1.000 | 0.999 |
| sequence_mlp | 1.815% | 0.966 [0.959, 0.973] | 0.983 | 0.989 |
| next_step_residual | 2.420% | 0.586 [0.567, 0.605] | 0.636 | 0.965 |
| next_step_residual_ridge | 1.819% | 0.567 [0.547, 0.587] | 0.610 | 0.958 |
| markov_transition | 1.546% | 0.542 [0.522, 0.561] | 0.611 | 0.753 |
| constant_velocity | 1.625% | 0.337 [0.318, 0.355] | 0.373 | 0.844 |
| ensemble_rank_sequence | 2.066% | 0.928 [0.918, 0.939] | 0.993 | 0.993 |

## Protocol: cross_day_b_to_a

Train vessels 48, test vessels 162, test segments 77,862, injections 2,359.

| Detector | Clean flag rate | Pooled recall [95% CI] | Severe recall | AUC |
|---|---:|---:|---:|---:|
| rules | 0.331% | 0.630 [0.611, 0.650] | 1.000 | 0.813 |
| isolation_forest_base6 | 2.102% | 0.747 [0.730, 0.763] | 0.842 | 0.981 |
| hist_gradient_boosting | 2.531% | 0.999 [0.998, 1.000] | 1.000 | 1.000 |
| sequence_hgb | 2.510% | 0.999 [0.997, 1.000] | 1.000 | 1.000 |
| sequence_mlp | 1.413% | 0.986 [0.981, 0.990] | 1.000 | 0.998 |
| next_step_residual | 4.929% | 0.735 [0.718, 0.752] | 0.813 | 0.960 |
| next_step_residual_ridge | 2.244% | 0.673 [0.654, 0.691] | 0.765 | 0.965 |
| markov_transition | 1.917% | 0.557 [0.537, 0.576] | 0.588 | 0.764 |
| constant_velocity | 1.778% | 0.343 [0.324, 0.361] | 0.381 | 0.891 |
| ensemble_rank_sequence | 3.460% | 0.960 [0.952, 0.967] | 1.000 | 0.995 |

## Protocol: within_day_b

Train vessels 48, test vessels 52, test segments 33,670, injections 2,376.

| Detector | Clean flag rate | Pooled recall [95% CI] | Severe recall | AUC |
|---|---:|---:|---:|---:|
| rules | 0.143% | 0.628 [0.608, 0.647] | 1.000 | 0.813 |
| isolation_forest_base6 | 0.478% | 0.804 [0.787, 0.819] | 0.903 | 0.994 |
| hist_gradient_boosting | 0.582% | 0.999 [0.998, 1.000] | 1.000 | 1.000 |
| sequence_hgb | 0.695% | 0.999 [0.998, 1.000] | 1.000 | 1.000 |
| sequence_mlp | 0.719% | 0.994 [0.991, 0.997] | 0.998 | 0.999 |
| next_step_residual | 2.884% | 0.754 [0.736, 0.770] | 0.823 | 0.976 |
| next_step_residual_ridge | 0.659% | 0.664 [0.644, 0.683] | 0.754 | 0.978 |
| markov_transition | 1.589% | 0.572 [0.553, 0.591] | 0.618 | 0.698 |
| constant_velocity | 0.722% | 0.335 [0.317, 0.354] | 0.363 | 0.928 |
| ensemble_rank_sequence | 1.001% | 0.971 [0.963, 0.977] | 1.000 | 0.999 |

## Protocol: cross_day_b_to_c

Train vessels 48, test vessels 169, test segments 69,461, injections 2,365.

| Detector | Clean flag rate | Pooled recall [95% CI] | Severe recall | AUC |
|---|---:|---:|---:|---:|
| rules | 0.478% | 0.633 [0.613, 0.653] | 0.998 | 0.814 |
| isolation_forest_base6 | 3.481% | 0.745 [0.728, 0.763] | 0.819 | 0.973 |
| hist_gradient_boosting | 3.092% | 0.996 [0.993, 0.998] | 1.000 | 0.999 |
| sequence_hgb | 3.373% | 0.997 [0.995, 0.999] | 1.000 | 0.999 |
| sequence_mlp | 2.172% | 0.981 [0.975, 0.986] | 0.995 | 0.994 |
| next_step_residual | 5.738% | 0.709 [0.689, 0.727] | 0.787 | 0.953 |
| next_step_residual_ridge | 3.609% | 0.691 [0.672, 0.709] | 0.780 | 0.960 |
| markov_transition | 1.713% | 0.554 [0.533, 0.573] | 0.587 | 0.779 |
| constant_velocity | 2.648% | 0.377 [0.357, 0.396] | 0.415 | 0.864 |
| ensemble_rank_sequence | 4.187% | 0.947 [0.938, 0.956] | 0.997 | 0.992 |

## Protocol: cross_day_c_to_a

Train vessels 101, test vessels 146, test segments 71,519, injections 2,377.

| Detector | Clean flag rate | Pooled recall [95% CI] | Severe recall | AUC |
|---|---:|---:|---:|---:|
| rules | 0.333% | 0.630 [0.610, 0.650] | 0.997 | 0.813 |
| isolation_forest_base6 | 0.478% | 0.608 [0.588, 0.627] | 0.705 | 0.988 |
| hist_gradient_boosting | 1.019% | 0.997 [0.995, 0.999] | 1.000 | 1.000 |
| sequence_hgb | 0.947% | 0.996 [0.993, 0.998] | 0.997 | 1.000 |
| sequence_mlp | 0.797% | 0.986 [0.981, 0.991] | 0.995 | 0.998 |
| next_step_residual | 0.765% | 0.560 [0.541, 0.580] | 0.587 | 0.972 |
| next_step_residual_ridge | 0.751% | 0.556 [0.537, 0.575] | 0.573 | 0.970 |
| markov_transition | 1.351% | 0.438 [0.416, 0.459] | 0.585 | 0.760 |
| constant_velocity | 0.737% | 0.307 [0.288, 0.325] | 0.331 | 0.866 |
| ensemble_rank_sequence | 1.096% | 0.946 [0.937, 0.955] | 1.000 | 0.998 |

## Protocol: cross_day_c_to_b

Train vessels 101, test vessels 64, test segments 43,600, injections 2,367.

| Detector | Clean flag rate | Pooled recall [95% CI] | Severe recall | AUC |
|---|---:|---:|---:|---:|
| rules | 0.115% | 0.625 [0.605, 0.646] | 1.000 | 0.812 |
| isolation_forest_base6 | 0.188% | 0.650 [0.631, 0.671] | 0.777 | 0.993 |
| hist_gradient_boosting | 0.420% | 0.997 [0.995, 0.999] | 1.000 | 1.000 |
| sequence_hgb | 0.500% | 0.998 [0.997, 1.000] | 1.000 | 1.000 |
| sequence_mlp | 0.436% | 0.981 [0.977, 0.986] | 0.997 | 0.998 |
| next_step_residual | 0.243% | 0.542 [0.522, 0.562] | 0.581 | 0.976 |
| next_step_residual_ridge | 0.358% | 0.541 [0.520, 0.561] | 0.576 | 0.962 |
| markov_transition | 0.968% | 0.377 [0.357, 0.395] | 0.500 | 0.726 |
| constant_velocity | 0.344% | 0.293 [0.275, 0.310] | 0.326 | 0.907 |
| ensemble_rank_sequence | 0.411% | 0.947 [0.938, 0.956] | 0.998 | 0.999 |

## Protocol: within_day_c

Train vessels 101, test vessels 102, test segments 46,069, injections 2,362.

| Detector | Clean flag rate | Pooled recall [95% CI] | Severe recall | AUC |
|---|---:|---:|---:|---:|
| rules | 0.545% | 0.634 [0.614, 0.653] | 1.000 | 0.814 |
| isolation_forest_base6 | 1.146% | 0.619 [0.598, 0.638] | 0.702 | 0.982 |
| hist_gradient_boosting | 0.944% | 0.999 [0.998, 1.000] | 1.000 | 1.000 |
| sequence_hgb | 1.081% | 0.998 [0.996, 1.000] | 1.000 | 1.000 |
| sequence_mlp | 0.999% | 0.977 [0.971, 0.983] | 0.995 | 0.995 |
| next_step_residual | 1.400% | 0.588 [0.568, 0.608] | 0.621 | 0.967 |
| next_step_residual_ridge | 1.528% | 0.585 [0.565, 0.605] | 0.616 | 0.963 |
| markov_transition | 1.402% | 0.413 [0.393, 0.431] | 0.547 | 0.762 |
| constant_velocity | 1.268% | 0.338 [0.318, 0.357] | 0.357 | 0.872 |
| ensemble_rank_sequence | 1.029% | 0.939 [0.929, 0.948] | 0.997 | 0.997 |

## Ablations (within day A, sequence HGB)

| Window | Dim | Clean flag rate | Pooled recall | AUC |
|---:|---:|---:|---:|---:|
| 0 | 23 | 1.550% | 0.997 | 0.999 |
| 1 | 114 | 1.226% | 1.000 | 1.000 |
| 3 | 140 | 1.228% | 0.997 | 1.000 |
| 5 | 166 | 1.462% | 0.997 | 1.000 |
| 8 | 205 | 1.675% | 0.996 | 0.999 |
| 12 | 257 | 1.689% | 0.995 | 0.999 |

| Feature groups | Dim | Clean flag rate | Pooled recall | AUC |
|---|---:|---:|---:|---:|
| current_only | 23 | 1.550% | 0.997 | 0.999 |
| current+lags | 127 | 1.685% | 0.997 | 0.999 |
| current+summary | 101 | 1.665% | 0.996 | 0.999 |
| lags+summary_no_current | 182 | 1.796% | 0.995 | 0.999 |
| all_groups | 205 | 1.675% | 0.996 | 0.999 |

| Markov alpha | Clean flag rate | Pooled recall |
|---:|---:|---:|
| 0.1 | 1.657% | 0.571 |
| 0.5 | 1.639% | 0.564 |
| 2.0 | 1.574% | 0.530 |
| 10.0 | 1.375% | 0.505 |

## Calibration and conformal coverage (sequence classifiers)

Artificial injected prevalence 25%; fit vessels 65, calibration vessels 31 (vessel-disjoint).

| Detector | Variant | ECE A | ECE C | Brier A | Brier C | Conformal cov. A (90%) | Conformal cov. C (90%) | Mean set size C |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| sequence_hgb | raw | 0.0079 | 0.0053 | 0.0088 | 0.0069 | 0.843 | 0.843 | 0.843 |
| sequence_hgb | platt | 0.0024 | 0.0063 | 0.0070 | 0.0070 | 0.851 | 0.820 | 0.820 |
| sequence_hgb | isotonic | 0.0026 | 0.0073 | 0.0071 | 0.0074 | 0.875 | 0.880 | 0.880 |
| sequence_mlp | raw | 0.0103 | 0.0127 | 0.0167 | 0.0168 | 0.876 | 0.857 | 0.864 |
| sequence_mlp | platt | 0.0041 | 0.0114 | 0.0160 | 0.0166 | 0.876 | 0.858 | 0.864 |
| sequence_mlp | isotonic | 0.0055 | 0.0113 | 0.0163 | 0.0168 | 0.913 | 0.907 | 0.916 |

## Latency (day-A bundle, day-A held-out segments)

| Detector | Model size | Batch-1 median | Batch-4096 throughput |
|---|---:|---:|---:|
| isolation_forest_base6 | 2.24 MB | 81.033 ms | 16,312 seg/s |
| hist_gradient_boosting | 0.57 MB | 5.155 ms | 44,507 seg/s |
| sequence_hgb | 0.72 MB | 4.689 ms | 40,969 seg/s |
| sequence_mlp | 0.38 MB | 0.474 ms | 315,421 seg/s |
| next_step_residual | 2.83 MB | 81.353 ms | 6,855 seg/s |
| next_step_residual_ridge | 0.01 MB | 1.150 ms | 54,415 seg/s |
| ensemble_rank_sequence | n/a | 155.010 ms | 3,711 seg/s |
Featurisation (extended_23): 3,886 segments/s (257.3 us/segment).
Featurisation (sequence): 3,200 segments/s (312.5 us/segment).

Full per-cell, McNemar, error-analysis, drift, reliability-bin and latency detail: `results/v12_results.json`. Figures: `figures/map_traffic_density.png`, `figures/map_flagged_segments.png`, `figures/sequence_protocols.png`, `figures/sequence_ablation.png`, `figures/sequence_recall_by_severity.png`, `figures/calibration_sequence.png`.
