# Advanced results (DMA AIS, held-out vessels)

Seed 42; sample `data/aisdk-2024-06-15-sample-mod25.csv` (sha256 `77acb78a4e2b4c60...`, data not committed); Python 3.12.3, numpy 2.5.5, scikit-learn 1.10.0. Split: 96 train / 98 held-out vessels (52,341 / 50,395 segments), stratified by ship type, disjoint vessels. ML baselines are calibrated to flag 1.000% of train segments; rules use fixed thresholds. **No real-world anomaly labels exist** -- flag rates are descriptive; recall/AUC refer only to injected faults.

## Baselines

| Detector | Train flag rate | Held-out flag rate | Jaccard vs rules (held-out) | Pooled injected recall [95% CI] | Severe-only recall |
|---|---:|---:|---:|---:|---:|
| rules | 0.331% | 0.252% | n/a | 0.642 [0.622, 0.663] | 1.000 |
| isolation_forest | 1.001% | 1.220% | 0.099 | 0.745 [0.725, 0.762] | 0.832 |
| lof | 1.001% | 1.611% | 0.002 | 0.262 [0.243, 0.279] | 0.266 |
| one_class_svm | 1.001% | 2.226% | 0.068 | 0.769 [0.751, 0.785] | 0.919 |
| robust_z | 0.995% | 1.508% | 0.006 | 0.336 [0.317, 0.354] | 0.536 |

- rules: transparent thresholds (RuleConfig defaults), not calibrated to a flag rate
- isolation_forest: 200 trees, contamination=0.01
- lof: novelty=True, k=20, RobustScaler, train subsampled to 20000 segments
- one_class_svm: RBF kernel, nu=0.01, gamma='scale', RobustScaler, train subsampled to 10000 segments
- robust_z: max |median/MAD z| over features

## Injected-anomaly benchmark (held-out vessels, paired sites)

| Fault:severity | n | rules recall | isolation_forest recall | lof recall | one_class_svm recall | robust_z recall |
|---|---:|---:|---:|---:|---:|---:|
| position_jump:2.2km | 150 | 1.000 | 1.000 | 0.980 | 1.000 | 0.993 |
| position_jump:5.6km | 150 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| position_jump:11km | 150 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| position_jump:22km | 150 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| sog_spike:+3kn | 150 | 0.013 | 0.987 | 0.000 | 1.000 | 0.013 |
| sog_spike:+6kn | 150 | 0.040 | 1.000 | 0.000 | 1.000 | 0.013 |
| sog_spike:+10kn | 150 | 0.993 | 1.000 | 0.000 | 1.000 | 0.013 |
| sog_spike:+15kn | 150 | 1.000 | 1.000 | 0.000 | 1.000 | 0.013 |
| course_flip:+30deg | 150 | 0.013 | 0.140 | 0.000 | 0.093 | 0.013 |
| course_flip:+60deg | 150 | 0.087 | 0.207 | 0.013 | 0.340 | 0.013 |
| course_flip:+120deg | 150 | 1.000 | 0.287 | 0.007 | 0.753 | 0.013 |
| course_flip:+180deg | 150 | 1.000 | 0.487 | 0.000 | 0.913 | 0.987 |
| dropout_gap:15min | 147 | 0.068 | 0.510 | 0.020 | 0.340 | 0.020 |
| dropout_gap:30min | 146 | 0.103 | 0.678 | 0.027 | 0.452 | 0.041 |
| dropout_gap:60min | 141 | 1.000 | 0.787 | 0.050 | 0.638 | 0.085 |
| dropout_gap:120min | 132 | 1.000 | 0.841 | 0.038 | 0.742 | 0.091 |

AUC of injected-segment scores vs clean held-out segments (score-based detectors):

| Fault:severity | isolation_forest | lof | one_class_svm | robust_z |
|---|---:|---:|---:|---:|
| position_jump:2.2km | 0.997 | 0.985 | 1.000 | 1.000 |
| position_jump:5.6km | 0.997 | 0.985 | 1.000 | 1.000 |
| position_jump:11km | 0.997 | 0.985 | 1.000 | 1.000 |
| position_jump:22km | 0.997 | 0.985 | 1.000 | 1.000 |
| sog_spike:+3kn | 0.995 | 0.889 | 0.996 | 0.805 |
| sog_spike:+6kn | 0.999 | 0.907 | 0.999 | 0.805 |
| sog_spike:+10kn | 1.000 | 0.972 | 1.000 | 0.809 |
| sog_spike:+15kn | 1.000 | 0.982 | 1.000 | 0.833 |
| course_flip:+30deg | 0.940 | 0.901 | 0.272 | 0.808 |
| course_flip:+60deg | 0.964 | 0.931 | 0.750 | 0.858 |
| course_flip:+120deg | 0.977 | 0.944 | 0.934 | 0.946 |
| course_flip:+180deg | 0.988 | 0.941 | 0.972 | 0.998 |
| dropout_gap:15min | 0.984 | 0.900 | 0.441 | 0.819 |
| dropout_gap:30min | 0.990 | 0.913 | 0.602 | 0.835 |
| dropout_gap:60min | 0.994 | 0.922 | 0.751 | 0.861 |
| dropout_gap:120min | 0.995 | 0.936 | 0.917 | 0.881 |

## Threshold sweep (score-quantile thresholds)

| Detector | Target train rate | Held-out flag rate | Pooled injected recall | Severe-only recall |
|---|---:|---:|---:|---:|
| isolation_forest | 0.100% | 0.062% | 0.240 | 0.392 |
| isolation_forest | 0.300% | 0.232% | 0.423 | 0.527 |
| isolation_forest | 1.000% | 1.220% | 0.745 | 0.832 |
| isolation_forest | 3.000% | 3.506% | 0.892 | 1.000 |
| isolation_forest | 5.000% | 5.268% | 0.948 | 1.000 |
| lof | 0.100% | 0.425% | 0.000 | 0.000 |
| lof | 0.300% | 0.687% | 0.000 | 0.000 |
| lof | 1.000% | 1.611% | 0.262 | 0.266 |
| lof | 3.000% | 5.493% | 0.649 | 0.813 |
| lof | 5.000% | 9.318% | 0.806 | 0.931 |
| one_class_svm | 0.100% | 0.135% | 0.507 | 0.612 |
| one_class_svm | 0.300% | 0.405% | 0.574 | 0.677 |
| one_class_svm | 1.000% | 2.226% | 0.769 | 0.919 |
| one_class_svm | 3.000% | 4.764% | 0.781 | 0.924 |
| one_class_svm | 5.000% | 8.094% | 0.788 | 0.926 |
| robust_z | 0.100% | 0.181% | 0.304 | 0.454 |
| robust_z | 0.300% | 0.405% | 0.317 | 0.502 |
| robust_z | 1.000% | 1.508% | 0.336 | 0.536 |
| robust_z | 3.000% | 4.796% | 0.389 | 0.586 |
| robust_z | 5.000% | 6.316% | 0.457 | 0.596 |

## Feature-set ablation (IsolationForest)

| Feature set | Features | Held-out flag rate | Pooled injected recall | Recall by kind (position/sog/course/gap) |
|---|---|---:|---:|---|
| full_6 | log_dt_s, implied_kn, sog_kn, abs_sog_delta, cog_change_deg, mismatch_kn | 1.220% | 0.745 | 1.000/0.997/0.280/0.700 |
| no_course | log_dt_s, implied_kn, sog_kn, abs_sog_delta, mismatch_kn | 1.064% | 0.707 | 1.000/1.000/0.060/0.770 |
| no_dt | implied_kn, sog_kn, abs_sog_delta, cog_change_deg, mismatch_kn | 1.393% | 0.657 | 1.000/0.977/0.268/0.366 |
| kinematics_only | log_dt_s, implied_kn, mismatch_kn | 0.802% | 0.711 | 1.000/0.838/0.027/0.995 |
| speed_only | sog_kn, abs_sog_delta | 1.385% | 0.371 | 0.113/0.998/0.113/0.251 |
| implied_mismatch_only | implied_kn, mismatch_kn | 0.778% | 0.557 | 1.000/0.898/0.053/0.258 |

## Rule-threshold sensitivity (one at a time)

| Variant | Held-out flag rate | Flagged | Pooled injected recall | Severe-only recall |
|---|---:|---:|---:|---:|
| defaults | 0.252% | 127 | 0.642 | 1.000 |
| gap_30min | 0.302% | 152 | 0.698 | 1.000 |
| gap_60min | 0.204% | 103 | 0.641 | 1.000 |
| gap_90min | 0.167% | 84 | 0.582 | 1.000 |
| mismatch_8kn | 0.284% | 143 | 0.642 | 1.000 |
| mismatch_16kn | 0.244% | 123 | 0.642 | 1.000 |
| heading_50deg | 0.341% | 172 | 0.701 | 1.000 |
| heading_90deg | 0.198% | 100 | 0.637 | 1.000 |
| speed_jump_5kn | 0.284% | 143 | 0.704 | 1.000 |
| speed_jump_11kn | 0.246% | 124 | 0.583 | 1.000 |

## Error analysis (held-out flags; heuristic categories, not verified false positives)

- **rules**: 127 flagged; categories: sharp_turn_underway 48, long_gap_stationary 40, long_gap_underway 23, kinematic_inconsistency 9, high_speed_transit 4, speed_change_underway 3. Ship types: Pleasure 45, Undefined 15, Sailing 13, Passenger 13, Cargo 12.
- **isolation_forest**: 615 flagged; categories: other 228, low_speed_manoeuvre_or_jitter 156, high_speed_transit 117, sharp_turn_underway 80, long_gap_underway 18, kinematic_inconsistency 9, long_gap_stationary 5, speed_change_underway 2. Ship types: Passenger 131, HSC 124, Sailing 115, Pleasure 68, SAR 44.
- **lof**: 812 flagged; categories: low_speed_manoeuvre_or_jitter 809, kinematic_inconsistency 2, high_speed_transit 1. Ship types: Sailing 289, Pleasure 199, Other 162, Fishing 85, Undefined 21.
- **one_class_svm**: 1122 flagged; categories: high_speed_transit 445, low_speed_manoeuvre_or_jitter 282, other 282, sharp_turn_underway 65, long_gap_underway 20, long_gap_stationary 16, kinematic_inconsistency 9, speed_change_underway 3. Ship types: HSC 452, Sailing 172, Passenger 145, Pleasure 96, SAR 62.
- **robust_z**: 760 flagged; categories: low_speed_manoeuvre_or_jitter 563, high_speed_transit 186, sharp_turn_underway 6, kinematic_inconsistency 2, long_gap_stationary 2, long_gap_underway 1. Ship types: Fishing 251, HSC 204, Other 100, Pleasure 45, SAR 33.

Missed injections by cell (top cells per detector):
- rules: sog_spike:+3kn 148, course_flip:+30deg 148, sog_spike:+6kn 144, course_flip:+60deg 137, dropout_gap:15min 137, dropout_gap:30min 131
- isolation_forest: course_flip:+30deg 129, course_flip:+60deg 119, course_flip:+120deg 107, course_flip:+180deg 77, dropout_gap:15min 72, dropout_gap:30min 47
- lof: sog_spike:+3kn 150, sog_spike:+6kn 150, sog_spike:+10kn 150, sog_spike:+15kn 150, course_flip:+30deg 150, course_flip:+180deg 150
- one_class_svm: course_flip:+30deg 136, course_flip:+60deg 99, dropout_gap:15min 97, dropout_gap:30min 80, dropout_gap:60min 51, course_flip:+120deg 37
- robust_z: sog_spike:+3kn 148, sog_spike:+6kn 148, sog_spike:+10kn 148, sog_spike:+15kn 148, course_flip:+30deg 148, course_flip:+60deg 148

## Vessel behaviour clustering (KMeans, one day)

Silhouette sweep: k=2 silhouette 0.502, k=3 silhouette 0.487, k=4 silhouette 0.522, k=5 silhouette 0.520, k=6 silhouette 0.507. Chosen k=4; seed-stability ARI vs 4 other seeds: [1.0, 1.0, 1.0, 1.0].

| Cluster | Vessels | Median frac. stationary | Median underway SOG (kn) | Median dwell (h) | Top ship types |
|---|---:|---:|---:|---:|---|
| 0 | 97 | 1.000 | 0.0 | 23.94 | Pleasure 35, Sailing 25, Fishing 20, Other 5 |
| 1 | 19 | 0.000 | 12.5 | 0.00 | Cargo 10, Tanker 4, Passenger 2, HSC 1 |
| 2 | 49 | 0.253 | 6.9 | 2.74 | Sailing 14, Passenger 8, Cargo 6, Pleasure 5 |
| 3 | 29 | 1.000 | 0.0 | 2.15 | Sailing 9, Pleasure 9, Undefined 3, Cargo 3 |

## Bootstrap confidence intervals (held-out flag rates)

Vessel-cluster bootstrap, 1000 resamples of held-out vessels.

| Quantity | Estimate | 95% CI |
|---|---:|---|
| rules | 0.252% | [0.151%, 0.377%] |
| isolation_forest | 1.220% | [0.672%, 1.874%] |
| lof | 1.611% | [1.051%, 2.347%] |
| one_class_svm | 2.226% | [0.973%, 4.375%] |
| robust_z | 1.508% | [0.646%, 2.488%] |
| isolation_forest_minus_rules | 0.968% | [0.466%, 1.579%] |
| lof_minus_rules | 1.359% | [0.767%, 2.108%] |
| one_class_svm_minus_rules | 1.974% | [0.778%, 4.089%] |
| robust_z_minus_rules | 1.256% | [0.406%, 2.233%] |

## Limits

- One day, Danish waters, ~4% vessel subsample (194 vessels).
- No anomaly ground truth: real-segment flag rates are not precision/recall; error-analysis categories are heuristic.
- Injected faults are stylised single-ping/gap faults; recall on them does not estimate real-world detection performance.
- LOF/One-Class SVM are trained on subsampled train segments (see per-detector notes); thresholds are calibrated to a matched 1% train flag rate.
- Clustering describes one day of behaviour; labels are not validated vessel classes.
