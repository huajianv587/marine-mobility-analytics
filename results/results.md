# Evaluation Results (actual run)

> **Honest limits.** All inputs are **synthetic AIS-like tracks** generated
> by this repository — no real AIS/vessel data, no GIS or marine-science
> authority claimed, and detectors are **transparent hand-written rules**
> (not trained ML). High scores on separable synthetic scenes reflect rule
> consistency, not real-world performance. Not for navigation or enforcement.

## 1. Standard synthetic scene (`seed=42`, 12 vessels/scenario)

Vessels: 96, pings: 1097, runtime: 43.63 ms (25141.0 pings/s)

### Clean

| Detector | TP | FP | FN | TN | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|---|---|---|
| incursion | 36 | 0 | 0 | 60 | 1.0 | 1.0 | 1.0 | 0.0 |
| loitering | 12 | 0 | 0 | 84 | 1.0 | 1.0 | 1.0 | 0.0 |
| speed_anomaly | 12 | 0 | 0 | 84 | 1.0 | 1.0 | 1.0 | 0.0 |
| heading_anomaly | 12 | 0 | 0 | 84 | 1.0 | 1.0 | 1.0 | 0.0 |
| gap_anomaly | 12 | 0 | 0 | 84 | 1.0 | 1.0 | 1.0 | 0.0 |
| **macro avg** | - | - | - | - | **1.0** | **1.0** | **1.0** | - |

Biosecurity risk score distribution (0-100, excluding `kinematic_anomaly`):

| Scenario | Mean risk | Std | Min | Max |
|---|---|---|---|---|
| dark_gap | 30.07 | 0.45 | 29.42 | 30.7 |
| heading_anomaly | 10.98 | 0.48 | 10.34 | 11.72 |
| high_risk_port | 52.69 | 3.74 | 46.16 | 57.09 |
| incursion | 26.05 | 0.49 | 25.44 | 26.8 |
| loitering | 35.11 | 0.46 | 34.45 | 35.74 |
| low_risk_port | 8.63 | 0.27 | 8.24 | 9.01 |
| normal_transit | 8.01 | 0.42 | 7.31 | 8.76 |
| speed_anomaly | 11.99 | 0.4 | 11.31 | 12.73 |

- Risk AUC (`high_risk_port` vs `low_risk_port`): **1.0**
- Risk AUC (risky vs benign scenarios): **1.0**

### Degraded (0.5 km isotropic noise, 50% deterministic dropout)

Pings after dropout: 565, runtime: 30.89 ms (18289.0 pings/s)

| Detector | TP | FP | FN | TN | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|---|---|---|
| incursion | 36 | 0 | 0 | 60 | 1.0 | 1.0 | 1.0 | 0.0 |
| loitering | 12 | 0 | 0 | 84 | 1.0 | 1.0 | 1.0 | 0.0 |
| speed_anomaly | 12 | 0 | 0 | 84 | 1.0 | 1.0 | 1.0 | 0.0 |
| heading_anomaly | 12 | 0 | 0 | 84 | 1.0 | 1.0 | 1.0 | 0.0 |
| gap_anomaly | 12 | 0 | 0 | 84 | 1.0 | 1.0 | 1.0 | 0.0 |
| **macro avg** | - | - | - | - | **1.0** | **1.0** | **1.0** | - |

## 2. Held-out synthetic stress-test (`seed=2026`, 10 vessels/case)

Distinct seed, geometries, edge cases, and hard negatives (`near_miss_boundary`,
`corner_cut_sparse`, `brief_slow_stop`, `borderline_loiter`, `spoofed_sog_loiter`,
`gradual_acceleration`, `abrupt_speed_spike`, `gradual_course_turn`,
`sharp_evasive_turn`, `dark_crossing_gap`, `benign_sparse_open`, `teleport_glitch`).

Vessels: 120, pings: 840, runtime: 32.72 ms (25671.0 pings/s)

### Held-out clean

| Detector | TP | FP | FN | TN | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|---|---|---|
| incursion | 50 | 0 | 0 | 70 | 1.0 | 1.0 | 1.0 | 0.0 |
| loitering | 20 | 0 | 0 | 100 | 1.0 | 1.0 | 1.0 | 0.0 |
| speed_anomaly | 10 | 0 | 0 | 110 | 1.0 | 1.0 | 1.0 | 0.0 |
| heading_anomaly | 10 | 0 | 0 | 110 | 1.0 | 1.0 | 1.0 | 0.0 |
| gap_anomaly | 10 | 0 | 0 | 110 | 1.0 | 1.0 | 1.0 | 0.0 |
| kinematic_anomaly | 20 | 0 | 0 | 100 | 1.0 | 1.0 | 1.0 | 0.0 |
| **macro avg** | - | - | - | - | **1.0** | **1.0** | **1.0** | - |

| Scenario | Mean risk | Std | Min | Max |
|---|---|---|---|---|
| abrupt_speed_spike | 11.9 | 0.0 | 11.9 | 11.9 |
| benign_sparse_open | 7.9 | 0.0 | 7.9 | 7.9 |
| borderline_loiter | 35.28 | 0.36 | 34.65 | 35.69 |
| brief_slow_stop | 26.15 | 0.37 | 25.3 | 26.48 |
| corner_cut_sparse | 25.9 | 0.0 | 25.9 | 25.9 |
| dark_crossing_gap | 29.9 | 0.0 | 29.9 | 29.9 |
| gradual_acceleration | 7.9 | 0.0 | 7.9 | 7.9 |
| gradual_course_turn | 7.9 | 0.0 | 7.9 | 7.9 |
| near_miss_boundary | 7.88 | 0.34 | 7.45 | 8.49 |
| sharp_evasive_turn | 10.9 | 0.0 | 10.9 | 10.9 |
| spoofed_sog_loiter | 34.9 | 0.0 | 34.9 | 34.9 |
| teleport_glitch | 7.9 | 0.0 | 7.9 | 7.9 |

- Risk AUC (risky vs benign held-out cases): **1.0**

### Held-out degraded (0.5 km isotropic noise, 50% random dropout, shuffled order)

Pings after dropout: 444, runtime: 16.55 ms (26831.0 pings/s)

| Detector | TP | FP | FN | TN | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|---|---|---|
| incursion | 47 | 2 | 3 | 68 | 0.959 | 0.94 | 0.949 | 0.029 |
| loitering | 11 | 1 | 9 | 99 | 0.917 | 0.55 | 0.688 | 0.01 |
| speed_anomaly | 6 | 0 | 4 | 110 | 1.0 | 0.6 | 0.75 | 0.0 |
| heading_anomaly | 2 | 0 | 8 | 110 | 1.0 | 0.2 | 0.333 | 0.0 |
| gap_anomaly | 9 | 24 | 1 | 86 | 0.273 | 0.9 | 0.419 | 0.218 |
| kinematic_anomaly | 14 | 0 | 6 | 100 | 1.0 | 0.7 | 0.824 | 0.0 |
| **macro avg** | - | - | - | - | **0.858** | **0.648** | **0.66** | - |

## 3. Geofence ablation: ping-only vs segment-crossing (incursion)

| Setting | Mode | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| held-out clean | ping-only | 30 | 0 | 20 | 70 | 1.0 | 0.6 | 0.75 |
| held-out clean | segment-crossing | 50 | 0 | 0 | 70 | 1.0 | 1.0 | 1.0 |
| held-out degraded | ping-only | 30 | 1 | 20 | 69 | 0.968 | 0.6 | 0.741 |
| held-out degraded | segment-crossing | 47 | 2 | 3 | 68 | 0.959 | 0.94 | 0.949 |

## 4. Geofence buffer sensitivity (held-out clean, incursion)

| Buffer (km) | TP | FP | FN | TN | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 50 | 0 | 0 | 70 | 1.0 | 1.0 | 1.0 | 0.0 |
| 0.25 | 50 | 5 | 0 | 65 | 0.909 | 1.0 | 0.952 | 0.071 |
| 0.5 | 50 | 10 | 0 | 60 | 0.833 | 1.0 | 0.909 | 0.143 |
| 1.0 | 50 | 10 | 0 | 60 | 0.833 | 1.0 | 0.909 | 0.143 |

## Interpretation

- **Segment-crossing geofencing** recovers sparse corner cuts and dark crossings
  that ping-only geofencing misses completely (+0.40 recall on held-out clean,
  +0.34 recall on held-out degraded).
- **Buffer sensitivity**: increasing the geofence buffer above 0.0 km immediately
  triggers false positives on `near_miss_boundary` transits (~0.25 km outside the
  reserve), dropping precision from 1.0 to 0.909 at 0.25 km and 0.833 at >= 0.5 km.
- **Held-out degraded failure modes** (0.5 km isotropic noise, 50% random dropout,
  shuffled order):
  - `incursion`: 2 FPs on `near_miss_boundary` where noise pushed pings/chords
    across the reserve edge; 3 FNs where dropout removed all pings on one side.
  - `loitering`: recall drops to 0.55 when surviving pings span < 40 min; 1 FP on
    `brief_slow_stop` where implied speed over 40 min dipped below 1.5 kn.
  - `heading_anomaly`: recall drops to 0.20 because random dropout removes sharp
    turn pings or doubles `dt`, lowering turn rate below `4.0 deg/min`.
  - `gap_anomaly`: precision drops to 0.273 (24 FPs) because random dropout turns
    normal/sparse intervals into >= 45 min gaps indistinguishable from blackouts.
  - `speed_anomaly` / `kinematic_anomaly`: precision remains 1.0, while recall
    falls (0.60 / 0.70) when spike/teleport pings are dropped.
  - Out-of-order pings are handled deterministically via non-mutating time sorting.
- Note on standard `degraded` (`loitering` recall 1.0): `loiter_at=1` emits 9 slow
  pings spanning 80 min, so deterministic every-other-ping dropout still leaves a
  >= 60 min span. That contrasts with the harder `heldout_degraded` set where
  borderline 50 min loiters and random dropout expose the threshold fragility.
