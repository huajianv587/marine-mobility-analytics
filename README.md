# Marine Mobility Analytics (Prototype)

> **Honest limits first.** Synthetic AIS-like data only — **no real AIS or vessel
> data**, **no GIS or marine-science expertise claimed**, and all detectors are
> **transparent hand-written rules (not trained ML)**. Perfect scores on clean
> synthetic scenes reflect how separable the generated scenarios are and prove
> pipeline consistency, **not** real-world detection accuracy. Do **not** use
> this prototype for navigation, safety-of-life, or enforcement.

A pure-Python (standard library only) research prototype for maritime trajectory
analytics on fictional coastal zones: geofence incursion (with segment-crossing
detection), loitering, speed/heading/gap/kinematic anomaly rules, and an
additive biosecurity risk score.

## Architecture & Rules

All thresholds live in a single frozen dataclass (`DetectorConfig`) and every
detector accepts time-unordered pings via non-mutating sorting (`sort_pings`).
Geometry uses spherical point helpers (`haversine_km`, `bearing_deg`,
`destination`) and a local equirectangular tangent-plane projection adequate at
the few-km scale of these fictional zones (not an authoritative GIS library).

| Detector | Rule summary (`DetectorConfig` defaults) |
|---|---|
| `incursion` | Contiguous stay inside a protected zone (with polygon hole support, deterministic boundary checks, and optional buffer `geofence_buffer_km=0.0`), plus **segment-crossing** checks (`use_segment_crossing=True`) to catch sparse corner cuts and blackouts across the zone. |
| `loitering` | Inside a protected zone for `>= 40 min`, breaking on gaps `> 45 min`, with spatial compactness `radius <= 2.0 km` (rejects slow steady transits) and optional implied-speed pass (`use_implied_speed=True`) to catch stationary drift with inflated/spoofed SOG. |
| `speed_anomaly` | Underway (`>= 3.0 kn` on both pings), `|delta SOG| >= 8.0 kn`, and acceleration rate `>= 0.5 kn/min` (avoids flagging stopping or gradual ramps). |
| `heading_anomaly` | Underway (`>= 3.0 kn`), `turn >= 70 deg`, and turn rate `>= 4.0 deg/min` (avoids flagging slow drift or smooth curved arcs). |
| `gap_anomaly` | Reporting interval `dt >= 45 min`, tagging `crosses_protected` when the connecting chord intersects a protected zone. |
| `kinematic_anomaly` | Data-integrity / spoofing signal: implied speed `> 35 kn` or `|implied - reported_mean| >= 12 kn` (`dt >= 1.0 min`). **Excluded** from biosecurity risk so GPS glitches do not inflate environmental risk. |

### Biosecurity Risk Score (0–100, additive)

| Component | Max points | Rule |
|---|---|---|
| `previous_port` | 35 | `35 * fictional_port_risk` |
| `hull_age` | 22 | `22 * clamp(days_since_hull_clean, 0, 730) / 730` |
| `incursion` | 18 | Detected protected-area incursion |
| `loitering` | 9 | Detected protected-area loitering |
| `speed_anomaly` | 4 | Detected speed anomaly |
| `heading_anomaly` | 3 | Detected heading anomaly |
| `gap_anomaly` | 4 | Detected AIS-like reporting gap |
| `port_visit_in_track` | 5 | `5 * max_port_risk_visited` |
| **Total** | **100** | Fully explained per-component breakdown |

## Evaluation Summary (actual run)

Full tables, risk distributions, and JSON artifacts are in
[results/results.md](results/results.md) and
[results/results.json](results/results.json).

- **Standard synthetic scene** (`seed=42`, 8 scenarios, 96 vessels, 1,097 pings):
  - Clean: macro P/R/F1 = **1.000 / 1.000 / 1.000**, port risk AUC = **1.000**, risky-vs-benign AUC = **1.000** (~24k pings/s).
  - Degraded (0.5 km isotropic noise, 50% deterministic dropout, 565 pings): macro P/R/F1 = **1.000 / 1.000 / 1.000**.
- **Held-out synthetic stress-test** (`seed=2026`, 12 edge-case & hard-negative cases, 120 vessels, 840 pings):
  - Clean: macro P/R/F1 = **1.000 / 1.000 / 1.000**, risky-vs-benign AUC = **1.000** (~25k pings/s).
  - Degraded (0.5 km isotropic noise, 50% random dropout, shuffled order, 444 pings): macro P/R/F1 = **0.858 / 0.648 / 0.660**:
    - `incursion`: P=0.959, R=0.940, F1=0.949 (2 FPs from noisy near-miss; 3 FNs from lost pings)
    - `loitering`: P=0.917, R=0.550, F1=0.688 (9 FNs from shortened spans; 1 implied-speed FP)
    - `speed_anomaly`: P=1.000, R=0.600, F1=0.750
    - `heading_anomaly`: P=1.000, R=0.200, F1=0.333 (rate drops when turn pings drop)
    - `gap_anomaly`: P=0.273, R=0.900, F1=0.419 (24 FPs from random dropout mimicking blackouts)
    - `kinematic_anomaly`: P=1.000, R=0.700, F1=0.824
- **Geofence ablation (`incursion`)**:
  - Held-out clean: ping-only F1 = **0.750** (R=0.600) vs segment-crossing F1 = **1.000** (R=1.000).
  - Held-out degraded: ping-only F1 = **0.741** (R=0.600) vs segment-crossing F1 = **0.949** (R=0.940).
- **Buffer sensitivity (held-out clean, `incursion`)**: `0.0 km` F1=1.000 → `0.25 km` F1=0.952 (5 FPs) → `0.5 km` F1=0.909 (10 FPs).

## Usage

```bash
python evaluate.py      # regenerates results/results.md and results/results.json
python -m pytest -q     # runs unit, edge-case, and integration tests (26 tests)
```

Minimal Python API:

```python
from marine_mobility import (
    DetectorConfig,
    biosecurity_risk,
    detect_all,
    generate_heldout_scene,
)

tracks = generate_heldout_scene(seed=2026, n_per_case=2)
events = detect_all(tracks[0], config=DetectorConfig(use_segment_crossing=True))
score, breakdown = biosecurity_risk(tracks[0], events=events)
```

## Known Limitations

- Synthetic trajectories only: real AIS has multipath jitter, coastal occlusion,
  receiver congestion, variable reporting rates, and vessel-class dynamics.
- Hand-tuned static thresholds cannot distinguish legitimate weather/traffic
  avoidance, fishing patterns, or normal receiver dropouts from evasive behavior.
- Planar local tangent-plane geometry is valid only for small coastal prototype
  zones (not geodetic polygon clipping or polar/global routing).
- No vessel metadata (class, length, draft), currents/tides, or multi-vessel
  interaction features (e.g., ship-to-ship rendezvous).
- Licensed under [MIT](LICENSE).
