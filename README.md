# Marine Mobility Analytics

> **Honest limits first.** Real-data results below use one day of free Danish
> AIS data (subsampled vessels). There is **no anomaly ground truth**, so flag
> rates are not real-world precision/recall; the only labelled evaluation is
> faults **injected into real tracks**, labelled as such. **No GIS,
> GeoAI, or marine-science expertise is claimed.** Do not use this for
> navigation, safety-of-life, or enforcement. The original synthetic
> prototype is documented further down.

## Real-data results (actual run, 2024-06-15 Danish waters)

**Source & licence.** Danish Maritime Authority / Danish Emergency
Management Agency historical AIS, free download with no signup, re-use under
the Danish PSI Act (cite DMA):
`http://aisdata.ais.dk/2024/aisdk-2024-06-15.zip` (674,788,732 bytes).
The daily archive is streamed and inflated incrementally
(`download_ais_sample.py`); only Class A/B rows with
`hash(MMSI) % 25 == 0` (~4% of vessels, full-day tracks) are kept.
Raw/sampled data are **not committed** (`data/` is git-ignored); only
aggregate results are. Full numbers: [results/real_results.md](results/real_results.md)
and [results/real_results.json](results/real_results.json).

- **Sample:** 19,279,718 archive rows scanned in 183 s; 605,980 messages
  kept; after 60 s/vessel downsampling and a >=5-ping filter:
  **102,943 messages, 194 vessels, 102,736 trajectory segments**,
  2024-06-15T00:00:00Z to 2024-06-15T23:59:58Z, bounding box
  lat 53.838..58.053, lon 4.490..18.952 (Danish waters / western Baltic /
  Skagerrak approaches as received by DMA shore stations).
- **Fleet mix (per-vessel mid-ping ship type):** Pleasure 50, Sailing 48,
  Fishing 24, Cargo 20, Passenger 13, Other 8, Undefined 7, Tanker 6,
  Military 5, Tug 4 (top 10). Class A 63,635 / Class B 39,308 messages.
- **Mobility:** SOG percentiles p50=0.0 kn (half the downsampled pings are
  stationary), p90=10.7, p99=20.4, max=33.8 kn. Median segment dt 64 s.
  Median vessel track distance 1.1 km (many vessels moored all day),
  p90 209.0 km.
- **Dwell / port-stay proxy** (SOG <= 0.5 kn for >= 30 min; speed-based
  only, no port polygons, so moored/anchored/drifting are not
  distinguished): **319 episodes across 151 of 194 vessels**, median
  duration 3.52 h, p90 23.95 h.
- **Rule detectors** (gap >= 45 min; kinematic implied speed > 35 kn or
  reported-vs-implied mismatch >= 12 kn; speed jump; heading jump --
  thresholds adapted from the synthetic prototype, not tuned on labels):
  **300 of 102,736 segments flagged (0.292%)** -- gap 141, heading_jump
  137, kinematic 15, speed_jump 9.
- **Unsupervised ML:** IsolationForest (scikit-learn, 200 trees,
  contamination 0.01) on segment features (log dt, implied speed, SOG,
  |SOG delta|, course change, speed mismatch), trained on 46,449 segments
  from half the vessels. Flag rate **1.001% on train vessels vs 0.704% on
  held-out vessels** (split-half stability check); 861 segments flagged
  overall. Overlap with rules is low: Jaccard 0.126 (130 segments flagged
  by both) -- the model mostly flags a different, broader set of unusual
  segments than the hand-written rules, and without labels we cannot say
  which set is "right".
- **Injected-anomaly evaluation** (faults injected into real underway
  tracks; **not** real-world accuracy; clean-segment flag rates: rules
  0.292%, ML 0.838%): position jump (~22 km teleport, n=200) rule recall
  1.000 / ML 1.000; SOG spike (+15 kn, n=200) rules 0.995 / ML 1.000;
  course flip (+180 deg, n=200) rules 1.000 / **ML 0.300** -- course
  change alone is not extreme enough in feature space for the
  IsolationForest at 1% contamination, a concrete rules-vs-ML difference.

**Reproduce:**

```bash
pip install -r requirements-real.txt   # numpy + scikit-learn (ML part)
python download_ais_sample.py --date 2024-06-15 --modulus 25  # ~675 MB streamed, ~3 min
python run_real_analysis.py            # writes results/real_results.{json,md}
python -m pytest -q                    # 32 tests (synthetic + real-pipeline)
```

**Real-data limits:** one day, one region, ~4% vessel subsample (194
vessels -- small); no anomaly labels; AIS fields are as broadcast (entry
errors/spoofing pass through, DMA does not guarantee correctness); dwell is
a speed proxy without port polygons; downsampling to 60 s smooths
short manoeuvres; thresholds hand-set. If scikit-learn is unavailable the
pipeline falls back to a robust-z detector and labels it as such in the
results (the run above used IsolationForest).

---

## Synthetic prototype (original)

A pure-Python (standard library only) research prototype for maritime
trajectory analytics on fictional coastal zones with synthetic AIS-like
data: geofence incursion (with segment-crossing detection), loitering,
speed/heading/gap/kinematic anomaly rules, and an additive biosecurity
risk score. Perfect scores on clean synthetic scenes reflect how separable
the generated scenarios are and prove pipeline consistency, **not**
real-world detection accuracy.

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
python -m pytest -q     # runs unit, edge-case, and integration tests (32 tests)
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

- Synthetic prototype: real AIS has multipath jitter, coastal occlusion,
  receiver congestion, variable reporting rates, and vessel-class dynamics.
- Hand-tuned static thresholds cannot distinguish legitimate weather/traffic
  avoidance, fishing patterns, or normal receiver dropouts from evasive behavior.
- Planar local tangent-plane geometry is valid only for small coastal prototype
  zones (not geodetic polygon clipping or polar/global routing).
- No vessel metadata (class, length, draft), currents/tides, or multi-vessel
  interaction features (e.g., ship-to-ship rendezvous).
- Licensed under [MIT](LICENSE).
