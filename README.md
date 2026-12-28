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
./reproduce.sh                         # one command: pinned deps + tests + advanced analysis
.venv/bin/python download_ais_sample.py --date 2024-06-15 --modulus 25  # ~675 MB streamed, ~3 min (if data/ empty)
.venv/bin/python run_real_analysis.py  # writes results/real_results.{json,md}
.venv/bin/python run_advanced_analysis.py  # writes results/advanced_results.{json,md}
.venv/bin/python -m pytest -q          # 65 tests (synthetic + real-pipeline + advanced)
```

**Real-data limits:** one day, one region, ~4% vessel subsample (194
vessels -- small); no anomaly labels; AIS fields are as broadcast (entry
errors/spoofing pass through, DMA does not guarantee correctness); dwell is
a speed proxy without port polygons; downsampling to 60 s smooths
short manoeuvres; thresholds hand-set. If scikit-learn is unavailable the
pipeline falls back to a robust-z detector and labels it as such in the
results (the run above used IsolationForest).

## Advanced evaluation (held-out vessels, baselines, ablations)

The analysis above is extended by `advanced.py` /
`run_advanced_analysis.py` (full tables:
[results/advanced_results.md](results/advanced_results.md),
[results/advanced_results.json](results/advanced_results.json)).
Design: vessels are split **stratified by ship type into disjoint
train (96 vessels, 52,341 segments) and held-out (98 vessels, 50,395
segments)** sets, seed 42 throughout. ML baselines are calibrated to
flag the same nominal 1.000% of train segments (score-quantile
threshold), so they differ in *which* segments they flag; rules keep
their fixed thresholds. The injected benchmark applies 4 fault kinds x
4 severities to the **same paired sites** in held-out vessels only
(2,366 injections; n=132-150 per cell). There is still no real-world
anomaly ground truth: held-out flag rates are descriptive, and
recall/AUC refer only to injected faults.

### Baselines

| Detector | Train flag rate | Held-out flag rate | Jaccard vs rules | Pooled injected recall [95% CI] | Severe-only recall |
|---|---:|---:|---:|---:|---:|
| rules | 0.331% | 0.252% | n/a | 0.642 [0.622, 0.663] | 1.000 |
| IsolationForest | 1.001% | 1.220% | 0.099 | 0.745 [0.725, 0.762] | 0.832 |
| LOF (novelty, k=20) | 1.001% | 1.611% | 0.002 | 0.262 [0.243, 0.279] | 0.266 |
| One-Class SVM (RBF) | 1.001% | 2.226% | 0.068 | 0.769 [0.751, 0.785] | 0.919 |
| robust-z (max \|z\|) | 0.995% | 1.508% | 0.006 | 0.336 [0.317, 0.354] | 0.536 |

LOF and One-Class SVM are trained on subsampled train segments
(20,000 / 10,000; see results file). Reading the table at face value
needs care: One-Class SVM has the highest pooled injected recall but
also flags 2.226% of held-out segments -- more than twice its 1%
calibration target, so it is not operating at the same flag budget as
IsolationForest (1.220%). LOF and robust-z perform poorly at the
calibrated threshold despite respectable ranking quality (injected-vs-
clean AUC up to 0.98): their score distributions are dominated by a
small set of extreme real segments (for LOF, 809 of its 812 held-out
flags are low-speed segments), so the 99th-percentile train threshold
sits above most injected-fault scores. Rules are the mirror image:
perfect recall on the most severe fault of each kind, but sharp
threshold cliffs below that (next table).

### Injected-anomaly benchmark by severity (recall)

| Fault:severity | n | rules | IsolationForest | LOF | One-Class SVM | robust-z |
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

Patterns: position jumps are easy for every detector even at 2.2 km
(implied-speed/mismatch features saturate). Course changes are the
hardest fault for ML detectors -- IsolationForest recall is only
0.487 even at +180 deg, because a single large course change is not
extreme in the 6-feature space -- while the heading rule catches
>=120 deg flips perfectly and misses <=60 deg almost entirely.
Dropout gaps show the same split: rules switch on exactly at the
45 min threshold, ML recall rises gradually with gap length.
Threshold sweep (full table in the results file): raising the
IsolationForest target rate from 1% to 3% lifts pooled recall
0.745 -> 0.892 and severe-only recall to 1.000, at a 3.506% held-out
flag rate -- an explicit flag-budget/recall trade-off, not a free win.

### Ablations

Feature sets (IsolationForest, same calibration):

| Feature set | Held-out flag rate | Pooled recall | Recall by kind (position/sog/course/gap) |
|---|---:|---:|---|
| full_6 | 1.220% | 0.745 | 1.000/0.997/0.280/0.700 |
| no_course | 1.064% | 0.707 | 1.000/1.000/0.060/0.770 |
| no_dt | 1.393% | 0.657 | 1.000/0.977/0.268/0.366 |
| kinematics_only (log dt, implied, mismatch) | 0.802% | 0.711 | 1.000/0.838/0.027/0.995 |
| speed_only | 1.385% | 0.371 | 0.113/0.998/0.113/0.251 |
| implied_mismatch_only | 0.778% | 0.557 | 1.000/0.898/0.053/0.258 |

Removing the course feature collapses course-flip recall
(0.280 -> 0.060) and removing log-dt roughly halves gap recall
(0.700 -> 0.366), confirming those features carry their respective
faults; kinematics-only keeps most pooled recall (0.711) at a lower
flag rate but is blind to course flips (0.027).

Rule thresholds, one at a time (defaults: gap 45 min, mismatch 12 kn,
heading 70 deg, speed jump 8 kn): relaxing any single threshold --
gap 30 min, heading 50 deg, or speed jump 5 kn -- raises pooled
injected recall from 0.642 to 0.698-0.704 while raising the held-out
flag rate from 0.252% to 0.284-0.341%; tightening thresholds trades
recall away roughly proportionally. Defaults are therefore
conservative rather than recall-optimal on this benchmark, which is a
statement about injected faults only.

### Error analysis, clustering, uncertainty

- **Flagged-segment categories** (heuristic candidate explanations,
  not verified false positives; first-match order documented in
  `advanced.categorize_segment`): rule flags are mostly sharp turns
  underway (48/127) and long stationary gaps (40/127).
  IsolationForest flags are broader -- 228/615 "other", 156 low-speed,
  117 high-speed transit, concentrated in Passenger/HSC/Sailing
  vessels. One-Class SVM flags are dominated by high-speed transit
  (445/1,122; HSC vessels alone 452). LOF (809/812 low-speed) and
  robust-z (563/760 low-speed) mostly flag slow/stationary jitter,
  which explains their poor injected-fault recall at the calibrated
  threshold.
- **Behaviour clustering** (KMeans on standardised vessel-level
  features, all 194 vessels; silhouette sweep k=2..6, best k=4,
  silhouette 0.522, seed-stability ARI 1.0 across 4 other seeds):
  97 vessels stationary essentially all day (median dwell 23.94 h,
  mostly Pleasure/Sailing/Fishing); 19 fast long-distance vessels
  (median underway SOG 12.5 kn, no dwell, mostly Cargo/Tanker);
  49 mixed day-activity vessels (median underway SOG 6.9 kn, median
  dwell 2.74 h); 29 sparsely-reporting stationary vessels (median
  dwell 2.15 h, few pings). Cluster descriptions are post-hoc labels
  for one day of behaviour, not validated vessel classes.
- **Bootstrap CIs** (1,000 vessel-cluster resamples of held-out
  vessels): held-out flag-rate 95% CIs are wide -- rules 0.252%
  [0.151%, 0.377%], IsolationForest 1.220% [0.672%, 1.874%],
  One-Class SVM 2.226% [0.973%, 4.375%] -- because segments are
  strongly correlated within vessels and a few vessels contribute
  many flags. Paired bootstrap over injections: IsolationForest
  pooled recall exceeds rules by 0.102 [0.079, 0.126]; LOF and
  robust-z trail rules by 0.381 and 0.307 respectively (CIs in the
  results file).

**Reproduce the advanced analysis** (seed 42, pinned dependencies in
`requirements.txt`: numpy 2.5.5, scipy 1.18.1, scikit-learn 1.10.0,
pytest 9.2.0, Python 3.12):

```bash
./reproduce.sh   # one command: venv + pinned deps + tests + advanced run
                 # (downloads the DMA sample first if data/ is empty)
# or, with the cached sample already in data/:
make setup && make reproduce
```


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
python -m pytest -q     # runs unit, edge-case, and integration tests (65 tests)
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
