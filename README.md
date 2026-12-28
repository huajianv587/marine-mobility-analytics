# Marine Mobility Analytics

![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

*English first; a full Chinese translation follows at the end of this
document （中文版见文末）.*

## Introduction

Marine Mobility Analytics is an open, reproducible study of vessel
trajectory analytics on real Automatic Identification System (AIS)
data. It asks a practical question: **given only the position, speed
and course messages vessels broadcast, how well can transparent rules
and machine-learning detectors distinguish unusual trajectory segments
from ordinary traffic — and how honestly can that be measured when no
labelled anomalies exist?**

The project is built around that measurement problem. Real AIS has no
anomaly ground truth, so the repository never reports real-world
precision or recall. Instead it combines three complementary kinds of
evidence, each labelled for exactly what it is:

1. **Descriptive real-data analysis** — mobility, dwell (port-stay
   proxy) and fleet-mix statistics, plus flag rates of every detector
   on real segments. Flag rates say how much a detector would ask a
   human to review; without labels they say nothing about correctness.
2. **Injected-fault benchmark** — four fault kinds (position jump, SOG
   spike, course flip, dropout gap) at four severities are injected
   into real underway tracks at paired sites, in held-out vessels only.
   Recall, AUC and paired statistical tests refer solely to these
   injected faults.
3. **Synthetic prototype** — a pure-Python geofence/loitering/risk
   engine on fictional zones with known labels, used to verify
   pipeline consistency (not real-world accuracy).

Methodologically, the emphasis is on comparisons that cannot be
gamed by flagging more traffic: every ML detector is calibrated to
the same nominal 1% clean-train flag budget; train and test vessels
are always disjoint (a stratified held-out split plus 5-fold
cross-validation by vessel); detector differences on the same
injected faults are tested with exact paired McNemar tests under Holm
correction; and negative results (feature sets and models that made
detection *worse*) are reported with the same prominence as wins.

**Headline findings** (details and caveats below): transparent rules
catch severe faults perfectly but have sharp threshold cliffs
(pooled injected recall 0.642); IsolationForest on six kinematic
features reaches 0.745 at a 1.220% clean held-out flag rate;
extending it to 23 causal trajectory features *hurts* (0.447), and a
bottleneck autoencoder ranks faults well (AUC 0.967) yet recalls only
0.146 at the fixed budget because extreme clean segments set its
threshold. Detectors supervised on injected faults from train
vessels only — logistic regression (0.978) and HistGradientBoosting
(0.997, CV 0.997 ± 0.005) — separate the injected fault families in
unseen vessels almost perfectly, which is evidence about those fault
families, not about real-world anomalies. A second, winter day
(2024-12-15) confirms cross-day transfer of injected-fault recall
(HGB 1.000 summer→winter, 0.999 winter→summer) but not of clean flag
rates: winter-calibrated thresholds flag up to 5.5% of summer clean
segments, so the flag budget needs seasonal recalibration. Stronger
models (deep HGB, ExtraTrees, RandomForest, MLP), probability
calibration with split-conformal coverage, and latency profiling are
reported in the cross-day section below. Version 1.2.0 adds a third,
autumn day (2024-09-15, 203 vessels / 94,499 segments), explicit
sequence/trajectory models (causal lag/summary features, one-step-ahead
prediction residuals, a Markov transition model and a constant-velocity
physics score), a full 3x3 within/cross-day protocol matrix, window and
feature-group ablations, calibration/conformal transfer to autumn, and
map figures. The honest summary is mostly negative for supervised
sequence features: sequence HGB at window 8 (0.996 within-day A) does
not beat current-segment HGB (0.997; McNemar not significant), a
window-1 ablation is best (1.000 at a 1.226% flag rate), and longer
windows monotonically worsen the flag rate. The unsupervised sequence
detectors are complementary rather than strong: next-step residuals
rank faults well (AUC 0.95-0.98) but recall only 0.54-0.75 at the
budget and flag up to 5.7% of clean segments cross-season; the Markov
model catches dropout gaps (0.94-0.98) but is blind to position jumps
by construction; constant-velocity error catches position jumps
perfectly and almost nothing else. Autumn-trained thresholds transfer
best flag-wise (0.42-1.08% elsewhere), while summer/winter thresholds
flag 2.0-3.4% of autumn clean segments — seasonal recalibration is
needed in every direction, not just winter-to-summer.

### Architecture

```mermaid
flowchart TD
    DMA["Danish Maritime Authority<br/>daily AIS archives (~550-675 MB zip)<br/>2024-06-15 summer + 2024-09-15 autumn<br/>+ 2024-12-15 winter"]
    DL["download_ais_sample.py<br/>streaming inflate, ~4% vessel subsample"]
    CSV[("data/ sample CSV<br/>(git-ignored)")]
    AIS["ais_real.py<br/>parse · downsample 60 s · segments<br/>dwell proxy · rule detectors"]
    FEAT["Features<br/>6 kinematic (advanced.py)<br/>23 causal context (trajectory_features.py)<br/>205 sequence lag/summary (sequence_models.py)"]
    RULES["Transparent rules"]
    UNSUP["Unsupervised<br/>IsolationForest · LOF · OC-SVM · robust-z<br/>autoencoder · next-step residual<br/>Markov transition · constant-velocity"]
    SUP["Supervised on injected faults<br/>(train vessels only)<br/>logistic · HGB (+deep) · ExtraTrees<br/>RandomForest · MLP · rank ensembles<br/>sequence HGB · sequence MLP"]
    EVAL["Evaluation<br/>held-out vessels · 5-fold CV by vessel<br/>3x3 within/cross-day matrix (3 DMA days)<br/>injected benchmark · McNemar + Holm<br/>calibration + conformal · ablations<br/>latency profiling · error analysis · maps"]
    OUT["results/*.json + *.md<br/>figures/*.png"]
    SYN["marine_mobility.py + evaluate.py<br/>synthetic geofence / loitering / risk prototype"]
    CLI["cli.py — marine-mobility<br/>info · download · real · advanced · v2<br/>cross-day · v12 · demo · test<br/>notebooks/demo.ipynb · docs/ · Dockerfile"]

    DMA --> DL --> CSV --> AIS --> FEAT
    FEAT --> RULES & UNSUP & SUP
    RULES & UNSUP & SUP --> EVAL --> OUT
    SYN --> OUT
    CLI -.-> DL & AIS & EVAL
```

| Module | Role |
|---|---|
| `ais_real.py` | DMA streaming download, parsing, downsampling, trajectory segments, dwell proxy, rule detectors |
| `advanced.py` | Matched unsupervised baselines, stratified vessel split, injected benchmark, ablations, clustering, bootstrap |
| `trajectory_features.py` | 23 causal trajectory features, autoencoder, supervised-on-injected detectors, rank ensemble, validated `V2Config` |
| `stats_tests.py` | Exact McNemar test, Holm correction, Wilson intervals, stratified group folds |
| `run_real_analysis.py` / `run_advanced_analysis.py` / `run_v2_analysis.py` / `run_cross_day_analysis.py` / `run_v12_analysis.py` | Reproducible analysis entry points writing `results/` and `figures/` |
| `calibration.py` | Reliability bins, ECE/Brier/log-loss, Platt & isotonic recalibration, split-conformal sets/coverage |
| `latency.py` | Batch-size latency/throughput profiling, fit timing, model size, machine info |
| `sequence_models.py` | Causal sequence features (lags/summary), sequence HGB/MLP, next-step prediction residuals, Markov transition detector, constant-velocity physics score |
| `run_v12_analysis.py` | Third-day (autumn) 3x3 protocol matrix, sequence ablations, calibration/conformal, error analysis, map figures |
| `demo.py` + `notebooks/demo.ipynb` | Runnable demo: rules + calibrated IsolationForest on a sample (flagged-segment CSV), synthetic no-data mode, notebook walkthrough |
| `docs/methods.md` / `docs/reproducing.md` | Measurement design, leakage controls, and step-by-step reproduction |
| `marine_mobility.py` / `evaluate.py` | Synthetic prototype (stdlib only): geofence, loitering, anomaly rules, biosecurity risk score |
| `cli.py` | Unified `marine-mobility` command with logging and JSON config |

### Contents

- [Honest limits](#honest-limits-first) ·
  [Real-data results](#real-data-results-actual-run-2024-06-15-danish-waters) ·
  [Advanced evaluation](#advanced-evaluation-held-out-vessels-baselines-ablations) ·
  [V2: extended features & vessel CV](#v2-extended-trajectory-features-stronger-detectors-vessel-group-cv) ·
  [Cross-day, calibration & latency](#cross-day-generalisation-stronger-models-calibration-latency-v110) ·
  [Sequence models & third day](#sequence-models-third-day-autumn-and-maps-v120) ·
  [Demo & docs](#demo-notebook-and-docs) ·
  [Synthetic prototype](#synthetic-prototype-original) ·
  [Known limitations](#known-limitations) ·
  [中文版](#中文版)

## Honest limits first

> **Honest limits first.** Real-data results below use three days of free
> Danish AIS data (summer, autumn and winter 2024; subsampled vessels). There is **no anomaly ground truth**, so flag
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
.venv/bin/python -m pytest -q          # 149 tests (synthetic + real + advanced + v2 + cross-day + calibration + latency + sequence + demo + CLI)
.venv/bin/python run_v2_analysis.py     # v2: writes results/v2_results.{json,md} + figures/
.venv/bin/python download_ais_sample.py --date 2024-12-15 --modulus 25  # second (winter) day
.venv/bin/python run_cross_day_analysis.py  # cross-day + calibration + latency results/figures
.venv/bin/python download_ais_sample.py --date 2024-09-15 --modulus 25  # third (autumn) day
.venv/bin/python run_v12_analysis.py   # sequence models + 3-day matrix + maps (or: marine-mobility v12)
marine-mobility demo --synthetic       # no-data demo; `marine-mobility demo --out flagged.csv` scores the June sample
```

**Real-data limits:** the first analysis uses one day (a second winter
day is added in the cross-day section), one region, ~4% vessel subsample (194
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

**Packaging & CLI.** `pyproject.toml` (setuptools, pinned dependencies,
ruff/mypy/pytest configuration) installs a `marine-mobility` console
script: `marine-mobility info|download|real|advanced|v2|cross-day|test`, with
`Dockerfile` for containerised test runs,
structured logging (`--log-level`) and JSON configuration for the v2
pipeline (`--config config.example.json`, validated against
`V2Config`). `make lint`, `make typecheck`, `make coverage` and
`make v2` cover the quality gates (ruff, mypy, tests) locally.


## V2: extended trajectory features, stronger detectors, vessel-group CV

`trajectory_features.py` + `run_v2_analysis.py` add a second modelling
layer on the same real DMA sample and the same final held-out-vessel
split as the advanced analysis above (96 train / 98 held-out vessels,
2,366 injected faults in held-out vessels), plus
5-fold cross-validation **by vessel** (stratified group
folds: no vessel appears on both sides of any fold). Full tables:
[results/v2_results.md](results/v2_results.md),
[results/v2_results.json](results/v2_results.json).

**Features (23, causal).** The original 6 segment features plus
derived quantities (log distance, acceleration, turn rate,
implied/reported speed ratio, missing-value flags; rates winsorised
to physical bounds) and rolling context from the previous 5 segments
of the same vessel only (mean/std SOG, mean/max course change, dt
ratio vs context, stationary fraction). No future pings and no
whole-track vessel statistics are used, so featurisation is online-safe.

**Detectors, matched budget.** Every ML detector is calibrated to flag
the same nominal 1.000% of clean train segments. † Logistic regression
and HistGradientBoosting are **supervised on injected faults from train
vessels only** and evaluated on injections in disjoint vessels; their
recall measures detection of *these injected fault types*, not
real-world anomalies, and would not transfer unchanged to fault types
absent from training. The autoencoder is an unsupervised bottleneck
MLP (16-4-16) on robust-scaled features, trained winsorised but scored
unwinsorised so injected extremes are not capped. The ensemble
rank-averages HGB and logistic regression via their
clean-train empirical CDFs.

| Detector | Clean held-out flag rate | Pooled injected recall [95% CI] | Severe-only recall | AUC (inj. vs clean) |
|---|---:|---:|---:|---:|
| Rules | 0.252% | 0.642 [0.622, 0.663] | 1.000 | 0.820 |
| IsolationForest (6 feat.) | 1.220% | 0.745 [0.725, 0.762] | 0.832 | 0.988 |
| IsolationForest (23 feat.) | 0.788% | 0.447 [0.425, 0.467] | 0.560 | 0.977 |
| Autoencoder (MLP bottleneck) | 0.268% | 0.146 [0.131, 0.162] | 0.258 | 0.967 |
| Logistic regression † | 1.343% | 0.978 [0.973, 0.984] | 1.000 | 0.997 |
| HistGradientBoosting † | 1.550% | 0.997 [0.995, 0.999] | 1.000 | 0.999 |
| Rank ensemble (HGB+LR) | 1.458% | 0.989 [0.984, 0.993] | 1.000 | 0.999 |

### 5-fold cross-validation by vessel (mean ± sd)

| Detector | Clean flag rate | Pooled injected recall | AUC |
|---|---:|---:|---:|
| Rules | 0.303% ± 0.128% | 0.640 ± 0.008 | 0.818 ± 0.004 |
| IsolationForest (6 feat.) | 0.921% ± 0.424% | 0.675 ± 0.047 | 0.987 ± 0.002 |
| IsolationForest (23 feat.) | 1.013% ± 0.515% | 0.330 ± 0.073 | 0.974 ± 0.007 |
| Autoencoder (MLP bottleneck) | 1.499% ± 1.046% | 0.416 ± 0.110 | 0.934 ± 0.014 |
| Logistic regression † | 1.036% ± 0.413% | 0.978 ± 0.014 | 0.998 ± 0.001 |
| HistGradientBoosting † | 1.120% ± 0.276% | 0.997 ± 0.005 | 1.000 ± 0.000 |
| Rank ensemble (HGB+LR) | 1.085% ± 0.314% | 0.997 ± 0.002 | 0.999 ± 0.000 |


Two negative results are as informative as the headline: IsolationForest
on the 23 extended features is *worse* than on the original 6 (final
recall 0.447 vs 0.745; CV 0.330 ± 0.073 vs 0.675 ± 0.047), because the
added context dimensions dilute the isolation of kinematic extremes;
and the autoencoder ranks injected faults well (AUC 0.967 final,
0.934 ± 0.014 CV) but recalls only 0.146 at the calibrated 1% budget,
because a heavy tail of extreme clean train segments sets its
reconstruction-error threshold above most injected faults -- the same
threshold-tail failure seen for LOF/robust-z in the advanced analysis.
Feature count and ranking quality alone do not guarantee detection at
a fixed flag budget.

![Recall by injected fault kind and severity](figures/recall_by_severity.png)

![Cross-validation by vessel](figures/cv_by_vessel.png)

![Flag budget vs injected recall](figures/flag_rate_vs_recall.png)

Paired exact McNemar tests vs rules (same injections, Holm-corrected across 6 comparisons): significant at 0.05 for IsolationForest (6 feat.), IsolationForest (23 feat.), Autoencoder (MLP bottleneck), Logistic regression †, HistGradientBoosting †, Rank ensemble (HGB+LR). Effect sizes (recall differences) and discordant-pair counts are in [results/v2_results.md](results/v2_results.md).

Paired exact McNemar tests vs isolation forest base6 (same injections, Holm-corrected across 6 comparisons): significant at 0.05 for Rules, IsolationForest (23 feat.), Autoencoder (MLP bottleneck), Logistic regression †, HistGradientBoosting †, Rank ensemble (HGB+LR). Effect sizes (recall differences) and discordant-pair counts are in [results/v2_results.md](results/v2_results.md).

### Error analysis (final split)

HistGradientBoosting recall by fault kind: position_jump 1.000 (n=600), sog_spike 1.000 (n=600), course_flip 0.988 (n=600), dropout_gap 1.000 (n=566).
Remaining misses and clean-flag composition by heuristic category,
ship type and speed regime, plus threshold sweeps (0.5%-3% flag
budgets), are tabulated in `results/v2_results.json`
(`error_analysis`); clean flags remain candidate explanations only,
not verified false positives.

![HGB recall heatmap](figures/hgb_error_heatmap.png)

Permutation importance for HistGradientBoosting (ROC-AUC drop,
held-out clean + injected segments): `sog0_kn` 0.028, `mismatch_kn` 0.022, `cog_change_deg` 0.014, `log_dist_km` 0.008, `abs_sog_delta` 0.006.

![Feature importance](figures/feature_importance.png)

Reading these numbers honestly: supervised-on-injected detectors are
near ceiling *for the injected fault families they were trained on*;
that is evidence the features separate those faults from clean
segments in unseen vessels, not evidence about real anomalies,
spoofing, or fault types outside the benchmark. Unsupervised
detectors and rules remain the relevant comparison for unlabelled
deployment, and their held-out flag rates are descriptive only.

## Cross-day generalisation, stronger models, calibration, latency (v1.1.0)

A second free DMA day — **2024-12-15 (winter)**, six months after the
2024-06-15 summer day — tests whether detectors transfer across time
and season in the same region. Same deterministic ~4% vessel subsample
(`hash(MMSI) % 25 == 0`): 15,538,054 archive rows scanned, 524,067
messages kept; after 60 s downsampling and the >=5-ping filter,
**100 vessels and 68,101 segments** (vs 194 vessels / 102,736 segments
in June — the winter sample has far fewer pleasure/sailing vessels:
Fishing 21, Pleasure 16, Cargo 15, Passenger 12, Sailing 8; SOG
p50/p90/p99 = 0.0/11.8/19.3 kn, max 23.0 kn; 162 dwell episodes,
median 2.67 h; bounding box lat 53.594..58.090, lon 3.349..16.298).
70 MMSIs appear on both days. Per-feature distribution shift between
the days' clean segments is modest but real (largest two-sample KS
statistics: `ctx_mean_log_dt` 0.131, `log_dt_s` 0.104, `cog_missing`
0.088 — reporting cadence and course availability shift most).

**Protocols.** Four vessel-disjoint evaluations at the same matched
nominal 1% clean-train flag budget, 2,359–2,376 injected faults each:
within-day A (June), within-day B (December), **cross-day A→B** (fit
and calibrate on June train vessels; test on December vessels whose
MMSI was *not* in June training — 67 vessels, 44,215 segments) and
**cross-day B→A** (reverse; 162 test vessels, 77,862 segments). The
detector set adds a deeper HGB variant (63 leaves, lr 0.04, L2),
ExtraTrees and RandomForest (400 trees), an MLP classifier (128-64)
and a rank ensemble of deep-HGB + ExtraTrees + logistic regression.
Full tables, per-cell recall and McNemar tests vs HGB:
[results/cross_day_results.md](results/cross_day_results.md),
[results/cross_day_results.json](results/cross_day_results.json).

Pooled injected-fault recall / clean test flag rate:

| Detector | Within A | Within B | Cross A→B | Cross B→A |
|---|---:|---:|---:|---:|
| Rules | 0.642 / 0.252% | 0.628 / 0.143% | 0.626 / 0.111% | 0.630 / 0.331% |
| IsolationForest (6 feat.) | 0.745 / 1.220% | 0.804 / 0.478% | 0.692 / 0.391% | 0.747 / 2.102% |
| Logistic regression † | 0.978 / 1.343% | 0.986 / 0.731% | 0.991 / 0.595% | 0.986 / 1.793% |
| HistGradientBoosting † | 0.997 / 1.550% | 0.999 / 0.582% | **1.000 / 0.816%** | 0.999 / 2.531% |
| HGB deep † | 0.997 / 1.526% | 1.000 / 0.609% | **1.000 / 0.658%** | 0.999 / 2.569% |
| ExtraTrees † | 0.998 / 2.643% | 1.000 / 2.679% | 1.000 / 0.934% | 1.000 / 5.435% |
| RandomForest † | 0.999 / 2.403% | 1.000 / 3.389% | 1.000 / 1.205% | 1.000 / 5.487% |
| MLP classifier † | 0.974 / 1.470% | 0.985 / 0.446% | 0.993 / 0.563% | 0.993 / 1.602% |
| Rank ensemble (strong) † | 0.990 / 1.687% | 0.988 / 0.757% | 0.995 / 0.681% | 0.995 / 2.293% |

† Supervised on injected faults from source-day train vessels only.

Reading this honestly:

- **Injected-fault recall transfers across days** for supervised
  detectors (HGB 1.000 A→B, 0.999 B→A; AUC 1.000/1.000 rounded) —
  evidence about these fault families under seasonal shift, still not
  about real-world anomalies.
- **Clean flag rates do not transfer symmetrically.** Winter-trained
  detectors flag 1.6–5.5% of summer clean segments (nominal budget
  1%): summer traffic is more diverse, so a winter-calibrated
  threshold is too tight for it. Summer→winter flag rates stay at or
  below budget (0.56–1.21%). Deployment would need per-season (or
  rolling) recalibration of the flag budget; recall alone hides this.
- **Stronger is not uniformly better.** ExtraTrees/RandomForest reach
  recall 0.998–1.000 but their discrete vote fractions make the 1%
  quantile threshold unstable, so clean flag rates overshoot badly
  (up to 5.487% B→A) and models are 13–37 MB with ~316 ms batch-1
  latency. Deep HGB matches HGB recall at a slightly lower flag rate
  cross-day; the MLP is weakest of the supervised set within-day
  (0.974–0.985) but has the best latency/size profile after logistic
  regression. Paired McNemar tests vs HGB (Holm-corrected): deep HGB,
  ExtraTrees and RandomForest are not significantly different from HGB
  in any protocol; rules, IsolationForest, logistic regression, MLP
  and the ensemble are significantly below HGB everywhere.

![Within-day vs cross-day recall](figures/cross_day_recall.png)

### Calibration and conformal uncertainty

Detector probabilities are only meaningful at a stated prevalence, so
calibration is measured on constructed segment sets with **25%
injected segments (artificial; not a real-world anomaly rate)**.
Three detectors were refit on 65 June train vessels, recalibrated
(Platt / isotonic) and conformalised on 31 disjoint calibration
vessels, then measured on June held-out vessels (A) and December
cross-day vessels (B), ~16.6k segments per set:

| Detector | Variant | ECE A | ECE B | Brier A | Brier B | 90% conformal coverage A | B | Mean set size B |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | raw | 0.0157 | 0.0180 | 0.0186 | 0.0094 | 0.914 | 0.905 | 0.909 |
| Logistic regression | Platt | 0.0244 | 0.0379 | 0.0211 | 0.0154 | 0.911 | 0.928 | 0.930 |
| Logistic regression | isotonic | 0.0028 | 0.0101 | 0.0179 | 0.0081 | 0.896 | 0.910 | 0.912 |
| HistGradientBoosting | raw | 0.0071 | 0.0016 | 0.0083 | 0.0024 | 0.853 | 0.914 | 0.914 |
| HistGradientBoosting | Platt | 0.0027 | 0.0018 | 0.0073 | 0.0024 | 0.862 | 0.909 | 0.909 |
| HistGradientBoosting | isotonic | 0.0031 | 0.0017 | 0.0075 | 0.0026 | 0.931 | 0.973 | 0.973 |
| ExtraTrees | raw | 0.0170 | 0.0086 | 0.0097 | 0.0030 | 0.893 | 0.955 | 0.955 |
| ExtraTrees | Platt | 0.0036 | 0.0020 | 0.0078 | 0.0025 | 0.892 | 0.955 | 0.955 |
| ExtraTrees | isotonic | 0.0053 | 0.0028 | 0.0085 | 0.0028 | 0.903 | 0.963 | 0.963 |

Raw scores are already fairly calibrated at this prevalence (ECE
0.002–0.018); isotonic recalibration helps logistic regression most
(ECE 0.0157→0.0028 on A), Platt helps ExtraTrees/HGB on A but *hurts*
logistic regression — recalibration is not a free win and must be
validated per detector. Split-conformal 90% sets cover 0.853–0.931 on
same-day held-out vessels (HGB raw under-covers: segments cluster
within vessels, so exchangeability is approximate) and 0.905–0.973
cross-day, with mean set size < 1 (most sets are singletons, some
empty). Coverage at 95% target and per-class coverage are in the JSON.

![Calibration curves](figures/calibration_curves.png)

### Latency and model size

Wall-clock profiling of the A→B detectors on December segments
(shared 4-CPU cloud VM; order-of-magnitude only, machine recorded in
the JSON). Featurisation runs at ~2,337 segments/s (428 µs/segment,
pure Python) and is the streaming bottleneck for every detector
except the tree ensembles:

| Detector | Fit (s) | Model size | Batch-1 median | Batch-4096 throughput |
|---|---:|---:|---:|---:|
| Rules | n/a | n/a | 0.001 ms | 330,910 seg/s |
| IsolationForest (6 feat.) | 12.5 | 2.24 MB | 90.1 ms | 11,830 seg/s |
| Logistic regression | 5.3 | <0.01 MB | 0.53 ms | 2,456,730 seg/s |
| HistGradientBoosting | 17.2 | 0.57 MB | 5.27 ms | 41,774 seg/s |
| HGB deep | 33.0 | 1.22 MB | 5.72 ms | 19,795 seg/s |
| ExtraTrees | 31.4 | 37.12 MB | 317 ms | 5,677 seg/s |
| RandomForest | 83.9 | 12.71 MB | 316 ms | 6,259 seg/s |
| MLP classifier | 202.2 | 0.28 MB | 0.32 ms | 267,016 seg/s |
| Rank ensemble (strong) | 22.3 | n/a | 509 ms | 3,412 seg/s |

Batch-1 latency is dominated by per-call overhead in tree ensembles
(90–509 ms) — unsuitable for per-message streaming without batching —
while logistic regression and the MLP score a single segment in
~0.3–0.5 ms. Fit times include shared-CPU contention and vary run to
run; the ranking (logistic ≪ HGB < ExtraTrees < RandomForest ≪ MLP
training) is the durable part.

![Scoring throughput by batch size](figures/latency_throughput.png)

**Reproduce:**

```bash
.venv/bin/python download_ais_sample.py --date 2024-12-15 --modulus 25  # ~547 MB streamed
.venv/bin/python run_cross_day_analysis.py  # writes results/cross_day_results.{json,md} + figures
# or: marine-mobility cross-day [--quick]
docker build -t marine-mobility-analytics . && docker run --rm marine-mobility-analytics  # tests in container
```


## Sequence models, third day (autumn) and maps (v1.2.0)

Version 1.2.0 adds a third free DMA day — **2024-09-15 (autumn)** —
and an explicit sequence/trajectory modelling layer
(`sequence_models.py`, runner `run_v12_analysis.py`). Same region,
same deterministic ~4% vessel subsample (`hash(MMSI) % 25 == 0`):
19,241,938 archive rows scanned, 605,710 messages kept; after 60 s
downsampling and the >=5-ping filter, **203 vessels and 94,499
segments** (fleet mix Pleasure 54, Sailing 49, Fishing 30, Cargo 18,
Passenger 11 — pleasure/sailing-heavy like summer, unlike winter;
SOG p50/p90/p99 = 0.0/10.6/20.1 kn, max 51.4 kn as broadcast;
257 dwell episodes, median 4.65 h; bounding box lat 53.579..59.412,
lon 3.333..18.284). MMSI overlap with the other sampled days:
103 vessels also appear in June, 73 in December (70 June/December).
Per-feature distribution shift June-vs-autumn is again modest
(largest two-sample KS: `implied_over_sog` and `implied_kn` 0.118,
`log_dist_km` 0.112).

![AIS traffic density by sampled day](figures/map_traffic_density.png)

**Sequence features and models.** Each segment gets 205 causal
features: the 23 extended features (`current`), the raw 13-feature
vector of each of the previous 8 segments (`lags`), and rolling
mean/std/max/EWMA of the previous 8 raw vectors plus
current-minus-context differences/z-scores (`summary`). Causality is
unit-tested (changing a later segment cannot change earlier rows).
Detectors, all at the matched nominal 1% clean-train flag budget:

- **Sequence HGB / sequence MLP** (64-32) — supervised on injected
  faults from train vessels only, like the v2 supervised detectors.
- **Next-step residual** (unsupervised) — a multi-output HGB (or
  ridge) regressor predicts the current segment's six base kinematic
  features from *strictly past* context only; the summary diff/z
  columns are excluded because they are functions of the current
  segment and would leak the target (also unit-tested). Score = mean
  squared residual standardised by robust per-target scales; scales
  and threshold are calibrated on a held-out 20% row split the
  regressor did not fit.
- **Markov transition** (unsupervised) — first-order Markov chain
  over 80 discretised states (speed regime x turn regime x gap
  regime); score = negative log transition probability. The state
  deliberately contains no implied-speed/mismatch information.
- **Constant-velocity** (physics, no fitted parameters) —
  velocity-vector error in knots versus the previous segment.
- **Rank ensemble** of sequence HGB + sequence MLP + next-step
  residual, plus the v2 references (rules, IsolationForest-6,
  current-segment HGB).

**Protocols.** Detectors are fitted once per source day (train
vessels only) and evaluated within-day and on both other days —
9 protocols, 2,358-2,377 injected faults each, cross-day test
vessels excluding every source-train MMSI. Full tables, per-cell
recall, McNemar tests vs sequence HGB, error analysis, drift,
calibration and latency detail:
[results/v12_results.md](results/v12_results.md),
[results/v12_results.json](results/v12_results.json).

Pooled injected-fault recall / clean test flag rate, within-day:

| Detector | Within A (summer) | Within B (winter) | Within C (autumn) |
|---|---:|---:|---:|
| Rules | 0.642 / 0.252% | 0.628 / 0.143% | 0.634 / 0.545% |
| IsolationForest (6 feat.) | 0.745 / 1.220% | 0.804 / 0.478% | 0.619 / 1.146% |
| HistGradientBoosting † (current 23) | 0.997 / 1.550% | 0.999 / 0.582% | 0.999 / 0.944% |
| Sequence HGB † (window 8) | 0.996 / 1.675% | 0.999 / 0.695% | 0.998 / 1.081% |
| Sequence MLP † | 0.955 / 1.550% | 0.994 / 0.719% | 0.977 / 0.999% |
| Next-step residual | 0.627 / 1.953% | 0.754 / 2.884% | 0.588 / 1.400% |
| Next-step residual (ridge) | 0.603 / 1.125% | 0.664 / 0.659% | 0.585 / 1.528% |
| Markov transition | 0.564 / 1.639% | 0.572 / 1.589% | 0.413 / 1.402% |
| Constant-velocity | 0.346 / 1.101% | 0.335 / 0.722% | 0.338 / 1.268% |
| Rank ensemble (sequence) † | 0.944 / 1.834% | 0.971 / 1.001% | 0.939 / 1.029% |

Cross-day (source -> target):

| Detector | A->B | A->C | B->A | B->C | C->A | C->B |
|---|---:|---:|---:|---:|---:|---:|
| Rules | 0.626 / 0.111% | 0.632 / 0.481% | 0.630 / 0.331% | 0.633 / 0.478% | 0.630 / 0.333% | 0.625 / 0.115% |
| IsolationForest (6 feat.) | 0.692 / 0.391% | 0.692 / 2.091% | 0.747 / 2.102% | 0.745 / 3.481% | 0.608 / 0.478% | 0.650 / 0.188% |
| HistGradientBoosting † | 1.000 / 0.816% | 0.998 / 2.022% | 0.999 / 2.531% | 0.996 / 3.092% | 0.997 / 1.019% | 0.997 / 0.420% |
| Sequence HGB † | 1.000 / 0.789% | 0.997 / 2.165% | 0.999 / 2.510% | 0.997 / 3.373% | 0.996 / 0.947% | 0.998 / 0.500% |
| Sequence MLP † | 0.998 / 0.679% | 0.966 / 1.815% | 0.986 / 1.413% | 0.981 / 2.172% | 0.986 / 0.797% | 0.981 / 0.436% |
| Next-step residual | 0.554 / 0.369% | 0.586 / 2.420% | 0.735 / 4.929% | 0.709 / 5.738% | 0.560 / 0.765% | 0.542 / 0.243% |
| Markov transition | 0.618 / 1.070% | 0.542 / 1.546% | 0.557 / 1.917% | 0.554 / 1.713% | 0.438 / 1.351% | 0.377 / 0.968% |
| Constant-velocity | 0.305 / 0.443% | 0.337 / 1.625% | 0.343 / 1.778% | 0.377 / 2.648% | 0.307 / 0.737% | 0.293 / 0.344% |
| Rank ensemble (sequence) † | 0.940 / 0.622% | 0.928 / 2.066% | 0.960 / 3.460% | 0.947 / 4.187% | 0.946 / 1.096% | 0.947 / 0.411% |

† Supervised on injected faults from source-day train vessels only.

Reading this honestly:

- **Supervised sequence features do not beat the current segment.**
  Sequence HGB (window 8) is statistically indistinguishable from
  current-segment HGB in every protocol (paired McNemar, Holm
  p = 0.38-0.55) and usually flags slightly more clean traffic. The
  injected faults are already separable from the touched segment
  itself; eight segments of context mostly add variance. The window
  ablation below shows the useful context is short.
- **Injected recall still transfers; flag rates still do not.**
  Sequence HGB recall is 0.996-1.000 in all nine protocols, but
  clean flag rates range 0.50-3.37%. Autumn is the hardest target:
  summer-trained thresholds flag 2.165% of autumn clean segments and
  winter-trained 3.373%, while autumn-trained thresholds transfer
  best (0.947% on summer, 0.500% on winter). Seasonal recalibration
  is needed in every direction. The sequence MLP recalls slightly
  less (0.955-0.998) but consistently flags less cross-day
  (e.g. B->A 1.413% vs sequence HGB 2.510%).
- **Unsupervised sequence detectors are complementary, not strong.**
  Next-step residuals rank injected faults well (AUC 0.953-0.980)
  and catch position jumps and SOG spikes almost perfectly, but
  recall only 0.54-0.75 at the budget, are near-blind to course
  flips (0.003-0.243; the course-change residual is diluted across
  six standardised targets), and their flag rate inflates worst
  cross-season (winter->autumn 5.738%). Ridge residuals recall
  slightly less at a usually lower flag rate. The Markov model is
  the mirror image: dropout-gap recall 0.94-0.98, position-jump
  recall 0.000-0.047 (reported SOG does not change in a teleport,
  and the state has no implied-speed term — by construction).
  Constant-velocity error catches position jumps at 1.000 and
  almost nothing else (pooled 0.29-0.38). No unsupervised detector
  here beats IsolationForest-6 pooled recall within-day A
  (0.745 at 1.220%).
- **The rank ensemble is dragged down by its weakest member.**
  Averaging sequence HGB/MLP ranks with the residual detector gives
  0.928-0.971 recall, significantly below sequence HGB everywhere
  (Holm p < 0.001) — ensembling a strong supervised detector with a
  weaker unsupervised one is not a free win at a fixed flag budget.

![Within-day and cross-day protocols](figures/sequence_protocols.png)

![Injected recall by fault kind and severity, within day A](figures/sequence_recall_by_severity.png)

### Ablations (within day A, sequence HGB)

| Window (previous segments) | Dim | Clean flag rate | Pooled recall | AUC |
|---:|---:|---:|---:|---:|
| 0 (current only) | 23 | 1.550% | 0.997 | 0.999 |
| 1 | 114 | 1.226% | 1.000 | 1.000 |
| 3 | 140 | 1.228% | 0.997 | 1.000 |
| 5 | 166 | 1.462% | 0.997 | 1.000 |
| 8 | 205 | 1.675% | 0.996 | 0.999 |
| 12 | 257 | 1.689% | 0.995 | 0.999 |

| Feature groups (window 8) | Dim | Clean flag rate | Pooled recall |
|---|---:|---:|---:|
| current only | 23 | 1.550% | 0.997 |
| current+lags | 127 | 1.685% | 0.997 |
| current+summary | 101 | 1.665% | 0.996 |
| lags+summary (no current) | 182 | 1.796% | 0.995 |
| all groups | 205 | 1.675% | 0.996 |

One previous segment is enough: window 1 reaches recall 1.000
(all four fault kinds) at the lowest flag rate, and every longer
window trades flag rate away for no recall gain — the same
context-dilution pattern seen for IsolationForest in v2. At window 8
no feature group dominates; even without the current segment,
lags+summary recall 0.995, because the fault also contaminates the
following segment's context. Markov smoothing alpha trades recall
for flag rate monotonically (alpha 0.1: 0.571 at 1.657%; alpha 10:
0.505 at 1.375%).

![Sequence ablations](figures/sequence_ablation.png)

### Calibration and conformal transfer to autumn

Same design as v1.1.0 (fit/calibration/test vessels disjoint,
**25% artificial injected prevalence**), now for the sequence
classifiers, tested on June held-out vessels (A) and autumn
cross-day vessels (C):

| Detector | Variant | ECE A | ECE C | Brier A | Brier C | Conformal cov. A (90%) | C | Mean set size C |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Sequence HGB | raw | 0.0079 | 0.0053 | 0.0088 | 0.0069 | 0.843 | 0.843 | 0.843 |
| Sequence HGB | Platt | 0.0024 | 0.0063 | 0.0070 | 0.0070 | 0.851 | 0.820 | 0.820 |
| Sequence HGB | isotonic | 0.0026 | 0.0073 | 0.0071 | 0.0074 | 0.875 | 0.880 | 0.880 |
| Sequence MLP | raw | 0.0103 | 0.0127 | 0.0167 | 0.0168 | 0.876 | 0.857 | 0.864 |
| Sequence MLP | Platt | 0.0041 | 0.0114 | 0.0160 | 0.0166 | 0.876 | 0.858 | 0.864 |
| Sequence MLP | isotonic | 0.0055 | 0.0113 | 0.0163 | 0.0168 | 0.913 | 0.907 | 0.916 |

Recalibration helps same-day ECE (Platt 0.0079 -> 0.0024 for
sequence HGB) but not autumn ECE, which is already low raw.
Split-conformal 90% sets under-cover for sequence HGB in both
seasons (0.820-0.880; segments cluster within vessels, so
exchangeability is approximate), while isotonic-recalibrated
sequence MLP covers close to target (0.913 same-day, 0.907 autumn).

![Sequence-classifier calibration curves](figures/calibration_sequence.png)

### Error analysis and latency

Within day A, sequence HGB misses only 10 of 2,366 injections
(5 course flips at +30 deg, 5 dropout gaps); its 844 clean flags
are mostly heuristic "other" (667), concentrated in Passenger
(281), Sailing (190) and Pleasure (130) vessels — candidate
explanations only, not verified false positives. Next-step
residual misses are dominated by course flips (519 of 882) and
gaps (356); its clean flags are dominated by high-speed transit
(445 of 984; HSC vessels alone 464), the same failure shape as
One-Class SVM in the advanced analysis. Markov misses are
dominated by position jumps (576 of 600) and its clean flags by
low-speed jitter (571 of 826). Full breakdowns per protocol are in
the JSON (`error_analysis`).

![Where clean-segment flags fall](figures/map_flagged_segments.png)

Latency (day-A bundle, shared cloud VM; order-of-magnitude only):
sequence featurisation runs at ~3,200 segments/s (312 us/segment,
vs ~3,886 for the 23 extended features) and remains the streaming
bottleneck. Batch-1 scoring: sequence MLP 0.47 ms, sequence HGB
4.69 ms (0.72 MB), next-step residual 81 ms (six HGB regressors,
2.83 MB; the ridge variant is 1.15 ms and 13 KB), rank ensemble
155 ms. Batch-4096 throughput: sequence MLP ~315k segments/s,
sequence HGB ~41k, residual ~6.9k.

**Reproduce:**

```bash
.venv/bin/python download_ais_sample.py --date 2024-09-15 --modulus 25  # ~672 MB streamed
.venv/bin/python run_v12_analysis.py  # writes results/v12_results.{json,md} + figures
# or: marine-mobility v12 [--quick] [--window 1]
```

## Demo, notebook and docs

```bash
marine-mobility demo --synthetic        # synthetic prototype, no data needed
marine-mobility demo --out flagged.csv  # rules + calibrated IsolationForest
                                        # on the June sample; flagged-segment CSV
```

`notebooks/demo.ipynb` walks through the same demo interactively
(scoring, one injected fault, a flagged-segment map).
[`docs/methods.md`](docs/methods.md) documents the measurement
design and leakage controls; [`docs/reproducing.md`](docs/reproducing.md)
is the step-by-step reproduction guide (one-command `./reproduce.sh`,
Makefile targets, Docker, quality gates). Flag rates in the demo are
human-review workload, not accuracy — there is still no anomaly
ground truth.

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
python -m pytest -q     # runs unit, edge-case, and integration tests (149 tests)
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
- Real-data evidence is three days in one region at ~4% vessel subsample;
  cross-day flag-rate drift shows thresholds need seasonal recalibration
  in every direction, and calibration/conformal numbers hold only at the
  stated artificial 25% injected prevalence. Latency numbers are from
  one shared cloud VM.
- Sequence models see at most the previous 12 segments of one vessel;
  there are no multi-vessel interaction features, no weather/traffic
  context, and no learned deep sequence model (no recurrent/attention
  network — the sequence MLP is a flattened-window classifier). Map
  figures are plain lon/lat plots without a coastline basemap.
- Licensed under [MIT](LICENSE).

---

# 中文版

> 以下为上文英文 README 的完整中文翻译。数值、表格与结论与英文版一致；
> 如有歧义，以英文版及 `results/` 中的结果文件为准。

## 引言

Marine Mobility Analytics（船舶移动分析）是一个开放、可复现的研究项目，
使用真实的船舶自动识别系统（AIS）数据做船舶轨迹分析。它回答一个实际
问题：**仅凭船舶广播的位置、航速和航向报文，透明规则与机器学习检测器
能多好地区分异常轨迹段与普通交通——而在没有任何异常标注的情况下，
这种能力又能被多诚实地测量？**

整个项目围绕这一测量问题构建。真实 AIS 没有异常真值（ground truth），
因此本仓库从不报告真实世界的精确率或召回率。取而代之的是三类互补证据，
每一类都明确标注其确切含义：

1. **真实数据描述性分析**——移动性、停留（靠港代理）与船队构成统计，
   以及每个检测器在真实轨迹段上的标记率。标记率说明检测器会要求人工
   复核多少内容；在没有标注时，它不说明对错。
2. **注入故障基准**——将四类故障（位置跳变、SOG 尖峰、航向翻转、
   信号中断间隔）以四个严重程度注入真实航行轨迹的配对位置，且只注入
   留出（held-out）船舶。召回率、AUC 与配对统计检验仅针对这些注入故障。
3. **合成原型**——纯 Python 的地理围栏/徘徊/风险引擎，运行在虚构海域、
   标签已知，用于验证流水线一致性（而非真实世界准确率）。

方法上，重点是无法靠"多标记"取巧的比较：每个机器学习检测器都校准到
相同的名义 1% 干净训练标记预算；训练与测试船舶始终不重叠（按船型分层
的留出划分，加上按船舶分组的 5 折交叉验证）；同一批注入故障上的检测器
差异用精确配对 McNemar 检验并做 Holm 校正；负结果（让检测变*差*的特征集
与模型）与正面结果以同等篇幅报告。

**核心发现**（细节与 caveats 见下文）：透明规则能完美捕获严重故障，但
阈值悬崖陡峭（注入故障合并召回率 0.642）；六个运动学特征上的
IsolationForest 在 1.220% 的干净留出标记率下达到 0.745；扩展到 23 个
因果轨迹特征反而*变差*（0.447）；瓶颈自编码器排序能力好（AUC 0.967），
但在固定预算下召回率仅 0.146，因为极端干净轨迹段抬高了其阈值。仅用
训练船舶注入故障监督训练的检测器——逻辑回归（0.978）与
HistGradientBoosting（0.997，交叉验证 0.997 ± 0.005）——能在未见船舶上
近乎完美地区分注入故障族；这是关于这些故障族的证据，不是关于真实
世界异常的证据。第二个冬季日（2024-12-15）证实注入故障召回率可跨日
迁移（HGB 夏→冬 1.000、冬→夏 0.999），但干净标记率不能：冬季校准的
阈值会标记高达 5.5% 的夏季干净航段，标记预算需要按季节重新校准。
更强模型（深层 HGB、ExtraTrees、RandomForest、MLP）、带分割共形
覆盖率的概率校准与延迟分析见下文跨日章节。v1.2.0 新增第三个秋季日
（2024-09-15，203 艘船 / 94,499 个航段）、显式序列/轨迹模型
（因果滞后/汇总特征、一步预测残差、Markov 转移模型与等速物理分数）、
完整的 3x3 同日/跨日协议矩阵、窗口与特征组消融、向秋季迁移的
校准/共形分析，以及地图图件。对监督序列特征而言，诚实的总结以
负结果为主：窗口 8 的序列 HGB（同日 A 召回 0.996）并不优于
当前航段 HGB（0.997；McNemar 不显著），窗口 1 的消融最好
（召回 1.000、标记率 1.226%），更长窗口单调恶化标记率。无监督
序列检测器是互补而非强力：一步残差排序能力好（AUC 0.95-0.98），
但在预算下召回仅 0.54-0.75，跨季节干净标记率最高达 5.7%；
Markov 模型能抓信号中断间隔（0.94-0.98），但按构造对位置跳变
盲视；等速误差完美捕获位置跳变、几乎抓不住其他故障。秋季训练的
阈值在标记率上迁移最好（在其他季节 0.42-1.08%），而夏季/冬季
阈值会标记 2.0-3.4% 的秋季干净航段——每个方向都需要按季节
重新校准，不只是冬到夏。

### 架构

```mermaid
flowchart TD
    DMA["丹麦海事局<br/>每日 AIS 档案（约 550-675 MB zip）<br/>2024-06-15 夏 + 2024-09-15 秋<br/>+ 2024-12-15 冬"]
    DL["download_ais_sample.py<br/>流式解压，约 4% 船舶子采样"]
    CSV[("data/ 样本 CSV<br/>（git 忽略）")]
    AIS["ais_real.py<br/>解析 · 60 秒降采样 · 轨迹段<br/>停留代理 · 规则检测器"]
    FEAT["特征<br/>6 个运动学特征（advanced.py）<br/>23 个因果上下文特征（trajectory_features.py）<br/>205 个序列滞后/汇总特征（sequence_models.py）"]
    RULES["透明规则"]
    UNSUP["无监督<br/>IsolationForest · LOF · OC-SVM · robust-z<br/>自编码器 · 一步预测残差<br/>Markov 转移 · 等速物理分数"]
    SUP["注入故障监督训练<br/>（仅训练船舶）<br/>逻辑回归 · HGB（+深层）· ExtraTrees<br/>RandomForest · MLP · 秩集成<br/>序列 HGB · 序列 MLP"]
    EVAL["评估<br/>留出船舶 · 按船舶 5 折 CV<br/>3x3 同日/跨日矩阵（3 个 DMA 日期）<br/>注入基准 · McNemar + Holm<br/>校准 + 共形 · 消融<br/>延迟分析 · 误差分析 · 地图"]
    OUT["results/*.json + *.md<br/>figures/*.png"]
    SYN["marine_mobility.py + evaluate.py<br/>合成地理围栏 / 徘徊 / 风险原型"]
    CLI["cli.py — marine-mobility<br/>info · download · real · advanced · v2<br/>cross-day · v12 · demo · test<br/>notebooks/demo.ipynb · docs/ · Dockerfile"]

    DMA --> DL --> CSV --> AIS --> FEAT
    FEAT --> RULES & UNSUP & SUP
    RULES & UNSUP & SUP --> EVAL --> OUT
    SYN --> OUT
    CLI -.-> DL & AIS & EVAL
```

| 模块 | 作用 |
|---|---|
| `ais_real.py` | DMA 流式下载、解析、降采样、轨迹段、停留代理、规则检测器 |
| `advanced.py` | 匹配校准的无监督基线、按船型分层船舶划分、注入基准、消融、聚类、bootstrap |
| `trajectory_features.py` | 23 个因果轨迹特征、自编码器、注入故障监督检测器、排名集成、带校验的 `V2Config` |
| `stats_tests.py` | 精确 McNemar 检验、Holm 校正、Wilson 区间、分层分组折分 |
| `calibration.py` | 可靠性分箱、ECE/Brier/对数损失、Platt 与等渗重校准、分割共形集/覆盖率 |
| `latency.py` | 按批量大小的延迟/吞吐分析、拟合计时、模型体积、机器信息 |
| `sequence_models.py` | 因果序列特征（滞后/汇总）、序列 HGB/MLP、一步预测残差、Markov 转移检测器、等速物理分数 |
| `run_real_analysis.py` / `run_advanced_analysis.py` / `run_v2_analysis.py` / `run_cross_day_analysis.py` / `run_v12_analysis.py` | 可复现分析入口，写入 `results/` 与 `figures/`（v12：第三日 3x3 矩阵、序列消融、校准/共形、误差分析、地图图件） |
| `demo.py` + `notebooks/demo.ipynb` | 可运行演示：规则 + 校准 IsolationForest 评分样本（标记航段 CSV）、无数据合成模式、笔记本走读 |
| `docs/methods.md` / `docs/reproducing.md` | 测量设计、防泄漏控制与逐步复现指南 |
| `marine_mobility.py` / `evaluate.py` | 合成原型（仅标准库）：地理围栏、徘徊、异常规则、生物安全风险评分 |
| `cli.py` | 统一 `marine-mobility` 命令，带日志与 JSON 配置 |

## 诚实边界（先读）

> **先说诚实边界。** 下文真实数据结果使用三天免费丹麦 AIS 数据
> （2024 年夏、秋、冬；船舶子采样）。**没有异常真值**，因此标记率不是真实世界的
> 精确率/召回率；唯一带标签的评估是**注入真实轨迹的故障**，并如此标注。
> **不声称任何 GIS、GeoAI 或海洋科学专业能力。** 请勿用于导航、
> 生命安全或执法。原始合成原型在后文说明。

## 真实数据结果（实际运行，2024-06-15 丹麦水域）

**来源与许可。** 丹麦海事局/丹麦应急管理局历史 AIS，免费下载、无需注册，
依据丹麦 PSI 法再利用（须引用 DMA）：
`http://aisdata.ais.dk/2024/aisdk-2024-06-15.zip`（674,788,732 字节）。
每日档案以流式增量解压（`download_ais_sample.py`）；仅保留
`hash(MMSI) % 25 == 0` 的 Class A/B 行（约 4% 船舶，全天轨迹）。
原始/采样数据**不提交**（`data/` 被 git 忽略）；只提交聚合结果。
完整数值：[results/real_results.md](results/real_results.md) 与
[results/real_results.json](results/real_results.json)。

- **样本：** 183 秒扫描 19,279,718 行档案；保留 605,980 条报文；
  经每船 60 秒降采样与 ≥5 个 ping 过滤后：**102,943 条报文、194 艘船、
  102,736 个轨迹段**，2024-06-15T00:00:00Z 至 2024-06-15T23:59:58Z，
  包围盒纬度 53.838..58.053、经度 4.490..18.952（丹麦水域/西波罗的海/
  斯卡格拉克进港航道，DMA 岸站接收范围）。
- **船队构成（每船中间 ping 的船型）：** Pleasure 50、Sailing 48、
  Fishing 24、Cargo 20、Passenger 13、Other 8、Undefined 7、Tanker 6、
  Military 5、Tug 4（前 10）。Class A 63,635 / Class B 39,308 条报文。
- **移动性：** SOG 分位数 p50=0.0 节（一半降采样 ping 静止）、p90=10.7、
  p99=20.4、最大 33.8 节。轨迹段 dt 中位数 64 秒。船舶轨迹距离中位数
  1.1 km（许多船全天系泊），p90 为 209.0 km。
- **停留/靠港代理**（SOG ≤ 0.5 节持续 ≥ 30 分钟；仅速度依据、无港口
  多边形，因此不区分系泊/锚泊/漂移）：**194 艘船中 151 艘共 319 段**，
  时长中位数 3.52 小时，p90 为 23.95 小时。
- **规则检测器**（间隔 ≥ 45 分钟；运动学推算速度 > 35 节或报告与推算
  不匹配 ≥ 12 节；速度跳变；航向跳变——阈值源自合成原型，未用标签调优）：
  **102,736 段中标记 300 段（0.292%）**——gap 141、heading_jump 137、
  kinematic 15、speed_jump 9。
- **无监督机器学习：** IsolationForest（scikit-learn，200 棵树，
  contamination 0.01）作用于轨迹段特征（log dt、推算速度、SOG、
  |SOG 变化|、航向变化、速度不匹配），在半数船舶的 46,449 段上训练。
  标记率**训练船舶 1.001% vs 留出船舶 0.704%**（对半划分稳定性检查）；
  共标记 861 段。与规则重叠低：Jaccard 0.126（130 段被两者标记）——
  模型主要标记与手写规则不同、更宽的一组异常段；没有标签时无法判断
  哪一组"对"。
- **注入异常评估**（故障注入真实航行轨迹；**不是**真实世界准确率；
  干净段标记率：规则 0.292%、ML 0.838%）：位置跳变（约 22 km 瞬移，
  n=200）规则召回 1.000 / ML 1.000；SOG 尖峰（+15 节，n=200）规则
  0.995 / ML 1.000；航向翻转（+180°，n=200）规则 1.000 / **ML 0.300**——
  单独航向变化在特征空间中不够极端，IsolationForest 在 1% contamination
  下抓不住，这是规则与 ML 的具体差异。

**复现：**

```bash
./reproduce.sh                         # 一条命令：固定依赖 + 测试 + 高级分析
.venv/bin/python download_ais_sample.py --date 2024-06-15 --modulus 25  # 流式约 675 MB，约 3 分钟（data/ 为空时）
.venv/bin/python run_real_analysis.py  # 写入 results/real_results.{json,md}
.venv/bin/python run_advanced_analysis.py  # 写入 results/advanced_results.{json,md}
.venv/bin/python -m pytest -q          # 149 个测试（合成 + 真实 + 高级 + v2 + 跨日 + 校准 + 延迟 + 序列 + 演示 + CLI）
.venv/bin/python run_v2_analysis.py     # v2：写入 results/v2_results.{json,md} + figures/
.venv/bin/python download_ais_sample.py --date 2024-09-15 --modulus 25  # 第三个（秋季）日
.venv/bin/python run_v12_analysis.py   # 序列模型 + 三日矩阵 + 地图（或 marine-mobility v12）
marine-mobility demo --synthetic       # 无数据演示；marine-mobility demo --out flagged.csv 评分 6 月样本
```

**真实数据局限：** 一天、一个区域、约 4% 船舶子采样（194 艘——小）；
无异常标签；AIS 字段为广播原样（录入错误/欺骗直接通过，DMA 不保证
正确性）；停留是无港口多边形的速度代理；降采样到 60 秒平滑了短时
机动；阈值为手工设定。若 scikit-learn 不可用，流水线回退到 robust-z
检测器并在结果中标注（上述运行使用 IsolationForest）。

## 高级评估（留出船舶、基线、消融）

上文分析由 `advanced.py` / `run_advanced_analysis.py` 扩展（完整表格：
[results/advanced_results.md](results/advanced_results.md)、
[results/advanced_results.json](results/advanced_results.json)）。
设计：船舶按船型分层划分为不重叠的**训练集（96 艘，52,341 段）与留出集
（98 艘，50,395 段）**，全程种子 42。ML 基线校准到标记相同名义 1.000% 的
训练段（分数分位数阈值），因此差异在于*标记哪些段*；规则保留固定阈值。
注入基准将 4 类故障 × 4 个严重程度施加到留出船舶的**相同配对位置**
（2,366 次注入；每格 n=132-150）。仍然没有真实世界异常真值：留出标记率
是描述性的，召回率/AUC 仅针对注入故障。

### 基线

| 检测器 | 训练标记率 | 留出标记率 | 与规则 Jaccard | 合并注入召回 [95% CI] | 仅最严重召回 |
|---|---:|---:|---:|---:|---:|
| rules | 0.331% | 0.252% | n/a | 0.642 [0.622, 0.663] | 1.000 |
| IsolationForest | 1.001% | 1.220% | 0.099 | 0.745 [0.725, 0.762] | 0.832 |
| LOF (novelty, k=20) | 1.001% | 1.611% | 0.002 | 0.262 [0.243, 0.279] | 0.266 |
| One-Class SVM (RBF) | 1.001% | 2.226% | 0.068 | 0.769 [0.751, 0.785] | 0.919 |
| robust-z (max \|z\|) | 0.995% | 1.508% | 0.006 | 0.336 [0.317, 0.354] | 0.536 |

LOF 与 One-Class SVM 在子采样训练段上训练（20,000 / 10,000；见结果文件）。
按表面读表需谨慎：One-Class SVM 合并注入召回最高，但也标记 2.226% 的
留出段——超过其 1% 校准目标两倍，因此与 IsolationForest（1.220%）不在
同一标记预算下运行。LOF 与 robust-z 在校准阈值下表现差，尽管排序质量
不错（注入 vs 干净 AUC 高达 0.98）：其分数分布被一小批极端真实段主导
（LOF 的 812 个留出标记中 809 个是低速段），使训练第 99 百分位阈值高于
大多数注入故障分数。规则恰相反：每类故障最严重档召回完美，但其下
阈值悬崖陡峭（见下表）。

### 按严重程度的注入异常基准（召回率）

| 故障:严重程度 | n | rules | IsolationForest | LOF | One-Class SVM | robust-z |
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

规律：位置跳变对每个检测器都容易，哪怕 2.2 km（推算速度/不匹配特征
饱和）。航向变化是 ML 检测器最难的故障——IsolationForest 即使 +180°
召回也只有 0.487，因为单次大航向变化在 6 特征空间中不极端——而航向
规则完美捕获 ≥120° 翻转、几乎完全漏掉 ≤60°。信号中断间隔同理：规则
恰在 45 分钟阈值开启，ML 召回随间隔长度渐增。阈值扫描（完整表在结果
文件）：将 IsolationForest 目标率从 1% 提到 3%，合并召回 0.745 → 0.892、
仅最严重召回达 1.000，代价是 3.506% 留出标记率——明确的标记预算/召回
权衡，不是免费收益。

### 消融

特征集（IsolationForest，相同校准）：

| 特征集 | 留出标记率 | 合并召回 | 按类召回（位置/SOG/航向/间隔） |
|---|---:|---:|---|
| full_6 | 1.220% | 0.745 | 1.000/0.997/0.280/0.700 |
| no_course | 1.064% | 0.707 | 1.000/1.000/0.060/0.770 |
| no_dt | 1.393% | 0.657 | 1.000/0.977/0.268/0.366 |
| kinematics_only (log dt, implied, mismatch) | 0.802% | 0.711 | 1.000/0.838/0.027/0.995 |
| speed_only | 1.385% | 0.371 | 0.113/0.998/0.113/0.251 |
| implied_mismatch_only | 0.778% | 0.557 | 1.000/0.898/0.053/0.258 |

去掉航向特征使航向翻转召回崩溃（0.280 → 0.060），去掉 log-dt 使间隔
召回大致减半（0.700 → 0.366），证实这些特征承载各自故障；仅运动学
特征以更低标记率保留大部分合并召回（0.711），但对航向翻转盲视（0.027）。

规则阈值逐个变化（默认：间隔 45 分钟、不匹配 12 节、航向 70°、速度
跳变 8 节）：放宽任一阈值——间隔 30 分钟、航向 50° 或速度跳变 5 节——
合并注入召回从 0.642 升至 0.698-0.704，留出标记率从 0.252% 升至
0.284-0.341%；收紧阈值则大致成比例地损失召回。因此默认阈值在此基准上
偏保守而非召回最优——这是仅关于注入故障的陈述。

### 误差分析、聚类、不确定性

- **被标记段类别**（启发式候选解释，非已验证误报；首匹配顺序见
  `advanced.categorize_segment`）：规则标记多为航行中急转（48/127）与
  长时静止间隔（40/127）。IsolationForest 标记更宽——228/615 为
  "other"、156 低速、117 高速航行，集中于 Passenger/HSC/Sailing 船舶。
  One-Class SVM 标记以高速航行为主（445/1,122；仅 HSC 船就 452）。
  LOF（809/812 低速）与 robust-z（563/760 低速）主要标记慢速/静止抖动，
  这解释了其在校准阈值下注入故障召回差。
- **行为聚类**（标准化船舶级特征上的 KMeans，全部 194 艘；轮廓系数
  扫描 k=2..6，最佳 k=4，轮廓系数 0.522，其他 4 个种子下种子稳定性
  ARI 1.0）：97 艘基本全天静止（停留中位数 23.94 小时，多为
  Pleasure/Sailing/Fishing）；19 艘快速长距离船（航行 SOG 中位数
  12.5 节、无停留，多为 Cargo/Tanker）；49 艘混合日间活动船（航行
  SOG 中位数 6.9 节、停留中位数 2.74 小时）；29 艘稀疏报告静止船
  （停留中位数 2.15 小时、ping 少）。聚类描述是一天行为的事后标签，
  不是已验证的船舶类别。
- **Bootstrap 置信区间**（1,000 次留出船舶整群重采样）：留出标记率
  95% CI 很宽——规则 0.252% [0.151%, 0.377%]、IsolationForest
  1.220% [0.672%, 1.874%]、One-Class SVM 2.226% [0.973%, 4.375%]——
  因为轨迹段在船内强相关，少数船舶贡献许多标记。注入配对 bootstrap：
  IsolationForest 合并召回比规则高 0.102 [0.079, 0.126]；LOF 与
  robust-z 分别落后规则 0.381 与 0.307（CI 见结果文件）。

**复现高级分析**（种子 42，`requirements.txt` 固定依赖：numpy 2.5.5、
scipy 1.18.1、scikit-learn 1.10.0、pytest 9.2.0、Python 3.12）：

```bash
./reproduce.sh   # 一条命令：venv + 固定依赖 + 测试 + 高级运行
                 #（data/ 为空时先下载 DMA 样本）
# 或，已有缓存样本时：
make setup && make reproduce
```

**打包与 CLI。** `pyproject.toml`（setuptools、固定依赖、ruff/mypy/pytest
配置）安装 `marine-mobility` 控制台脚本：
`marine-mobility info|download|real|advanced|v2|cross-day|test`，带结构化日志
与容器化测试用的 `Dockerfile`，
（`--log-level`）与 v2 流水线 JSON 配置（`--config config.example.json`，
按 `V2Config` 校验）。`make lint`、`make typecheck`、`make coverage`、
`make v2` 在本地覆盖质量门（ruff、mypy、测试）。

## V2：扩展轨迹特征、更强检测器、按船舶分组交叉验证

`trajectory_features.py` + `run_v2_analysis.py` 在同一真实 DMA 样本、
与上文高级分析相同的最终留出船舶划分（96 训练 / 98 留出船舶、
留出船舶 2,366 次注入故障）上增加第二层建模，
并做按**船舶**分组的 5 折交叉验证（分层分组折分：
任何一折两侧都不出现同一艘船）。完整表格：
[results/v2_results.md](results/v2_results.md)、
[results/v2_results.json](results/v2_results.json)。

**特征（23 个，因果）。** 原 6 个轨迹段特征，加上派生量（log 距离、
加速度、转弯率、推算/报告速度比、缺失值标记；速率按物理界限缩尾）
与仅来自同船前 5 个轨迹段的滚动上下文（SOG 均值/标准差、航向变化
均值/最大值、相对上下文的 dt 比、静止比例）。不使用未来 ping，
也不使用全轨迹船舶统计，因此特征化可在线运行。

**检测器，匹配预算。** 每个 ML 检测器都校准到标记相同名义 1.000% 的
干净训练段。† 逻辑回归与 HistGradientBoosting **仅用训练船舶的注入
故障监督训练**，在不重叠船舶的注入上评估；其召回率衡量对*这些注入
故障类型*的检测，不是真实世界异常，也不会原样迁移到训练中不存在的
故障类型。自编码器是无监督瓶颈 MLP（16-4-16），作用于稳健缩放特征，
训练时缩尾、评分时不缩尾，以免注入极端值被封顶。集成通过干净训练
经验 CDF 对 HGB 与逻辑回归做排名平均。

| 检测器 | 干净留出标记率 | 合并注入召回 [95% CI] | 仅最严重召回 | AUC（注入 vs 干净） |
|---|---:|---:|---:|---:|
| 规则 | 0.252% | 0.642 [0.622, 0.663] | 1.000 | 0.820 |
| IsolationForest（6 特征） | 1.220% | 0.745 [0.725, 0.762] | 0.832 | 0.988 |
| IsolationForest（23 特征） | 0.788% | 0.447 [0.425, 0.467] | 0.560 | 0.977 |
| 自编码器（MLP 瓶颈） | 0.268% | 0.146 [0.131, 0.162] | 0.258 | 0.967 |
| 逻辑回归 † | 1.343% | 0.978 [0.973, 0.984] | 1.000 | 0.997 |
| HistGradientBoosting † | 1.550% | 0.997 [0.995, 0.999] | 1.000 | 0.999 |
| 排名集成（HGB+LR） | 1.458% | 0.989 [0.984, 0.993] | 1.000 | 0.999 |

### 按船舶 5 折交叉验证（均值 ± 标准差）

| 检测器 | 干净标记率 | 合并注入召回 | AUC |
|---|---:|---:|---:|
| 规则 | 0.303% ± 0.128% | 0.640 ± 0.008 | 0.818 ± 0.004 |
| IsolationForest（6 特征） | 0.921% ± 0.424% | 0.675 ± 0.047 | 0.987 ± 0.002 |
| IsolationForest（23 特征） | 1.013% ± 0.515% | 0.330 ± 0.073 | 0.974 ± 0.007 |
| 自编码器（MLP 瓶颈） | 1.499% ± 1.046% | 0.416 ± 0.110 | 0.934 ± 0.014 |
| 逻辑回归 † | 1.036% ± 0.413% | 0.978 ± 0.014 | 0.998 ± 0.001 |
| HistGradientBoosting † | 1.120% ± 0.276% | 0.997 ± 0.005 | 1.000 ± 0.000 |
| 排名集成（HGB+LR） | 1.085% ± 0.314% | 0.997 ± 0.002 | 0.999 ± 0.000 |

两个负结果与头条同样有信息量：23 个扩展特征上的 IsolationForest
*差于*原 6 特征（最终召回 0.447 vs 0.745；CV 0.330 ± 0.073 vs
0.675 ± 0.047），因为新增上下文维度稀释了运动学极端值的隔离；
自编码器对注入故障排序良好（AUC 0.967，CV 0.934 ± 0.014），但在
校准 1% 预算下召回仅 0.146，因为极端干净训练段的长尾把其重构误差
阈值抬到大多数注入故障之上——与高级分析中 LOF/robust-z 相同的
阈值长尾失效。特征数量与排序质量本身不保证固定标记预算下的检测。

![按注入故障类与严重程度的召回](figures/recall_by_severity.png)

![按船舶交叉验证](figures/cv_by_vessel.png)

![标记预算 vs 注入召回](figures/flag_rate_vs_recall.png)

配对精确 McNemar 检验（相对规则，相同注入，6 次比较 Holm 校正）：0.05 水平显著的检测器为 IsolationForest（6 特征）、IsolationForest（23 特征）、自编码器（MLP 瓶颈）、逻辑回归 †、HistGradientBoosting †、排名集成（HGB+LR）。效应量（召回差）与不一致对计数见 [results/v2_results.md](results/v2_results.md)。

配对精确 McNemar 检验（相对 IsolationForest（6 特征），相同注入，6 次比较 Holm 校正）：0.05 水平显著的检测器为 规则、IsolationForest（23 特征）、自编码器（MLP 瓶颈）、逻辑回归 †、HistGradientBoosting †、排名集成（HGB+LR）。效应量（召回差）与不一致对计数见 [results/v2_results.md](results/v2_results.md)。

### 误差分析（最终划分）

HistGradientBoosting 按故障类召回：position_jump 1.000（n=600）、sog_spike 1.000（n=600）、course_flip 0.988（n=600）、dropout_gap 1.000（n=566）。
剩余漏检与干净标记按启发式类别、船型、速度区间的构成，以及阈值扫描
（0.5%-3% 标记预算）见 `results/v2_results.json`（`error_analysis`）；
干净标记仍只是候选解释，不是已验证误报。

![HGB 召回热图](figures/hgb_error_heatmap.png)

HistGradientBoosting 置换重要性（ROC-AUC 下降，留出干净 + 注入段）：`sog0_kn` 0.028、`mismatch_kn` 0.022、`cog_change_deg` 0.014、`log_dist_km` 0.008、`abs_sog_delta` 0.006。

![特征重要性](figures/feature_importance.png)

诚实解读这些数值：注入故障监督检测器*对其训练过的注入故障族*接近
天花板；这是特征能在未见船舶上区分这些故障与干净段的证据，不是
关于真实异常、欺骗或基准外故障类型的证据。无监督检测器与规则仍是
无标注部署的相关比较对象，其留出标记率仅为描述性。

---

## 跨日泛化、更强模型、校准与延迟（v1.1.0）

第二个免费 DMA 日期——**2024-12-15（冬季）**，距 2024-06-15 夏季日六个月——
检验检测器在同一区域跨时间、跨季节的迁移能力。相同的确定性约 4% 船舶子样本
（`hash(MMSI) % 25 == 0`）：扫描归档 15,538,054 行，保留 524,067 条消息；
60 秒降采样与 >=5 点过滤后，**100 艘船、68,101 个航段**（6 月为 194 艘船 /
102,736 个航段——冬季样本中休闲/帆船大幅减少：渔船 21、休闲 16、货船 15、
客船 12、帆船 8；SOG p50/p90/p99 = 0.0/11.8/19.3 节，最大 23.0 节；
162 次停留，时长中位数 2.67 小时；范围 lat 53.594..58.090，
lon 3.349..16.298）。70 个 MMSI 在两天都出现。两天干净航段的逐特征分布
偏移不大但真实存在（两样本 KS 统计量最大：`ctx_mean_log_dt` 0.131、
`log_dt_s` 0.104、`cog_missing` 0.088——报告间隔与航向可用性偏移最大）。

**协议。** 四个船舶不相交的评估，相同的名义 1% 干净训练标记预算，
每个含 2,359–2,376 个注入故障：同日 A（6 月）、同日 B（12 月）、
**跨日 A→B**（在 6 月训练船舶上拟合与校准；在 MMSI *不在* 6 月训练集中的
12 月船舶上测试——67 艘船、44,215 个航段）与**跨日 B→A**（反向；
162 艘测试船、77,862 个航段）。检测器集新增更深的 HGB 变体
（63 叶、lr 0.04、L2）、ExtraTrees 与 RandomForest（各 400 棵树）、
MLP 分类器（128-64），以及深层 HGB + ExtraTrees + 逻辑回归的秩集成。
完整表格、逐格召回率与相对 HGB 的 McNemar 检验见
[results/cross_day_results.md](results/cross_day_results.md)、
[results/cross_day_results.json](results/cross_day_results.json)。

合并注入故障召回率 / 干净测试标记率：

| 检测器 | 同日 A | 同日 B | 跨日 A→B | 跨日 B→A |
|---|---:|---:|---:|---:|
| 规则 | 0.642 / 0.252% | 0.628 / 0.143% | 0.626 / 0.111% | 0.630 / 0.331% |
| IsolationForest（6 特征） | 0.745 / 1.220% | 0.804 / 0.478% | 0.692 / 0.391% | 0.747 / 2.102% |
| 逻辑回归 † | 0.978 / 1.343% | 0.986 / 0.731% | 0.991 / 0.595% | 0.986 / 1.793% |
| HistGradientBoosting † | 0.997 / 1.550% | 0.999 / 0.582% | **1.000 / 0.816%** | 0.999 / 2.531% |
| 深层 HGB † | 0.997 / 1.526% | 1.000 / 0.609% | **1.000 / 0.658%** | 0.999 / 2.569% |
| ExtraTrees † | 0.998 / 2.643% | 1.000 / 2.679% | 1.000 / 0.934% | 1.000 / 5.435% |
| RandomForest † | 0.999 / 2.403% | 1.000 / 3.389% | 1.000 / 1.205% | 1.000 / 5.487% |
| MLP 分类器 † | 0.974 / 1.470% | 0.985 / 0.446% | 0.993 / 0.563% | 0.993 / 1.602% |
| 秩集成（强） † | 0.990 / 1.687% | 0.988 / 0.757% | 0.995 / 0.681% | 0.995 / 2.293% |

† 仅在源日训练船舶的注入故障上监督训练。

诚实解读：

- **注入故障召回率可跨日迁移**（监督检测器：HGB A→B 1.000、B→A 0.999；
  AUC 四舍五入 1.000/1.000）——这是关于这些故障类型在季节偏移下的证据，
  仍不是关于真实世界异常的证据。
- **干净标记率不能对称迁移。** 冬季训练的检测器标记了 1.6–5.5% 的夏季
  干净航段（名义预算 1%）：夏季交通更多样，冬季校准的阈值对它太紧。
  夏→冬标记率保持在预算内或以下（0.56–1.21%）。部署需要按季节
  （或滚动）重新校准标记预算；只看召回率会掩盖这一点。
- **更强不等于全面更好。** ExtraTrees/RandomForest 召回率达
  0.998–1.000，但其离散投票分数使 1% 分位数阈值不稳定，干净标记率
  严重超标（B→A 高达 5.487%），模型 13–37 MB、单条延迟约 316 ms。
  深层 HGB 跨日召回率与 HGB 相同、标记率略低；MLP 同日最弱
  （0.974–0.985），但延迟/体积仅次于逻辑回归。相对 HGB 的配对
  McNemar 检验（Holm 校正）：深层 HGB、ExtraTrees、RandomForest
  在所有协议中与 HGB 无显著差异；规则、IsolationForest、逻辑回归、
  MLP 与集成在所有协议中显著低于 HGB。

![同日与跨日召回率](figures/cross_day_recall.png)

### 校准与共形不确定性

检测器概率只在给定发生率下有意义，因此校准在构造的航段集上测量：
**注入航段占 25%（人为设定；不是真实世界异常率）**。三个检测器在
65 艘 6 月训练船上重新拟合，在 31 艘不相交的校准船上重新校准
（Platt / 等渗）并构建共形集，然后在 6 月留出船舶（A）与 12 月跨日
船舶（B）上测量，每集约 16.6k 个航段：

| 检测器 | 变体 | ECE A | ECE B | Brier A | Brier B | 90% 共形覆盖 A | B | B 平均集大小 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 逻辑回归 | 原始 | 0.0157 | 0.0180 | 0.0186 | 0.0094 | 0.914 | 0.905 | 0.909 |
| 逻辑回归 | Platt | 0.0244 | 0.0379 | 0.0211 | 0.0154 | 0.911 | 0.928 | 0.930 |
| 逻辑回归 | 等渗 | 0.0028 | 0.0101 | 0.0179 | 0.0081 | 0.896 | 0.910 | 0.912 |
| HistGradientBoosting | 原始 | 0.0071 | 0.0016 | 0.0083 | 0.0024 | 0.853 | 0.914 | 0.914 |
| HistGradientBoosting | Platt | 0.0027 | 0.0018 | 0.0073 | 0.0024 | 0.862 | 0.909 | 0.909 |
| HistGradientBoosting | 等渗 | 0.0031 | 0.0017 | 0.0075 | 0.0026 | 0.931 | 0.973 | 0.973 |
| ExtraTrees | 原始 | 0.0170 | 0.0086 | 0.0097 | 0.0030 | 0.893 | 0.955 | 0.955 |
| ExtraTrees | Platt | 0.0036 | 0.0020 | 0.0078 | 0.0025 | 0.892 | 0.955 | 0.955 |
| ExtraTrees | 等渗 | 0.0053 | 0.0028 | 0.0085 | 0.0028 | 0.903 | 0.963 | 0.963 |

在此发生率下原始分数已相当校准（ECE 0.002–0.018）；等渗重校准对
逻辑回归帮助最大（A 上 ECE 0.0157→0.0028），Platt 对 ExtraTrees/HGB
在 A 上有帮助但*损害*逻辑回归——重校准不是免费的收益，必须逐检测器
验证。90% 分割共形集在同日留出船舶上覆盖 0.853–0.931（HGB 原始分数
覆盖不足：航段在船舶内聚集，可交换性只是近似），跨日覆盖
0.905–0.973，平均集大小 < 1（多数为单元素集，部分为空集）。
95% 目标覆盖率与逐类别覆盖率见 JSON。

![校准曲线](figures/calibration_curves.png)

### 延迟与模型体积

A→B 检测器在 12 月航段上的墙钟计时（共享 4-CPU 云 VM；仅数量级，
机器信息记录在 JSON 中）。特征提取约 2,337 航段/秒（428 µs/航段，
纯 Python），是除树集成外所有检测器的流式瓶颈：

| 检测器 | 拟合（秒） | 模型体积 | 单条中位延迟 | 批量 4096 吞吐 |
|---|---:|---:|---:|---:|
| 规则 | n/a | n/a | 0.001 ms | 330,910 航段/秒 |
| IsolationForest（6 特征） | 12.5 | 2.24 MB | 90.1 ms | 11,830 航段/秒 |
| 逻辑回归 | 5.3 | <0.01 MB | 0.53 ms | 2,456,730 航段/秒 |
| HistGradientBoosting | 17.2 | 0.57 MB | 5.27 ms | 41,774 航段/秒 |
| 深层 HGB | 33.0 | 1.22 MB | 5.72 ms | 19,795 航段/秒 |
| ExtraTrees | 31.4 | 37.12 MB | 317 ms | 5,677 航段/秒 |
| RandomForest | 83.9 | 12.71 MB | 316 ms | 6,259 航段/秒 |
| MLP 分类器 | 202.2 | 0.28 MB | 0.32 ms | 267,016 航段/秒 |
| 秩集成（强） | 22.3 | n/a | 509 ms | 3,412 航段/秒 |

单条延迟被树集成的单次调用开销主导（90–509 ms）——不批量处理则不适合
逐消息流式评分——而逻辑回归与 MLP 单航段评分约 0.3–0.5 ms。拟合时间
包含共享 CPU 竞争、逐次运行有波动；排序（逻辑回归 ≪ HGB <
ExtraTrees < RandomForest ≪ MLP 训练）是持久的部分。

![按批量大小的评分吞吐](figures/latency_throughput.png)

**复现：**

```bash
.venv/bin/python download_ais_sample.py --date 2024-12-15 --modulus 25  # 流式下载约 547 MB
.venv/bin/python run_cross_day_analysis.py  # 写入 results/cross_day_results.{json,md} 与 figures
# 或：marine-mobility cross-day [--quick]
docker build -t marine-mobility-analytics . && docker run --rm marine-mobility-analytics  # 容器内跑测试
```


## 序列模型、第三日（秋季）与地图（v1.2.0）

v1.2.0 新增第三个免费 DMA 日期——**2024-09-15（秋季）**——以及
显式的序列/轨迹建模层（`sequence_models.py`，运行入口
`run_v12_analysis.py`）。同一区域、相同的确定性约 4% 船舶子样本
（`hash(MMSI) % 25 == 0`）：扫描归档 19,241,938 行，保留
605,710 条消息；60 秒降采样与 >=5 点过滤后，**203 艘船、
94,499 个航段**（船队构成：休闲 54、帆船 49、渔船 30、货船 18、
客船 11——与夏季一样以休闲/帆船为主，不同于冬季；
SOG p50/p90/p99 = 0.0/10.6/20.1 节，广播最大值 51.4 节；
257 次停留，时长中位数 4.65 小时；范围 lat 53.579..59.412、
lon 3.333..18.284）。与其他采样日的 MMSI 重叠：103 艘也出现在
6 月，73 艘出现在 12 月（6 月/12 月重叠 70 艘）。6 月与秋季的
逐特征分布偏移同样不大（两样本 KS 最大：`implied_over_sog` 与
`implied_kn` 0.118，`log_dist_km` 0.112）。

![各采样日 AIS 交通密度](figures/map_traffic_density.png)

**序列特征与模型。** 每个航段有 205 个因果特征：23 个扩展特征
（`current` 组）、前 8 个航段各自的原始 13 特征向量（`lags` 组），
以及前 8 个原始向量的滚动均值/标准差/最大值/EWMA 加
当前减上下文差值/z 分数（`summary` 组）。因果性有单元测试
（修改更晚的航段不能改变更早的特征行）。检测器均在相同的名义
1% 干净训练标记预算下比较：

- **序列 HGB / 序列 MLP**（64-32）——仅用训练船舶注入故障监督
  训练，与 v2 监督检测器相同。
- **一步预测残差**（无监督）——多输出 HGB（或 ridge）回归器仅从
  *严格过去*的上下文预测当前航段的六个基础运动学特征；汇总
  diff/z 列被排除，因为它们是当前航段的函数、会泄漏预测目标
  （同样有单元测试）。分数为按稳健逐目标尺度标准化的均方残差；
  尺度与阈值在回归器未拟合的留出 20% 行划分上校准。
- **Markov 转移**（无监督）——80 个离散状态（速度区间 x 转弯
  区间 x 间隔区间）上的一阶 Markov 链；分数为转移概率的负对数。
  状态按设计不含推算速度/不匹配信息。
- **等速物理分数**（无拟合参数）——相对前一航段的速度向量
  误差（节）。
- **秩集成**（序列 HGB + 序列 MLP + 一步残差），以及 v2 参考
  检测器（规则、IsolationForest-6、当前航段 HGB）。

**协议。** 检测器按源日各拟合一次（仅训练船舶），在同日与另外
两天评估——共 9 个协议，每个含 2,358-2,377 个注入故障，跨日
测试船舶排除所有源日训练 MMSI。完整表格、逐格召回率、相对序列
HGB 的 McNemar 检验、误差分析、漂移、校准与延迟细节见
[results/v12_results.md](results/v12_results.md)、
[results/v12_results.json](results/v12_results.json)。

合并注入故障召回率 / 干净测试标记率，同日：

| 检测器 | 同日 A（夏） | 同日 B（冬） | 同日 C（秋） |
|---|---:|---:|---:|
| 规则 | 0.642 / 0.252% | 0.628 / 0.143% | 0.634 / 0.545% |
| IsolationForest（6 特征） | 0.745 / 1.220% | 0.804 / 0.478% | 0.619 / 1.146% |
| HistGradientBoosting †（当前 23） | 0.997 / 1.550% | 0.999 / 0.582% | 0.999 / 0.944% |
| 序列 HGB †（窗口 8） | 0.996 / 1.675% | 0.999 / 0.695% | 0.998 / 1.081% |
| 序列 MLP † | 0.955 / 1.550% | 0.994 / 0.719% | 0.977 / 0.999% |
| 一步预测残差 | 0.627 / 1.953% | 0.754 / 2.884% | 0.588 / 1.400% |
| 一步预测残差（ridge） | 0.603 / 1.125% | 0.664 / 0.659% | 0.585 / 1.528% |
| Markov 转移 | 0.564 / 1.639% | 0.572 / 1.589% | 0.413 / 1.402% |
| 等速物理分数 | 0.346 / 1.101% | 0.335 / 0.722% | 0.338 / 1.268% |
| 秩集成（序列）† | 0.944 / 1.834% | 0.971 / 1.001% | 0.939 / 1.029% |

跨日（源 -> 目标）：

| 检测器 | A->B | A->C | B->A | B->C | C->A | C->B |
|---|---:|---:|---:|---:|---:|---:|
| 规则 | 0.626 / 0.111% | 0.632 / 0.481% | 0.630 / 0.331% | 0.633 / 0.478% | 0.630 / 0.333% | 0.625 / 0.115% |
| IsolationForest（6 特征） | 0.692 / 0.391% | 0.692 / 2.091% | 0.747 / 2.102% | 0.745 / 3.481% | 0.608 / 0.478% | 0.650 / 0.188% |
| HistGradientBoosting † | 1.000 / 0.816% | 0.998 / 2.022% | 0.999 / 2.531% | 0.996 / 3.092% | 0.997 / 1.019% | 0.997 / 0.420% |
| 序列 HGB † | 1.000 / 0.789% | 0.997 / 2.165% | 0.999 / 2.510% | 0.997 / 3.373% | 0.996 / 0.947% | 0.998 / 0.500% |
| 序列 MLP † | 0.998 / 0.679% | 0.966 / 1.815% | 0.986 / 1.413% | 0.981 / 2.172% | 0.986 / 0.797% | 0.981 / 0.436% |
| 一步预测残差 | 0.554 / 0.369% | 0.586 / 2.420% | 0.735 / 4.929% | 0.709 / 5.738% | 0.560 / 0.765% | 0.542 / 0.243% |
| Markov 转移 | 0.618 / 1.070% | 0.542 / 1.546% | 0.557 / 1.917% | 0.554 / 1.713% | 0.438 / 1.351% | 0.377 / 0.968% |
| 等速物理分数 | 0.305 / 0.443% | 0.337 / 1.625% | 0.343 / 1.778% | 0.377 / 2.648% | 0.307 / 0.737% | 0.293 / 0.344% |
| 秩集成（序列）† | 0.940 / 0.622% | 0.928 / 2.066% | 0.960 / 3.460% | 0.947 / 4.187% | 0.946 / 1.096% | 0.947 / 0.411% |

† 仅在源日训练船舶的注入故障上监督训练。

诚实解读：

- **监督序列特征并不优于当前航段。** 窗口 8 的序列 HGB 在每个
  协议中与当前航段 HGB 统计上不可区分（配对 McNemar，Holm
  p = 0.38-0.55），且通常标记略多的干净交通。注入故障从被触及
  航段本身已经可分；八个航段的上下文主要增加方差。下文窗口
  消融表明有用的上下文很短。
- **注入召回仍可迁移；标记率仍不能。** 序列 HGB 在九个协议中
  召回 0.996-1.000，但干净标记率在 0.50-3.37% 之间。秋季是最
  难的目标：夏季训练阈值标记 2.165% 的秋季干净航段，冬季训练
  标记 3.373%，而秋季训练阈值迁移最好（夏季 0.947%、冬季
  0.500%）。每个方向都需要按季节重新校准。序列 MLP 召回略低
  （0.955-0.998），但跨日标记率持续更低（例如 B->A 为 1.413%，
  序列 HGB 为 2.510%）。
- **无监督序列检测器是互补而非强力。** 一步残差对注入故障排序
  良好（AUC 0.953-0.980），几乎完美捕获位置跳变与 SOG 尖峰，但
  在预算下召回仅 0.54-0.75，对航向翻转近乎盲视（0.003-0.243；
  航向变化残差被六个标准化目标稀释），且标记率跨季节膨胀最
  严重（冬->秋 5.738%）。ridge 残差召回略低、标记率通常更低。
  Markov 模型恰相反：信号中断间隔召回 0.94-0.98，位置跳变
  召回 0.000-0.047（瞬移时报告 SOG 不变，且状态无推算速度项
  ——按构造如此）。等速误差以 1.000 捕获位置跳变、几乎抓不住
  其他故障（合并 0.29-0.38）。同日 A 没有无监督检测器在合并
  召回上优于 IsolationForest-6（0.745，标记率 1.220%）。
- **秩集成被最弱成员拖累。** 将序列 HGB/MLP 的秩与残差检测器
  平均得到 0.928-0.971 召回，在所有协议中显著低于序列 HGB
  （Holm p < 0.001）——在固定标记预算下，把强监督检测器与弱
  无监督检测器集成不是免费收益。

![同日与跨日协议](figures/sequence_protocols.png)

![同日 A 按故障类与严重程度的注入召回](figures/sequence_recall_by_severity.png)

### 消融（同日 A，序列 HGB）

| 窗口（前序航段数） | 维度 | 干净标记率 | 合并召回 | AUC |
|---:|---:|---:|---:|---:|
| 0（仅当前） | 23 | 1.550% | 0.997 | 0.999 |
| 1 | 114 | 1.226% | 1.000 | 1.000 |
| 3 | 140 | 1.228% | 0.997 | 1.000 |
| 5 | 166 | 1.462% | 0.997 | 1.000 |
| 8 | 205 | 1.675% | 0.996 | 0.999 |
| 12 | 257 | 1.689% | 0.995 | 0.999 |

| 特征组（窗口 8） | 维度 | 干净标记率 | 合并召回 |
|---|---:|---:|---:|
| 仅当前 | 23 | 1.550% | 0.997 |
| 当前+滞后 | 127 | 1.685% | 0.997 |
| 当前+汇总 | 101 | 1.665% | 0.996 |
| 滞后+汇总（无当前） | 182 | 1.796% | 0.995 |
| 全部组 | 205 | 1.675% | 0.996 |

一个前序航段就够了：窗口 1 达到召回 1.000（四类故障全部）且
标记率最低，每个更长窗口都以标记率换取零召回收益——与 v2 中
IsolationForest 的上下文稀释模式相同。窗口 8 时没有特征组占优；
即使没有当前航段，滞后+汇总召回也有 0.995，因为故障同样污染
下一航段的上下文。Markov 平滑 alpha 单调地以召回换标记率
（alpha 0.1：0.571 / 1.657%；alpha 10：0.505 / 1.375%）。

![序列消融](figures/sequence_ablation.png)

### 向秋季迁移的校准与共形

与 v1.1.0 相同设计（拟合/校准/测试船舶不相交，**25% 人为注入
发生率**），对象为序列分类器，在 6 月留出船舶（A）与秋季跨日
船舶（C）上测试：

| 检测器 | 变体 | ECE A | ECE C | Brier A | Brier C | 90% 共形覆盖 A | C | C 平均集大小 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 序列 HGB | 原始 | 0.0079 | 0.0053 | 0.0088 | 0.0069 | 0.843 | 0.843 | 0.843 |
| 序列 HGB | Platt | 0.0024 | 0.0063 | 0.0070 | 0.0070 | 0.851 | 0.820 | 0.820 |
| 序列 HGB | 等渗 | 0.0026 | 0.0073 | 0.0071 | 0.0074 | 0.875 | 0.880 | 0.880 |
| 序列 MLP | 原始 | 0.0103 | 0.0127 | 0.0167 | 0.0168 | 0.876 | 0.857 | 0.864 |
| 序列 MLP | Platt | 0.0041 | 0.0114 | 0.0160 | 0.0166 | 0.876 | 0.858 | 0.864 |
| 序列 MLP | 等渗 | 0.0055 | 0.0113 | 0.0163 | 0.0168 | 0.913 | 0.907 | 0.916 |

重校准改善同日 ECE（序列 HGB Platt 0.0079 -> 0.0024），但不改善
秋季 ECE（原始已低）。90% 分割共形集对序列 HGB 在两个季节都
覆盖不足（0.820-0.880；航段在船舶内聚集，可交换性只是近似），
而等渗重校准的序列 MLP 覆盖接近目标（同日 0.913、秋季 0.907）。

![序列分类器校准曲线](figures/calibration_sequence.png)

### 误差分析与延迟

同日 A，序列 HGB 仅漏检 2,366 次注入中的 10 次（5 次 +30 度
航向翻转、5 次信号中断间隔）；其 844 个干净标记多为启发式
"other"（667），集中于客船（281）、帆船（190）与休闲船（130）
——只是候选解释，不是已验证误报。一步残差的漏检以航向翻转
（882 次中 519 次）与间隔（356 次）为主；其干净标记以高速
航行为主（984 个中 445 个；仅 HSC 船 464 个），与高级分析中
One-Class SVM 的失效形态相同。Markov 漏检以位置跳变为主
（600 次中 576 次），干净标记以低速抖动为主（826 个中 571 个）。
各协议完整构成见 JSON（`error_analysis`）。

![干净航段标记的空间分布](figures/map_flagged_segments.png)

延迟（A 日模型包，共享云 VM；仅数量级）：序列特征提取约
3,200 航段/秒（312 µs/航段，23 个扩展特征约 3,886 航段/秒），
仍是流式瓶颈。单条评分：序列 MLP 0.47 ms，序列 HGB 4.69 ms
（0.72 MB），一步残差 81 ms（六个 HGB 回归器，2.83 MB；ridge
变体 1.15 ms、13 KB），秩集成 155 ms。批量 4096 吞吐：序列
MLP 约 315k 航段/秒，序列 HGB 约 41k，残差约 6.9k。

**复现：**

```bash
.venv/bin/python download_ais_sample.py --date 2024-09-15 --modulus 25  # 流式下载约 672 MB
.venv/bin/python run_v12_analysis.py  # 写入 results/v12_results.{json,md} + figures
# 或：marine-mobility v12 [--quick] [--window 1]
```

## 演示、笔记本与文档

```bash
marine-mobility demo --synthetic        # 合成原型，无需数据
marine-mobility demo --out flagged.csv  # 规则 + 校准 IsolationForest
                                        # 评分 6 月样本；标记航段 CSV
```

`notebooks/demo.ipynb` 交互式走读同一演示（评分、一次注入故障、
标记航段地图）。[`docs/methods.md`](docs/methods.md) 记录测量设计
与防泄漏控制；[`docs/reproducing.md`](docs/reproducing.md) 是逐步
复现指南（一条命令 `./reproduce.sh`、Makefile 目标、Docker、
质量门）。演示中的标记率是人工复核工作量，不是准确率——仍然
没有异常真值。

## 合成原型（原始）

纯 Python（仅标准库）海事轨迹分析研究原型，运行在虚构沿海海域的合成
类 AIS 数据上：地理围栏入侵（含轨迹段穿越检测）、徘徊、速度/航向/
间隔/运动学异常规则，以及加性生物安全风险评分。干净合成场景的满分
反映生成场景的可分性，证明流水线一致性，**不**证明真实世界检测准确率。

## 架构与规则

所有阈值位于单一冻结 dataclass（`DetectorConfig`）中，每个检测器通过
非变异排序（`sort_pings`）接受时间无序 ping。几何使用球面点辅助函数
（`haversine_km`、`bearing_deg`、`destination`）与局部等距圆柱切平面
投影，在这些虚构海域的数公里尺度足够（不是权威 GIS 库）。

| 检测器 | 规则概要（`DetectorConfig` 默认值） |
|---|---|
| `incursion` | 在保护区内连续停留（支持多边形孔、确定性边界检查、可选缓冲 `geofence_buffer_km=0.0`），加**轨迹段穿越**检查（`use_segment_crossing=True`），捕获稀疏切角与穿越海域的黑障。 |
| `loitering` | 在保护区内 `>= 40 分钟`，间隔 `> 45 分钟` 时中断，空间紧凑半径 `<= 2.0 km`（拒绝慢速匀速穿越），可选推算速度通道（`use_implied_speed=True`）捕获 SOG 虚高/欺骗的静止漂移。 |
| `speed_anomaly` | 航行中（两个 ping 均 `>= 3.0 节`）、`|delta SOG| >= 8.0 节` 且加速度率 `>= 0.5 节/分钟`（避免标记停船或渐进加速）。 |
| `heading_anomaly` | 航行中（`>= 3.0 节`）、`转弯 >= 70°` 且转弯率 `>= 4.0°/分钟`（避免标记慢漂移或平滑弧线）。 |
| `gap_anomaly` | 报告间隔 `dt >= 45 分钟`，连接弦与保护区相交时标记 `crosses_protected`。 |
| `kinematic_anomaly` | 数据完整性/欺骗信号：推算速度 `> 35 节` 或 `|推算 - 报告均值| >= 12 节`（`dt >= 1.0 分钟`）。**排除**在生物安全风险之外，以免 GPS 故障抬高环境风险。 |

### 生物安全风险评分（0–100，加性）

| 组件 | 最高分 | 规则 |
|---|---|---|
| `previous_port` | 35 | `35 * 虚构港口风险` |
| `hull_age` | 22 | `22 * clamp(距船体清洁天数, 0, 730) / 730` |
| `incursion` | 18 | 检测到保护区入侵 |
| `loitering` | 9 | 检测到保护区徘徊 |
| `speed_anomaly` | 4 | 检测到速度异常 |
| `heading_anomaly` | 3 | 检测到航向异常 |
| `gap_anomaly` | 4 | 检测到类 AIS 报告间隔 |
| `port_visit_in_track` | 5 | `5 * 轨迹中访问的最高港口风险` |
| **总计** | **100** | 逐组件完全可解释分解 |

## 评估概要（实际运行）

完整表格、风险分布与 JSON 产物见
[results/results.md](results/results.md) 与
[results/results.json](results/results.json)。

- **标准合成场景**（`seed=42`，8 个场景、96 艘船、1,097 个 ping）：
  - 干净：宏平均 P/R/F1 = **1.000 / 1.000 / 1.000**，港口风险 AUC =
    **1.000**，风险 vs 良性 AUC = **1.000**（约 24k ping/秒）。
  - 退化（0.5 km 各向同性噪声、50% 确定性丢弃、565 个 ping）：宏平均
    P/R/F1 = **1.000 / 1.000 / 1.000**。
- **留出合成压力测试**（`seed=2026`，12 个边界与困难负例、120 艘船、
  840 个 ping）：
  - 干净：宏平均 P/R/F1 = **1.000 / 1.000 / 1.000**，风险 vs 良性
    AUC = **1.000**（约 25k ping/秒）。
  - 退化（0.5 km 各向同性噪声、50% 随机丢弃、顺序打乱、444 个 ping）：
    宏平均 P/R/F1 = **0.858 / 0.648 / 0.660**：
    - `incursion`：P=0.959、R=0.940、F1=0.949（噪声近失 2 个 FP；ping 丢失 3 个 FN）
    - `loitering`：P=0.917、R=0.550、F1=0.688（跨度缩短 9 个 FN；推算速度 1 个 FP）
    - `speed_anomaly`：P=1.000、R=0.600、F1=0.750
    - `heading_anomaly`：P=1.000、R=0.200、F1=0.333（转弯 ping 丢失时速率下降）
    - `gap_anomaly`：P=0.273、R=0.900、F1=0.419（随机丢弃模拟黑障造成 24 个 FP）
    - `kinematic_anomaly`：P=1.000、R=0.700、F1=0.824
- **地理围栏消融（`incursion`）**：
  - 留出干净：仅 ping F1 = **0.750**（R=0.600）vs 轨迹段穿越 F1 = **1.000**（R=1.000）。
  - 留出退化：仅 ping F1 = **0.741**（R=0.600）vs 轨迹段穿越 F1 = **0.949**（R=0.940）。
- **缓冲敏感性（留出干净，`incursion`）**：`0.0 km` F1=1.000 →
  `0.25 km` F1=0.952（5 个 FP）→ `0.5 km` F1=0.909（10 个 FP）。

## 用法

```bash
python evaluate.py      # 重新生成 results/results.md 与 results/results.json
python -m pytest -q     # 运行单元、边界与集成测试（149 个测试）
```

最小 Python API：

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

## 已知局限

- 合成原型：真实 AIS 有多径抖动、海岸遮挡、接收机拥塞、可变报告率与
  船级动力学。
- 手调静态阈值无法区分合法天气/交通避让、捕鱼模式或正常接收丢弃与
  规避行为。
- 平面局部切平面几何仅适用于小型沿海原型海域（不是测地多边形裁剪或
  极地/全球航线）。
- 无船舶元数据（类别、长度、吃水）、洋流/潮汐或多船交互特征
  （如船对船会合）。
- 真实数据证据为同一区域三天、约 4% 船舶子样本；跨日标记率漂移表明
  每个方向都需要按季节重新校准阈值，校准/共形数值仅在所述人为 25%
  注入发生率下成立。延迟数值来自一台共享云 VM。
- 序列模型至多看到同一艘船的前 12 个航段；没有多船交互特征、没有
  天气/交通上下文，也没有学到的深度序列模型（无循环/注意力网络——
  序列 MLP 是展平窗口分类器）。地图图件是无海岸底图的经纬度图。
- 采用 [MIT](LICENSE) 许可。
