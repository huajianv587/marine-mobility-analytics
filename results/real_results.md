# Real-data results (DMA AIS)

Source: http://aisdata.ais.dk/2024/aisdk-2024-06-15.zip — Danish Maritime Authority /
Danish Emergency Management Agency historical AIS, free download, no signup,
re-use under the Danish PSI Act (cite DMA). Streamed and subsampled
(Class A/B and hash(MMSI) % 25 == 0); raw/sampled data are not committed.

- Archive rows scanned: 19,279,718;
  messages kept: 605,980; after 60 s/vessel downsampling
  and >=5-ping filter: 102,943 messages,
  194 vessels,
  102,736 segments.
- Time window (UTC): 2024-06-15T00:00:00+00:00 to 2024-06-15T23:59:58+00:00.
- Bounding box: lat 53.838..58.053,
  lon 4.490..18.952.
- SOG percentiles (kn): p50=0.0,
  p90=10.7, p99=20.4,
  max=33.8.
- Median segment dt: 64 s; median vessel track
  distance: 1.1 km
  (p90 209.0 km).
- Dwell proxy (SOG<=0.5 kn, >=30 min, no port polygons): 319
  episodes across 151 vessels; median
  duration 3.52 h (p90 23.95 h).
- Rules: 300 segments flagged
  (0.292%); by rule {'kinematic': 15, 'gap': 141, 'heading_jump': 137, 'speed_jump': 9}.
- Unsupervised (IsolationForest (scikit-learn), contamination 0.01, trained on
  46,449 segments from half the vessels): flag rate
  1.001% on train vessels vs
  0.704% on held-out vessels;
  861 segments flagged overall; overlap with rules
  Jaccard=0.126 (130 both).
- Injected-anomaly evaluation (faults injected into real tracks, NOT
  real-world accuracy; clean-segment flag rates: rules
  0.292%, ML 0.838%):
  - position_jump: n=200, rule recall=1.000, ML recall=1.000
  - sog_spike: n=200, rule recall=0.995, ML recall=1.000
  - course_flip: n=200, rule recall=1.000, ML recall=0.300

Limits: one day, Danish waters, ~4% vessel subsample; no anomaly ground
truth, so flag rates are not precision/recall on real incidents; dwell is a
speed proxy without port polygons; AIS fields are as broadcast (errors and
spoofing pass through); thresholds are hand-set, not tuned on labels.
