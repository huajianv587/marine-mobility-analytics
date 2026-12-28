"""Analyse the sampled real DMA AIS day; write results/real_results.{json,md}.

Evaluation honesty: real AIS has no anomaly ground-truth labels here, so we
report (a) descriptive statistics on real vessels, (b) rule vs unsupervised
flag rates and their overlap, (c) held-out-vessel flag rate (split-half:
train on half the vessels, flag rate on the other half), and (d) recall on
anomalies INJECTED into real tracks (position jump / SOG spike / course
flip), clearly labelled as injected -- not real-world accuracy.
"""
import argparse
import copy
import glob
import json
import math
import os
import random
import statistics
from collections import Counter
from datetime import datetime, timezone

import numpy as np

from ais_real import (FEATURE_NAMES, downsample, dwell_episodes,
                      fit_isolation_forest, load_sample, rule_flags,
                      segment_features, segments_for_track)


def pct(xs, q):
    return float(np.percentile(xs, q)) if len(xs) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default=None, help="sampled CSV (default: newest in data/)")
    ap.add_argument("--min-interval-s", type=float, default=60.0)
    args = ap.parse_args()
    sample = args.sample or sorted(glob.glob("data/aisdk-*-sample-*.csv"))[-1]
    meta = {}
    if os.path.exists(sample + ".meta.json"):
        meta = json.load(open(sample + ".meta.json"))

    tracks_raw = load_sample(sample)
    n_messages_raw = sum(len(v) for v in tracks_raw.values())
    tracks = {m: downsample(p, args.min_interval_s) for m, p in tracks_raw.items()}
    tracks = {m: p for m, p in tracks.items() if len(p) >= 5}
    n_messages = sum(len(v) for v in tracks.values())
    all_pings = [p for v in tracks.values() for p in v]
    t_min = min(p["ts"] for p in all_pings)
    t_max = max(p["ts"] for p in all_pings)
    sogs = [p["sog_kn"] for p in all_pings if p["sog_kn"] is not None]
    ship_types = Counter(p["ship_type"] or "(blank)" for v in tracks.values()
                         for p in [v[len(v) // 2]])
    nav_status = Counter(p["navigational_status"] for p in all_pings)
    mobile = Counter(p["type_of_mobile"] for p in all_pings)

    segs_by_vessel = {m: segments_for_track(m, p) for m, p in tracks.items()}
    segs = [s for v in segs_by_vessel.values() for s in v]
    dts = [s.dt_s for s in segs]
    dist_by_vessel = {m: sum(s.dist_km for s in v) for m, v in segs_by_vessel.items()}

    dwell = [ep for p in tracks.values() for ep in dwell_episodes(p)]
    dwell_hours = [(b - a) / 3600.0 for a, b in dwell]
    vessels_with_dwell = sum(1 for p in tracks.values() if dwell_episodes(p))

    # ---- rules ----
    rule_counts = Counter()
    rule_any = 0
    for s in segs:
        f = rule_flags(s)
        rule_counts.update(f)
        rule_any += bool(f)

    # ---- unsupervised (IsolationForest / fallback), split-half by vessel ----
    rng = random.Random(42)
    vessels = sorted(tracks)
    rng.shuffle(vessels)
    half = len(vessels) // 2
    train_v, test_v = set(vessels[:half]), set(vessels[half:])
    X_all = np.array([segment_features(s) for s in segs], dtype=float)
    is_train = np.array([s.mmsi in train_v for s in segs])
    cap = 120000
    idx_train = np.where(is_train)[0]
    if len(idx_train) > cap:
        idx_train = np.sort(rng.sample(list(idx_train), cap))
    model_name, predict, score = fit_isolation_forest(X_all[idx_train],
                                                       contamination=0.01)
    ml_flag = predict(X_all)
    ml_train_rate = float(ml_flag[is_train].mean())
    ml_test_rate = float(ml_flag[~is_train].mean())
    rule_flag_arr = np.array([bool(rule_flags(s)) for s in segs])
    both = int((ml_flag & rule_flag_arr).sum())
    union = int((ml_flag | rule_flag_arr).sum())
    feat_median_flagged = {FEATURE_NAMES[i]: float(np.median(X_all[ml_flag, i]))
                           for i in range(len(FEATURE_NAMES))}
    feat_median_rest = {FEATURE_NAMES[i]: float(np.median(X_all[~ml_flag, i]))
                        for i in range(len(FEATURE_NAMES))}

    # ---- injected anomalies into real tracks (labelled, synthetic faults) ----
    # Sites: underway pings (SOG>=5) with neighbours, deterministic sample.
    sites = []
    for m in vessels:
        p = tracks[m]
        for i in range(1, len(p) - 1):
            if p[i]["sog_kn"] is not None and p[i]["sog_kn"] >= 5.0:
                sites.append((m, i))
    rng.shuffle(sites)
    sites = sites[:600]
    inj = {"position_jump": [0, 0, 0], "sog_spike": [0, 0, 0],
           "course_flip": [0, 0, 0]}  # n, rule_detected, ml_detected
    for k, (m, i) in enumerate(sites):
        kind = ["position_jump", "sog_spike", "course_flip"][k % 3]
        pings = copy.deepcopy(tracks[m])
        if kind == "position_jump":
            pings[i]["latitude"] += 0.2  # ~22 km teleport, one ping
        elif kind == "sog_spike":
            pings[i]["sog_kn"] += 15.0
        else:
            if pings[i]["cog_deg"] is None:
                continue
            pings[i]["cog_deg"] = (pings[i]["cog_deg"] + 180.0) % 360.0
        mod_segs = segments_for_track(m, pings)
        # segments touching ping i are indices i-1 and i (dt filter may drop)
        touched = [s for j, s in enumerate(mod_segs) if j in (i - 1, i)]
        if not touched:
            continue
        inj[kind][0] += 1
        if any(rule_flags(s) for s in touched):
            inj[kind][1] += 1
        X = np.array([segment_features(s) for s in touched], dtype=float)
        if predict(X).any():
            inj[kind][2] += 1
    clean_rule_rate = float(rule_flag_arr.mean())
    clean_ml_rate = float(ml_flag.mean())

    results = {
        "source": {
            "provider": "Danish Maritime Authority / Danish Emergency Management Agency",
            "archive_url": meta.get("url"),
            "licence": "Free historical download, no signup; re-use under Danish PSI Act; cite DMA",
            "rows_scanned_in_archive": meta.get("rows_scanned"),
            "archive_content_length_bytes": meta.get("content_length"),
            "compressed_bytes_read": meta.get("compressed_bytes_read"),
            "sample_rule": f"Class A/B and hash(MMSI) % {meta.get('modulus')} == 0",
            "sample_file": sample,
        },
        "sample": {
            "messages_kept_raw": n_messages_raw,
            "vessels_with_at_least_5_pings_after_downsample": len(tracks),
            "messages_after_60s_downsample": n_messages,
            "time_window_utc": [
                datetime.fromtimestamp(t_min, timezone.utc).isoformat(),
                datetime.fromtimestamp(t_max, timezone.utc).isoformat()],
            "bbox_lat": [min(p["latitude"] for p in all_pings),
                         max(p["latitude"] for p in all_pings)],
            "bbox_lon": [min(p["longitude"] for p in all_pings),
                         max(p["longitude"] for p in all_pings)],
            "mobile_types": dict(mobile),
            "ship_types_per_vessel_midping": dict(ship_types.most_common(10)),
            "navigational_status_top": dict(nav_status.most_common(8)),
            "sog_kn_percentiles": {f"p{q}": pct(sogs, q) for q in (50, 90, 99, 100)},
            "segments": len(segs),
            "segment_dt_s_median": float(np.median(dts)),
            "vessel_track_distance_km_median": float(np.median(
                list(dist_by_vessel.values()))),
            "vessel_track_distance_km_p90": pct(list(dist_by_vessel.values()), 90),
        },
        "dwell_proxy_sog_le_0p5kn_at_least_30min": {
            "episodes": len(dwell),
            "vessels_with_at_least_one": vessels_with_dwell,
            "duration_hours_median": float(np.median(dwell_hours)) if dwell_hours else None,
            "duration_hours_p90": pct(dwell_hours, 90),
            "note": "speed-based proxy only; no port polygons (moored/anchored/drifting not distinguished)",
        },
        "rules": {
            "counts": dict(rule_counts),
            "any_rule_segments": rule_any,
            "any_rule_rate": rule_any / len(segs),
        },
        "unsupervised": {
            "model": model_name,
            "features": FEATURE_NAMES,
            "contamination": 0.01,
            "train_segments": int(len(idx_train)),
            "flag_rate_train_vessels": ml_train_rate,
            "flag_rate_heldout_vessels": ml_test_rate,
            "flagged_segments": int(ml_flag.sum()),
            "overlap_with_rules_both": both,
            "overlap_jaccard": both / union if union else None,
            "feature_medians_flagged": feat_median_flagged,
            "feature_medians_rest": feat_median_rest,
        },
        "injected_anomaly_evaluation": {
            "note": "faults injected into real tracks; NOT real-world accuracy",
            "clean_segment_rule_flag_rate": clean_rule_rate,
            "clean_segment_ml_flag_rate": clean_ml_rate,
            "by_kind": {k: {"n": v[0],
                            "rule_recall": v[1] / v[0] if v[0] else None,
                            "ml_recall": v[2] / v[0] if v[0] else None}
                        for k, v in inj.items()},
        },
    }
    os.makedirs("results", exist_ok=True)
    with open("results/real_results.json", "w") as fh:
        json.dump(results, fh, indent=2)
    s, r, u, d = results["sample"], results["rules"], results["unsupervised"], \
        results["dwell_proxy_sog_le_0p5kn_at_least_30min"]
    md = f"""# Real-data results (DMA AIS)

Source: {results['source']['archive_url']} — Danish Maritime Authority /
Danish Emergency Management Agency historical AIS, free download, no signup,
re-use under the Danish PSI Act (cite DMA). Streamed and subsampled
({results['source']['sample_rule']}); raw/sampled data are not committed.

- Archive rows scanned: {results['source']['rows_scanned_in_archive']:,};
  messages kept: {s['messages_kept_raw']:,}; after 60 s/vessel downsampling
  and >=5-ping filter: {s['messages_after_60s_downsample']:,} messages,
  {s['vessels_with_at_least_5_pings_after_downsample']:,} vessels,
  {s['segments']:,} segments.
- Time window (UTC): {s['time_window_utc'][0]} to {s['time_window_utc'][1]}.
- Bounding box: lat {s['bbox_lat'][0]:.3f}..{s['bbox_lat'][1]:.3f},
  lon {s['bbox_lon'][0]:.3f}..{s['bbox_lon'][1]:.3f}.
- SOG percentiles (kn): p50={s['sog_kn_percentiles']['p50']:.1f},
  p90={s['sog_kn_percentiles']['p90']:.1f}, p99={s['sog_kn_percentiles']['p99']:.1f},
  max={s['sog_kn_percentiles']['p100']:.1f}.
- Median segment dt: {s['segment_dt_s_median']:.0f} s; median vessel track
  distance: {s['vessel_track_distance_km_median']:.1f} km
  (p90 {s['vessel_track_distance_km_p90']:.1f} km).
- Dwell proxy (SOG<=0.5 kn, >=30 min, no port polygons): {d['episodes']:,}
  episodes across {d['vessels_with_at_least_one']:,} vessels; median
  duration {d['duration_hours_median']:.2f} h (p90 {d['duration_hours_p90']:.2f} h).
- Rules: {r['any_rule_segments']:,} segments flagged
  ({100*r['any_rule_rate']:.3f}%); by rule {r['counts']}.
- Unsupervised ({u['model']}, contamination 0.01, trained on
  {u['train_segments']:,} segments from half the vessels): flag rate
  {100*u['flag_rate_train_vessels']:.3f}% on train vessels vs
  {100*u['flag_rate_heldout_vessels']:.3f}% on held-out vessels;
  {u['flagged_segments']:,} segments flagged overall; overlap with rules
  Jaccard={u['overlap_jaccard']:.3f} ({u['overlap_with_rules_both']:,} both).
- Injected-anomaly evaluation (faults injected into real tracks, NOT
  real-world accuracy; clean-segment flag rates: rules
  {100*clean_rule_rate:.3f}%, ML {100*clean_ml_rate:.3f}%):
"""
    for k, v in results["injected_anomaly_evaluation"]["by_kind"].items():
        md += (f"  - {k}: n={v['n']}, rule recall={v['rule_recall']:.3f}, "
               f"ML recall={v['ml_recall']:.3f}\n")
    md += """
Limits: one day, Danish waters, ~4% vessel subsample; no anomaly ground
truth, so flag rates are not precision/recall on real incidents; dwell is a
speed proxy without port polygons; AIS fields are as broadcast (errors and
spoofing pass through); thresholds are hand-set, not tuned on labels.
"""
    with open("results/real_results.md", "w") as fh:
        fh.write(md)
    print(md)


if __name__ == "__main__":
    main()
