"""Runnable demo: score AIS segments with rules + IsolationForest.

Two modes, both honest about what they show (flag rates are review
workload, not accuracy -- real AIS has no anomaly ground truth):

* ``marine-mobility demo --synthetic`` -- the stdlib synthetic
  prototype scene (fictional zones, known labels) end to end; needs
  no downloaded data.
* ``marine-mobility demo [--sample data/...csv] [--out flagged.csv]``
  -- real DMA sample: transparent rules on every segment plus an
  IsolationForest calibrated to flag a nominal 1% of train-vessel
  segments, applied to all vessels. Prints a summary and the
  highest-scoring flagged segments; optionally writes every flagged
  segment to CSV for inspection in a spreadsheet / GIS tool.
"""
from __future__ import annotations

import csv
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_SAMPLE = "data/aisdk-2024-06-15-sample-mod25.csv"


def run_synthetic_demo(seed: int = 42) -> dict[str, Any]:
    """Synthetic prototype scene -> events + risk scores (no data file)."""
    from marine_mobility import (
        DetectorConfig,
        biosecurity_risk,
        detect_all,
        generate_heldout_scene,
    )

    tracks = generate_heldout_scene(seed=seed, n_per_case=2)
    config = DetectorConfig(use_segment_crossing=True)
    per_track: list[dict[str, Any]] = []
    event_counts: dict[str, int] = {}
    for track in tracks:
        events = detect_all(track, config=config)
        score, _breakdown = biosecurity_risk(track, events=events)
        kinds = sorted({e.kind for e in events})
        for kind in kinds:
            event_counts[kind] = event_counts.get(kind, 0) + 1
        per_track.append({
            "mmsi": track.mmsi,
            "n_pings": len(track.pings),
            "event_kinds": kinds,
            "risk_score": round(float(score), 1),
        })
    return {
        "mode": "synthetic",
        "seed": seed,
        "n_tracks": len(tracks),
        "tracks_with_event_kind": event_counts,
        "top_risk_tracks": sorted(per_track,
                                  key=lambda r: -r["risk_score"])[:5],
        "note": "Fictional zones with known synthetic labels; verifies "
                "pipeline consistency, not real-world accuracy.",
    }


def score_sample(sample: str = DEFAULT_SAMPLE, out_csv: str | None = None,
                 seed: int = 42, target_rate: float = 0.01,
                 top_n: int = 10) -> dict[str, Any]:
    """Rules + calibrated IsolationForest over a DMA sample CSV."""
    from advanced import stratified_vessel_split
    from ais_real import (
        downsample,
        load_sample,
        rule_flags,
        segment_features,
        segments_for_track,
    )

    if not Path(sample).exists():
        raise FileNotFoundError(
            f"{sample} not found -- download a sample first, e.g. "
            f"`marine-mobility download --date 2024-06-15 --modulus 25` "
            f"or use `marine-mobility demo --synthetic`")
    tracks_raw = load_sample(sample)
    tracks = {m: downsample(p, 60.0) for m, p in tracks_raw.items()}
    tracks = {m: p for m, p in tracks.items() if len(p) >= 5}
    vessel_types = {m: (p[len(p) // 2]["ship_type"] or "(blank)")
                    for m, p in tracks.items()}
    segs_by_vessel = {m: segments_for_track(m, p)
                      for m, p in tracks.items()}
    train_vessels, _test = stratified_vessel_split(vessel_types, seed)
    X_train = np.array([segment_features(s) for m in train_vessels
                        for s in segs_by_vessel[m]], dtype=float)
    from sklearn.ensemble import IsolationForest

    model = IsolationForest(n_estimators=200, contamination=target_rate,
                            random_state=seed, n_jobs=2)
    model.fit(X_train)
    threshold = float(np.quantile(-model.decision_function(X_train),
                                  1.0 - target_rate))

    rows: list[dict[str, Any]] = []
    n_segments = 0
    for m in sorted(tracks):
        segs = segs_by_vessel[m]
        if not segs:
            continue
        X = np.array([segment_features(s) for s in segs], dtype=float)
        scores = -model.decision_function(X)
        # Segment start position, for mapping / inspection.
        pos = {p["ts"]: (p["latitude"], p["longitude"])
               for p in tracks[m]}
        for seg, score in zip(segs, scores, strict=True):
            n_segments += 1
            rules = sorted(rule_flags(seg))
            ml_flag = bool(score > threshold)
            if not rules and not ml_flag:
                continue
            lat, lon = pos.get(seg.t0, (None, None))
            rows.append({
                "mmsi": m,
                "ship_type": seg.ship_type,
                "t0_utc": datetime.fromtimestamp(
                    seg.t0, UTC).isoformat(),
                "latitude": lat,
                "longitude": lon,
                "dt_s": round(seg.dt_s, 1),
                "dist_km": round(seg.dist_km, 3),
                "implied_kn": round(seg.implied_kn, 2),
                "sog0_kn": seg.sog0,
                "sog1_kn": seg.sog1,
                "cog_change_deg": (round(seg.cog_change, 1)
                                   if seg.cog_change is not None else None),
                "mismatch_kn": (round(seg.mismatch_kn, 2)
                                if seg.mismatch_kn is not None else None),
                "rule_flags": ";".join(rules),
                "isolation_forest_score": round(float(score), 4),
                "ml_flag": ml_flag,
            })
    rows.sort(key=lambda r: -r["isolation_forest_score"])
    if out_csv:
        with open(out_csv, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys())
                                    if rows else ["mmsi"])
            writer.writeheader()
            writer.writerows(rows)
        logger.info("wrote %d flagged segments to %s", len(rows), out_csv)
    n_rule = sum(1 for r in rows if r["rule_flags"])
    n_ml = sum(1 for r in rows if r["ml_flag"])
    return {
        "mode": "real_sample",
        "sample": sample,
        "vessels": len(tracks),
        "segments": n_segments,
        "train_vessels": len(train_vessels),
        "target_rate": target_rate,
        "rule_flagged": n_rule,
        "rule_flag_rate": n_rule / n_segments if n_segments else 0.0,
        "ml_flagged": n_ml,
        "ml_flag_rate": n_ml / n_segments if n_segments else 0.0,
        "flagged_total": len(rows),
        "out_csv": out_csv,
        "top_flagged": rows[:top_n],
        "note": "Flag rates are human-review workload only; without "
                "anomaly ground truth they are not precision/recall.",
    }


def print_demo_summary(summary: dict[str, Any]) -> None:
    """Human-readable demo output (used by the CLI)."""
    if summary["mode"] == "synthetic":
        print(f"Synthetic demo (seed={summary['seed']}): "
              f"{summary['n_tracks']} fictional tracks")
        print(f"Tracks with each event kind: "
              f"{summary['tracks_with_event_kind']}")
        for row in summary["top_risk_tracks"]:
            print(f"  vessel {row['mmsi']}: risk "
                  f"{row['risk_score']}, events {row['event_kinds']}")
        print(summary["note"])
        return
    print(f"Sample {summary['sample']}: {summary['vessels']} vessels, "
          f"{summary['segments']:,} segments")
    print(f"Rules flagged {summary['rule_flagged']:,} "
          f"({100 * summary['rule_flag_rate']:.3f}%), "
          f"IsolationForest (nominal {100 * summary['target_rate']:.0f}% "
          f"train budget) flagged {summary['ml_flagged']:,} "
          f"({100 * summary['ml_flag_rate']:.3f}%)")
    print("Highest-scoring flagged segments:")
    for row in summary["top_flagged"]:
        print(f"  MMSI {row['mmsi']} {row['t0_utc']} "
              f"({row['latitude']}, {row['longitude']}) "
              f"implied {row['implied_kn']} kn, SOG {row['sog0_kn']}->"
              f"{row['sog1_kn']} kn, rules [{row['rule_flags']}], "
              f"IF score {row['isolation_forest_score']}")
    if summary["out_csv"]:
        print(f"All {summary['flagged_total']:,} flagged segments "
              f"written to {summary['out_csv']}")
    print(summary["note"])
