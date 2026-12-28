"""Advanced analysis on the cached DMA AIS sample (one command).

Usage:
    python run_advanced_analysis.py [--sample data/...csv] [--seed 42]

Writes results/advanced_results.json and results/advanced_results.md.

Design summary (see advanced.py for details and honesty constraints):
stratified held-out-vessel split; rules vs IsolationForest / LOF /
One-Class SVM / robust-z at a matched 1% train flag rate; injected-fault
benchmark (4 kinds x 4 severities, held-out vessels only); feature-set
and rule-threshold ablations; score-threshold sweep; flagged-segment
error analysis; vessel behaviour clustering; vessel-cluster bootstrap
CIs. No real-world anomaly labels exist, so real-segment flag rates are
descriptive and recall/AUC refer only to injected faults.
"""
import argparse
import glob
import hashlib
import json
import os
import platform
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np

from advanced import (FEATURE_SETS, INJECTION_SEVERITIES, SEED, auc,
                      build_injection_benchmark, categorize_segment,
                      cluster_vessels, feature_matrix, find_injection_sites,
                      fit_baselines, fit_isolation_forest_det, flag_breakdown,
                      jaccard, paired_bootstrap_recall,
                      stratified_vessel_split, vessel_cluster_bootstrap,
                      vessel_feature_vector, VESSEL_FEATURE_NAMES)
from ais_real import (FEATURE_NAMES, RuleConfig, downsample, dwell_episodes,
                      load_sample, rule_flags, segments_for_track)

TARGET_RATE = 0.01
N_PER_CELL = 150
N_BOOT = 1000


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default=None)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--min-interval-s", type=float, default=60.0)
    args = ap.parse_args()
    seed = args.seed
    t_start = time.time()
    sample = args.sample or sorted(glob.glob("data/aisdk-*-sample-*.csv"))[-1]

    tracks_raw = load_sample(sample)
    tracks = {m: downsample(p, args.min_interval_s)
              for m, p in tracks_raw.items()}
    tracks = {m: p for m, p in tracks.items() if len(p) >= 5}
    vessel_types = {m: (p[len(p) // 2]["ship_type"] or "(blank)")
                    for m, p in tracks.items()}
    train_vessels, test_vessels = stratified_vessel_split(vessel_types, seed=seed)
    train_set, test_set = set(train_vessels), set(test_vessels)

    segs_by_vessel = {m: segments_for_track(m, p) for m, p in tracks.items()}
    train_segs = [s for m in train_vessels for s in segs_by_vessel[m]]
    test_segs = [s for m in test_vessels for s in segs_by_vessel[m]]
    X_train = feature_matrix(train_segs)
    X_test = feature_matrix(test_segs)
    print(f"vessels train={len(train_vessels)} test={len(test_vessels)}; "
          f"segments train={len(train_segs):,} test={len(test_segs):,}")

    rule_train = np.array([bool(rule_flags(s)) for s in train_segs])
    rule_test = np.array([bool(rule_flags(s)) for s in test_segs])

    # ------------------------------------------------------------ baselines
    detectors = fit_baselines(X_train, target_rate=TARGET_RATE, seed=seed)
    det_scores_test, det_flags_test, det_flags_train = {}, {}, {}
    for name, det in detectors.items():
        det_scores_test[name] = det.scores(X_test)
        det_flags_test[name] = det_scores_test[name] > det.threshold
        det_flags_train[name] = det.flags(X_train)
        print(f"{name}: train flag {det_flags_train[name].mean():.4%}, "
              f"held-out flag {det_flags_test[name].mean():.4%}")

    # ------------------------------------------------- injected benchmark
    sites = find_injection_sites(tracks, test_vessels, seed=seed)
    injections = build_injection_benchmark(tracks, sites, n_per_cell=N_PER_CELL)
    print(f"injection sites available={len(sites):,}, "
          f"injections built={len(injections):,}")
    # Batch-score every touched segment once per detector.
    inj_seg_index = []          # (injection idx) per touched segment
    inj_segments = []
    for idx, inj in enumerate(injections):
        for s in inj.segments:
            inj_seg_index.append(idx)
            inj_segments.append(s)
    X_inj = feature_matrix(inj_segments)
    inj_rule_flags = np.array([bool(rule_flags(s)) for s in inj_segments])
    inj_det_scores = {name: det.scores(X_inj)
                      for name, det in detectors.items()}

    def per_injection(segment_values, reducer):
        out = [None] * len(injections)
        grouped = defaultdict(list)
        for seg_pos, inj_idx in enumerate(inj_seg_index):
            grouped[inj_idx].append(segment_values[seg_pos])
        for inj_idx, vals in grouped.items():
            out[inj_idx] = reducer(vals)
        return out

    # detection = any touched segment flagged; score = max touched score
    detected = {"rules": per_injection(inj_rule_flags, lambda v: bool(any(v)))}
    inj_score = {}
    for name, det in detectors.items():
        seg_flags = inj_det_scores[name] > det.threshold
        detected[name] = per_injection(seg_flags, lambda v: bool(any(v)))
        inj_score[name] = per_injection(inj_det_scores[name],
                                        lambda v: float(max(v)))

    cells = [(kind, label) for kind, sevs in INJECTION_SEVERITIES.items()
             for label, _ in sevs]
    cell_index = {cell: [i for i, inj in enumerate(injections)
                         if (inj.kind, inj.severity) == cell]
                  for cell in cells}
    benchmark = {}
    for kind, label in cells:
        idxs = cell_index[(kind, label)]
        entry = {"n": len(idxs)}
        for name in ["rules"] + list(detectors):
            entry[f"{name}_recall"] = (float(np.mean(
                [detected[name][i] for i in idxs])) if idxs else None)
        for name in detectors:
            entry[f"{name}_auc_vs_clean_heldout"] = auc(
                [inj_score[name][i] for i in idxs], det_scores_test[name])
        benchmark[f"{kind}:{label}"] = entry

    pooled = {}
    for name in ["rules"] + list(detectors):
        pooled[name] = paired_bootstrap_recall(
            detected[name],
            detected["rules"] if name != "rules" else None,
            n_boot=N_BOOT, seed=seed)
    severe_idxs = [i for i, inj in enumerate(injections)
                   if inj.severity == INJECTION_SEVERITIES[inj.kind][-1][0]]
    pooled_severe = {name: float(np.mean([detected[name][i]
                                          for i in severe_idxs]))
                     for name in ["rules"] + list(detectors)}

    baselines = {
        "rules": {
            "note": "transparent thresholds (RuleConfig defaults), "
                    "not calibrated to a flag rate",
            "train_flag_rate": float(rule_train.mean()),
            "heldout_flag_rate": float(rule_test.mean()),
            "heldout_flagged": int(rule_test.sum()),
            "pooled_injected_recall": pooled["rules"],
            "severe_only_injected_recall": pooled_severe["rules"],
        }
    }
    for name, det in detectors.items():
        baselines[name] = {
            "note": det.note,
            "train_segments_used_for_fit": det.train_n,
            "threshold_train_quantile": 1.0 - TARGET_RATE,
            "train_flag_rate": float(det_flags_train[name].mean()),
            "heldout_flag_rate": float(det_flags_test[name].mean()),
            "heldout_flagged": int(det_flags_test[name].sum()),
            "jaccard_with_rules_heldout": jaccard(det_flags_test[name],
                                                  rule_test),
            "pooled_injected_recall": pooled[name],
            "severe_only_injected_recall": pooled_severe[name],
        }

    # ------------------------------------------------------ threshold sweep
    sweep_rates = [0.001, 0.003, 0.01, 0.03, 0.05]
    threshold_sweep = {}
    for name, det in detectors.items():
        train_scores = det.scores(X_train)
        rows = []
        for rate in sweep_rates:
            thr = float(np.quantile(train_scores, 1.0 - rate))
            heldout_rate = float((det_scores_test[name] > thr).mean())
            inj_recall = float(np.mean(
                [inj_score[name][i] > thr for i in range(len(injections))]))
            severe_recall = float(np.mean(
                [inj_score[name][i] > thr for i in severe_idxs]))
            rows.append({"target_train_rate": rate,
                         "heldout_flag_rate": heldout_rate,
                         "pooled_injected_recall": inj_recall,
                         "severe_only_injected_recall": severe_recall})
        threshold_sweep[name] = rows

    # --------------------------------------------------- feature ablation
    feature_ablation = {}
    for fs_name, idx in FEATURE_SETS.items():
        det = fit_isolation_forest_det(X_train[:, idx],
                                       target_rate=TARGET_RATE, seed=seed)
        test_scores = det.scores(X_test[:, idx])
        inj_scores_fs = det.scores(X_inj[:, idx])
        inj_max = per_injection(inj_scores_fs, lambda v: float(max(v)))
        by_kind = {}
        for kind in INJECTION_SEVERITIES:
            idxs = [i for i, inj in enumerate(injections) if inj.kind == kind]
            by_kind[kind] = float(np.mean(
                [inj_max[i] > det.threshold for i in idxs]))
        feature_ablation[fs_name] = {
            "features": [FEATURE_NAMES[i] for i in idx],
            "heldout_flag_rate": float((test_scores > det.threshold).mean()),
            "pooled_injected_recall": float(np.mean(
                [inj_max[i] > det.threshold
                 for i in range(len(injections))])),
            "injected_recall_by_kind": by_kind,
        }
        print(f"ablation {fs_name}: held-out "
              f"{feature_ablation[fs_name]['heldout_flag_rate']:.4%}, "
              f"pooled recall "
              f"{feature_ablation[fs_name]['pooled_injected_recall']:.3f}")

    # ---------------------------------------------- rule-threshold ablation
    base = RuleConfig()
    variants = {
        "defaults": base,
        "gap_30min": replace(base, gap_min=30.0),
        "gap_60min": replace(base, gap_min=60.0),
        "gap_90min": replace(base, gap_min=90.0),
        "mismatch_8kn": replace(base, kinematic_mismatch_kn=8.0),
        "mismatch_16kn": replace(base, kinematic_mismatch_kn=16.0),
        "heading_50deg": replace(base, heading_jump_deg=50.0),
        "heading_90deg": replace(base, heading_jump_deg=90.0),
        "speed_jump_5kn": replace(base, speed_jump_kn=5.0),
        "speed_jump_11kn": replace(base, speed_jump_kn=11.0),
    }
    rule_ablation = {}
    for vname, cfg in variants.items():
        test_flags = np.array([bool(rule_flags(s, cfg)) for s in test_segs])
        seg_flags = np.array([bool(rule_flags(s, cfg)) for s in inj_segments])
        inj_det = per_injection(seg_flags, lambda v: bool(any(v)))
        rule_ablation[vname] = {
            "heldout_flag_rate": float(test_flags.mean()),
            "heldout_flagged": int(test_flags.sum()),
            "pooled_injected_recall": float(np.mean(inj_det)),
            "severe_only_injected_recall": float(np.mean(
                [inj_det[i] for i in severe_idxs])),
        }

    # ------------------------------------------------------- error analysis
    error_analysis = {
        "note": "No ground truth: categories are heuristic candidate "
                "benign explanations for flags, not verified false "
                "positives. Held-out vessels only.",
        "rules": flag_breakdown(test_segs, rule_test),
    }
    for name in detectors:
        error_analysis[name] = flag_breakdown(test_segs,
                                              det_flags_test[name], rule_test)
    # missed injections (false negatives on the injected benchmark)
    missed = {}
    for name in ["rules"] + list(detectors):
        miss_cells = Counter()
        for i, inj in enumerate(injections):
            if not detected[name][i]:
                miss_cells[f"{inj.kind}:{inj.severity}"] += 1
        missed[name] = dict(miss_cells.most_common())
    error_analysis["missed_injections_by_cell"] = missed

    # ---------------------------------------------------------- clustering
    dwell_hours_by_vessel = {}
    for m, p in tracks.items():
        dwell_hours_by_vessel[m] = sum((b - a) / 3600.0
                                       for a, b in dwell_episodes(p))
    vessel_order = sorted(tracks)
    X_vessel = np.array([vessel_feature_vector(tracks[m], segs_by_vessel[m],
                                               dwell_hours_by_vessel[m])
                         for m in vessel_order], dtype=float)
    clustering = cluster_vessels(X_vessel, seed=seed)
    labels = clustering.pop("labels")
    profiles = []
    for c in range(clustering["chosen_k"]):
        members = [vessel_order[i] for i in range(len(vessel_order))
                   if labels[i] == c]
        medians = {VESSEL_FEATURE_NAMES[j]: float(np.median(
            X_vessel[labels == c, j])) for j in range(len(VESSEL_FEATURE_NAMES))}
        profiles.append({
            "cluster": c, "n_vessels": len(members),
            "feature_medians": medians,
            "ship_types": dict(Counter(vessel_types[m]
                                       for m in members).most_common(5)),
            "median_dwell_hours": float(np.median(
                [dwell_hours_by_vessel[m] for m in members])),
        })
    clustering["profiles"] = profiles
    clustering["feature_names"] = VESSEL_FEATURE_NAMES
    clustering["note"] = ("KMeans on standardised vessel-level behaviour "
                          "features, all vessels; descriptive segmentation "
                          "of one day, not a validated taxonomy.")

    # ------------------------------------------------------------ bootstrap
    per_vessel_counts = []
    test_pos = {m: [] for m in test_vessels}
    for pos, s in enumerate(test_segs):
        test_pos[s.mmsi].append(pos)
    for m in test_vessels:
        pos = test_pos[m]
        row = {"n": len(pos), "rules": int(rule_test[pos].sum()) if pos else 0}
        for name in detectors:
            row[name] = int(det_flags_test[name][pos].sum()) if pos else 0
        per_vessel_counts.append(row)
    bootstrap = {
        "heldout_flag_rates_vessel_cluster_bootstrap":
            vessel_cluster_bootstrap(per_vessel_counts, n_boot=N_BOOT,
                                     seed=seed),
        "note": f"{N_BOOT} resamples of held-out vessels (cluster "
                "bootstrap); recall CIs are paired bootstrap over "
                "injections (see baselines.pooled_injected_recall).",
    }

    import sklearn
    results = {
        "meta": {
            "seed": seed,
            "sample_file": sample,
            "sample_sha256": sha256_of(sample),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "platform": platform.platform(),
            "runtime_seconds": round(time.time() - t_start, 1),
            "target_train_flag_rate_ml": TARGET_RATE,
            "injections_per_cell_target": N_PER_CELL,
            "bootstrap_resamples": N_BOOT,
        },
        "split": {
            "method": "stratified by per-vessel ship type, disjoint vessels",
            "train_vessels": len(train_vessels),
            "test_vessels": len(test_vessels),
            "train_segments": len(train_segs),
            "test_segments": len(test_segs),
            "train_ship_types": dict(Counter(
                vessel_types[m] for m in train_vessels).most_common()),
            "test_ship_types": dict(Counter(
                vessel_types[m] for m in test_vessels).most_common()),
        },
        "baselines": baselines,
        "injected_benchmark": {
            "note": "Faults injected into held-out real tracks; paired "
                    "sites across kinds/severities. NOT real-world "
                    "accuracy. AUC compares injected-segment scores with "
                    "clean held-out segment scores.",
            "sites_available_heldout": len(sites),
            "total_injections": len(injections),
            "cells": benchmark,
        },
        "threshold_sweep": threshold_sweep,
        "feature_ablation_isolation_forest": feature_ablation,
        "rule_threshold_ablation": rule_ablation,
        "error_analysis": error_analysis,
        "behaviour_clustering": clustering,
        "bootstrap": bootstrap,
        "limits": [
            "One day, Danish waters, ~4% vessel subsample (194 vessels).",
            "No anomaly ground truth: real-segment flag rates are not "
            "precision/recall; error-analysis categories are heuristic.",
            "Injected faults are stylised single-ping/gap faults; recall "
            "on them does not estimate real-world detection performance.",
            "LOF/One-Class SVM are trained on subsampled train segments "
            "(see per-detector notes); thresholds are calibrated to a "
            "matched 1% train flag rate.",
            "Clustering describes one day of behaviour; labels are not "
            "validated vessel classes.",
        ],
    }
    os.makedirs("results", exist_ok=True)
    with open("results/advanced_results.json", "w") as fh:
        json.dump(results, fh, indent=2)
    md = render_markdown(results)
    with open("results/advanced_results.md", "w") as fh:
        fh.write(md)
    print(md)


def _pct(x):
    return f"{100 * x:.3f}%" if x is not None else "n/a"


def _f3(x):
    return f"{x:.3f}" if x is not None else "n/a"


def render_markdown(r):
    names = list(r["baselines"])
    lines = []
    lines.append("# Advanced results (DMA AIS, held-out vessels)\n")
    lines.append(
        f"Seed {r['meta']['seed']}; sample `{r['meta']['sample_file']}` "
        f"(sha256 `{r['meta']['sample_sha256'][:16]}...`, data not "
        f"committed); Python {r['meta']['python']}, numpy "
        f"{r['meta']['numpy']}, scikit-learn {r['meta']['scikit_learn']}. "
        f"Split: {r['split']['train_vessels']} train / "
        f"{r['split']['test_vessels']} held-out vessels "
        f"({r['split']['train_segments']:,} / "
        f"{r['split']['test_segments']:,} segments), stratified by ship "
        "type, disjoint vessels. ML baselines are calibrated to flag "
        "1.000% of train segments; rules use fixed thresholds. "
        "**No real-world anomaly labels exist** -- flag rates are "
        "descriptive; recall/AUC refer only to injected faults.\n")

    lines.append("## Baselines\n")
    lines.append("| Detector | Train flag rate | Held-out flag rate | "
                 "Jaccard vs rules (held-out) | Pooled injected recall "
                 "[95% CI] | Severe-only recall |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for name in names:
        b = r["baselines"][name]
        rec = b["pooled_injected_recall"]
        lines.append(
            f"| {name} | {_pct(b['train_flag_rate'])} | "
            f"{_pct(b['heldout_flag_rate'])} | "
            f"{_f3(b.get('jaccard_with_rules_heldout'))} | "
            f"{rec['recall']:.3f} [{rec['ci95'][0]:.3f}, "
            f"{rec['ci95'][1]:.3f}] | "
            f"{b['severe_only_injected_recall']:.3f} |")
    lines.append("")
    for name in names:
        lines.append(f"- {name}: {r['baselines'][name]['note']}")
    lines.append("")

    lines.append("## Injected-anomaly benchmark (held-out vessels, "
                 "paired sites)\n")
    header = "| Fault:severity | n | " + " | ".join(
        f"{n} recall" for n in names) + " |"
    lines.append(header)
    lines.append("|---|---:|" + "---:|" * len(names))
    for cell, entry in r["injected_benchmark"]["cells"].items():
        row = " | ".join(_f3(entry[f"{n}_recall"]) for n in names)
        lines.append(f"| {cell} | {entry['n']} | {row} |")
    lines.append("")
    lines.append("AUC of injected-segment scores vs clean held-out "
                 "segments (score-based detectors):\n")
    ml_names = [n for n in names if n != "rules"]
    lines.append("| Fault:severity | " + " | ".join(ml_names) + " |")
    lines.append("|---|" + "---:|" * len(ml_names))
    for cell, entry in r["injected_benchmark"]["cells"].items():
        row = " | ".join(_f3(entry[f"{n}_auc_vs_clean_heldout"])
                         for n in ml_names)
        lines.append(f"| {cell} | {row} |")
    lines.append("")

    lines.append("## Threshold sweep (score-quantile thresholds)\n")
    lines.append("| Detector | Target train rate | Held-out flag rate | "
                 "Pooled injected recall | Severe-only recall |")
    lines.append("|---|---:|---:|---:|---:|")
    for name, rows in r["threshold_sweep"].items():
        for row in rows:
            lines.append(
                f"| {name} | {_pct(row['target_train_rate'])} | "
                f"{_pct(row['heldout_flag_rate'])} | "
                f"{row['pooled_injected_recall']:.3f} | "
                f"{row['severe_only_injected_recall']:.3f} |")
    lines.append("")

    lines.append("## Feature-set ablation (IsolationForest)\n")
    lines.append("| Feature set | Features | Held-out flag rate | "
                 "Pooled injected recall | Recall by kind "
                 "(position/sog/course/gap) |")
    lines.append("|---|---|---:|---:|---|")
    for fs, entry in r["feature_ablation_isolation_forest"].items():
        by_kind = entry["injected_recall_by_kind"]
        kinds = "/".join(f"{by_kind[k]:.3f}" for k in
                         ["position_jump", "sog_spike", "course_flip",
                          "dropout_gap"])
        lines.append(f"| {fs} | {', '.join(entry['features'])} | "
                     f"{_pct(entry['heldout_flag_rate'])} | "
                     f"{entry['pooled_injected_recall']:.3f} | {kinds} |")
    lines.append("")

    lines.append("## Rule-threshold sensitivity (one at a time)\n")
    lines.append("| Variant | Held-out flag rate | Flagged | "
                 "Pooled injected recall | Severe-only recall |")
    lines.append("|---|---:|---:|---:|---:|")
    for vname, entry in r["rule_threshold_ablation"].items():
        lines.append(f"| {vname} | {_pct(entry['heldout_flag_rate'])} | "
                     f"{entry['heldout_flagged']} | "
                     f"{entry['pooled_injected_recall']:.3f} | "
                     f"{entry['severe_only_injected_recall']:.3f} |")
    lines.append("")

    lines.append("## Error analysis (held-out flags; heuristic categories, "
                 "not verified false positives)\n")
    for name in names:
        ea = r["error_analysis"][name]
        cats = ", ".join(f"{k} {v}" for k, v in ea["by_category"].items())
        lines.append(f"- **{name}**: {ea['flagged']} flagged; categories: "
                     f"{cats}. Ship types: "
                     f"{', '.join(f'{k} {v}' for k, v in list(ea['by_ship_type'].items())[:5])}.")
    lines.append("")
    lines.append("Missed injections by cell (top cells per detector):")
    for name in names:
        missed = r["error_analysis"]["missed_injections_by_cell"][name]
        top = ", ".join(f"{k} {v}" for k, v in list(missed.items())[:6])
        lines.append(f"- {name}: {top if top else 'none'}")
    lines.append("")

    cl = r["behaviour_clustering"]
    lines.append("## Vessel behaviour clustering (KMeans, one day)\n")
    sweep = ", ".join(f"k={k} silhouette {v['silhouette']:.3f}"
                      for k, v in cl["k_sweep"].items())
    lines.append(f"Silhouette sweep: {sweep}. Chosen k={cl['chosen_k']}; "
                 f"seed-stability ARI vs 4 other seeds: "
                 f"{[round(a, 3) for a in cl['seed_stability_ari']]}.\n")
    lines.append("| Cluster | Vessels | Median frac. stationary | "
                 "Median underway SOG (kn) | Median dwell (h) | "
                 "Top ship types |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for p in cl["profiles"]:
        fm = p["feature_medians"]
        lines.append(
            f"| {p['cluster']} | {p['n_vessels']} | "
            f"{fm['frac_stationary']:.3f} | "
            f"{fm['median_sog_underway_kn']:.1f} | "
            f"{p['median_dwell_hours']:.2f} | "
            f"{', '.join(f'{k} {v}' for k, v in list(p['ship_types'].items())[:4])} |")
    lines.append("")

    lines.append("## Bootstrap confidence intervals (held-out flag rates)\n")
    lines.append(f"Vessel-cluster bootstrap, "
                 f"{r['meta']['bootstrap_resamples']} resamples of "
                 "held-out vessels.\n")
    lines.append("| Quantity | Estimate | 95% CI |")
    lines.append("|---|---:|---|")
    boot = r["bootstrap"]["heldout_flag_rates_vessel_cluster_bootstrap"]
    for key, entry in boot.items():
        lines.append(f"| {key} | {_pct(entry['estimate'])} | "
                     f"[{_pct(entry['ci95'][0])}, {_pct(entry['ci95'][1])}] |")
    lines.append("")
    lines.append("## Limits\n")
    for limit in r["limits"]:
        lines.append(f"- {limit}")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
