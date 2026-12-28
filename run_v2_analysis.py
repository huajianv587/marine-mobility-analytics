"""V2 analysis: extended features, stronger detectors, vessel-group CV.

Usage:
    python run_v2_analysis.py [--sample data/...csv]
                              [--config config.example.json] [--seed 42]
                              [--quick] [--log-level INFO]

Writes results/v2_results.{json,md} and figures/*.png.

Design (honesty constraints unchanged): real DMA AIS has no anomaly
ground truth. Clean-segment flag rates are descriptive; recall/AUC and
all statistical tests refer only to faults injected into real tracks.
The gradient-boosting / logistic detectors are supervised on injected
faults from *train vessels only* and evaluated on injections in
disjoint vessels (final split and every CV fold), so no vessel leaks
across the train/test boundary.
"""
from __future__ import annotations

import argparse
import glob
import os

# Cap BLAS/OpenMP threads: on small CPU quotas, thread oversubscription
# in gradient boosting / forests costs far more than it saves.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "2")
import hashlib
import json
import logging
import platform
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from advanced import (
    INJECTION_SEVERITIES,
    auc,
    find_injection_sites,
    flag_breakdown,
    paired_bootstrap_recall,
    stratified_vessel_split,
)
from ais_real import downsample, load_sample, rule_flags, segments_for_track
from stats_tests import holm_adjust, mcnemar_exact, stratified_group_folds, wilson_ci
from trajectory_features import (
    EXTENDED_FEATURE_NAMES,
    ScoredDetector,
    V2Config,
    extended_features,
    fit_autoencoder,
    fit_isolation_forest_ext,
    fit_rank_ensemble,
    fit_supervised,
    injected_segment_rows,
)

logger = logging.getLogger("run_v2_analysis")
DETECTOR_ORDER = ["rules", "isolation_forest_base6", "isolation_forest_ext",
                  "autoencoder", "logistic_regression",
                  "hist_gradient_boosting", "ensemble_rank"]


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Dataset:
    """Tracks + per-vessel segments + extended features, computed once."""

    def __init__(self, sample: str, cfg: V2Config) -> None:
        tracks_raw = load_sample(sample)
        tracks = {m: downsample(p, cfg.min_interval_s)
                  for m, p in tracks_raw.items()}
        self.tracks = {m: p for m, p in tracks.items()
                       if len(p) >= cfg.min_pings_per_vessel}
        self.vessel_types = {
            m: (p[len(p) // 2]["ship_type"] or "(blank)")
            for m, p in self.tracks.items()}
        self.segs = {m: segments_for_track(m, p)
                     for m, p in self.tracks.items()}
        self.X = {m: extended_features(s, cfg.context_window)
                  for m, s in self.segs.items() if s}
        logger.info("dataset: %d vessels, %d segments",
                    len(self.tracks),
                    sum(len(s) for s in self.segs.values()))

    def matrix(self, vessels: list[int]) -> tuple[np.ndarray, list[Any]]:
        blocks = [self.X[m] for m in vessels if m in self.X]
        flat = [s for m in vessels for s in self.segs.get(m, [])]
        return (np.vstack(blocks) if blocks
                else np.empty((0, len(EXTENDED_FEATURE_NAMES)))), flat


def _fit_detectors(ds: Dataset, train_vessels: list[int],
                   cfg: V2Config) -> dict[str, ScoredDetector]:
    X_train, _ = ds.matrix(train_vessels)
    # Supervised training rows: injections in train vessels only,
    # distinct site seed from evaluation injections.
    train_sites = find_injection_sites(ds.tracks, train_vessels,
                                       seed=cfg.seed + 1000)
    train_rows = injected_segment_rows(
        ds.tracks, train_sites, cfg.final_n_per_cell, cfg.context_window)
    X_inj_train = np.vstack([r["X"] for r in train_rows])
    logger.info("supervised train: %d clean, %d injected segments "
                "(%d injections, train vessels only)",
                len(X_train), len(X_inj_train), len(train_rows))

    from sklearn.ensemble import IsolationForest

    base_model = IsolationForest(n_estimators=200,
                                 contamination=cfg.target_rate,
                                 random_state=cfg.seed, n_jobs=2)
    base_model.fit(X_train[:, :6])
    base_scores = -base_model.decision_function(X_train[:, :6])
    detectors: dict[str, ScoredDetector] = {
        "isolation_forest_base6": ScoredDetector(
            "isolation_forest_base6",
            lambda Z: -base_model.decision_function(Z[:, :6]),
            float(np.quantile(base_scores, 1 - cfg.target_rate)),
            len(X_train), "200 trees, original 6 features (reference)",
            base_model),
        "isolation_forest_ext": fit_isolation_forest_ext(X_train, cfg),
        "autoencoder": fit_autoencoder(X_train, cfg),
        "logistic_regression": fit_supervised(
            X_train, X_inj_train, cfg, kind="logreg"),
        "hist_gradient_boosting": fit_supervised(
            X_train, X_inj_train, cfg, kind="hgb"),
    }
    detectors["ensemble_rank"] = fit_rank_ensemble(
        [detectors["hist_gradient_boosting"],
         detectors["logistic_regression"]],
        X_train, cfg)
    return detectors


def evaluate_split(ds: Dataset, train_vessels: list[int],
                   test_vessels: list[int], cfg: V2Config,
                   n_per_cell: int, label: str) -> dict[str, Any]:
    """Fit on train vessels; evaluate clean flags + injected recall."""
    t0 = time.time()
    detectors = _fit_detectors(ds, train_vessels, cfg)
    X_train, _ = ds.matrix(train_vessels)
    X_test, test_segs = ds.matrix(test_vessels)
    sites = find_injection_sites(ds.tracks, test_vessels, seed=cfg.seed)
    rows = injected_segment_rows(ds.tracks, sites, n_per_cell,
                                 cfg.context_window)
    X_inj = np.vstack([r["X"] for r in rows])
    inj_owner = np.concatenate(
        [np.full(len(r["segments"]), i) for i, r in enumerate(rows)])
    inj_segs = [s for r in rows for s in r["segments"]]
    logger.info("%s: train %d vessels/%d segs, test %d/%d, "
                "%d injections (%d touched segs)",
                label, len(train_vessels), len(X_train),
                len(test_vessels), len(X_test), len(rows), len(inj_segs))

    # Per-detector segment scores/flags on clean test + injected segs.
    seg_scores: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    rule_test = np.array([len(rule_flags(s)) for s in test_segs],
                         dtype=float)
    rule_inj = np.array([len(rule_flags(s)) for s in inj_segs], dtype=float)
    seg_scores["rules"] = (rule_test, rule_inj)
    thresholds = {"rules": 0.5}  # >=1 rule firing
    for name, det in detectors.items():
        seg_scores[name] = (det.scores(X_test), det.scores(X_inj))
        thresholds[name] = det.threshold

    results: dict[str, Any] = {}
    detected: dict[str, list[bool]] = {}
    inj_max_score: dict[str, list[float]] = {}
    for name in DETECTOR_ORDER:
        clean_scores, inj_scores = seg_scores[name]
        clean_flags = clean_scores > thresholds[name]
        inj_flags = inj_scores > thresholds[name]
        det_list, score_list = [], []
        for i in range(len(rows)):
            mask = inj_owner == i
            det_list.append(bool(inj_flags[mask].any()))
            score_list.append(float(inj_scores[mask].max()))
        detected[name] = det_list
        inj_max_score[name] = score_list
        boot = paired_bootstrap_recall(det_list, n_boot=cfg.n_boot,
                                       seed=cfg.seed)
        severe = [i for i, r in enumerate(rows)
                  if r["severity"] == INJECTION_SEVERITIES[r["kind"]][-1][0]]
        per_kind = {}
        for kind in INJECTION_SEVERITIES:
            idx = [i for i, r in enumerate(rows) if r["kind"] == kind]
            per_kind[kind] = {
                "n": len(idx),
                "recall": float(np.mean([det_list[i] for i in idx])),
                "wilson_ci95": wilson_ci(
                    int(sum(det_list[i] for i in idx)), len(idx)),
            }
        results[name] = {
            "note": (detectors[name].note if name in detectors
                     else "transparent thresholds (RuleConfig defaults)"),
            "threshold": float(thresholds[name]),
            "clean_test_flag_rate": float(clean_flags.mean()),
            "clean_test_flagged": int(clean_flags.sum()),
            "pooled_injected_recall": boot["recall"],
            "pooled_recall_ci95": boot["ci95"],
            "severe_only_recall": float(
                np.mean([det_list[i] for i in severe])),
            "auc_injected_vs_clean": auc(score_list, clean_scores),
            "recall_by_kind": per_kind,
        }
        logger.info("%s %s: clean flag %.3f%%, pooled recall %.3f, "
                    "AUC %.3f", label, name,
                    100 * clean_flags.mean(), boot["recall"],
                    results[name]["auc_injected_vs_clean"] or float("nan"))

    cells: dict[str, Any] = {}
    for kind, severities in INJECTION_SEVERITIES.items():
        for sev_label, _ in severities:
            idx = [i for i, r in enumerate(rows)
                   if r["kind"] == kind and r["severity"] == sev_label]
            cells[f"{kind}:{sev_label}"] = {
                "n": len(idx),
                **{f"{name}_recall": float(
                    np.mean([detected[name][i] for i in idx]))
                   for name in DETECTOR_ORDER},
            }
    return {
        "label": label,
        "train_vessels": len(train_vessels),
        "test_vessels": len(test_vessels),
        "train_segments": int(len(X_train)),
        "test_segments": int(len(X_test)),
        "n_injections": len(rows),
        "detectors": results,
        "cells": cells,
        "seconds": round(time.time() - t0, 1),
        "_detected": detected,
        "_rows": rows,
        "_seg_scores": seg_scores,
        "_thresholds": thresholds,
        "_test_segs": test_segs,
        "_X_test": X_test,
        "_X_train": X_train,
        "_detector_objs": detectors,
    }


def strip_private(split: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in split.items() if not k.startswith("_")}


def cross_validate(ds: Dataset, cfg: V2Config) -> dict[str, Any]:
    folds = stratified_group_folds(ds.vessel_types, cfg.n_folds, cfg.seed)
    all_vessels = sorted(ds.tracks)
    fold_results = []
    for k, test_vessels in enumerate(folds):
        train_vessels = [m for m in all_vessels if m not in set(test_vessels)]
        split = evaluate_split(ds, train_vessels, test_vessels, cfg,
                               cfg.cv_n_per_cell, f"cv_fold_{k}")
        fold_results.append(strip_private(split))
    aggregate: dict[str, Any] = {}
    for name in DETECTOR_ORDER:
        for metric in ("clean_test_flag_rate", "pooled_injected_recall",
                       "severe_only_recall", "auc_injected_vs_clean"):
            vals = np.array([f["detectors"][name][metric]
                             for f in fold_results], dtype=float)
            aggregate.setdefault(name, {})[metric] = {
                "mean": float(vals.mean()),
                "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                "min": float(vals.min()), "max": float(vals.max()),
                "per_fold": [float(v) for v in vals],
            }
    return {"n_folds": cfg.n_folds,
            "fold_test_vessel_counts": [len(f) for f in folds],
            "folds": fold_results, "aggregate": aggregate}


def statistical_tests(split: dict[str, Any]) -> dict[str, Any]:
    detected = split["_detected"]
    out: dict[str, Any] = {}
    for reference in ("rules", "isolation_forest_base6"):
        family = {}
        raw_p = {}
        for name in DETECTOR_ORDER:
            if name == reference:
                continue
            test = mcnemar_exact(detected[name], detected[reference])
            family[name] = test
            raw_p[name] = float(test["p_value"])
        adjusted = holm_adjust(raw_p)
        for name in family:
            family[name]["p_value_holm"] = adjusted[name]
            family[name]["significant_holm_0.05"] = adjusted[name] < 0.05
        out[f"vs_{reference}"] = family
    return out


def error_analysis(split: dict[str, Any]) -> dict[str, Any]:
    rows, detected = split["_rows"], split["_detected"]
    test_segs = split["_test_segs"]
    rule_flags_arr = np.array([bool(rule_flags(s)) for s in test_segs])
    out: dict[str, Any] = {"clean_flag_breakdown": {},
                           "misses_by_ship_type": {},
                           "flag_rate_by_speed_regime": {}}
    for name in DETECTOR_ORDER:
        clean_scores, _ = split["_seg_scores"][name]
        flags = clean_scores > split["_thresholds"][name]
        out["clean_flag_breakdown"][name] = flag_breakdown(
            test_segs, flags, rule_flags_arr)
        regimes: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for seg, flag in zip(test_segs, flags, strict=True):
            sog = seg.sog1 if seg.sog1 is not None else 0.0
            regime = ("stationary<=0.5kn" if sog <= 0.5 else
                      "slow<3kn" if sog < 3 else
                      "underway3-15kn" if sog < 15 else "fast>=15kn")
            regimes[regime][1] += 1
            regimes[regime][0] += int(flag)
        out["flag_rate_by_speed_regime"][name] = {
            k: {"flagged": v[0], "n": v[1], "rate": v[0] / v[1]}
            for k, v in sorted(regimes.items())}
        misses = [rows[i] for i, d in enumerate(detected[name]) if not d]
        out["misses_by_ship_type"][name] = dict(
            Counter(r["ship_type"] for r in misses).most_common(8))
        out.setdefault("misses_by_kind", {})[name] = dict(
            Counter(r["kind"] for r in misses))
    # Threshold sweep for the two strongest families: flag budget vs recall.
    sweep: dict[str, Any] = {}
    for name in ("isolation_forest_ext", "hist_gradient_boosting",
                 "autoencoder", "ensemble_rank"):
        clean_scores, inj_scores = split["_seg_scores"][name]
        train_scores = split["_detector_objs"][name].scores(split["_X_train"])
        owner_counts = [len(r["segments"]) for r in rows]
        owner = np.concatenate([np.full(c, i)
                                for i, c in enumerate(owner_counts)])
        sweep[name] = {}
        for rate in (0.005, 0.01, 0.02, 0.03):
            thr = float(np.quantile(train_scores, 1 - rate))
            inj_flags = inj_scores > thr
            det = [bool(inj_flags[owner == i].any())
                   for i in range(len(rows))]
            sweep[name][f"target_{rate:.3f}"] = {
                "threshold": thr,
                "clean_test_flag_rate": float((clean_scores > thr).mean()),
                "pooled_injected_recall": float(np.mean(det)),
            }
    out["threshold_sweep"] = sweep
    return out


def permutation_importance(split: dict[str, Any],
                           cfg: V2Config) -> dict[str, Any]:
    from sklearn.inspection import permutation_importance

    rng = np.random.default_rng(cfg.seed)
    X_test, rows = split["_X_test"], split["_rows"]
    n_clean = min(5000, len(X_test))
    clean_idx = np.sort(rng.choice(len(X_test), n_clean, replace=False))
    X_inj = np.vstack([r["X"] for r in rows])
    X = np.vstack([X_test[clean_idx], X_inj])
    y = np.concatenate([np.zeros(n_clean), np.ones(len(X_inj))])
    model = split["_detector_objs"]["hist_gradient_boosting"].model
    result = permutation_importance(
        model, X, y, n_repeats=5, random_state=cfg.seed,
        scoring="roc_auc", n_jobs=2)
    order = np.argsort(result.importances_mean)[::-1]
    return {
        "method": "permutation importance (ROC AUC drop), HGB, "
                  f"{n_clean} clean held-out + {len(X_inj)} injected "
                  "segments, 5 repeats",
        "features": [
            {"feature": EXTENDED_FEATURE_NAMES[j],
             "importance_mean": float(result.importances_mean[j]),
             "importance_sd": float(result.importances_std[j])}
            for j in order],
    }


# ------------------------------------------------------------------- figures
def make_figures(final: dict[str, Any], cv: dict[str, Any],
                 importance: dict[str, Any], out_dir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    cells = final["cells"]

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), sharey=True)
    for ax, (kind, severities) in zip(axes.flat,
                                      INJECTION_SEVERITIES.items(), strict=True):
        labels = [s for s, _ in severities]
        for name in DETECTOR_ORDER:
            ax.plot(labels,
                    [cells[f"{kind}:{s}"][f"{name}_recall"]
                     for s in labels],
                    marker="o", label=name)
        ax.set_title(kind)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.3)
    axes.flat[0].set_ylabel("injected-fault recall")
    axes.flat[2].set_ylabel("injected-fault recall")
    fig.suptitle("Recall by injected fault kind/severity "
                 "(held-out vessels; no real-world ground truth)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8,
               frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    p = out_dir / "recall_by_severity.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    written.append(str(p))

    fig, ax = plt.subplots(figsize=(8, 4.2))
    for j, name in enumerate(DETECTOR_ORDER):
        vals = cv["aggregate"][name]["pooled_injected_recall"]["per_fold"]
        ax.scatter(np.full(len(vals), j) + np.linspace(-0.12, 0.12,
                                                       len(vals)),
                   vals, zorder=3)
        ax.scatter([j], [np.mean(vals)], marker="_", s=900, color="black",
                   zorder=4)
    ax.set_xticks(range(len(DETECTOR_ORDER)))
    ax.set_xticklabels(DETECTOR_ORDER, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("pooled injected recall per fold")
    ax.set_title(f"{cv['n_folds']}-fold cross-validation by vessel "
                 "(points = folds, bar = mean)")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    p = out_dir / "cv_by_vessel.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    written.append(str(p))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name in DETECTOR_ORDER:
        d = final["detectors"][name]
        ax.scatter(100 * d["clean_test_flag_rate"],
                   d["pooled_injected_recall"], s=70)
        ax.annotate(name, (100 * d["clean_test_flag_rate"],
                           d["pooled_injected_recall"]),
                    fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("clean held-out flag rate (%) — descriptive, no labels")
    ax.set_ylabel("pooled injected-fault recall")
    ax.set_title("Flag budget vs injected recall (final held-out split)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = out_dir / "flag_rate_vs_recall.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    written.append(str(p))

    top = importance["features"][:12][::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.barh([f["feature"] for f in top],
            [f["importance_mean"] for f in top],
            xerr=[f["importance_sd"] for f in top], capsize=3)
    ax.set_xlabel("permutation importance (ROC AUC drop)")
    ax.set_title("HistGradientBoosting feature importance (top 12)")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    p = out_dir / "feature_importance.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    written.append(str(p))

    kinds = list(INJECTION_SEVERITIES)
    matrix = np.array([[cells[f"{kind}:{sev}"]
                        ["hist_gradient_boosting_recall"]
                        for sev, _ in INJECTION_SEVERITIES[kind]]
                       for kind in kinds])
    fig, ax = plt.subplots(figsize=(7, 3.8))
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["mild", "moderate", "strong", "severe"])
    ax.set_yticks(range(len(kinds)))
    ax.set_yticklabels(kinds)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                    color="white" if matrix[i, j] < 0.6 else "black",
                    fontsize=9)
    ax.set_title("HGB injected recall by kind x severity (held-out)")
    fig.colorbar(im, ax=ax, label="recall")
    fig.tight_layout()
    p = out_dir / "hgb_error_heatmap.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    written.append(str(p))
    return written


# ------------------------------------------------------------------ markdown
def render_markdown(r: dict[str, Any]) -> str:
    final, cv = r["final_split"], r["cross_validation"]
    lines = [
        "# V2 results: extended features, stronger detectors, vessel CV",
        "",
        "> No real-world anomaly ground truth exists. Clean flag rates are",
        "> descriptive; recall/AUC/tests refer only to faults injected",
        "> into real tracks in held-out vessels. HGB/logistic detectors",
        "> are supervised on injected faults from train vessels only.",
        "",
        f"Sample `{r['meta']['sample']}` (sha256 "
        f"`{r['meta']['sample_sha256'][:16]}…`), seed {r['meta']['seed']}, "
        f"{r['meta']['vessels']} vessels, {r['meta']['segments']:,} segments.",
        "",
        "## Final held-out-vessel split (same split as advanced analysis)",
        "",
        "| Detector | Clean flag rate | Pooled recall [95% CI] | "
        "Severe recall | AUC |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in DETECTOR_ORDER:
        d = final["detectors"][name]
        lines.append(
            f"| {name} | {100*d['clean_test_flag_rate']:.3f}% | "
            f"{d['pooled_injected_recall']:.3f} "
            f"[{d['pooled_recall_ci95'][0]:.3f}, "
            f"{d['pooled_recall_ci95'][1]:.3f}] | "
            f"{d['severe_only_recall']:.3f} | "
            f"{d['auc_injected_vs_clean']:.3f} |")
    lines += ["", f"## {cv['n_folds']}-fold cross-validation by vessel "
              "(mean ± sd across folds)", "",
              "| Detector | Clean flag rate | Pooled recall | AUC |",
              "|---|---:|---:|---:|"]
    for name in DETECTOR_ORDER:
        a = cv["aggregate"][name]
        lines.append(
            f"| {name} | {100*a['clean_test_flag_rate']['mean']:.3f}% ± "
            f"{100*a['clean_test_flag_rate']['sd']:.3f}% | "
            f"{a['pooled_injected_recall']['mean']:.3f} ± "
            f"{a['pooled_injected_recall']['sd']:.3f} | "
            f"{a['auc_injected_vs_clean']['mean']:.3f} ± "
            f"{a['auc_injected_vs_clean']['sd']:.3f} |")
    lines += ["", "## Paired McNemar tests (final split, Holm-corrected)",
              ""]
    for ref, family in r["statistical_tests"].items():
        lines += [f"### {ref.replace('_', ' ')}", "",
                  "| Detector | Recall diff | Discordant (this/ref) | "
                  "p (Holm) |", "|---|---:|---:|---:|"]
        for name, t in family.items():
            lines.append(
                f"| {name} | {t['recall_diff_a_minus_b']:+.3f} | "
                f"{t['a_only']}/{t['b_only']} | "
                f"{'<1e-300' if t['p_value_holm'] == 0 else format(t['p_value_holm'], '.3g')} |")
        lines.append("")
    lines += ["## Recall by fault kind (final split)", "",
              "| Detector | " + " | ".join(INJECTION_SEVERITIES) + " |",
              "|---|" + "---:|" * len(INJECTION_SEVERITIES)]
    for name in DETECTOR_ORDER:
        by_kind = final["detectors"][name]["recall_by_kind"]
        lines.append(f"| {name} | " + " | ".join(
            f"{by_kind[k]['recall']:.3f}" for k in INJECTION_SEVERITIES)
            + " |")
    lines += ["", "Full per-cell, error-analysis, threshold-sweep and "
              "feature-importance detail: `results/v2_results.json`. "
              "Figures: `figures/`.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample", default=None)
    ap.add_argument("--config", default=None, help="JSON V2Config file")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--quick", action="store_true",
                    help="smoke run: 3 folds, fewer injections")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S")
    cfg = V2Config()
    if args.config:
        cfg = V2Config.from_dict(
            json.loads(Path(args.config).read_text(encoding="utf-8")))
    if args.seed is not None:
        cfg = replace(cfg, seed=args.seed)
    if args.quick:
        cfg = replace(cfg, n_folds=3, cv_n_per_cell=30,
                      final_n_per_cell=60, n_boot=200)
    sample = args.sample or sorted(glob.glob("data/aisdk-*-sample-*.csv"))[-1]
    t_start = time.time()
    ds = Dataset(sample, cfg)

    train_vessels, test_vessels = stratified_vessel_split(
        ds.vessel_types, seed=cfg.seed)
    final = evaluate_split(ds, train_vessels, test_vessels, cfg,
                           cfg.final_n_per_cell, "final_split")
    cv = cross_validate(ds, cfg)
    stats = statistical_tests(final)
    errors = error_analysis(final)
    importance = permutation_importance(final, cfg)
    figures = make_figures(final, cv, importance, Path("figures"))

    import sklearn
    result = {
        "meta": {
            "sample": sample,
            "sample_sha256": sha256_of(sample),
            "seed": cfg.seed,
            "config": cfg.to_dict(),
            "vessels": len(ds.tracks),
            "segments": int(sum(len(s) for s in ds.segs.values())),
            "extended_features": EXTENDED_FEATURE_NAMES,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "seconds": round(time.time() - t_start, 1),
            "honesty": "No real-world anomaly ground truth; recall/AUC/"
                       "tests are injected-fault only. HGB/logistic "
                       "supervised on injected faults from train "
                       "vessels only.",
        },
        "final_split": strip_private(final),
        "cross_validation": cv,
        "statistical_tests": stats,
        "error_analysis": errors,
        "feature_importance": importance,
        "figures": figures,
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/v2_results.json").write_text(
        json.dumps(result, indent=2, default=float), encoding="utf-8")
    Path("results/v2_results.md").write_text(
        render_markdown(result), encoding="utf-8")
    logger.info("wrote results/v2_results.{json,md} and %d figures "
                "in %.1fs", len(figures), time.time() - t_start)
    for name in DETECTOR_ORDER:
        d = final["detectors"][name]
        a = cv["aggregate"][name]["pooled_injected_recall"]
        print(f"{name:28s} final recall {d['pooled_injected_recall']:.3f} "
              f"clean flag {100*d['clean_test_flag_rate']:.3f}% | "
              f"CV recall {a['mean']:.3f} ± {a['sd']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
