"""Cross-day generalisation, stronger models, calibration, latency.

Usage:
    python download_ais_sample.py --date 2024-06-15 --modulus 25
    python download_ais_sample.py --date 2024-12-15 --modulus 25
    python run_cross_day_analysis.py [--quick] [--log-level INFO]

Writes results/cross_day_results.{json,md} and figures/cross_day_*.png,
figures/calibration_curves.png, figures/latency_throughput.png.

Design (honesty constraints unchanged): real DMA AIS has no anomaly
ground truth. Clean flag rates are descriptive; recall/AUC/tests refer
only to faults injected into real tracks. Supervised detectors are
trained on injected faults from train vessels of the *source* day only.

Four protocols, all with vessel-disjoint train/test and the matched
nominal 1% clean-train flag budget:

* ``within_day_a`` / ``within_day_b``: stratified vessel split of one
  day (2024-06-15 summer / 2024-12-15 winter), same design as v2;
* ``cross_day_a_to_b``: fit/calibrate on day-A train vessels, evaluate
  on day-B vessels whose MMSI is not in the day-A train set (so no
  vessel is seen in training, even though the deterministic hash
  subsample overlaps between days);
* ``cross_day_b_to_a``: the reverse direction.

The detector set extends v2 with a deeper HGB variant, ExtraTrees,
RandomForest, an MLP classifier and a rank ensemble of the three
strongest families. A separate calibration study refits three
detectors on a fit subset of day-A train vessels, recalibrates
(Platt/isotonic) and builds split-conformal sets on the remaining
vessel-disjoint calibration vessels, then measures calibration and
coverage on day-A held-out vessels and on day B. Calibration sets are
constructed at a stated artificial prevalence (25% injected segments);
probabilities have no real-world prevalence interpretation.
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import numpy as np

from advanced import (
    INJECTION_SEVERITIES,
    auc,
    find_injection_sites,
    paired_bootstrap_recall,
    stratified_vessel_split,
)
from ais_real import dwell_episodes, load_sample, rule_flags
from calibration import (
    IsotonicCalibrator,
    PlattCalibrator,
    calibration_metrics,
    conformal_evaluation,
    conformal_quantile,
)
from latency import machine_info, model_size_bytes, profile_detector, time_fit
from run_v2_analysis import Dataset
from stats_tests import holm_adjust, mcnemar_exact, wilson_ci
from trajectory_features import (
    EXTENDED_FEATURE_NAMES,
    ScoredDetector,
    V2Config,
    extended_features,
    fit_rank_ensemble,
    fit_supervised,
    injected_segment_rows,
)

logger = logging.getLogger("run_cross_day_analysis")

DETECTOR_ORDER = [
    "rules", "isolation_forest_base6", "logistic_regression",
    "hist_gradient_boosting", "hist_gradient_boosting_deep",
    "extra_trees", "random_forest", "mlp_classifier",
    "ensemble_rank_strong",
]
SUPERVISED_KINDS = {
    "logistic_regression": "logreg",
    "hist_gradient_boosting": "hgb",
    "hist_gradient_boosting_deep": "hgb_deep",
    "extra_trees": "extra_trees",
    "random_forest": "random_forest",
    "mlp_classifier": "mlp",
}
CALIBRATION_DETECTORS = ["logistic_regression", "hist_gradient_boosting",
                         "extra_trees"]
CALIBRATION_PREVALENCE = 0.25  # artificial, stated everywhere it is used


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def day_summary(sample: str, ds: Dataset) -> dict[str, Any]:
    """Descriptive statistics for one sampled day (no labels involved)."""
    raw = load_sample(sample)
    pings = [p for v in ds.tracks.values() for p in v]
    sogs = np.array([p["sog_kn"] for p in pings if p["sog_kn"] is not None])
    lats = [p["latitude"] for p in pings]
    lons = [p["longitude"] for p in pings]
    dwell = [ep for v in ds.tracks.values() for ep in dwell_episodes(v)]
    dwell_h = np.array([(b - a) / 3600.0 for a, b in dwell])
    types = Counter(ds.vessel_types.values())
    return {
        "sample": sample,
        "sample_sha256": sha256_of(sample),
        "messages_kept": int(sum(len(v) for v in raw.values())),
        "vessels_raw": len(raw),
        "vessels_after_filter": len(ds.tracks),
        "messages_downsampled": int(len(pings)),
        "segments": int(sum(len(s) for s in ds.segs.values())),
        "bbox": {"lat_min": min(lats), "lat_max": max(lats),
                 "lon_min": min(lons), "lon_max": max(lons)},
        "sog_kn_percentiles": {
            f"p{int(q)}": float(np.percentile(sogs, q))
            for q in (50, 90, 99)},
        "sog_kn_max": float(sogs.max()),
        "fleet_mix_top10": dict(types.most_common(10)),
        "dwell_episodes": int(len(dwell)),
        "dwell_median_hours": float(np.median(dwell_h)) if len(dwell) else None,
        "dwell_p90_hours": (float(np.percentile(dwell_h, 90))
                            if len(dwell) else None),
    }


def fit_detectors(ds: Dataset, train_vessels: list[int],
                  cfg: V2Config) -> tuple[dict[str, ScoredDetector],
                                            dict[str, float]]:
    """Fit the extended detector set; also return per-detector fit times."""
    X_train, _ = ds.matrix(train_vessels)
    train_sites = find_injection_sites(ds.tracks, train_vessels,
                                       seed=cfg.seed + 1000)
    train_rows = injected_segment_rows(
        ds.tracks, train_sites, cfg.final_n_per_cell, cfg.context_window)
    X_inj = np.vstack([r["X"] for r in train_rows])
    logger.info("fit: %d train vessels, %d clean + %d injected segments",
                len(train_vessels), len(X_train), len(X_inj))

    detectors: dict[str, ScoredDetector] = {}
    fit_seconds: dict[str, float] = {}

    def _fit_if() -> ScoredDetector:
        from sklearn.ensemble import IsolationForest

        model = IsolationForest(n_estimators=200,
                                contamination=cfg.target_rate,
                                random_state=cfg.seed, n_jobs=2)
        model.fit(X_train[:, :6])
        scores = -model.decision_function(X_train[:, :6])
        return ScoredDetector(
            "isolation_forest_base6",
            lambda Z: -model.decision_function(Z[:, :6]),
            float(np.quantile(scores, 1 - cfg.target_rate)),
            len(X_train), "200 trees, original 6 features (reference)",
            model)

    detectors["isolation_forest_base6"], fit_seconds[
        "isolation_forest_base6"] = time_fit(_fit_if)
    for name, kind in SUPERVISED_KINDS.items():
        detectors[name], fit_seconds[name] = time_fit(
            lambda kind=kind: fit_supervised(X_train, X_inj, cfg, kind=kind))
        logger.info("fitted %s in %.1fs", name, fit_seconds[name])
    detectors["ensemble_rank_strong"], fit_seconds[
        "ensemble_rank_strong"] = time_fit(lambda: fit_rank_ensemble(
            [detectors["hist_gradient_boosting_deep"],
             detectors["extra_trees"],
             detectors["logistic_regression"]],
            X_train, cfg, name="ensemble_rank_strong"))
    return detectors, fit_seconds


def evaluate(detectors: dict[str, ScoredDetector], test_ds: Dataset,
             test_vessels: list[int], cfg: V2Config,
             n_per_cell: int) -> dict[str, Any]:
    """Clean flag rates + injected recall on test vessels of one day."""
    X_test, test_segs = test_ds.matrix(test_vessels)
    sites = find_injection_sites(test_ds.tracks, test_vessels, seed=cfg.seed)
    rows = injected_segment_rows(test_ds.tracks, sites, n_per_cell,
                                 cfg.context_window)
    X_inj = np.vstack([r["X"] for r in rows])
    owner = np.concatenate([np.full(len(r["segments"]), i)
                            for i, r in enumerate(rows)])
    inj_segs = [s for r in rows for s in r["segments"]]

    seg_scores: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "rules": (np.array([len(rule_flags(s)) for s in test_segs],
                           dtype=float),
                  np.array([len(rule_flags(s)) for s in inj_segs],
                           dtype=float))}
    thresholds = {"rules": 0.5}
    for name, det in detectors.items():
        seg_scores[name] = (det.scores(X_test), det.scores(X_inj))
        thresholds[name] = det.threshold

    results: dict[str, Any] = {}
    detected: dict[str, list[bool]] = {}
    for name in DETECTOR_ORDER:
        clean_scores, inj_scores = seg_scores[name]
        clean_flags = clean_scores > thresholds[name]
        inj_flags = inj_scores > thresholds[name]
        det_list = [bool(inj_flags[owner == i].any())
                    for i in range(len(rows))]
        inj_max = [float(inj_scores[owner == i].max())
                   for i in range(len(rows))]
        detected[name] = det_list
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
            "severe_only_recall": float(np.mean([det_list[i]
                                                 for i in severe])),
            "auc_injected_vs_clean": auc(inj_max, clean_scores),
            "recall_by_kind": per_kind,
        }
        logger.info("%s: clean flag %.3f%%, pooled recall %.3f, AUC %.3f",
                    name, 100 * clean_flags.mean(), boot["recall"],
                    results[name]["auc_injected_vs_clean"] or float("nan"))

    cells: dict[str, Any] = {}
    for kind, severities in INJECTION_SEVERITIES.items():
        for sev_label, _ in severities:
            idx = [i for i, r in enumerate(rows)
                   if r["kind"] == kind and r["severity"] == sev_label]
            cells[f"{kind}:{sev_label}"] = {
                "n": len(idx),
                **{f"{name}_recall": float(np.mean([detected[name][i]
                                                    for i in idx]))
                   for name in DETECTOR_ORDER},
            }
    # Paired tests vs the v2 HGB reference, Holm-corrected per protocol.
    family, raw_p = {}, {}
    for name in DETECTOR_ORDER:
        if name == "hist_gradient_boosting":
            continue
        test = mcnemar_exact(detected[name],
                             detected["hist_gradient_boosting"])
        family[name] = test
        raw_p[name] = float(test["p_value"])
    adjusted = holm_adjust(raw_p)
    for name in family:
        family[name]["p_value_holm"] = adjusted[name]
        family[name]["significant_holm_0.05"] = adjusted[name] < 0.05
    return {
        "test_vessels": len(test_vessels),
        "test_segments": int(len(X_test)),
        "n_injections": len(rows),
        "detectors": results,
        "cells": cells,
        "mcnemar_vs_hist_gradient_boosting": family,
        "_X_test": X_test, "_test_segs": test_segs,
    }


def run_protocol(label: str, train_ds: Dataset, train_vessels: list[int],
                 test_ds: Dataset, test_vessels: list[int],
                 cfg: V2Config, n_per_cell: int) -> dict[str, Any]:
    t0 = time.time()
    detectors, fit_seconds = fit_detectors(train_ds, train_vessels, cfg)
    out = evaluate(detectors, test_ds, test_vessels, cfg, n_per_cell)
    out.update({
        "label": label,
        "train_vessels": len(train_vessels),
        "fit_seconds": {k: round(v, 3) for k, v in fit_seconds.items()},
        "seconds": round(time.time() - t0, 1),
        "_detectors": detectors,
    })
    logger.info("%s done in %.1fs", label, out["seconds"])
    return out


# ------------------------------------------------- calibration / conformal
def _prevalence_set(clean_X: np.ndarray, inj_X: np.ndarray,
                    prevalence: float, seed: int) -> tuple[np.ndarray,
                                                            np.ndarray]:
    """Segment set with a stated injected prevalence (clean subsampled)."""
    rng = np.random.default_rng(seed)
    n_clean = int(round(len(inj_X) * (1.0 - prevalence) / prevalence))
    n_clean = min(n_clean, len(clean_X))
    idx = np.sort(rng.choice(len(clean_X), n_clean, replace=False))
    X = np.vstack([clean_X[idx], inj_X])
    y = np.concatenate([np.zeros(n_clean), np.ones(len(inj_X))])
    return X, y


def calibration_study(ds_a: Dataset, train_a: list[int], test_a: list[int],
                      ds_b: Dataset, test_b: list[int],
                      cfg: V2Config, n_per_cell: int) -> dict[str, Any]:
    """Vessel-disjoint recalibration + conformal, same-day and cross-day."""
    fit_vessels, calib_vessels = stratified_vessel_split(
        {m: ds_a.vessel_types[m] for m in train_a},
        seed=cfg.seed + 123, train_frac=0.7)
    logger.info("calibration study: fit %d vessels, calib %d, "
                "test A %d, test B %d", len(fit_vessels),
                len(calib_vessels), len(test_a), len(test_b))
    X_fit, _ = ds_a.matrix(fit_vessels)
    fit_sites = find_injection_sites(ds_a.tracks, fit_vessels,
                                     seed=cfg.seed + 1000)
    fit_rows = injected_segment_rows(ds_a.tracks, fit_sites,
                                     cfg.final_n_per_cell,
                                     cfg.context_window)
    X_inj_fit = np.vstack([r["X"] for r in fit_rows])

    def labelled_set(ds: Dataset, vessels: list[int], site_seed: int,
                     sample_seed: int) -> tuple[np.ndarray, np.ndarray]:
        X_clean, _ = ds.matrix(vessels)
        sites = find_injection_sites(ds.tracks, vessels, seed=site_seed)
        rows = injected_segment_rows(ds.tracks, sites, n_per_cell,
                                     cfg.context_window)
        X_inj = np.vstack([r["X"] for r in rows])
        return _prevalence_set(X_clean, X_inj, CALIBRATION_PREVALENCE,
                               sample_seed)

    X_cal, y_cal = labelled_set(ds_a, calib_vessels, cfg.seed + 2000,
                                cfg.seed + 2001)
    X_test_a, y_test_a = labelled_set(ds_a, test_a, cfg.seed,
                                      cfg.seed + 2002)
    X_test_b, y_test_b = labelled_set(ds_b, test_b, cfg.seed,
                                      cfg.seed + 2003)
    out: dict[str, Any] = {
        "prevalence": CALIBRATION_PREVALENCE,
        "prevalence_note": "artificial segment-level prevalence of the "
                           "constructed calibration/evaluation sets; not "
                           "a real-world anomaly rate",
        "fit_vessels": len(fit_vessels),
        "calibration_vessels": len(calib_vessels),
        "calibration_set": {"n": int(len(y_cal)),
                            "n_injected": int(y_cal.sum())},
        "test_day_a_set": {"n": int(len(y_test_a)),
                           "n_injected": int(y_test_a.sum())},
        "test_day_b_set": {"n": int(len(y_test_b)),
                           "n_injected": int(y_test_b.sum())},
        "detectors": {},
        "_curves": {},
    }
    for name in CALIBRATION_DETECTORS:
        det = fit_supervised(X_fit, X_inj_fit, cfg,
                             kind=SUPERVISED_KINDS[name])
        p_cal = np.clip(det.scores(X_cal), 0.0, 1.0)
        platt = PlattCalibrator().fit(y_cal, p_cal)
        isotonic = IsotonicCalibrator().fit(y_cal, p_cal)
        variants = {"raw": lambda p: p,
                    "platt": platt.predict,
                    "isotonic": isotonic.predict}
        entry: dict[str, Any] = {"note": det.note, "variants": {}}
        curves: dict[str, Any] = {}
        for variant, transform in variants.items():
            entry["variants"][variant] = {}
            for set_label, X_t, y_t in (("day_a_held_out", X_test_a,
                                         y_test_a),
                                        ("day_b_cross_day", X_test_b,
                                         y_test_b)):
                p_t = np.clip(transform(np.clip(det.scores(X_t), 0.0, 1.0)),
                              0.0, 1.0)
                entry["variants"][variant][set_label] = \
                    calibration_metrics(y_t, p_t)
                curves[f"{variant}:{set_label}"] = (y_t, p_t)
            # Conformal quantiles from the calibration vessels, coverage
            # measured on both test sets (raw and recalibrated scores).
            p_cal_v = np.clip(transform(p_cal), 0.0, 1.0)
            conformal: dict[str, Any] = {}
            for alpha in (0.10, 0.05):
                q = conformal_quantile(y_cal, p_cal_v, alpha)
                conformal[f"alpha_{alpha:.2f}"] = {
                    "target_coverage": 1.0 - alpha,
                    "day_a_held_out": conformal_evaluation(
                        y_test_a,
                        np.clip(transform(np.clip(det.scores(X_test_a),
                                                  0.0, 1.0)), 0.0, 1.0), q),
                    "day_b_cross_day": conformal_evaluation(
                        y_test_b,
                        np.clip(transform(np.clip(det.scores(X_test_b),
                                                  0.0, 1.0)), 0.0, 1.0), q),
                }
            entry["variants"][variant]["conformal"] = conformal
        out["detectors"][name] = entry
        out["_curves"][name] = curves
        logger.info("calibration %s done", name)
    return out


# ------------------------------------------------------------------- drift
def feature_drift(ds_a: Dataset, ds_b: Dataset, seed: int = 42,
                  max_n: int = 20_000) -> dict[str, Any]:
    """Per-feature two-sample KS statistic between the two days' clean
    segments (descriptive distribution shift, not a detector result)."""
    from scipy import stats

    rng = np.random.default_rng(seed)
    X_a, _ = ds_a.matrix(sorted(ds_a.tracks))
    X_b, _ = ds_b.matrix(sorted(ds_b.tracks))
    sub_a = X_a[np.sort(rng.choice(len(X_a), min(max_n, len(X_a)),
                                   replace=False))]
    sub_b = X_b[np.sort(rng.choice(len(X_b), min(max_n, len(X_b)),
                                   replace=False))]
    features = {}
    for j, name in enumerate(EXTENDED_FEATURE_NAMES):
        ks = stats.ks_2samp(sub_a[:, j], sub_b[:, j])
        features[name] = {
            "median_day_a": float(np.median(X_a[:, j])),
            "median_day_b": float(np.median(X_b[:, j])),
            "ks_statistic": float(ks.statistic),
            "ks_p_value": float(ks.pvalue),
        }
    ranked = sorted(features.items(), key=lambda kv: -kv[1]["ks_statistic"])
    return {"n_day_a": int(len(sub_a)), "n_day_b": int(len(sub_b)),
            "features": features,
            "largest_shift_features": [name for name, _ in ranked[:8]]}


# ------------------------------------------------------------------ latency
def latency_study(protocol: dict[str, Any], ds_b: Dataset,
                  cfg: V2Config, quick: bool) -> dict[str, Any]:
    """Profile the cross-day A->B detectors on day-B segments."""
    detectors = protocol["_detectors"]
    X_test = protocol["_X_test"]
    test_segs = protocol["_test_segs"]
    repeats = 5 if quick else 20
    out: dict[str, Any] = {"machine": machine_info(),
                           "fit_seconds": protocol["fit_seconds"],
                           "detectors": {}}
    # Rules operate on Segment objects, not feature rows.
    rng = np.random.default_rng(cfg.seed)
    rules_profile: dict[str, Any] = {}
    for batch in (1, 32, 256, 4096):
        idx = rng.integers(0, len(test_segs), size=batch)
        batch_segs = [test_segs[i] for i in idx]
        for _ in range(3):
            [rule_flags(s) for s in batch_segs]
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            [rule_flags(s) for s in batch_segs]
            times.append(time.perf_counter() - t0)
        median = float(np.median(times))
        rules_profile[f"batch_{batch}"] = {
            "batch_size": batch, "repeats": repeats,
            "median_ms_per_batch": median * 1000.0,
            "p95_ms_per_batch": float(np.quantile(times, 0.95)) * 1000.0,
            "median_us_per_segment": median / batch * 1e6,
            "throughput_segments_per_s": batch / median,
        }
    out["detectors"]["rules"] = {"profile": rules_profile,
                                 "model_size_bytes": None}
    for name, det in detectors.items():
        out["detectors"][name] = {
            "profile": profile_detector(det, X_test, repeats=repeats,
                                        seed=cfg.seed),
            "model_size_bytes": model_size_bytes(det.model),
        }
        logger.info("latency %s done", name)
    # Featurisation: extended features for whole vessel tracks.
    vessel_segs = [s for s in ds_b.segs.values() if len(s) >= 50][:20]
    total_segs = sum(len(s) for s in vessel_segs)
    times = []
    for _ in range(3 if quick else 10):
        t0 = time.perf_counter()
        for segs in vessel_segs:
            extended_features(segs, cfg.context_window)
        times.append(time.perf_counter() - t0)
    median = float(np.median(times))
    out["featurisation"] = {
        "segments": int(total_segs),
        "vessels": len(vessel_segs),
        "median_seconds": median,
        "segments_per_s": total_segs / median,
        "us_per_segment": median / total_segs * 1e6,
    }
    return out


# ------------------------------------------------------------------ figures
def make_figures(protocols: dict[str, Any], calibration: dict[str, Any],
                 latency: dict[str, Any], out_dir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    labels = list(protocols)
    x = np.arange(len(DETECTOR_ORDER))
    width = 0.8 / len(labels)
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, label in enumerate(labels):
        recalls = [protocols[label]["detectors"][n]
                   ["pooled_injected_recall"] for n in DETECTOR_ORDER]
        ax.bar(x + i * width, recalls, width, label=label)
    ax.set_xticks(x + width * (len(labels) - 1) / 2)
    ax.set_xticklabels(DETECTOR_ORDER, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("pooled injected-fault recall (1% flag budget)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.set_title("Within-day vs cross-day injected-fault recall\n"
                 "(injected faults only; no real-world ground truth)")
    fig.tight_layout()
    path = out_dir / "cross_day_recall.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(str(path))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True,
                             sharey=True)
    for ax, set_label, title in (
            (axes[0], "day_a_held_out", "Day A held-out vessels"),
            (axes[1], "day_b_cross_day", "Day B (cross-day)")):
        ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect")
        for name in CALIBRATION_DETECTORS:
            for variant, style in (("raw", "-"), ("platt", ":"),
                                   ("isotonic", "--")):
                bins = calibration["detectors"][name]["variants"][variant][
                    set_label]["reliability_bins"]
                xs = [b["mean_predicted"] for b in bins if b["n"] >= 30]
                ys = [b["observed_fraction"] for b in bins if b["n"] >= 30]
                ax.plot(xs, ys, style, marker="o", ms=3,
                        label=f"{name} {variant}")
        ax.set_xlabel("mean predicted probability")
        ax.set_title(title)
        ax.legend(fontsize=6)
    axes[0].set_ylabel("observed injected fraction")
    fig.suptitle("Calibration at 25% artificial injected prevalence "
                 "(bins with n>=30)")
    fig.tight_layout()
    path = out_dir / "calibration_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(str(path))

    names = [n for n in DETECTOR_ORDER if n in latency["detectors"]]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for batch in (1, 256, 4096):
        vals = [latency["detectors"][n]["profile"][f"batch_{batch}"]
                ["throughput_segments_per_s"] for n in names]
        ax.plot(names, vals, marker="o", label=f"batch {batch}")
    ax.set_yscale("log")
    ax.set_ylabel("throughput (segments/s, log scale)")
    ax.tick_params(axis="x", rotation=30, labelsize=8)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    ax.legend()
    ax.set_title("Scoring throughput by batch size (this machine; "
                 "see results JSON for machine info)")
    fig.tight_layout()
    path = out_dir / "latency_throughput.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(str(path))
    return written


# ------------------------------------------------------------------- report
def _fmt(value: Any, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def write_markdown(result: dict[str, Any], path: Path) -> None:
    lines = [
        "# Cross-day generalisation, calibration and latency results",
        "",
        "> No real-world anomaly ground truth exists. Clean flag rates are",
        "> descriptive; recall/AUC/tests refer only to faults injected",
        "> into real tracks. Supervised detectors are trained on injected",
        "> faults from source-day train vessels only. Calibration",
        "> probabilities are at a stated artificial prevalence and do not",
        "> estimate real-world anomaly probabilities.",
        "",
        f"Day A `{result['meta']['day_a']}`, day B "
        f"`{result['meta']['day_b']}`, seed {result['meta']['seed']}.",
        "",
    ]
    for label, proto in result["protocols"].items():
        lines += [f"## Protocol: {label}", "",
                  f"Train vessels {proto['train_vessels']}, test vessels "
                  f"{proto['test_vessels']}, test segments "
                  f"{proto['test_segments']:,}, injections "
                  f"{proto['n_injections']:,}.", "",
                  "| Detector | Clean flag rate | Pooled recall [95% CI] "
                  "| Severe recall | AUC |",
                  "|---|---:|---:|---:|---:|"]
        for name in DETECTOR_ORDER:
            d = proto["detectors"][name]
            ci = d["pooled_recall_ci95"]
            lines.append(
                f"| {name} | {100 * d['clean_test_flag_rate']:.3f}% "
                f"| {d['pooled_injected_recall']:.3f} "
                f"[{ci[0]:.3f}, {ci[1]:.3f}] "
                f"| {d['severe_only_recall']:.3f} "
                f"| {_fmt(d['auc_injected_vs_clean'])} |")
        lines.append("")
    cal = result["calibration"]
    lines += ["## Calibration and conformal coverage", "",
              f"Artificial injected prevalence {cal['prevalence']:.0%}; "
              f"fit vessels {cal['fit_vessels']}, calibration vessels "
              f"{cal['calibration_vessels']} (all vessel-disjoint).", "",
              "| Detector | Variant | ECE A | ECE B | Brier A | Brier B "
              "| Conformal cov. A (90%) | Conformal cov. B (90%) "
              "| Mean set size B |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in CALIBRATION_DETECTORS:
        for variant in ("raw", "platt", "isotonic"):
            v = cal["detectors"][name]["variants"][variant]
            conf = v["conformal"]["alpha_0.10"]
            lines.append(
                f"| {name} | {variant} "
                f"| {v['day_a_held_out']['ece']:.4f} "
                f"| {v['day_b_cross_day']['ece']:.4f} "
                f"| {v['day_a_held_out']['brier']:.4f} "
                f"| {v['day_b_cross_day']['brier']:.4f} "
                f"| {conf['day_a_held_out']['coverage']:.3f} "
                f"| {conf['day_b_cross_day']['coverage']:.3f} "
                f"| {conf['day_b_cross_day']['mean_set_size']:.3f} |")
    lines += ["", "## Latency (cross-day A->B detectors, day-B segments)",
              "",
              "| Detector | Fit (s) | Model size | Batch-1 median "
              "| Batch-4096 throughput |",
              "|---|---:|---:|---:|---:|"]
    lat = result["latency"]
    for name in DETECTOR_ORDER:
        entry = lat["detectors"][name]
        size = entry["model_size_bytes"]
        size_s = f"{size / 1e6:.2f} MB" if size else "n/a"
        fit_s = lat["fit_seconds"].get(name)
        throughput = entry["profile"]["batch_4096"][
            "throughput_segments_per_s"]
        lines.append(
            f"| {name} | {_fmt(fit_s, 1) if fit_s else 'n/a'} | {size_s} "
            f"| {entry['profile']['batch_1']['median_ms_per_batch']:.3f} ms "
            f"| {throughput:,.0f} seg/s |")
    feat = lat["featurisation"]
    lines += ["",
              f"Featurisation: {feat['segments_per_s']:,.0f} segments/s "
              f"({feat['us_per_segment']:.1f} us/segment). Machine: "
              f"{lat['machine']['platform']}, "
              f"{lat['machine']['cpu_count']} CPUs. Timings are "
              "machine-specific.",
              "",
              "Full per-cell, McNemar, drift, reliability-bin and "
              "latency detail: `results/cross_day_results.json`. "
              "Figures: `figures/cross_day_recall.png`, "
              "`figures/calibration_curves.png`, "
              "`figures/latency_throughput.png`.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def strip_private(obj: Any) -> Any:
    """Drop ``_private`` keys recursively; non-string keys (e.g. hour
    buckets) are stringified so the result is JSON-serialisable."""
    if isinstance(obj, dict):
        return {str(k): strip_private(v) for k, v in obj.items()
                if not (isinstance(k, str) and k.startswith("_"))}
    if isinstance(obj, list):
        return [strip_private(v) for v in obj]
    return obj


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-a",
                        default="data/aisdk-2024-06-15-sample-mod25.csv")
    parser.add_argument("--sample-b",
                        default="data/aisdk-2024-12-15-sample-mod25.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true",
                        help="smaller injection/latency sizes (smoke run)")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level),
                        format="%(asctime)s %(levelname)s %(name)s: "
                               "%(message)s", datefmt="%H:%M:%S")
    for sample, date in ((args.sample_a, "2024-06-15"),
                         (args.sample_b, "2024-12-15")):
        if not Path(sample).exists():
            logger.error("missing %s -- run: python "
                         "download_ais_sample.py --date %s --modulus 25",
                         sample, date)
            return 2
    cfg = V2Config(seed=args.seed)
    n_per_cell = 40 if args.quick else cfg.final_n_per_cell
    t0 = time.time()

    ds_a, ds_b = Dataset(args.sample_a, cfg), Dataset(args.sample_b, cfg)
    train_a, test_a = stratified_vessel_split(ds_a.vessel_types, cfg.seed)
    train_b, test_b = stratified_vessel_split(ds_b.vessel_types, cfg.seed)
    # Cross-day test sets exclude any MMSI seen in source-day training.
    test_b_cross = sorted(set(ds_b.tracks) - set(train_a))
    test_a_cross = sorted(set(ds_a.tracks) - set(train_b))
    overlap = sorted(set(ds_a.tracks) & set(ds_b.tracks))
    logger.info("day A %d vessels (train %d/test %d), day B %d "
                "(train %d/test %d), MMSI overlap %d, cross test "
                "B %d / A %d", len(ds_a.tracks), len(train_a), len(test_a),
                len(ds_b.tracks), len(train_b), len(test_b), len(overlap),
                len(test_b_cross), len(test_a_cross))

    protocols = {
        "within_day_a": run_protocol("within_day_a", ds_a, train_a,
                                     ds_a, test_a, cfg, n_per_cell),
        "within_day_b": run_protocol("within_day_b", ds_b, train_b,
                                     ds_b, test_b, cfg, n_per_cell),
        "cross_day_a_to_b": run_protocol("cross_day_a_to_b", ds_a, train_a,
                                         ds_b, test_b_cross, cfg,
                                         n_per_cell),
        "cross_day_b_to_a": run_protocol("cross_day_b_to_a", ds_b, train_b,
                                         ds_a, test_a_cross, cfg,
                                         n_per_cell),
    }
    calibration = calibration_study(ds_a, train_a, test_a, ds_b,
                                    test_b_cross, cfg, n_per_cell)
    latency = latency_study(protocols["cross_day_a_to_b"], ds_b, cfg,
                            args.quick)
    drift = feature_drift(ds_a, ds_b, cfg.seed)
    figures = make_figures(protocols, calibration, latency, Path("figures"))

    import sklearn
    result = {
        "meta": {
            "day_a": args.sample_a, "day_b": args.sample_b,
            "seed": cfg.seed, "config": cfg.to_dict(),
            "n_per_cell": n_per_cell, "quick": args.quick,
            "vessel_overlap_mmsi_count": len(overlap),
            "python": platform.python_version(),
            "numpy": np.__version__, "scikit_learn": sklearn.__version__,
            "seconds": round(time.time() - t0, 1),
            "honesty": "No real-world anomaly ground truth; recall/AUC/"
                       "tests/calibration refer only to injected faults "
                       "at stated artificial prevalence. Supervised "
                       "detectors trained on injected faults from "
                       "source-day train vessels only; cross-day test "
                       "vessels exclude source-train MMSIs.",
        },
        "day_a_summary": day_summary(args.sample_a, ds_a),
        "day_b_summary": day_summary(args.sample_b, ds_b),
        "feature_drift": drift,
        "protocols": strip_private(protocols),
        "calibration": strip_private(calibration),
        "latency": latency,
        "figures": figures,
    }
    Path("results").mkdir(exist_ok=True)
    import json
    with open("results/cross_day_results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    write_markdown(result, Path("results/cross_day_results.md"))
    logger.info("wrote results/cross_day_results.{json,md} in %.1fs",
                time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
