"""Sequence models + third-day generalisation (v1.2.0).

Usage:
    python download_ais_sample.py --date 2024-06-15 --modulus 25
    python download_ais_sample.py --date 2024-09-15 --modulus 25
    python download_ais_sample.py --date 2024-12-15 --modulus 25
    python run_v12_analysis.py [--quick] [--log-level INFO]

Writes results/v12_results.{json,md} and figures/map_*.png,
figures/sequence_*.png, figures/calibration_sequence.png.

Design (honesty constraints unchanged): real DMA AIS has no anomaly
ground truth. Clean flag rates are descriptive review workload;
recall/AUC/tests/calibration refer only to faults injected into real
tracks, at a stated artificial prevalence where probabilities are
involved. Supervised detectors are trained on injected faults from
train vessels of the *source* day only; cross-day test vessels exclude
every MMSI seen in source-day training.

Three days, same region and deterministic ~4% vessel subsample:
A = 2024-06-15 (summer), B = 2024-12-15 (winter),
C = 2024-09-15 (autumn, new in v1.2.0). Detectors are fitted once per
source day and evaluated within-day and on both other days (9
protocols), all at the matched nominal 1% clean-train flag budget:

* references: transparent rules, IsolationForest (6 features),
  HistGradientBoosting on the 23 extended features (v2);
* sequence models (``sequence_models.py``): HGB and MLP on causal
  lag/summary sequence features (supervised on injected faults),
  one-step-ahead prediction-residual detectors (unsupervised, HGB and
  ridge regressors), a Markov transition-surprise detector and a
  constant-velocity physics score (both unsupervised), plus a rank
  ensemble of the three matrix sequence detectors.

Also: window-length and feature-group ablations, Markov smoothing
ablation, probability calibration + split-conformal coverage for the
sequence classifiers (same-day vs autumn cross-day), per-detector
error analysis, sequence featurisation/scoring latency, and map
figures (traffic density per day; flagged-segment locations; plain
lon/lat, no coastline basemap is bundled).
"""
from __future__ import annotations

import argparse
import logging
import os
import platform
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import numpy as np

from advanced import (
    INJECTION_SEVERITIES,
    auc,
    find_injection_sites,
    flag_breakdown,
    paired_bootstrap_recall,
    stratified_vessel_split,
)
from ais_real import rule_flags
from calibration import (
    IsotonicCalibrator,
    PlattCalibrator,
    calibration_metrics,
    conformal_evaluation,
    conformal_quantile,
)
from latency import machine_info, model_size_bytes, profile_detector
from run_cross_day_analysis import day_summary, feature_drift, strip_private
from run_v2_analysis import Dataset
from sequence_models import (
    FEATURE_GROUPS,
    MarkovTransitionDetector,
    SeqConfig,
    constant_velocity_scores,
    fit_next_step_residual,
    fit_sequence_supervised,
    injected_sequence_rows,
    sequence_feature_names,
    sequence_features,
    sequence_matrix_by_vessel,
)
from stats_tests import holm_adjust, mcnemar_exact, wilson_ci
from trajectory_features import (
    ScoredDetector,
    V2Config,
    extended_features,
    fit_rank_ensemble,
    fit_supervised,
    injected_segment_rows,
)

logger = logging.getLogger("run_v12_analysis")

DAYS = {
    "a_summer_2024-06-15": "data/aisdk-2024-06-15-sample-mod25.csv",
    "b_winter_2024-12-15": "data/aisdk-2024-12-15-sample-mod25.csv",
    "c_autumn_2024-09-15": "data/aisdk-2024-09-15-sample-mod25.csv",
}
DETECTOR_ORDER = [
    "rules", "isolation_forest_base6", "hist_gradient_boosting",
    "sequence_hgb", "sequence_mlp", "next_step_residual",
    "next_step_residual_ridge", "markov_transition", "constant_velocity",
    "ensemble_rank_sequence",
]
ERROR_ANALYSIS_DETECTORS = ["rules", "sequence_hgb", "next_step_residual",
                            "markov_transition"]
CALIBRATION_PREVALENCE = 0.25  # artificial, stated everywhere it is used


def _wrap_columns(det: ScoredDetector, n_cols: int,
                  name: str) -> ScoredDetector:
    """Adapt a detector fitted on the first ``n_cols`` columns to the
    full sequence matrix (whose current block is the extended matrix)."""
    return ScoredDetector(name, lambda Z: det.scores(Z[:, :n_cols]),
                          det.threshold, det.train_n, det.note, det.model)


def fit_bundle(ds: Dataset, train_vessels: list[int], cfg: V2Config,
               seq_cfg: SeqConfig) -> dict[str, Any]:
    """Fit every detector on one source day's train vessels."""
    t0 = time.time()
    X_ext, _ = ds.matrix(train_vessels)
    X_seq, _ = sequence_matrix_by_vessel(
        ds.segs, train_vessels, seq_cfg.window, seq_cfg.groups,
        cfg.context_window)
    train_sites = find_injection_sites(ds.tracks, train_vessels,
                                       seed=cfg.seed + 1000)
    ext_rows = injected_segment_rows(ds.tracks, train_sites,
                                     cfg.final_n_per_cell,
                                     cfg.context_window)
    X_inj_ext = np.vstack([r["X"] for r in ext_rows])
    seq_rows = injected_sequence_rows(ds.tracks, train_sites,
                                      cfg.final_n_per_cell, seq_cfg.window,
                                      seq_cfg.groups, cfg.context_window)
    X_inj_seq = np.vstack([r["X"] for r in seq_rows])
    logger.info("bundle fit: %d train vessels, %d clean, %d+%d injected "
                "segments, seq dim %d", len(train_vessels), len(X_seq),
                len(X_inj_ext), len(X_inj_seq), X_seq.shape[1])

    from sklearn.ensemble import IsolationForest

    if_model = IsolationForest(n_estimators=200,
                               contamination=cfg.target_rate,
                               random_state=cfg.seed, n_jobs=2)
    if_model.fit(X_ext[:, :6])
    if_scores = -if_model.decision_function(X_ext[:, :6])
    detectors: dict[str, ScoredDetector] = {
        "isolation_forest_base6": ScoredDetector(
            "isolation_forest_base6",
            lambda Z: -if_model.decision_function(Z[:, :6]),
            float(np.quantile(if_scores, 1 - cfg.target_rate)),
            len(X_ext), "200 trees, original 6 features (reference)",
            if_model),
        "hist_gradient_boosting": _wrap_columns(
            fit_supervised(X_ext, X_inj_ext, cfg, kind="hgb"), 23,
            "hist_gradient_boosting"),
        "sequence_hgb": fit_sequence_supervised(
            X_seq, X_inj_seq, seq_cfg, kind="hgb"),
        "sequence_mlp": fit_sequence_supervised(
            X_seq, X_inj_seq, seq_cfg, kind="mlp"),
        "next_step_residual": fit_next_step_residual(
            X_seq, replace(seq_cfg, residual_kind="hgb")),
        "next_step_residual_ridge": _rename(
            fit_next_step_residual(
                X_seq, replace(seq_cfg, residual_kind="ridge")),
            "next_step_residual_ridge"),
    }
    detectors["ensemble_rank_sequence"] = fit_rank_ensemble(
        [detectors["sequence_hgb"], detectors["sequence_mlp"],
         detectors["next_step_residual"]],
        X_seq, cfg, name="ensemble_rank_sequence")
    markov = MarkovTransitionDetector(
        alpha=seq_cfg.markov_alpha,
        target_rate=seq_cfg.target_rate).fit(ds.segs, train_vessels)
    # Constant-velocity threshold calibrated on clean train segments.
    cv_train = np.concatenate(
        [constant_velocity_scores(ds.tracks[m]) for m in train_vessels
         if len(ds.tracks[m]) > 1])
    cv_threshold = float(np.quantile(cv_train, 1 - seq_cfg.target_rate))
    logger.info("bundle fitted in %.1fs (cv threshold %.3f kn, %d segs)",
                time.time() - t0, cv_threshold, len(cv_train))
    return {"detectors": detectors, "markov": markov,
            "cv_threshold": cv_threshold, "cv_train_n": int(len(cv_train)),
            "fit_seconds": round(time.time() - t0, 1),
            "train_vessels": list(train_vessels)}


def _rename(det: ScoredDetector, name: str) -> ScoredDetector:
    return ScoredDetector(name, det.score_fn, det.threshold, det.train_n,
                          det.note, det.model)


def _detector_scores(bundle: dict[str, Any], ds: Dataset,
                     test_vessels: list[int], cfg: V2Config,
                     seq_cfg: SeqConfig, n_per_cell: int,
                     ) -> dict[str, Any]:
    """Clean + injected scores for every detector on one test set."""
    X_test, test_segs = sequence_matrix_by_vessel(
        ds.segs, test_vessels, seq_cfg.window, seq_cfg.groups,
        cfg.context_window)
    sites = find_injection_sites(ds.tracks, test_vessels, seed=cfg.seed)
    rows = injected_sequence_rows(ds.tracks, sites, n_per_cell,
                                  seq_cfg.window, seq_cfg.groups,
                                  cfg.context_window)
    X_inj = np.vstack([r["X"] for r in rows])
    owner = np.concatenate([np.full(len(r["segments"]), i)
                            for i, r in enumerate(rows)])
    inj_segs = [s for r in rows for s in r["segments"]]

    clean_scores: dict[str, np.ndarray] = {
        "rules": np.array([len(rule_flags(s)) for s in test_segs],
                          dtype=float)}
    inj_scores: dict[str, np.ndarray] = {
        "rules": np.array([len(rule_flags(s)) for s in inj_segs],
                          dtype=float)}
    thresholds: dict[str, float] = {"rules": 0.5}
    notes: dict[str, str] = {
        "rules": "transparent thresholds (RuleConfig defaults)"}
    for name, det in bundle["detectors"].items():
        clean_scores[name] = det.scores(X_test)
        inj_scores[name] = det.scores(X_inj)
        thresholds[name] = det.threshold
        notes[name] = det.note
    # Segment-sequence detectors need per-vessel / per-window context.
    markov: MarkovTransitionDetector = bundle["markov"]
    clean_scores["markov_transition"] = np.concatenate(
        [markov.scores_segments(ds.segs[m]) for m in test_vessels
         if ds.segs.get(m)])
    inj_scores["markov_transition"] = np.concatenate([
        markov.scores_segments(r["window_segments"])[r["touched_idx"]]
        for r in rows])
    thresholds["markov_transition"] = markov.threshold
    notes["markov_transition"] = markov.note
    clean_scores["constant_velocity"] = np.concatenate(
        [constant_velocity_scores(ds.tracks[m]) for m in test_vessels
         if len(ds.tracks[m]) > 1])
    inj_scores["constant_velocity"] = np.concatenate([
        constant_velocity_scores(r["window_pings"])[r["touched_idx"]]
        for r in rows])
    thresholds["constant_velocity"] = bundle["cv_threshold"]
    notes["constant_velocity"] = (
        "velocity-vector error vs previous segment (knots), no fitted "
        f"parameters; threshold calibrated on {bundle['cv_train_n']} "
        "clean train segments")
    return {"X_test": X_test, "test_segs": test_segs, "rows": rows,
            "owner": owner, "clean_scores": clean_scores,
            "inj_scores": inj_scores, "thresholds": thresholds,
            "notes": notes}


def _summarise_scores(scored: dict[str, Any], cfg: V2Config,
                      detector_order: list[str]) -> dict[str, Any]:
    rows, owner = scored["rows"], scored["owner"]
    results: dict[str, Any] = {}
    detected: dict[str, list[bool]] = {}
    for name in detector_order:
        clean = scored["clean_scores"][name]
        inj = scored["inj_scores"][name]
        thr = scored["thresholds"][name]
        clean_flags = clean > thr
        inj_flags = inj > thr
        det_list = [bool(inj_flags[owner == i].any())
                    for i in range(len(rows))]
        inj_max = [float(inj[owner == i].max()) for i in range(len(rows))]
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
            "note": scored["notes"].get(name, ""),
            "threshold": float(thr),
            "clean_test_flag_rate": float(clean_flags.mean()),
            "clean_test_flagged": int(clean_flags.sum()),
            "clean_test_segments": int(len(clean)),
            "pooled_injected_recall": boot["recall"],
            "pooled_recall_ci95": boot["ci95"],
            "severe_only_recall": float(np.mean([det_list[i]
                                                 for i in severe])),
            "auc_injected_vs_clean": auc(inj_max, clean),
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
                   for name in detector_order},
            }
    return {"detectors": results, "cells": cells, "detected": detected}


def _error_analysis(scored: dict[str, Any],
                    detected: dict[str, list[bool]]) -> dict[str, Any]:
    rows = scored["rows"]
    test_segs = scored["test_segs"]
    out: dict[str, Any] = {}
    for name in ERROR_ANALYSIS_DETECTORS:
        clean_flags = (scored["clean_scores"][name]
                       > scored["thresholds"][name])
        # Markov/CV clean scores align with test_segs order (per-vessel
        # concatenation in the same vessel order); guard the length.
        breakdown = (flag_breakdown(test_segs, clean_flags)
                     if len(clean_flags) == len(test_segs) else
                     {"flagged": int(clean_flags.sum()),
                      "note": "segment alignment unavailable"})
        misses = [rows[i] for i, d in enumerate(detected[name]) if not d]
        miss_by_kind = Counter(r["kind"] for r in misses)
        miss_by_severity = Counter(f"{r['kind']}:{r['severity']}"
                                   for r in misses)
        miss_by_ship = Counter(r["ship_type"] for r in misses)
        def regime(row: dict[str, Any]) -> str:
            sog = row["segments"][0].sog0 or 0.0
            return ("<5kn" if sog < 5 else "5-10kn" if sog < 10
                    else "10-15kn" if sog < 15 else ">=15kn")
        out[name] = {
            "clean_flag_breakdown": breakdown,
            "n_missed_injections": len(misses),
            "misses_by_kind": dict(miss_by_kind.most_common()),
            "misses_by_cell": dict(miss_by_severity.most_common()),
            "misses_by_ship_type": dict(miss_by_ship.most_common(8)),
            "misses_by_speed_regime": dict(
                Counter(regime(r) for r in misses).most_common()),
        }
    return out


def evaluate_protocol(label: str, bundle: dict[str, Any], test_ds: Dataset,
                      test_vessels: list[int], cfg: V2Config,
                      seq_cfg: SeqConfig, n_per_cell: int) -> dict[str, Any]:
    t0 = time.time()
    scored = _detector_scores(bundle, test_ds, test_vessels, cfg, seq_cfg,
                              n_per_cell)
    summary = _summarise_scores(scored, cfg, DETECTOR_ORDER)
    # Paired tests vs sequence_hgb, Holm-corrected per protocol.
    family, raw_p = {}, {}
    for name in DETECTOR_ORDER:
        if name == "sequence_hgb":
            continue
        test = mcnemar_exact(summary["detected"][name],
                             summary["detected"]["sequence_hgb"])
        family[name] = test
        raw_p[name] = float(test["p_value"])
    adjusted = holm_adjust(raw_p)
    for name in family:
        family[name]["p_value_holm"] = adjusted[name]
        family[name]["significant_holm_0.05"] = adjusted[name] < 0.05
    out = {
        "label": label,
        "train_vessels": len(bundle["train_vessels"]),
        "test_vessels": len(test_vessels),
        "test_segments": int(len(scored["test_segs"])),
        "n_injections": len(scored["rows"]),
        "detectors": summary["detectors"],
        "cells": summary["cells"],
        "mcnemar_vs_sequence_hgb": family,
        "error_analysis": _error_analysis(scored, summary["detected"]),
        "seconds": round(time.time() - t0, 1),
        "_scored": scored,
    }
    logger.info("%s done in %.1fs", label, out["seconds"])
    return out


# ---------------------------------------------------------------- ablations
def ablation_study(ds: Dataset, train_vessels: list[int],
                   test_vessels: list[int], cfg: V2Config,
                   seq_cfg: SeqConfig, n_per_cell: int,
                   quick: bool) -> dict[str, Any]:
    """Window / feature-group / Markov-smoothing ablations (within day A).

    Each variant is refitted on the same train vessels and evaluated on
    the same paired injection sites in the same held-out vessels, at
    the same 1% clean-train flag budget.
    """
    train_sites = find_injection_sites(ds.tracks, train_vessels,
                                       seed=cfg.seed + 1000)
    test_sites = find_injection_sites(ds.tracks, test_vessels,
                                      seed=cfg.seed)
    out: dict[str, Any] = {"window_sweep": {}, "feature_groups": {},
                           "markov_alpha": {}}

    cache: dict[tuple[int, tuple[str, ...]], dict[str, Any]] = {}

    def run_variant(label: str, window: int,
                    groups: tuple[str, ...]) -> dict[str, Any]:
        # window_0/all-groups and window_8/current-only etc. coincide;
        # reuse the identical fit instead of refitting deterministically.
        key = (window, groups) if window > 0 else (0, ("current",))
        if key in cache:
            logger.info("ablation %s: reusing %s", label, key)
            return cache[key]
        variant_cfg = replace(seq_cfg, window=window, groups=groups)
        X_train, _ = sequence_matrix_by_vessel(
            ds.segs, train_vessels, window, groups, cfg.context_window)
        X_test, _ = sequence_matrix_by_vessel(
            ds.segs, test_vessels, window, groups, cfg.context_window)
        train_rows = injected_sequence_rows(
            ds.tracks, train_sites, cfg.final_n_per_cell, window, groups,
            cfg.context_window)
        test_rows = injected_sequence_rows(
            ds.tracks, test_sites, n_per_cell, window, groups,
            cfg.context_window)
        X_inj_train = np.vstack([r["X"] for r in train_rows])
        X_inj_test = np.vstack([r["X"] for r in test_rows])
        owner = np.concatenate([np.full(len(r["segments"]), i)
                                for i, r in enumerate(test_rows)])
        det = fit_sequence_supervised(X_train, X_inj_train, variant_cfg,
                                      kind="hgb")
        clean = det.scores(X_test)
        inj = det.scores(X_inj_test)
        det_list = [bool((inj[owner == i] > det.threshold).any())
                    for i in range(len(test_rows))]
        result = {
            "window": window, "groups": list(groups),
            "dim": int(X_train.shape[1]),
            "clean_test_flag_rate": float((clean > det.threshold).mean()),
            "pooled_injected_recall": float(np.mean(det_list)),
            "auc_injected_vs_clean": auc(
                [float(inj[owner == i].max())
                 for i in range(len(test_rows))], clean),
            "recall_by_kind": {
                kind: float(np.mean(
                    [det_list[i] for i, r in enumerate(test_rows)
                     if r["kind"] == kind]))
                for kind in INJECTION_SEVERITIES},
        }
        logger.info("ablation %s: flag %.3f%% recall %.3f dim %d", label,
                    100 * result["clean_test_flag_rate"],
                    result["pooled_injected_recall"], result["dim"])
        cache[key] = result
        return result

    windows = [0, 3, 8] if quick else [0, 1, 3, 5, 8, 12]
    for window in windows:
        out["window_sweep"][f"window_{window}"] = run_variant(
            f"window_{window}", window, FEATURE_GROUPS)
    group_variants = {
        "current_only": ("current",),
        "current+lags": ("current", "lags"),
        "current+summary": ("current", "summary"),
        "lags+summary_no_current": ("lags", "summary"),
        "all_groups": FEATURE_GROUPS,
    }
    for label, groups in group_variants.items():
        if quick and label not in ("current_only", "all_groups"):
            continue
        out["feature_groups"][label] = run_variant(label, seq_cfg.window,
                                                   groups)
    # Markov smoothing: refit is cheap, evaluation reuses window context.
    test_rows = injected_sequence_rows(
        ds.tracks, test_sites, n_per_cell, seq_cfg.window, seq_cfg.groups,
        cfg.context_window)
    for alpha in (0.1, 0.5, 2.0, 10.0):
        markov = MarkovTransitionDetector(
            alpha=alpha, target_rate=seq_cfg.target_rate).fit(
                ds.segs, train_vessels)
        clean = np.concatenate([markov.scores_segments(ds.segs[m])
                                for m in test_vessels if ds.segs.get(m)])
        det_list = [bool((markov.scores_segments(r["window_segments"])
                          [r["touched_idx"]] > markov.threshold).any())
                    for r in test_rows]
        out["markov_alpha"][f"alpha_{alpha}"] = {
            "alpha": alpha,
            "clean_test_flag_rate": float(
                (clean > markov.threshold).mean()),
            "pooled_injected_recall": float(np.mean(det_list)),
        }
        logger.info("ablation markov alpha=%s: flag %.3f%% recall %.3f",
                    alpha, 100 * out["markov_alpha"][f"alpha_{alpha}"]
                    ["clean_test_flag_rate"], float(np.mean(det_list)))
    return out


# ------------------------------------------------- calibration / conformal
def _prevalence_set(clean_X: np.ndarray, inj_X: np.ndarray,
                    prevalence: float, seed: int) -> tuple[np.ndarray,
                                                            np.ndarray]:
    rng = np.random.default_rng(seed)
    n_clean = int(round(len(inj_X) * (1.0 - prevalence) / prevalence))
    n_clean = min(n_clean, len(clean_X))
    idx = np.sort(rng.choice(len(clean_X), n_clean, replace=False))
    X = np.vstack([clean_X[idx], inj_X])
    y = np.concatenate([np.zeros(n_clean), np.ones(len(inj_X))])
    return X, y


def calibration_study(ds_a: Dataset, train_a: list[int], test_a: list[int],
                      ds_c: Dataset, test_c: list[int], cfg: V2Config,
                      seq_cfg: SeqConfig, n_per_cell: int,
                      ) -> dict[str, Any]:
    """Recalibration + conformal for sequence classifiers, A vs autumn C."""
    fit_vessels, calib_vessels = stratified_vessel_split(
        {m: ds_a.vessel_types[m] for m in train_a},
        seed=cfg.seed + 123, train_frac=0.7)
    logger.info("calibration: fit %d, calib %d, test A %d, test C %d",
                len(fit_vessels), len(calib_vessels), len(test_a),
                len(test_c))

    def seq_matrix(ds: Dataset, vessels: list[int]) -> np.ndarray:
        X, _ = sequence_matrix_by_vessel(ds.segs, vessels, seq_cfg.window,
                                         seq_cfg.groups, cfg.context_window)
        return X

    def labelled_set(ds: Dataset, vessels: list[int], site_seed: int,
                     sample_seed: int) -> tuple[np.ndarray, np.ndarray]:
        sites = find_injection_sites(ds.tracks, vessels, seed=site_seed)
        rows = injected_sequence_rows(ds.tracks, sites, n_per_cell,
                                      seq_cfg.window, seq_cfg.groups,
                                      cfg.context_window)
        X_inj = np.vstack([r["X"] for r in rows])
        return _prevalence_set(seq_matrix(ds, vessels), X_inj,
                               CALIBRATION_PREVALENCE, sample_seed)

    X_fit = seq_matrix(ds_a, fit_vessels)
    fit_sites = find_injection_sites(ds_a.tracks, fit_vessels,
                                     seed=cfg.seed + 1000)
    fit_rows = injected_sequence_rows(ds_a.tracks, fit_sites,
                                      cfg.final_n_per_cell, seq_cfg.window,
                                      seq_cfg.groups, cfg.context_window)
    X_inj_fit = np.vstack([r["X"] for r in fit_rows])
    X_cal, y_cal = labelled_set(ds_a, calib_vessels, cfg.seed + 2000,
                                cfg.seed + 2001)
    X_test_a, y_test_a = labelled_set(ds_a, test_a, cfg.seed,
                                      cfg.seed + 2002)
    X_test_c, y_test_c = labelled_set(ds_c, test_c, cfg.seed,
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
        "test_day_c_set": {"n": int(len(y_test_c)),
                           "n_injected": int(y_test_c.sum())},
        "detectors": {},
    }
    for name, kind in (("sequence_hgb", "hgb"), ("sequence_mlp", "mlp")):
        det = fit_sequence_supervised(X_fit, X_inj_fit, seq_cfg, kind=kind)
        p_cal = np.clip(det.scores(X_cal), 0.0, 1.0)
        platt = PlattCalibrator().fit(y_cal, p_cal)
        isotonic = IsotonicCalibrator().fit(y_cal, p_cal)
        variants = {"raw": lambda p: p, "platt": platt.predict,
                    "isotonic": isotonic.predict}
        entry: dict[str, Any] = {"note": det.note, "variants": {}}
        for variant, transform in variants.items():
            entry["variants"][variant] = {}
            for set_label, X_t, y_t in (
                    ("day_a_held_out", X_test_a, y_test_a),
                    ("day_c_autumn_cross_day", X_test_c, y_test_c)):
                p_t = np.clip(transform(np.clip(det.scores(X_t), 0.0, 1.0)),
                              0.0, 1.0)
                entry["variants"][variant][set_label] = \
                    calibration_metrics(y_t, p_t)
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
                    "day_c_autumn_cross_day": conformal_evaluation(
                        y_test_c,
                        np.clip(transform(np.clip(det.scores(X_test_c),
                                                  0.0, 1.0)), 0.0, 1.0), q),
                }
            entry["variants"][variant]["conformal"] = conformal
        out["detectors"][name] = entry
        logger.info("calibration %s done", name)
    return out


# ------------------------------------------------------------------- latency
def latency_study(bundle: dict[str, Any], protocol: dict[str, Any],
                  ds: Dataset, cfg: V2Config, seq_cfg: SeqConfig,
                  quick: bool) -> dict[str, Any]:
    """Featurisation rate + scoring latency for matrix detectors."""
    X_test = protocol["_scored"]["X_test"]
    repeats = 5 if quick else 10
    out: dict[str, Any] = {"machine": machine_info(), "detectors": {}}
    for name, det in bundle["detectors"].items():
        out["detectors"][name] = {
            "profile": profile_detector(det, X_test, repeats=repeats,
                                        seed=cfg.seed),
            "model_size_bytes": model_size_bytes(det.model),
        }
    vessel_segs = [s for s in ds.segs.values() if len(s) >= 50][:20]
    total = sum(len(s) for s in vessel_segs)
    timings: dict[str, Any] = {}
    for label, fn in (
            ("extended_23", lambda s: extended_features(
                s, cfg.context_window)),
            ("sequence", lambda s: sequence_features(
                s, seq_cfg.window, seq_cfg.groups, cfg.context_window))):
        times = []
        for _ in range(3 if quick else 10):
            t0 = time.perf_counter()
            for segs in vessel_segs:
                fn(segs)
            times.append(time.perf_counter() - t0)
        median = float(np.median(times))
        timings[label] = {
            "segments": int(total), "vessels": len(vessel_segs),
            "median_seconds": median,
            "segments_per_s": total / median,
            "us_per_segment": median / total * 1e6,
        }
    out["featurisation"] = timings
    return out


# ------------------------------------------------------------------- figures
def make_figures(datasets: dict[str, Dataset],
                 protocols: dict[str, Any], ablations: dict[str, Any],
                 calibration: dict[str, Any], ds_a: Dataset,
                 test_a: list[int], out_dir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    rng = np.random.default_rng(42)

    # 1. Traffic-density maps per day (plain lon/lat, no coastline).
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharex=True,
                             sharey=True)
    for ax, (label, ds) in zip(axes, datasets.items(), strict=True):
        lons = np.array([p["longitude"] for v in ds.tracks.values()
                         for p in v])
        lats = np.array([p["latitude"] for v in ds.tracks.values()
                         for p in v])
        hb = ax.hexbin(lons, lats, gridsize=90, mincnt=1, cmap="viridis",
                       norm=LogNorm())
        ax.set_title(f"{label}\n{len(ds.tracks)} vessels, "
                     f"{len(lons):,} pings", fontsize=10)
        ax.set_xlabel("longitude (deg E)")
    axes[0].set_ylabel("latitude (deg N)")
    fig.colorbar(hb, ax=axes, label="pings per hex (log scale)",
                 shrink=0.85)
    fig.suptitle("AIS traffic density by sampled day (60 s downsampled "
                 "pings; plain lon/lat, no coastline basemap)",
                 fontsize=12, y=1.02)
    path = out_dir / "map_traffic_density.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    written.append(str(path))

    # 2. Flagged-segment locations, day A held-out vessels.
    scored = protocols["within_day_a"]["_scored"]
    test_segs = scored["test_segs"]
    pos: dict[tuple[int, float], tuple[float, float]] = {}
    for m in test_a:
        for p in ds_a.tracks[m]:
            pos[(m, p["ts"])] = (p["longitude"], p["latitude"])
    xy = np.array([pos.get((s.mmsi, s.t0), (np.nan, np.nan))
                   for s in test_segs])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True,
                             sharey=True)
    for ax, name, colour in (
            (axes[0], "sequence_hgb", "darkorange"),
            (axes[1], "next_step_residual", "royalblue")):
        keep = rng.random(len(xy)) < 0.05
        ax.hexbin(xy[keep, 0], xy[keep, 1], gridsize=80, mincnt=1,
                  cmap="Greys", norm=LogNorm())
        flags = scored["clean_scores"][name] > scored["thresholds"][name]
        rules = scored["clean_scores"]["rules"] > 0.5
        ax.scatter(xy[flags, 0], xy[flags, 1], s=7, c=colour,
                   label=f"{name} flag ({int(flags.sum()):,})")
        ax.scatter(xy[rules, 0], xy[rules, 1], s=16, c="crimson",
                   marker="x", label=f"rule flag ({int(rules.sum()):,})")
        ax.set_xlabel("longitude (deg E)")
        ax.set_title(f"{name} vs rules, day A held-out", fontsize=10)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("latitude (deg N)")
    fig.suptitle("Where clean-segment flags fall (review workload, not "
                 "verified anomalies; no coastline basemap)")
    path = out_dir / "map_flagged_segments.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    written.append(str(path))

    # 3. Protocol matrix: recall and clean flag rate.
    labels = list(protocols)
    key_detectors = ["rules", "isolation_forest_base6",
                     "hist_gradient_boosting", "sequence_hgb",
                     "sequence_mlp", "next_step_residual",
                     "markov_transition", "constant_velocity"]
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    x = np.arange(len(labels))
    width = 0.8 / len(key_detectors)
    for i, name in enumerate(key_detectors):
        recalls = [protocols[p]["detectors"][name]
                   ["pooled_injected_recall"] for p in labels]
        flags = [100 * protocols[p]["detectors"][name]
                 ["clean_test_flag_rate"] for p in labels]
        axes[0].bar(x + i * width, recalls, width, label=name)
        axes[1].bar(x + i * width, flags, width, label=name)
    axes[1].axhline(1.0, color="grey", linestyle="--",
                    label="nominal 1% budget")
    axes[0].set_ylabel("pooled injected recall")
    axes[0].set_ylim(0, 1.05)
    axes[1].set_ylabel("clean flag rate (%)")
    axes[1].set_xticks(x + width * (len(key_detectors) - 1) / 2)
    axes[1].set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    axes[0].legend(fontsize=7, ncol=4, loc="lower center",
                   bbox_to_anchor=(0.5, 1.01), frameon=False)
    axes[1].legend(fontsize=7, ncol=4, loc="upper left")
    fig.suptitle("Within-day and cross-day protocols (injected faults "
                 "only; no real-world ground truth)")
    fig.tight_layout()
    path = out_dir / "sequence_protocols.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(str(path))

    # 4. Ablations: window sweep + feature groups.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sweep = ablations["window_sweep"]
    windows = [v["window"] for v in sweep.values()]
    ax_flag = axes[0]
    ax_recall = ax_flag.twinx()
    ax_flag.plot(windows, [100 * v["clean_test_flag_rate"]
                           for v in sweep.values()], marker="s",
                 color="darkorange", label="clean flag rate (%)")
    ax_recall.plot(windows, [v["pooled_injected_recall"]
                             for v in sweep.values()], marker="o",
                   color="royalblue", label="pooled recall")
    ax_flag.set_xlabel("sequence window (previous segments)")
    ax_flag.set_ylabel("clean flag rate (%)", color="darkorange")
    ax_recall.set_ylabel("pooled injected recall", color="royalblue")
    ax_recall.set_ylim(0.98, 1.005)
    ax_flag.set_title("Sequence-HGB window ablation (day A)", fontsize=10)
    handles = ax_flag.get_legend_handles_labels()[0] + \
        ax_recall.get_legend_handles_labels()[0]
    labels_ = ax_flag.get_legend_handles_labels()[1] + \
        ax_recall.get_legend_handles_labels()[1]
    ax_flag.legend(handles, labels_, fontsize=8, loc="center right")
    groups = ablations["feature_groups"]
    names = list(groups)
    axes[1].barh(names, [groups[n]["pooled_injected_recall"]
                         for n in names])
    for i, n in enumerate(names):
        axes[1].text(groups[n]["pooled_injected_recall"] + 0.005, i,
                     f"flag {100 * groups[n]['clean_test_flag_rate']:.2f}%"
                     f" dim {groups[n]['dim']}", va="center", fontsize=8)
    axes[1].set_xlim(0, 1.12)
    axes[1].set_xlabel("pooled injected recall")
    axes[1].set_title("Feature-group ablation (window=8)", fontsize=10)
    fig.tight_layout()
    path = out_dir / "sequence_ablation.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(str(path))

    # 5. Recall heatmap by cell, within day A.
    cells = protocols["within_day_a"]["cells"]
    cell_names = list(cells)
    matrix = np.array([[cells[c][f"{name}_recall"] for c in cell_names]
                       for name in DETECTOR_ORDER])
    fig, ax = plt.subplots(figsize=(12, 5))
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(cell_names)))
    ax.set_xticklabels(cell_names, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(DETECTOR_ORDER)))
    ax.set_yticklabels(DETECTOR_ORDER, fontsize=8)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center",
                    va="center", fontsize=6,
                    color="white" if matrix[i, j] < 0.6 else "black")
    fig.colorbar(im, ax=ax, label="injected recall")
    ax.set_title("Injected recall by fault kind/severity, within day A "
                 "(1% flag budget)")
    fig.tight_layout()
    path = out_dir / "sequence_recall_by_severity.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(str(path))

    # 6. Calibration curves, sequence classifiers, A vs C.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True,
                             sharey=True)
    for ax, set_label, title in (
            (axes[0], "day_a_held_out", "Day A held-out vessels"),
            (axes[1], "day_c_autumn_cross_day", "Day C autumn (cross-day)")):
        ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect")
        for name in ("sequence_hgb", "sequence_mlp"):
            for variant, style in (("raw", "-"), ("platt", ":"),
                                   ("isotonic", "--")):
                bins = calibration["detectors"][name]["variants"][
                    variant][set_label]["reliability_bins"]
                xs = [b["mean_predicted"] for b in bins if b["n"] >= 30]
                ys = [b["observed_fraction"] for b in bins if b["n"] >= 30]
                ax.plot(xs, ys, style, marker="o", ms=3,
                        label=f"{name} {variant}")
        ax.set_xlabel("mean predicted probability")
        ax.set_title(title)
        ax.legend(fontsize=6)
    axes[0].set_ylabel("observed injected fraction")
    fig.suptitle("Sequence-classifier calibration at 25% artificial "
                 "injected prevalence (bins with n>=30)")
    fig.tight_layout()
    path = out_dir / "calibration_sequence.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(str(path))
    return written


# ------------------------------------------------------------------- report
def _fmt(value: Any, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def write_markdown(result: dict[str, Any], path: Path) -> None:
    lines = [
        "# Sequence models + third-day generalisation results (v1.2.0)",
        "",
        "> No real-world anomaly ground truth exists. Clean flag rates are",
        "> descriptive review workload; recall/AUC/tests/calibration refer",
        "> only to faults injected into real tracks (calibration at a",
        "> stated artificial prevalence). Supervised detectors are trained",
        "> on injected faults from source-day train vessels only; cross-day",
        "> test vessels exclude source-train MMSIs.",
        "",
        f"Seed {result['meta']['seed']}; days: "
        + ", ".join(result["meta"]["days"]) + ".",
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
    abl = result["ablations"]
    lines += ["## Ablations (within day A, sequence HGB)", "",
              "| Window | Dim | Clean flag rate | Pooled recall | AUC |",
              "|---:|---:|---:|---:|---:|"]
    for v in abl["window_sweep"].values():
        lines.append(f"| {v['window']} | {v['dim']} "
                     f"| {100 * v['clean_test_flag_rate']:.3f}% "
                     f"| {v['pooled_injected_recall']:.3f} "
                     f"| {_fmt(v['auc_injected_vs_clean'])} |")
    lines += ["", "| Feature groups | Dim | Clean flag rate "
              "| Pooled recall | AUC |", "|---|---:|---:|---:|---:|"]
    for label, v in abl["feature_groups"].items():
        lines.append(f"| {label} | {v['dim']} "
                     f"| {100 * v['clean_test_flag_rate']:.3f}% "
                     f"| {v['pooled_injected_recall']:.3f} "
                     f"| {_fmt(v['auc_injected_vs_clean'])} |")
    lines += ["", "| Markov alpha | Clean flag rate | Pooled recall |",
              "|---:|---:|---:|"]
    for v in abl["markov_alpha"].values():
        lines.append(f"| {v['alpha']} "
                     f"| {100 * v['clean_test_flag_rate']:.3f}% "
                     f"| {v['pooled_injected_recall']:.3f} |")
    cal = result["calibration"]
    lines += ["", "## Calibration and conformal coverage (sequence "
              "classifiers)", "",
              f"Artificial injected prevalence {cal['prevalence']:.0%}; "
              f"fit vessels {cal['fit_vessels']}, calibration vessels "
              f"{cal['calibration_vessels']} (vessel-disjoint).", "",
              "| Detector | Variant | ECE A | ECE C | Brier A | Brier C "
              "| Conformal cov. A (90%) | Conformal cov. C (90%) "
              "| Mean set size C |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in ("sequence_hgb", "sequence_mlp"):
        for variant in ("raw", "platt", "isotonic"):
            v = cal["detectors"][name]["variants"][variant]
            conf = v["conformal"]["alpha_0.10"]
            lines.append(
                f"| {name} | {variant} "
                f"| {v['day_a_held_out']['ece']:.4f} "
                f"| {v['day_c_autumn_cross_day']['ece']:.4f} "
                f"| {v['day_a_held_out']['brier']:.4f} "
                f"| {v['day_c_autumn_cross_day']['brier']:.4f} "
                f"| {conf['day_a_held_out']['coverage']:.3f} "
                f"| {conf['day_c_autumn_cross_day']['coverage']:.3f} "
                f"| {conf['day_c_autumn_cross_day']['mean_set_size']:.3f} |")
    lat = result["latency"]
    lines += ["", "## Latency (day-A bundle, day-A held-out segments)", "",
              "| Detector | Model size | Batch-1 median "
              "| Batch-4096 throughput |", "|---|---:|---:|---:|"]
    for name, entry in lat["detectors"].items():
        size = entry["model_size_bytes"]
        size_s = f"{size / 1e6:.2f} MB" if size else "n/a"
        lines.append(
            f"| {name} | {size_s} "
            f"| {entry['profile']['batch_1']['median_ms_per_batch']:.3f} ms "
            f"| {entry['profile']['batch_4096']['throughput_segments_per_s']:,.0f} seg/s |")
    for label, feat in lat["featurisation"].items():
        lines.append(f"Featurisation ({label}): "
                     f"{feat['segments_per_s']:,.0f} segments/s "
                     f"({feat['us_per_segment']:.1f} us/segment).")
    lines += ["",
              "Full per-cell, McNemar, error-analysis, drift, "
              "reliability-bin and latency detail: "
              "`results/v12_results.json`. Figures: "
              "`figures/map_traffic_density.png`, "
              "`figures/map_flagged_segments.png`, "
              "`figures/sequence_protocols.png`, "
              "`figures/sequence_ablation.png`, "
              "`figures/sequence_recall_by_severity.png`, "
              "`figures/calibration_sequence.png`.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window", type=int, default=8,
                        help="sequence window (previous segments)")
    parser.add_argument("--quick", action="store_true",
                        help="smaller injection/ablation sizes (smoke run)")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level),
                        format="%(asctime)s %(levelname)s %(name)s: "
                               "%(message)s", datefmt="%H:%M:%S")
    dates = {"a_summer_2024-06-15": "2024-06-15",
             "b_winter_2024-12-15": "2024-12-15",
             "c_autumn_2024-09-15": "2024-09-15"}
    for label, sample in DAYS.items():
        if not Path(sample).exists():
            logger.error("missing %s -- run: python "
                         "download_ais_sample.py --date %s --modulus 25",
                         sample, dates[label])
            return 2
    cfg = V2Config(seed=args.seed)
    seq_cfg = SeqConfig(seed=args.seed, window=args.window)
    n_per_cell = 40 if args.quick else cfg.final_n_per_cell
    t0 = time.time()

    datasets = {label: Dataset(sample, cfg)
                for label, sample in DAYS.items()}
    splits = {label: stratified_vessel_split(ds.vessel_types, cfg.seed)
              for label, ds in datasets.items()}
    for label, ds in datasets.items():
        train, test = splits[label]
        logger.info("%s: %d vessels (train %d/test %d)", label,
                    len(ds.tracks), len(train), len(test))
    overlaps = {
        f"{a}__{b}": len(set(datasets[a].tracks) & set(datasets[b].tracks))
        for a in DAYS for b in DAYS if a < b}

    protocols: dict[str, Any] = {}
    bundles: dict[str, Any] = {}
    for src_label, ds in datasets.items():
        train, _test = splits[src_label]
        bundle = fit_bundle(ds, train, cfg, seq_cfg)
        bundles[src_label] = bundle
        src = src_label.split("_")[0]
        for dst_label, dst_ds in datasets.items():
            dst = dst_label.split("_")[0]
            if src_label == dst_label:
                test_vessels = splits[dst_label][1]
                label = f"within_day_{src}"
            else:
                test_vessels = sorted(set(dst_ds.tracks) - set(train))
                label = f"cross_day_{src}_to_{dst}"
            protocols[label] = evaluate_protocol(
                label, bundle, dst_ds, test_vessels, cfg, seq_cfg,
                n_per_cell)
            if len(protocols) == 1:
                import json as _json
                _json.dumps(strip_private(protocols[label]))

    ds_a = datasets["a_summer_2024-06-15"]
    ds_c = datasets["c_autumn_2024-09-15"]
    train_a, test_a = splits["a_summer_2024-06-15"]
    test_c_cross = sorted(set(ds_c.tracks) - set(train_a))
    ablations = ablation_study(ds_a, train_a, test_a, cfg, seq_cfg,
                               n_per_cell, args.quick)
    calibration = calibration_study(ds_a, train_a, test_a, ds_c,
                                    test_c_cross, cfg, seq_cfg,
                                    n_per_cell)
    latency = latency_study(bundles["a_summer_2024-06-15"],
                            protocols["within_day_a"], ds_a, cfg, seq_cfg,
                            args.quick)
    drift_ac = feature_drift(ds_a, ds_c, cfg.seed)
    figures = make_figures(datasets, protocols, ablations, calibration,
                           ds_a, test_a, Path("figures"))

    import sklearn
    result = {
        "meta": {
            "days": {label: sample for label, sample in DAYS.items()},
            "seed": cfg.seed, "config": cfg.to_dict(),
            "sequence_config": {
                "window": seq_cfg.window, "groups": list(seq_cfg.groups),
                "dim": len(sequence_feature_names(seq_cfg.window,
                                                  seq_cfg.groups)),
                "target_rate": seq_cfg.target_rate,
                "markov_alpha": seq_cfg.markov_alpha,
            },
            "n_per_cell": n_per_cell, "quick": args.quick,
            "vessel_overlap_mmsi_counts": overlaps,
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
        "day_summaries": {label: day_summary(sample, datasets[label])
                          for label, sample in DAYS.items()},
        "feature_drift_a_vs_c": drift_ac,
        "protocols": strip_private(protocols),
        "ablations": ablations,
        "calibration": calibration,
        "latency": latency,
        "figures": figures,
    }
    Path("results").mkdir(exist_ok=True)
    import json
    with open("results/v12_results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    write_markdown(result, Path("results/v12_results.md"))
    logger.info("wrote results/v12_results.{json,md} in %.1fs",
                time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
