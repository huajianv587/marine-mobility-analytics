"""Sequence / trajectory-context detectors (v1.2.0 layer).

The v2 layer summarised causal context with a handful of rolling
statistics (``trajectory_features.extended_features``). This module
adds explicitly *sequential* models that see the recent trajectory
itself, all causal (segment ``i`` may use segments ``< i`` of the same
vessel, never future pings):

* :func:`sequence_features` -- per-segment feature matrix with three
  selectable groups: ``current`` (the 23 extended features), ``lags``
  (the raw 13-feature vector of each of the previous ``window``
  segments, most recent first) and ``summary`` (mean / std / max /
  exponentially-weighted mean of the previous ``window`` raw vectors,
  plus current-minus-context-mean and its context z-score).
* :func:`fit_sequence_supervised` -- HistGradientBoosting or an MLP
  classifier on sequence features, supervised on injected faults from
  train vessels only (same honesty constraints as v2: recall refers
  to those injected fault families, not real-world anomalies).
* :func:`fit_next_step_residual` -- unsupervised one-step-ahead
  prediction: a regressor predicts the current segment's six base
  kinematic features from lag/summary context only, fitted on clean
  train vessels; the score is the mean squared residual standardised
  by the clean-train median absolute residual per target.
* :class:`MarkovTransitionDetector` -- unsupervised first-order Markov
  chain over discretised (speed regime x turn regime x reporting-gap
  regime) states; score = negative log transition probability.
* :func:`constant_velocity_scores` -- physics baseline with no fitted
  parameters: velocity-vector error (knots) between the previous
  segment's velocity and the current segment's implied velocity,
  computed from ping positions in a local tangent plane.

Every fitted detector is calibrated to the same matched nominal 1%
clean-train flag budget as the rest of the project, so comparisons
differ in *which* segments are flagged, not in how many.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ais_real import KNOT_KMH, Segment, segments_for_track
from trajectory_features import (
    EXTENDED_FEATURE_NAMES,
    ScoredDetector,
    extended_features,
)

logger = logging.getLogger(__name__)

# Raw per-segment vector used for lags/summary: the first 13 extended
# features (base 6 + segment-level derived, before rolling context).
RAW_FEATURE_NAMES: list[str] = EXTENDED_FEATURE_NAMES[:13]
N_RAW = len(RAW_FEATURE_NAMES)
# Next-step prediction targets: indices of the 6 base kinematic
# features inside the extended/sequence layout's current block.
TARGET_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
TARGET_NAMES: list[str] = [EXTENDED_FEATURE_NAMES[j] for j in TARGET_INDICES]
FEATURE_GROUPS = ("current", "lags", "summary")
_SUMMARY_STATS = ("mean", "std", "max", "ewma", "diff", "z")


@dataclass(frozen=True)
class SeqConfig:
    """Knobs for the sequence layer (validated, serialisable by hand)."""

    seed: int = 42
    target_rate: float = 0.01
    window: int = 8
    groups: tuple[str, ...] = FEATURE_GROUPS
    max_clean_train: int = 30_000
    mlp_max_clean_train: int = 8_000
    mlp_hidden: tuple[int, ...] = (64, 32)
    mlp_max_iter: int = 30
    hgb_max_iter: int = 250
    hgb_learning_rate: float = 0.06
    hgb_max_leaf_nodes: int = 31
    residual_kind: str = "hgb"  # "hgb" | "ridge" (ridge = ablation)
    residual_max_train: int = 20_000
    markov_alpha: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 < self.target_rate < 0.5:
            raise ValueError("target_rate must be in (0, 0.5)")
        if self.window < 0:
            raise ValueError("window must be >= 0")
        unknown = set(self.groups) - set(FEATURE_GROUPS)
        if unknown:
            raise ValueError(f"unknown feature groups: {sorted(unknown)}")
        if not self.groups:
            raise ValueError("at least one feature group is required")
        if self.residual_kind not in ("ridge", "hgb"):
            raise ValueError("residual_kind must be 'ridge' or 'hgb'")
        if self.markov_alpha <= 0:
            raise ValueError("markov_alpha must be > 0")


def sequence_feature_names(window: int = 8,
                           groups: Sequence[str] = FEATURE_GROUPS,
                           ) -> list[str]:
    """Column names for :func:`sequence_features` with the same args."""
    names: list[str] = []
    if "current" in groups:
        names += [f"cur_{n}" for n in EXTENDED_FEATURE_NAMES]
    if window > 0 and "lags" in groups:
        for k in range(1, window + 1):
            names += [f"lag{k}_{n}" for n in RAW_FEATURE_NAMES]
    if window > 0 and "summary" in groups:
        for stat in _SUMMARY_STATS:
            names += [f"ctx_{stat}_{n}" for n in RAW_FEATURE_NAMES]
    return names


def _summary_block(raw: np.ndarray, window: int) -> np.ndarray:
    """Rolling context summary of previous ``window`` rows (causal).

    Row ``i`` summarises ``raw[max(0, i-window):i]``; for ``i == 0``
    the summary falls back to the current row (diff/z are then 0), so
    every segment has a defined feature vector.
    """
    n, d = raw.shape
    counts = np.minimum(np.arange(n), window).astype(float)
    counts_safe = np.maximum(counts, 1.0)
    # Cumulative sums shifted by one row give sums over [0, i); a second
    # shift by window+1 removes rows older than the window.
    csum = np.vstack([np.zeros((1, d)), np.cumsum(raw, axis=0)])
    csq = np.vstack([np.zeros((1, d)), np.cumsum(raw ** 2, axis=0)])
    lo = np.maximum(np.arange(n) - window, 0)
    sums = csum[np.arange(n)] - csum[lo]
    sqs = csq[np.arange(n)] - csq[lo]
    mean = sums / counts_safe[:, None]
    var = np.maximum(sqs / counts_safe[:, None] - mean ** 2, 0.0)
    std = np.sqrt(var)
    # Rolling max over the previous window via a padded sliding view.
    padded = np.vstack([np.full((window, d), -np.inf), raw])
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, window, axis=0)[:n]  # windows[i, :, :] = raw[i-window:i] padded
    rmax = windows.max(axis=2)
    # Truncated EWMA (decay 0.5 per lag) via per-column convolution.
    weights = 0.5 ** np.arange(1, window + 1)  # lag1 .. lag_window
    ewma = np.zeros_like(raw)
    wsum = np.zeros(n)
    for k, w in enumerate(weights, start=1):
        if k < n:
            ewma[k:] += w * raw[:-k]
            wsum[k:] += w
    ewma = ewma / np.maximum(wsum, 1e-12)[:, None]
    empty = counts == 0
    if empty.any():
        mean[empty] = raw[empty]
        rmax[empty] = raw[empty]
        ewma[empty] = raw[empty]
        std[empty] = 0.0
    diff = raw - mean
    z = diff / (std + 1.0)
    return np.hstack([mean, std, rmax, ewma, diff, z])


def sequence_features(segments: Sequence[Segment], window: int = 8,
                      groups: Sequence[str] = FEATURE_GROUPS,
                      context_window: int = 5) -> np.ndarray:
    """Sequence feature matrix for one vessel's time-ordered segments.

    Causal: row ``i`` uses segment ``i`` (``current`` group) plus
    segments ``max(0, i-window):i`` (``lags``/``summary`` groups).
    Missing lags (start of track) are zero-filled; the ``current``
    block's ``ctx_n_prev`` feature records how much context exists.
    """
    unknown = set(groups) - set(FEATURE_GROUPS)
    if unknown:
        raise ValueError(f"unknown feature groups: {sorted(unknown)}")
    n = len(segments)
    width = len(sequence_feature_names(window, groups))
    if n == 0:
        return np.empty((0, width))
    ext = extended_features(segments, context_window)
    raw = ext[:, :N_RAW]
    blocks: list[np.ndarray] = []
    if "current" in groups:
        blocks.append(ext)
    if window > 0 and "lags" in groups:
        lag = np.zeros((n, window * N_RAW))
        for k in range(1, window + 1):
            if k < n:
                lag[k:, (k - 1) * N_RAW:k * N_RAW] = raw[:-k]
        blocks.append(lag)
    if window > 0 and "summary" in groups:
        blocks.append(_summary_block(raw, window))
    if not blocks:  # window == 0 and no current group
        return np.empty((n, 0))
    return np.hstack(blocks)


def sequence_matrix_by_vessel(
        segs_by_vessel: Mapping[int, Sequence[Segment]],
        vessels: Sequence[int], window: int = 8,
        groups: Sequence[str] = FEATURE_GROUPS,
        context_window: int = 5,
) -> tuple[np.ndarray, list[Segment]]:
    """Stack sequence features for ``vessels``; also return segments."""
    blocks: list[np.ndarray] = []
    flat: list[Segment] = []
    for m in vessels:
        segs = list(segs_by_vessel.get(m, []))
        if not segs:
            continue
        blocks.append(sequence_features(segs, window, groups,
                                        context_window))
        flat.extend(segs)
    width = len(sequence_feature_names(window, groups))
    if not blocks:
        return np.empty((0, width)), flat
    return np.vstack(blocks), flat


def _calibrate(name: str, score_fn: Any, X_clean: np.ndarray,
               target_rate: float, note: str = "",
               model: Any = None) -> ScoredDetector:
    train_scores = np.asarray(score_fn(X_clean), dtype=float)
    threshold = float(np.quantile(train_scores, 1.0 - target_rate))
    logger.info("%s calibrated: threshold=%.6g on %d clean train segments",
                name, threshold, len(X_clean))
    return ScoredDetector(name, score_fn, threshold, len(X_clean),
                          note, model)


def _subsample_rows(X: np.ndarray, max_n: int, seed: int) -> np.ndarray:
    if len(X) <= max_n:
        return X
    rng = np.random.default_rng(seed)
    return X[np.sort(rng.choice(len(X), max_n, replace=False))]


def fit_sequence_supervised(X_clean: np.ndarray, X_injected: np.ndarray,
                            cfg: SeqConfig,
                            kind: str = "hgb") -> ScoredDetector:
    """HGB / MLP on sequence features, supervised on injected faults.

    Injected rows must come from train vessels only; the threshold is
    calibrated to the matched clean-train flag budget, not 0.5.
    """
    if kind == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier

        X_neg = _subsample_rows(X_clean, cfg.max_clean_train, cfg.seed)
        X = np.vstack([X_neg, X_injected])
        y = np.concatenate([np.zeros(len(X_neg)),
                            np.ones(len(X_injected))])
        model: Any = HistGradientBoostingClassifier(
            max_iter=cfg.hgb_max_iter, learning_rate=cfg.hgb_learning_rate,
            max_leaf_nodes=cfg.hgb_max_leaf_nodes,
            class_weight="balanced", early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=20,
            random_state=cfg.seed)
        name = "sequence_hgb"
        note = (f"HGB on sequence features (window={cfg.window}, "
                f"groups={'+'.join(cfg.groups)}, dim={X_clean.shape[1]}), "
                f"{len(X_neg)} clean + {len(X_injected)} injected "
                f"train segments")
    elif kind == "mlp":
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        X_neg = _subsample_rows(X_clean, cfg.mlp_max_clean_train, cfg.seed)
        X = np.vstack([X_neg, X_injected])
        y = np.concatenate([np.zeros(len(X_neg)),
                            np.ones(len(X_injected))])
        # No class_weight in MLPClassifier: oversample injected rows.
        rng = np.random.default_rng(cfg.seed)
        if len(X_injected) < len(X_neg):
            extra = rng.choice(len(X_injected),
                               len(X_neg) - len(X_injected), replace=True)
            X = np.vstack([X, X_injected[extra]])
            y = np.concatenate([y, np.ones(len(extra))])
        model = make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=cfg.mlp_hidden, alpha=1e-3,
                          batch_size=256, learning_rate_init=1e-3,
                          max_iter=cfg.mlp_max_iter, early_stopping=True,
                          validation_fraction=0.1,
                          random_state=cfg.seed))
        name = "sequence_mlp"
        note = (f"MLP {cfg.mlp_hidden} on standardised sequence features "
                f"(window={cfg.window}, dim={X_clean.shape[1]}), injected "
                f"oversampled to balance; {len(X_neg)} clean + "
                f"{len(X_injected)} injected train segments")
    else:
        raise ValueError(f"unknown sequence supervised kind {kind!r}")
    model.fit(X, y)
    return _calibrate(name, lambda Z: model.predict_proba(Z)[:, 1],
                      X_clean, cfg.target_rate, note, model)


def _residual_context_mask(window: int, groups: Sequence[str],
                           width: int) -> np.ndarray:
    """Boolean mask of strictly-past columns for next-step prediction.

    Excludes the ``current`` block and the summary ``diff``/``z``
    statistics, which are functions of the current segment and would
    leak the prediction target into the inputs. Lag columns and the
    summary mean/std/max/EWMA statistics depend only on previous
    segments and are kept.
    """
    mask = np.zeros(width, dtype=bool)
    pos = 0
    if "current" in groups:
        pos += len(EXTENDED_FEATURE_NAMES)
    if window > 0 and "lags" in groups:
        mask[pos:pos + window * N_RAW] = True
        pos += window * N_RAW
    if window > 0 and "summary" in groups:
        for stat in _SUMMARY_STATS:
            if stat not in ("diff", "z"):
                mask[pos:pos + N_RAW] = True
            pos += N_RAW
    return mask


def fit_next_step_residual(X_clean: np.ndarray, cfg: SeqConfig,
                           ) -> ScoredDetector:
    """Unsupervised one-step-ahead prediction-residual detector.

    Predicts the current segment's six base kinematic features from
    strictly-past context only: lag columns and summary
    mean/std/max/EWMA statistics. The summary ``diff``/``z`` columns
    are excluded because they are functions of the current segment
    and would leak the target. The ``current`` group must be present
    so targets can be read from the same matrix, and at least one
    context group must be present. Fitted on clean train segments
    only; targets are winsorised at clean-train 0.1/99.9 percentiles
    for training stability but scored unwinsorised. Score = mean
    squared residual divided by per-target median absolute residual
    (robust scale), so targets contribute comparably. The robust
    scales and the flag-budget threshold are estimated on a held-out
    20% row split of the clean train segments that the regressor did
    not fit, so in-sample fit optimism does not shrink the threshold
    (rows still come from the same train vessels; vessel-level shift
    is measured by the held-out-vessel evaluation).
    """
    if "current" not in cfg.groups:
        raise ValueError("next-step residual needs the 'current' group "
                         "for prediction targets")
    ctx = _residual_context_mask(cfg.window, cfg.groups,
                                 X_clean.shape[1])
    if not ctx.any():
        raise ValueError("next-step residual needs lag/summary context "
                         "(window >= 1)")
    X_ctx = X_clean[:, ctx]
    Y = X_clean[:, list(TARGET_INDICES)]
    lo = np.quantile(Y, 0.001, axis=0)
    hi = np.quantile(Y, 0.999, axis=0)
    Y_fit = np.clip(Y, lo, hi)
    # Deterministic row split: fit on 80%, calibrate scales/threshold
    # on the held-out 20% the regressor never saw.
    rng = np.random.default_rng(cfg.seed)
    perm = rng.permutation(len(X_clean))
    n_cal = max(1, int(round(0.2 * len(X_clean))))
    cal_idx = np.sort(perm[:n_cal])
    idx = np.sort(perm[n_cal:])
    if len(idx) > cfg.residual_max_train:
        idx = np.sort(rng.choice(idx, cfg.residual_max_train,
                                 replace=False))
    if cfg.residual_kind == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.multioutput import MultiOutputRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        model: Any = make_pipeline(
            StandardScaler(),
            MultiOutputRegressor(Ridge(alpha=10.0)))
        desc = "multi-output ridge (alpha=10, standardised context)"
    else:
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.multioutput import MultiOutputRegressor

        model = MultiOutputRegressor(HistGradientBoostingRegressor(
            max_iter=120, learning_rate=0.06, max_leaf_nodes=31,
            random_state=cfg.seed))
        desc = "multi-output HGB regressor (120 iters)"
    model.fit(X_ctx[idx], Y_fit[idx])
    cal_resid = np.abs(Y[cal_idx] - model.predict(X_ctx[cal_idx]))
    scale = np.median(cal_resid, axis=0) * 1.4826
    scale = np.where(scale == 0, 1.0, scale)

    def score(Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=float)
        resid = np.abs(Z[:, list(TARGET_INDICES)]
                       - model.predict(Z[:, ctx]))
        return np.mean((resid / scale) ** 2, axis=1)

    note = (f"one-step-ahead residual ({desc}) predicting "
            f"{TARGET_NAMES} from strictly-past window={cfg.window} "
            f"context (diff/z summary columns excluded); trained on "
            f"{len(idx)} clean segments, scales/threshold calibrated "
            f"on {len(cal_idx)} held-out clean rows; robust residual "
            f"scales {np.round(scale, 4).tolist()}")
    return _calibrate("next_step_residual", score, X_clean[cal_idx],
                      cfg.target_rate, note, model)


# ------------------------------------------------------------- Markov chain
def markov_state(seg: Segment) -> int:
    """Discretised segment state: speed x turn x gap regime (80 states)."""
    sog = seg.sog1 if seg.sog1 is not None else 0.0
    speed = (0 if sog <= 0.5 else 1 if sog <= 3.0 else 2 if sog <= 8.0
             else 3 if sog <= 15.0 else 4)
    cog = seg.cog_change if seg.cog_change is not None else 0.0
    turn = 0 if cog < 10.0 else 1 if cog < 30.0 else 2 if cog < 70.0 else 3
    gap = (0 if seg.dt_s < 120.0 else 1 if seg.dt_s < 600.0
           else 2 if seg.dt_s < 2700.0 else 3)
    return (speed * 4 + turn) * 4 + gap


N_MARKOV_STATES = 5 * 4 * 4


@dataclass
class MarkovTransitionDetector:
    """First-order Markov transition surprise (unsupervised).

    Fitted on clean train-vessel segment sequences with additive
    smoothing; score for segment ``i`` is ``-log P(state_i |
    state_{i-1})`` (unigram ``-log P(state_0)`` for the first segment
    of a track). Threshold calibrated to the matched clean-train flag
    budget over train-vessel segments.
    """

    alpha: float = 0.5
    target_rate: float = 0.01
    log_transition: np.ndarray | None = None
    log_unigram: np.ndarray | None = None
    threshold: float = math.inf
    train_n: int = 0
    name: str = "markov_transition"
    note: str = ""

    def fit(self, segs_by_vessel: Mapping[int, Sequence[Segment]],
            vessels: Sequence[int]) -> MarkovTransitionDetector:
        trans = np.full((N_MARKOV_STATES, N_MARKOV_STATES), self.alpha)
        uni = np.full(N_MARKOV_STATES, self.alpha)
        for m in vessels:
            states = [markov_state(s) for s in segs_by_vessel.get(m, [])]
            for a in states:
                uni[a] += 1.0
            for a, b in zip(states, states[1:], strict=False):
                trans[a, b] += 1.0
        self.log_transition = np.log(trans / trans.sum(axis=1,
                                                        keepdims=True))
        self.log_unigram = np.log(uni / uni.sum())
        train_scores = np.concatenate(
            [self.scores_segments(segs_by_vessel.get(m, []))
             for m in vessels if segs_by_vessel.get(m)])
        self.train_n = int(len(train_scores))
        self.threshold = float(np.quantile(train_scores,
                                           1.0 - self.target_rate))
        self.note = (f"first-order Markov chain, {N_MARKOV_STATES} states "
                     f"(speed x turn x gap), alpha={self.alpha}, fitted "
                     f"on {self.train_n} clean train segments")
        logger.info("markov_transition calibrated: threshold=%.6g on %d "
                    "clean train segments", self.threshold, self.train_n)
        return self

    def scores_segments(self, segments: Sequence[Segment]) -> np.ndarray:
        if self.log_transition is None or self.log_unigram is None:
            raise RuntimeError("MarkovTransitionDetector is not fitted")
        states = [markov_state(s) for s in segments]
        out = np.empty(len(states))
        for i, state in enumerate(states):
            out[i] = -(self.log_unigram[state] if i == 0
                       else self.log_transition[states[i - 1], state])
        return out

    def flags_segments(self, segments: Sequence[Segment]) -> np.ndarray:
        return self.scores_segments(segments) > self.threshold


# ------------------------------------------------- constant-velocity physics
def constant_velocity_scores(pings: Sequence[dict[str, Any]],
                             max_dt_s: float = 6 * 3600.0) -> np.ndarray:
    """Velocity-vector error (knots) per segment, aligned with
    ``ais_real.segments_for_track`` output for the same pings.

    For segment ``a -> b`` the predicted velocity is the previous
    segment's implied velocity vector (local tangent plane, km/h);
    the score is ``|v_actual - v_previous|`` converted to knots and
    capped at 200. The first segment of a track scores 0 (no previous
    velocity). No parameters are fitted; calibration to a flag budget
    still uses clean train segments in the analysis runner.
    """
    scores: list[float] = []
    prev_vel: tuple[float, float] | None = None
    for a, b in zip(pings, pings[1:], strict=False):
        dt = b["ts"] - a["ts"]
        if dt <= 0 or dt > max_dt_s:
            prev_vel = None
            continue
        lat0 = math.radians(a["latitude"])
        dx_km = (math.radians(b["longitude"] - a["longitude"])
                 * 6371.0088 * math.cos(lat0))
        dy_km = math.radians(b["latitude"] - a["latitude"]) * 6371.0088
        vel = (dx_km / (dt / 3600.0), dy_km / (dt / 3600.0))  # km/h
        if prev_vel is None:
            scores.append(0.0)
        else:
            err_kmh = math.hypot(vel[0] - prev_vel[0],
                                 vel[1] - prev_vel[1])
            scores.append(min(err_kmh / KNOT_KMH, 200.0))
        prev_vel = vel
    return np.array(scores, dtype=float)


# ------------------------------------------------------- injected-fault rows
def injected_sequence_rows(
        tracks: Mapping[int, Sequence[dict[str, Any]]],
        sites: Sequence[tuple[int, int]],
        n_per_cell: int,
        window: int = 8,
        groups: Sequence[str] = FEATURE_GROUPS,
        context_window: int = 5,
) -> list[dict[str, Any]]:
    """Injected-fault touched segments with sequence features.

    Same fault kinds/severities and paired-site design as
    ``trajectory_features.injected_segment_rows``, but featurised with
    sequence features over a longer local ping window (enough preceding
    pings for ``window`` lag segments plus context). Each row also
    carries ``window_segments`` / ``window_pings`` / ``touched_idx`` so
    segment-sequence detectors (Markov, constant-velocity) can score
    touched segments with their true preceding context.
    """
    from advanced import INJECTION_SEVERITIES

    back = window + context_window + 3
    chosen = list(sites[:n_per_cell])
    rows: list[dict[str, Any]] = []
    for kind, severities in INJECTION_SEVERITIES.items():
        for label, magnitude in severities:
            for site_id, (mmsi, i) in enumerate(chosen):
                pings = tracks[mmsi]
                if kind == "dropout_gap":
                    end = next(
                        (j for j in range(i + 1, len(pings))
                         if pings[j]["ts"] - pings[i]["ts"] > magnitude),
                        None)
                    if end is None:
                        continue
                    window_pings = list(pings[max(0, i - back):i + 1]) + \
                        list(pings[end:end + 2])
                    touched = {pings[i]["ts"]}
                else:
                    if kind == "sog_spike" and pings[i]["sog_kn"] is None:
                        continue
                    if kind == "course_flip" and pings[i]["cog_deg"] is None:
                        continue
                    window_pings = [dict(p) for p in
                                    pings[max(0, i - back):i + 3]]
                    wi = i - max(0, i - back)
                    if kind == "position_jump":
                        window_pings[wi]["latitude"] += magnitude
                    elif kind == "sog_spike":
                        window_pings[wi]["sog_kn"] += magnitude
                    elif kind == "course_flip":
                        window_pings[wi]["cog_deg"] = \
                            (window_pings[wi]["cog_deg"] + magnitude) % 360.0
                    else:  # pragma: no cover - kinds are fixed above
                        raise ValueError(kind)
                    touched = {pings[i]["ts"]}
                    if i > 0:
                        touched.add(pings[i - 1]["ts"])
                segs = segments_for_track(mmsi, window_pings)
                if not segs:
                    continue
                X = sequence_features(segs, window, groups, context_window)
                idx = [j for j, s in enumerate(segs) if s.t0 in touched]
                if not idx:
                    continue
                rows.append({
                    "kind": kind, "severity": label, "site_id": site_id,
                    "mmsi": mmsi,
                    "segments": [segs[j] for j in idx],
                    "X": X[idx],
                    "window_segments": segs,
                    "window_pings": window_pings,
                    "touched_idx": idx,
                    "ship_type": pings[i].get("ship_type") or "(blank)",
                })
    return rows
