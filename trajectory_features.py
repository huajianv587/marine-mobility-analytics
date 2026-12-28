"""Extended causal trajectory features and stronger detectors (v2 layer).

Design notes
------------
* Features are *causal*: a segment's context features use only earlier
  segments of the same vessel (rolling window, default 5). No future
  pings and no whole-track vessel statistics are used, so the same
  featurisation applies online and does not leak held-out information.
* Detectors compared at a matched nominal 1% clean-train flag budget
  (score-quantile calibration, as in ``advanced.py``):

  - ``isolation_forest_ext``: IsolationForest on the extended features
    (unsupervised, clean train segments only);
  - ``autoencoder``: bottleneck MLP regressor (scikit-learn
    ``MLPRegressor``) trained to reconstruct robust-scaled, clipped
    clean features; score = reconstruction MSE (unsupervised);
  - ``hist_gradient_boosting``: ``HistGradientBoostingClassifier``
    trained on clean segments vs *injected-fault* segments from train
    vessels only. This is supervised on synthetic faults injected into
    real tracks -- it can only be evaluated honestly on injections in
    disjoint vessels, and its recall does **not** estimate real-world
    anomaly recall (no ground truth exists);
  - ``logistic_regression``: linear supervised-on-injected baseline.

* All randomness is seeded via :class:`V2Config`.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from ais_real import Segment, segment_features

logger = logging.getLogger(__name__)

EXTENDED_FEATURE_NAMES: list[str] = [
    # base 6 (ais_real.FEATURE_NAMES)
    "log_dt_s", "implied_kn", "sog_kn", "abs_sog_delta",
    "cog_change_deg", "mismatch_kn",
    # segment-level derived
    "log_dist_km", "sog0_kn", "accel_kn_per_min", "turn_rate_deg_per_min",
    "implied_over_sog", "sog_missing", "cog_missing",
    # causal context (previous segments of same vessel)
    "ctx_n_prev", "ctx_mean_sog", "ctx_std_sog", "ctx_mean_abs_sog_delta",
    "ctx_mean_cog_change", "ctx_max_cog_change", "ctx_mean_log_dt",
    "dt_ratio_vs_ctx", "sog_dev_from_ctx", "ctx_frac_stationary",
]


@dataclass(frozen=True)
class V2Config:
    """All v2 knobs in one validated, serialisable config object."""

    seed: int = 42
    target_rate: float = 0.01
    context_window: int = 5
    n_folds: int = 5
    cv_n_per_cell: int = 75
    final_n_per_cell: int = 150
    max_clean_train: int = 30_000
    autoencoder_max_train: int = 12_000
    autoencoder_hidden: tuple[int, ...] = (16, 4, 16)
    autoencoder_max_iter: int = 150
    hgb_max_iter: int = 250
    hgb_learning_rate: float = 0.06
    hgb_max_leaf_nodes: int = 31
    clip_quantile: float = 0.999
    n_boot: int = 1000
    min_interval_s: float = 60.0
    min_pings_per_vessel: int = 5

    def __post_init__(self) -> None:
        if not 0.0 < self.target_rate < 0.5:
            raise ValueError("target_rate must be in (0, 0.5)")
        if self.context_window < 1:
            raise ValueError("context_window must be >= 1")
        if self.n_folds < 2:
            raise ValueError("n_folds must be >= 2")
        if min(self.cv_n_per_cell, self.final_n_per_cell) < 1:
            raise ValueError("n_per_cell values must be >= 1")
        if not 0.9 < self.clip_quantile < 1.0:
            raise ValueError("clip_quantile must be in (0.9, 1)")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> V2Config:
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        kwargs = dict(data)
        if "autoencoder_hidden" in kwargs:
            kwargs["autoencoder_hidden"] = tuple(kwargs["autoencoder_hidden"])
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["autoencoder_hidden"] = list(self.autoencoder_hidden)
        return out


def extended_features(segments: Sequence[Segment],
                      context_window: int = 5) -> np.ndarray:
    """Extended feature matrix for one vessel's time-ordered segments.

    Row ``i`` uses segment ``i`` plus context from segments
    ``max(0, i-context_window):i`` only (causal). Returns shape
    ``(len(segments), len(EXTENDED_FEATURE_NAMES))``.
    """
    n = len(segments)
    X = np.zeros((n, len(EXTENDED_FEATURE_NAMES)), dtype=float)
    for i, seg in enumerate(segments):
        base = segment_features(seg)
        dt_min = max(seg.dt_s / 60.0, 1e-6)
        sog1 = seg.sog1 if seg.sog1 is not None else 0.0
        sog0 = seg.sog0 if seg.sog0 is not None else 0.0
        prev = segments[max(0, i - context_window):i]
        if prev:
            prev_sog = np.array(
                [s.sog1 if s.sog1 is not None else 0.0 for s in prev])
            prev_deltas = np.array(
                [abs(s.sog_delta) if s.sog_delta is not None else 0.0
                 for s in prev])
            prev_cog = np.array(
                [s.cog_change if s.cog_change is not None else 0.0
                 for s in prev])
            prev_log_dt = np.array([math.log1p(s.dt_s) for s in prev])
            ctx = [
                float(len(prev)), float(prev_sog.mean()),
                float(prev_sog.std()), float(prev_deltas.mean()),
                float(prev_cog.mean()), float(prev_cog.max()),
                float(prev_log_dt.mean()),
                float(min(seg.dt_s / max(np.median([s.dt_s for s in prev]), 1.0), 100.0)),
                float(sog1 - prev_sog.mean()),
                float((prev_sog <= 0.5).mean()),
            ]
        else:
            ctx = [0.0, sog1, 0.0, 0.0, 0.0, 0.0,
                   math.log1p(seg.dt_s), 1.0, 0.0,
                   1.0 if sog1 <= 0.5 else 0.0]
        # Derived rates are winsorised to physically sane bounds so a
        # single near-zero dt cannot produce 1e4-scale features that
        # dominate distance/reconstruction-based detectors.
        X[i] = [
            *base,
            math.log1p(seg.dist_km),
            sog0,
            float(np.clip(seg.sog_delta / dt_min, -20.0, 20.0))
            if seg.sog_delta is not None else 0.0,
            float(np.clip(seg.cog_change / dt_min, -180.0, 180.0))
            if seg.cog_change is not None else 0.0,
            min(min(seg.implied_kn, 100.0) / (abs(sog1) + 1.0), 50.0),
            1.0 if seg.sog1 is None else 0.0,
            1.0 if seg.cog_change is None else 0.0,
            *ctx,
        ]
    return X


def feature_matrix_by_vessel(
        segs_by_vessel: Mapping[int, Sequence[Segment]],
        vessels: Sequence[int],
        context_window: int = 5) -> tuple[np.ndarray, list[Segment]]:
    """Stack extended features for ``vessels``; also return segment list."""
    blocks: list[np.ndarray] = []
    flat: list[Segment] = []
    for m in vessels:
        segs = list(segs_by_vessel.get(m, []))
        if not segs:
            continue
        blocks.append(extended_features(segs, context_window))
        flat.extend(segs)
    if not blocks:
        return np.empty((0, len(EXTENDED_FEATURE_NAMES))), flat
    return np.vstack(blocks), flat


# ------------------------------------------------------------------ detectors
@dataclass
class ScoredDetector:
    """Higher score = more anomalous; threshold calibrated on clean train."""

    name: str
    score_fn: Callable[[np.ndarray], np.ndarray]
    threshold: float
    train_n: int
    note: str = ""
    model: Any = field(default=None, repr=False)

    def scores(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.score_fn(np.asarray(X, dtype=float)),
                          dtype=float)

    def flags(self, X: np.ndarray) -> np.ndarray:
        return self.scores(X) > self.threshold


def _calibrate(name: str, score_fn: Callable[[np.ndarray], np.ndarray],
               X_clean_train: np.ndarray, target_rate: float,
               note: str = "", model: Any = None) -> ScoredDetector:
    train_scores = np.asarray(score_fn(X_clean_train), dtype=float)
    threshold = float(np.quantile(train_scores, 1.0 - target_rate))
    logger.info("%s calibrated: threshold=%.6g on %d clean train segments",
                name, threshold, len(X_clean_train))
    return ScoredDetector(name, score_fn, threshold, len(X_clean_train),
                          note, model)


def _subsample(X: np.ndarray, max_n: int, seed: int) -> np.ndarray:
    if len(X) <= max_n:
        return X
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(X), max_n, replace=False))
    return X[idx]


def fit_isolation_forest_ext(X_clean: np.ndarray,
                             cfg: V2Config) -> ScoredDetector:
    from sklearn.ensemble import IsolationForest

    model = IsolationForest(n_estimators=200,
                            contamination=cfg.target_rate,
                            random_state=cfg.seed, n_jobs=2)
    model.fit(X_clean)
    return _calibrate("isolation_forest_ext",
                      lambda Z: -model.decision_function(Z),
                      X_clean, cfg.target_rate,
                      "200 trees, extended causal features", model)


class _RobustClipScaler:
    """Median/MAD scaling with train-quantile clipping (fit on clean)."""

    def __init__(self, clip_quantile: float = 0.999) -> None:
        self.clip_quantile = clip_quantile

    def fit(self, X: np.ndarray) -> _RobustClipScaler:
        # Per-feature winsorisation first: heavy-tailed AIS features
        # (course change, mismatch) otherwise produce scaled values in
        # the hundreds that dominate reconstruction error.
        self.lo_ = np.quantile(X, 1.0 - self.clip_quantile, axis=0)
        self.hi_ = np.quantile(X, self.clip_quantile, axis=0)
        clipped = np.clip(X, self.lo_, self.hi_)
        self.med_ = np.median(clipped, axis=0)
        mad = np.median(np.abs(clipped - self.med_), axis=0) * 1.4826
        self.scale_ = np.where(mad == 0, 1.0, mad)
        return self

    def transform(self, X: np.ndarray,
                  clip_raw: bool = True) -> np.ndarray:
        values = np.asarray(X, dtype=float)
        if clip_raw:
            values = np.clip(values, self.lo_, self.hi_)
            return np.clip((values - self.med_) / self.scale_,
                           -10.0, 10.0)
        # Scoring path: do NOT winsorise raw values -- capping an
        # injected teleport at the clean 99.9th percentile would cap
        # its reconstruction error too and hide exactly the extremes
        # the detector exists to flag. Only bound the scaled value.
        return np.clip((values - self.med_) / self.scale_, -30.0, 30.0)


def fit_autoencoder(X_clean: np.ndarray, cfg: V2Config) -> ScoredDetector:
    """Bottleneck-MLP autoencoder; score = per-row reconstruction MSE."""
    from sklearn.neural_network import MLPRegressor

    scaler = _RobustClipScaler(cfg.clip_quantile).fit(X_clean)
    X_fit = _subsample(scaler.transform(X_clean),
                       cfg.autoencoder_max_train, cfg.seed)
    model = MLPRegressor(hidden_layer_sizes=cfg.autoencoder_hidden,
                         activation="relu", solver="adam", alpha=1e-4,
                         batch_size=256, learning_rate_init=1e-3,
                         max_iter=cfg.autoencoder_max_iter,
                         early_stopping=True, validation_fraction=0.1,
                         random_state=cfg.seed)
    model.fit(X_fit, X_fit)
    logger.info("autoencoder trained: %d rows, %d iterations, loss=%.6g",
                len(X_fit), model.n_iter_, float(model.loss_))

    def score(Z: np.ndarray) -> np.ndarray:
        Zs = scaler.transform(Z, clip_raw=False)
        return np.mean((model.predict(Zs) - Zs) ** 2, axis=1)

    return _calibrate(
        "autoencoder", score, X_clean, cfg.target_rate,
        f"MLP bottleneck {cfg.autoencoder_hidden}, robust-scaled/clipped, "
        f"train subsample {len(X_fit)}, {model.n_iter_} iters", model)


def fit_supervised(X_clean: np.ndarray, X_injected: np.ndarray,
                   cfg: V2Config, kind: str = "hgb") -> ScoredDetector:
    """Supervised-on-injected detector (clean=0 vs injected segments=1).

    Threshold is still calibrated to the matched clean-train flag
    budget, not to the classifier's default 0.5 probability.
    """
    X_neg = _subsample(X_clean, cfg.max_clean_train, cfg.seed)
    X = np.vstack([X_neg, X_injected])
    y = np.concatenate([np.zeros(len(X_neg)), np.ones(len(X_injected))])
    if kind == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier

        model: Any = HistGradientBoostingClassifier(
            max_iter=cfg.hgb_max_iter, learning_rate=cfg.hgb_learning_rate,
            max_leaf_nodes=cfg.hgb_max_leaf_nodes,
            class_weight="balanced", early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=20,
            random_state=cfg.seed)
        name, note = "hist_gradient_boosting", (
            f"HGB {cfg.hgb_max_iter} iters, lr={cfg.hgb_learning_rate}, "
            f"leaves={cfg.hgb_max_leaf_nodes}, balanced; "
            f"{len(X_neg)} clean + {len(X_injected)} injected train segments")
        score_fn = lambda Z: model.predict_proba(Z)[:, 1]  # noqa: E731
    elif kind == "logreg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced",
                               random_state=cfg.seed))
        name, note = "logistic_regression", (
            f"standardised linear model; {len(X_neg)} clean + "
            f"{len(X_injected)} injected train segments")
        score_fn = lambda Z: model.predict_proba(Z)[:, 1]  # noqa: E731
    elif kind == "hgb_deep":
        # Deeper/slower HGB variant: more leaves, lower learning rate,
        # L2 regularisation. Same data and calibration as "hgb", so any
        # difference is capacity/regularisation, not extra information.
        from sklearn.ensemble import HistGradientBoostingClassifier

        model = HistGradientBoostingClassifier(
            max_iter=500, learning_rate=0.04, max_leaf_nodes=63,
            min_samples_leaf=20, l2_regularization=1.0,
            class_weight="balanced", early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=30,
            random_state=cfg.seed)
        name, note = "hist_gradient_boosting_deep", (
            f"HGB 500 iters, lr=0.04, leaves=63, L2=1.0, balanced; "
            f"{len(X_neg)} clean + {len(X_injected)} injected train segments")
        score_fn = lambda Z: model.predict_proba(Z)[:, 1]  # noqa: E731
    elif kind in ("extra_trees", "random_forest"):
        from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

        cls = (ExtraTreesClassifier if kind == "extra_trees"
               else RandomForestClassifier)
        model = cls(n_estimators=400, min_samples_leaf=2,
                    class_weight="balanced_subsample", n_jobs=2,
                    random_state=cfg.seed)
        name = kind
        note = (f"{cls.__name__} 400 trees, min_samples_leaf=2, "
                f"balanced; {len(X_neg)} clean + {len(X_injected)} "
                f"injected train segments")
        score_fn = lambda Z: model.predict_proba(Z)[:, 1]  # noqa: E731
    elif kind == "mlp":
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        # MLPClassifier has no class_weight; balance by oversampling
        # the injected rows to the clean count (seeded, train only).
        rng = np.random.default_rng(cfg.seed)
        if len(X_injected) < len(X_neg):
            extra = rng.choice(len(X_injected),
                               len(X_neg) - len(X_injected), replace=True)
            X = np.vstack([X, X_injected[extra]])
            y = np.concatenate([y, np.ones(len(extra))])
        model = make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3,
                          batch_size=256, learning_rate_init=1e-3,
                          max_iter=60, early_stopping=True,
                          validation_fraction=0.1,
                          random_state=cfg.seed))
        name, note = "mlp_classifier", (
            f"MLP (128, 64) standardised, injected oversampled to "
            f"balance; {len(X_neg)} clean + {len(X_injected)} injected "
            f"train segments")
        score_fn = lambda Z: model.predict_proba(Z)[:, 1]  # noqa: E731
    else:
        raise ValueError(f"unknown supervised kind {kind!r}")
    model.fit(X, y)
    return _calibrate(name, score_fn, X_clean, cfg.target_rate, note, model)


# ------------------------------------------------------- injected-fault rows
def injected_segment_rows(
        tracks: Mapping[int, Sequence[dict[str, Any]]],
        sites: Sequence[tuple[int, int]],
        n_per_cell: int,
        context_window: int = 5,
) -> list[dict[str, Any]]:
    """Injected-fault touched segments with extended features.

    Same fault kinds/severities and paired-site design as
    ``advanced.build_injection_benchmark``, but featurised with causal
    context. Only a local ping window around each site is re-segmented
    (context needs at most ``context_window`` preceding segments), and
    tracks are shallow-copied with only the modified ping copied.
    Each row: kind, severity, site_id, mmsi, segments, X (touched rows).
    """
    from advanced import INJECTION_SEVERITIES
    from ais_real import segments_for_track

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
                    window = list(pings[max(0, i - 10):i + 1]) + \
                        list(pings[end:end + 2])
                    touched = {pings[i]["ts"]}
                else:
                    if kind == "sog_spike" and pings[i]["sog_kn"] is None:
                        continue
                    if kind == "course_flip" and pings[i]["cog_deg"] is None:
                        continue
                    window = [dict(p) for p in
                              pings[max(0, i - 10):i + 3]]
                    wi = i - max(0, i - 10)
                    if kind == "position_jump":
                        window[wi]["latitude"] += magnitude
                    elif kind == "sog_spike":
                        window[wi]["sog_kn"] += magnitude
                    elif kind == "course_flip":
                        window[wi]["cog_deg"] = \
                            (window[wi]["cog_deg"] + magnitude) % 360.0
                    else:  # pragma: no cover - kinds are fixed above
                        raise ValueError(kind)
                    touched = {pings[i]["ts"]}
                    if i > 0:
                        touched.add(pings[i - 1]["ts"])
                segs = segments_for_track(mmsi, window)
                if not segs:
                    continue
                X = extended_features(segs, context_window)
                idx = [j for j, s in enumerate(segs) if s.t0 in touched]
                if not idx:
                    continue
                rows.append({
                    "kind": kind, "severity": label, "site_id": site_id,
                    "mmsi": mmsi,
                    "segments": [segs[j] for j in idx],
                    "X": X[idx],
                    "ship_type": pings[i].get("ship_type") or "(blank)",
                })
    return rows


def fit_rank_ensemble(members: Sequence[ScoredDetector],
                      X_clean: np.ndarray, cfg: V2Config,
                      name: str = "ensemble_rank") -> ScoredDetector:
    """Rank-average ensemble of fitted detectors.

    Each member score is mapped through its empirical CDF on clean
    train segments (so members are on a common [0, 1] scale regardless
    of raw score units), then averaged. Threshold calibrated to the
    same matched clean-train flag budget as every other detector.
    """
    if len(members) < 2:
        raise ValueError("ensemble needs at least two members")
    sorted_train = [np.sort(m.scores(X_clean)) for m in members]

    def score(Z: np.ndarray) -> np.ndarray:
        ranks = []
        for member, ref in zip(members, sorted_train, strict=True):
            ranks.append(np.searchsorted(ref, member.scores(Z),
                                         side="right") / len(ref))
        return np.mean(ranks, axis=0)

    return _calibrate(
        name, score, X_clean, cfg.target_rate,
        "rank-average (clean-train empirical CDF) of "
        + " + ".join(m.name for m in members))
