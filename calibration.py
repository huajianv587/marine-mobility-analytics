"""Probability calibration and split-conformal uncertainty.

The supervised detectors in this project output a probability-like score
for "this segment carries an injected fault". That probability is only
meaningful at the artificial clean:injected prevalence of the set it is
measured on -- real AIS has no anomaly labels and no known prevalence,
so nothing here estimates a real-world anomaly probability. What can be
measured honestly, and what this module measures, is:

* whether the score is *calibrated* on vessel-disjoint held-out data at
  a stated prevalence (reliability bins, expected calibration error,
  Brier score, log loss), before and after Platt (logistic) and isotonic
  recalibration fitted on a separate vessel-disjoint calibration set;
* whether split-conformal prediction sets built on the calibration
  vessels achieve their nominal coverage on unseen vessels -- and, in
  the cross-day study, on a different day, where exchangeability is
  only approximate because segments cluster within vessels and traffic
  mix shifts with season. Coverage shortfalls are reported, not hidden.

All functions are pure NumPy/scikit-learn and deterministic.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

_EPS = 1e-12


def _check(y: Sequence[int] | np.ndarray,
           p: Sequence[float] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y, dtype=float)
    p_arr = np.asarray(p, dtype=float)
    if y_arr.shape != p_arr.shape or y_arr.ndim != 1:
        raise ValueError("y and p must be 1-D arrays of equal length")
    if len(y_arr) == 0:
        raise ValueError("y and p must be non-empty")
    if not np.all(np.isfinite(p_arr)):
        raise ValueError("probabilities must be finite")
    if np.any((p_arr < 0.0) | (p_arr > 1.0)):
        raise ValueError("probabilities must lie in [0, 1]")
    if not np.all(np.isin(y_arr, [0.0, 1.0])):
        raise ValueError("labels must be 0/1")
    return y_arr, p_arr


def brier_score(y: Sequence[int] | np.ndarray,
                p: Sequence[float] | np.ndarray) -> float:
    """Mean squared error of the probability forecast."""
    y_arr, p_arr = _check(y, p)
    return float(np.mean((p_arr - y_arr) ** 2))


def log_loss(y: Sequence[int] | np.ndarray,
             p: Sequence[float] | np.ndarray) -> float:
    """Binary cross-entropy with probabilities clipped at 1e-12."""
    y_arr, p_arr = _check(y, p)
    p_clip = np.clip(p_arr, _EPS, 1.0 - _EPS)
    return float(-np.mean(y_arr * np.log(p_clip)
                          + (1.0 - y_arr) * np.log(1.0 - p_clip)))


def reliability_bins(y: Sequence[int] | np.ndarray,
                     p: Sequence[float] | np.ndarray,
                     n_bins: int = 10) -> list[dict[str, Any]]:
    """Equal-width reliability table over [0, 1].

    Each bin reports its count, mean predicted probability and observed
    positive fraction (``None`` for empty bins). The last bin includes
    p == 1.0.
    """
    if n_bins < 2:
        raise ValueError("n_bins must be >= 2")
    y_arr, p_arr = _check(y, p)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.minimum((p_arr * n_bins).astype(int), n_bins - 1)
    out: list[dict[str, Any]] = []
    for b in range(n_bins):
        mask = idx == b
        n = int(mask.sum())
        out.append({
            "bin_lo": float(edges[b]),
            "bin_hi": float(edges[b + 1]),
            "n": n,
            "mean_predicted": float(p_arr[mask].mean()) if n else None,
            "observed_fraction": float(y_arr[mask].mean()) if n else None,
        })
    return out


def expected_calibration_error(y: Sequence[int] | np.ndarray,
                               p: Sequence[float] | np.ndarray,
                               n_bins: int = 10) -> float:
    """Count-weighted mean |mean predicted - observed fraction| per bin."""
    y_arr, _ = _check(y, p)
    total = len(y_arr)
    ece = 0.0
    for row in reliability_bins(y, p, n_bins):
        if row["n"]:
            ece += (row["n"] / total) * abs(
                row["mean_predicted"] - row["observed_fraction"])
    return float(ece)


def calibration_metrics(y: Sequence[int] | np.ndarray,
                        p: Sequence[float] | np.ndarray,
                        n_bins: int = 10) -> dict[str, Any]:
    """Brier, log loss, ECE and the reliability table in one dict."""
    y_arr, p_arr = _check(y, p)
    return {
        "n": int(len(y_arr)),
        "prevalence": float(y_arr.mean()),
        "brier": brier_score(y_arr, p_arr),
        "log_loss": log_loss(y_arr, p_arr),
        "ece": expected_calibration_error(y_arr, p_arr, n_bins),
        "reliability_bins": reliability_bins(y_arr, p_arr, n_bins),
    }


class PlattCalibrator:
    """Logistic recalibration on the logit of the raw score.

    Fitted on a vessel-disjoint calibration set; monotone, so ranking
    (AUC, flag-budget recall at a recalibrated threshold) is unchanged.
    """

    def fit(self, y: Sequence[int] | np.ndarray,
            p: Sequence[float] | np.ndarray) -> PlattCalibrator:
        from sklearn.linear_model import LogisticRegression

        y_arr, p_arr = _check(y, p)
        if len(np.unique(y_arr)) < 2:
            raise ValueError("calibration set needs both classes")
        z = self._logit(p_arr).reshape(-1, 1)
        self.model_ = LogisticRegression(alpha=1.0, max_iter=1000)
        self.model_.fit(z, y_arr)
        return self

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        p_clip = np.clip(p, _EPS, 1.0 - _EPS)
        return np.log(p_clip / (1.0 - p_clip))

    def predict(self, p: Sequence[float] | np.ndarray) -> np.ndarray:
        p_arr = np.asarray(p, dtype=float)
        if np.any((p_arr < 0.0) | (p_arr > 1.0)):
            raise ValueError("probabilities must lie in [0, 1]")
        z = self._logit(p_arr).reshape(-1, 1)
        return self.model_.predict_proba(z)[:, 1]


class IsotonicCalibrator:
    """Non-parametric monotone recalibration (pool-adjacent-violators)."""

    def fit(self, y: Sequence[int] | np.ndarray,
            p: Sequence[float] | np.ndarray) -> IsotonicCalibrator:
        from sklearn.isotonic import IsotonicRegression

        y_arr, p_arr = _check(y, p)
        if len(np.unique(y_arr)) < 2:
            raise ValueError("calibration set needs both classes")
        self.model_ = IsotonicRegression(out_of_bounds="clip",
                                         y_min=0.0, y_max=1.0)
        self.model_.fit(p_arr, y_arr)
        return self

    def predict(self, p: Sequence[float] | np.ndarray) -> np.ndarray:
        p_arr = np.asarray(p, dtype=float)
        if np.any((p_arr < 0.0) | (p_arr > 1.0)):
            raise ValueError("probabilities must lie in [0, 1]")
        return np.asarray(self.model_.predict(p_arr), dtype=float)


# ------------------------------------------------------- split conformal
def conformal_quantile(y: Sequence[int] | np.ndarray,
                       p: Sequence[float] | np.ndarray,
                       alpha: float = 0.10) -> float:
    """Split-conformal quantile of the nonconformity score 1 - p_true.

    Uses the finite-sample correction ceil((n+1)(1-alpha))/n, capped at
    1.0 (the trivial set). ``alpha`` is the target miscoverage.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    y_arr, p_arr = _check(y, p)
    scores = np.where(y_arr == 1.0, 1.0 - p_arr, p_arr)
    n = len(scores)
    level = min(math.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    return float(np.quantile(scores, level, method="higher"))


def conformal_sets(p: Sequence[float] | np.ndarray,
                   quantile: float) -> list[tuple[int, ...]]:
    """Prediction sets {y : 1 - p_y <= quantile} for binary p = P(y=1)."""
    p_arr = np.asarray(p, dtype=float)
    if np.any((p_arr < 0.0) | (p_arr > 1.0)):
        raise ValueError("probabilities must lie in [0, 1]")
    sets: list[tuple[int, ...]] = []
    for prob in p_arr:
        members = []
        if prob <= quantile:            # 1 - p_0 = p <= q
            members.append(0)
        if 1.0 - prob <= quantile:      # 1 - p_1 <= q
            members.append(1)
        sets.append(tuple(members))
    return sets


def conformal_evaluation(y: Sequence[int] | np.ndarray,
                         p: Sequence[float] | np.ndarray,
                         quantile: float) -> dict[str, Any]:
    """Empirical coverage and set-size summary on an evaluation set."""
    y_arr, p_arr = _check(y, p)
    sets = conformal_sets(p_arr, quantile)
    covered = np.array([int(yi) in s for yi, s in zip(y_arr, sets,
                                                       strict=True)])
    sizes = np.array([len(s) for s in sets], dtype=float)
    out: dict[str, Any] = {
        "n": int(len(y_arr)),
        "quantile": float(quantile),
        "coverage": float(covered.mean()),
        "mean_set_size": float(sizes.mean()),
        "singleton_rate": float(np.mean(sizes == 1)),
        "empty_rate": float(np.mean(sizes == 0)),
        "both_rate": float(np.mean(sizes == 2)),
    }
    for label in (0, 1):
        mask = y_arr == label
        out[f"coverage_class_{label}"] = (
            float(covered[mask].mean()) if mask.any() else None)
        out[f"n_class_{label}"] = int(mask.sum())
    return out
