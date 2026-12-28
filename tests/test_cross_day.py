"""Tests for stronger supervised kinds and cross-day helper logic.

These use small synthetic feature matrices / tracks only -- no AIS
download is needed. The real two-day run is exercised by
run_cross_day_analysis.py itself, whose outputs are committed under
results/.
"""
import numpy as np
import pytest

from run_cross_day_analysis import (
    DETECTOR_ORDER,
    SUPERVISED_KINDS,
    _prevalence_set,
    strip_private,
)
from trajectory_features import V2Config, fit_supervised


def _synthetic(n_clean=800, n_inj=200, seed=0):
    rng = np.random.default_rng(seed)
    X_clean = rng.normal(size=(n_clean, 23))
    X_inj = rng.normal(size=(n_inj, 23))
    X_inj[:, 1] += 4.0   # implied speed separates injected rows
    X_inj[:, 5] += 4.0   # mismatch separates injected rows
    return X_clean, X_inj


@pytest.mark.parametrize("kind", ["hgb_deep", "extra_trees",
                                  "random_forest", "mlp"])
def test_stronger_supervised_kinds_separate(kind):
    X_clean, X_inj = _synthetic()
    cfg = V2Config(max_clean_train=800)
    det = fit_supervised(X_clean, X_inj, cfg, kind=kind)
    assert det.name in DETECTOR_ORDER
    assert det.note
    # Calibrated to ~1% of clean train; injected rows mostly flagged.
    assert det.flags(X_clean).mean() < 0.05
    assert det.flags(X_inj).mean() > 0.8
    scores = det.scores(X_inj[:10])
    assert np.all((scores >= 0) & (scores <= 1))


def test_supervised_kinds_registry_matches_detector_order():
    for name in SUPERVISED_KINDS:
        assert name in DETECTOR_ORDER
    assert DETECTOR_ORDER[0] == "rules"


def test_fit_supervised_unknown_kind():
    X_clean, X_inj = _synthetic(n_clean=50, n_inj=10)
    with pytest.raises(ValueError):
        fit_supervised(X_clean, X_inj, V2Config(), kind="nope")


def test_prevalence_set_exact_ratio():
    X_clean = np.zeros((1000, 3))
    X_inj = np.ones((100, 3))
    X, y = _prevalence_set(X_clean, X_inj, prevalence=0.25, seed=1)
    assert len(y) == 400
    assert y.mean() == pytest.approx(0.25)
    assert X[y == 1].sum() == 300  # injected rows preserved verbatim


def test_prevalence_set_capped_by_clean_available():
    X_clean = np.zeros((50, 3))
    X_inj = np.ones((100, 3))
    X, y = _prevalence_set(X_clean, X_inj, prevalence=0.25, seed=1)
    assert len(y) == 150  # all clean rows used, prevalence above target
    assert y.mean() > 0.25


def test_prevalence_set_deterministic():
    X_clean = np.random.default_rng(0).normal(size=(500, 3))
    X_inj = np.ones((50, 3))
    X1, y1 = _prevalence_set(X_clean, X_inj, 0.25, seed=7)
    X2, y2 = _prevalence_set(X_clean, X_inj, 0.25, seed=7)
    assert np.array_equal(X1, X2) and np.array_equal(y1, y2)


def test_strip_private_removes_underscore_keys():
    obj = {"a": 1, "_detectors": object(),
           "nested": {"_x": 2, "b": [{"_y": 3, "c": 4}]}}
    assert strip_private(obj) == {"a": 1,
                                  "nested": {"b": [{"c": 4}]}}


def test_strip_private_handles_int_keys():
    """Regression: hour-bucket dicts have int keys; strip_private must
    stringify them instead of crashing on k.startswith (v1.2.0 run)."""
    import json

    obj = {"_scored": object(), "by_hour_utc": {0: 3, 13: 5},
           "nested": [{"_x": 1, "y": {2: "z"}}]}
    out = strip_private(obj)
    assert out == {"by_hour_utc": {"0": 3, "13": 5},
                   "nested": [{"y": {"2": "z"}}]}
    json.dumps(out)
