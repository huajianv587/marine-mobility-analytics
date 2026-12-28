"""Tests for calibration metrics, recalibrators and conformal sets."""
import numpy as np
import pytest

from calibration import (
    IsotonicCalibrator,
    PlattCalibrator,
    brier_score,
    calibration_metrics,
    conformal_evaluation,
    conformal_quantile,
    conformal_sets,
    expected_calibration_error,
    log_loss,
    reliability_bins,
)


def _toy(n=4000, seed=0, miscalibrated=False):
    rng = np.random.default_rng(seed)
    p_true = rng.beta(2, 5, size=n)
    y = (rng.random(n) < p_true).astype(int)
    p = p_true ** 0.4 if miscalibrated else p_true  # overconfident-ish
    return y, np.clip(p, 0.001, 0.999)


# ------------------------------------------------------------------ metrics
def test_brier_perfect_and_worst():
    assert brier_score([0, 1], [0.0, 1.0]) == 0.0
    assert brier_score([0, 1], [1.0, 0.0]) == 1.0
    assert brier_score([1, 1], [0.5, 0.5]) == pytest.approx(0.25)


def test_log_loss_known_values():
    assert log_loss([1], [0.5]) == pytest.approx(np.log(2))
    assert log_loss([1, 0], [0.9, 0.1]) < log_loss([1, 0], [0.6, 0.4])
    assert np.isfinite(log_loss([1], [0.0]))  # clipped, not inf


def test_reliability_bins_structure():
    y, p = _toy()
    bins = reliability_bins(y, p, n_bins=10)
    assert len(bins) == 10
    assert sum(b["n"] for b in bins) == len(y)
    for b in bins:
        if b["n"]:
            assert b["bin_lo"] <= b["mean_predicted"] <= b["bin_hi"] + 1e-9
            assert 0.0 <= b["observed_fraction"] <= 1.0
        else:
            assert b["mean_predicted"] is None
    # p == 1.0 lands in the last bin, not out of range.
    edge = reliability_bins([1, 0], [1.0, 0.0])
    assert edge[-1]["n"] == 1 and edge[0]["n"] == 1


def test_ece_small_when_calibrated_large_when_not():
    y, p = _toy()
    assert expected_calibration_error(y, p) < 0.03
    y2, p2 = _toy(miscalibrated=True)
    assert expected_calibration_error(y2, p2) > 0.08
    assert expected_calibration_error([0, 1], [0.0, 1.0]) == 0.0


def test_calibration_metrics_bundle():
    y, p = _toy()
    out = calibration_metrics(y, p)
    assert out["n"] == len(y)
    assert out["prevalence"] == pytest.approx(y.mean())
    assert 0.0 <= out["brier"] <= 1.0
    assert len(out["reliability_bins"]) == 10


def test_metric_input_validation():
    with pytest.raises(ValueError):
        brier_score([0, 1], [0.5])
    with pytest.raises(ValueError):
        brier_score([], [])
    with pytest.raises(ValueError):
        brier_score([0, 1], [-0.1, 0.5])
    with pytest.raises(ValueError):
        brier_score([0, 2], [0.5, 0.5])
    with pytest.raises(ValueError):
        reliability_bins([0], [0.5], n_bins=1)


# -------------------------------------------------------------- recalibration
def test_platt_improves_miscalibrated_scores():
    y_cal, p_cal = _toy(seed=1, miscalibrated=True)
    y_test, p_test = _toy(seed=2, miscalibrated=True)
    platt = PlattCalibrator().fit(y_cal, p_cal)
    p_fixed = platt.predict(p_test)
    assert expected_calibration_error(y_test, p_fixed) < \
        expected_calibration_error(y_test, p_test)
    assert brier_score(y_test, p_fixed) <= brier_score(y_test, p_test)
    assert np.all((p_fixed >= 0) & (p_fixed <= 1))


def test_platt_is_monotone():
    y, p = _toy(seed=3, miscalibrated=True)
    platt = PlattCalibrator().fit(y, p)
    grid = np.linspace(0.01, 0.99, 50)
    out = platt.predict(grid)
    assert np.all(np.diff(out) >= -1e-12)


def test_isotonic_improves_and_is_monotone():
    y_cal, p_cal = _toy(seed=4, miscalibrated=True)
    y_test, p_test = _toy(seed=5, miscalibrated=True)
    iso = IsotonicCalibrator().fit(y_cal, p_cal)
    p_fixed = iso.predict(p_test)
    assert expected_calibration_error(y_test, p_fixed) < \
        expected_calibration_error(y_test, p_test)
    grid = np.linspace(0.0, 1.0, 101)
    assert np.all(np.diff(iso.predict(grid)) >= -1e-12)
    assert np.all((p_fixed >= 0) & (p_fixed <= 1))


def test_calibrators_reject_single_class_and_bad_p():
    with pytest.raises(ValueError):
        PlattCalibrator().fit([1, 1], [0.5, 0.6])
    with pytest.raises(ValueError):
        IsotonicCalibrator().fit([0, 0], [0.5, 0.6])
    y, p = _toy()
    platt = PlattCalibrator().fit(y, p)
    with pytest.raises(ValueError):
        platt.predict([1.5])


# ----------------------------------------------------------------- conformal
def test_conformal_quantile_bounds_and_alpha_order():
    y, p = _toy()
    q10 = conformal_quantile(y, p, alpha=0.10)
    q05 = conformal_quantile(y, p, alpha=0.05)
    assert 0.0 <= q10 <= q05 <= 1.0
    with pytest.raises(ValueError):
        conformal_quantile(y, p, alpha=0.0)
    with pytest.raises(ValueError):
        conformal_quantile(y, p, alpha=1.0)


def test_conformal_sets_membership_logic():
    # q=0.3: p=0.1 -> {0}; p=0.9 -> {1}; p=0.5 -> {} ; q=0.6, p=0.5 -> {0,1}
    assert conformal_sets([0.1], 0.3) == [(0,)]
    assert conformal_sets([0.9], 0.3) == [(1,)]
    assert conformal_sets([0.5], 0.3) == [()]
    assert conformal_sets([0.5], 0.6) == [(0, 1)]
    with pytest.raises(ValueError):
        conformal_sets([1.2], 0.5)


def test_conformal_coverage_near_nominal_iid():
    y_cal, p_cal = _toy(n=6000, seed=6)
    y_test, p_test = _toy(n=6000, seed=7)
    for alpha in (0.10, 0.05):
        q = conformal_quantile(y_cal, p_cal, alpha)
        out = conformal_evaluation(y_test, p_test, q)
        assert out["coverage"] >= 1.0 - alpha - 0.02
        assert out["coverage"] <= 1.0 - alpha + 0.03
        assert 0.0 < out["mean_set_size"] <= 2.0
        assert out["n_class_0"] + out["n_class_1"] == out["n"]


def test_conformal_evaluation_perfect_scores():
    y = np.array([0, 1] * 50)
    p = y.astype(float)
    q = conformal_quantile(y, p, alpha=0.10)
    out = conformal_evaluation(y, p, q)
    assert out["coverage"] == 1.0
    assert out["singleton_rate"] == 1.0
    assert out["empty_rate"] == 0.0
