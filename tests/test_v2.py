"""Tests for the v2 layer: extended features, detectors, stats, CV folds."""
import math

import numpy as np
import pytest

from ais_real import Segment, rule_flags, segments_for_track
from stats_tests import holm_adjust, mcnemar_exact, stratified_group_folds, wilson_ci
from trajectory_features import (
    EXTENDED_FEATURE_NAMES,
    V2Config,
    extended_features,
    feature_matrix_by_vessel,
    fit_autoencoder,
    fit_isolation_forest_ext,
    fit_supervised,
    injected_segment_rows,
)


def _seg(t0=0.0, dt=60.0, sog0=10.0, sog1=10.0, cog_change=2.0,
         implied=10.0, dist=0.31, mismatch=0.0):
    return Segment(mmsi=1, t0=t0, dt_s=dt, dist_km=dist, implied_kn=implied,
                   sog0=sog0, sog1=sog1,
                   sog_delta=(sog1 - sog0) if None not in (sog0, sog1) else None,
                   cog_change=cog_change, mismatch_kn=mismatch,
                   ship_type="Cargo")


def _track(n=40, sog=10.0):
    return [{"ts": float(i * 60), "latitude": 56.0 + i * 0.0028,
             "longitude": 10.0, "sog_kn": sog, "cog_deg": 0.0,
             "ship_type": "Cargo"} for i in range(n)]


# ------------------------------------------------------------------- config
def test_config_defaults_and_roundtrip():
    cfg = V2Config()
    assert V2Config.from_dict(cfg.to_dict()) == cfg


def test_config_rejects_unknown_and_invalid():
    with pytest.raises(ValueError):
        V2Config.from_dict({"nope": 1})
    with pytest.raises(ValueError):
        V2Config(target_rate=0.9)
    with pytest.raises(ValueError):
        V2Config(n_folds=1)


# ----------------------------------------------------------------- features
def test_extended_feature_shape_and_names():
    X = extended_features([_seg(t0=i * 60) for i in range(10)])
    assert X.shape == (10, len(EXTENDED_FEATURE_NAMES)) == (10, 23)
    assert np.isfinite(X).all()


def test_extended_features_empty():
    assert extended_features([]).shape == (0, 23)


def test_context_is_causal():
    segs = [_seg(t0=i * 60, sog1=10.0) for i in range(8)]
    X_before = extended_features(segs)
    segs_changed = segs[:5] + [_seg(t0=300, sog1=30.0, implied=30.0)] + segs[6:]
    X_after = extended_features(segs_changed)
    # Rows up to and including the changed segment's predecessors are
    # unchanged; only the changed row and later context may differ.
    np.testing.assert_allclose(X_before[:5], X_after[:5])
    assert not np.allclose(X_before[6], X_after[6])  # context sees change


def test_context_features_reflect_history():
    segs = [_seg(t0=i * 60, sog0=10.0, sog1=10.0) for i in range(6)]
    X = extended_features(segs, context_window=5)
    idx = {n: i for i, n in enumerate(EXTENDED_FEATURE_NAMES)}
    assert X[0, idx["ctx_n_prev"]] == 0
    assert X[5, idx["ctx_n_prev"]] == 5
    assert X[5, idx["ctx_mean_sog"]] == pytest.approx(10.0)
    assert X[5, idx["ctx_frac_stationary"]] == 0.0
    assert X[5, idx["sog_dev_from_ctx"]] == pytest.approx(0.0)


def test_missing_values_flagged_not_nan():
    seg = _seg(sog0=None, sog1=None, cog_change=None, mismatch=None)
    X = extended_features([seg])
    idx = {n: i for i, n in enumerate(EXTENDED_FEATURE_NAMES)}
    assert X[0, idx["sog_missing"]] == 1.0
    assert X[0, idx["cog_missing"]] == 1.0
    assert np.isfinite(X).all()


def test_feature_matrix_by_vessel_stacks_in_order():
    segs = {1: [_seg(t0=0), _seg(t0=60)], 2: [_seg(t0=0)]}
    X, flat = feature_matrix_by_vessel(segs, [2, 1, 99])
    assert X.shape == (3, 23)
    assert len(flat) == 3
    X0, flat0 = feature_matrix_by_vessel(segs, [])
    assert X0.shape == (0, 23) and flat0 == []


# ----------------------------------------------------------------- detectors
def _clean_matrix(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    segs = [_seg(t0=i * 60, sog1=float(10 + rng.normal(0, 0.5)),
                 implied=float(10 + rng.normal(0, 0.5)),
                 cog_change=float(abs(rng.normal(0, 3))))
            for i in range(n)]
    return extended_features(segs)


def test_isolation_forest_ext_calibration():
    X = _clean_matrix()
    det = fit_isolation_forest_ext(X, V2Config())
    assert det.flags(X).mean() == pytest.approx(0.01, abs=0.005)
    extreme = extended_features([_seg(implied=95.0, mismatch=85.0,
                                      sog1=40.0, dist=3.0)])
    assert det.flags(extreme)[0]


def test_autoencoder_scores_extreme_higher():
    cfg = V2Config(autoencoder_max_iter=60)
    X = _clean_matrix(2000)
    det = fit_autoencoder(X, cfg)
    extreme = extended_features([_seg(implied=95.0, mismatch=85.0,
                                      sog1=40.0, cog_change=179.0,
                                      dist=3.0)])
    assert det.scores(extreme)[0] > np.median(det.scores(X))
    assert det.flags(X).mean() == pytest.approx(0.01, abs=0.01)


@pytest.mark.parametrize("kind", ["hgb", "logreg"])
def test_supervised_detectors_separate_injected(kind):
    X = _clean_matrix()
    rng = np.random.default_rng(1)
    inj = extended_features(
        [_seg(sog1=float(25 + rng.normal(0, 1)), implied=10.0,
              mismatch=15.0) for _ in range(300)])
    det = fit_supervised(X, inj, V2Config(), kind=kind)
    assert det.flags(inj).mean() > 0.8
    # At most the calibrated budget (ties at the threshold can flag fewer).
    assert det.flags(X).mean() <= 0.015


def test_supervised_unknown_kind_raises():
    with pytest.raises(ValueError):
        fit_supervised(_clean_matrix(100), _clean_matrix(10), V2Config(),
                       kind="svm")


# ----------------------------------------------------------------- injection
def test_injected_rows_all_kinds_and_paired_sites():
    tracks = {1: _track(300), 2: _track(300)}
    sites = [(1, 20), (2, 30), (1, 150)]
    rows = injected_segment_rows(tracks, sites, n_per_cell=3)
    assert len(rows) == 16 * 3
    assert {r["site_id"] for r in rows} == {0, 1, 2}
    for r in rows:
        assert r["X"].shape == (len(r["segments"]), 23)
        assert np.isfinite(r["X"]).all()


def test_injected_position_jump_matches_rule_and_advanced():
    from advanced import inject_fault, touched_segments
    tracks = {1: _track(60)}
    rows = injected_segment_rows(tracks, [(1, 20)], n_per_cell=1)
    jump = [r for r in rows if r["kind"] == "position_jump"
            and r["severity"] == "22km"][0]
    assert any(rule_flags(s) for s in jump["segments"])
    # Same touched segments as the advanced (deepcopy) implementation.
    mod, touched = inject_fault(tracks[1], 20, "position_jump", 0.20)
    ref = touched_segments(1, mod, touched)
    assert [s.t0 for s in jump["segments"]] == [s.t0 for s in ref]
    assert [s.implied_kn for s in jump["segments"]] == \
        pytest.approx([s.implied_kn for s in ref])


def test_injected_dropout_gap_segment_dt():
    tracks = {1: _track(200)}
    rows = injected_segment_rows(tracks, [(1, 20)], n_per_cell=1)
    gap = [r for r in rows if r["kind"] == "dropout_gap"
           and r["severity"] == "120min"][0]
    assert max(s.dt_s for s in gap["segments"]) > 7200


def test_injected_rows_do_not_mutate_tracks():
    tracks = {1: _track(60)}
    before = [dict(p) for p in tracks[1]]
    injected_segment_rows(tracks, [(1, 20)], n_per_cell=1)
    assert tracks[1] == before


# --------------------------------------------------------------------- stats
def test_mcnemar_exact_known_values():
    a = [True] * 90 + [False] * 10
    b = [True] * 50 + [False] * 50
    # discordant: a_only=40 (positions 50-89), b_only=0
    out = mcnemar_exact(a, b)
    assert out["a_only"] == 40 and out["b_only"] == 0
    assert out["recall_diff_a_minus_b"] == pytest.approx(0.4)
    assert out["p_value"] < 1e-9


def test_mcnemar_identical_is_p1():
    out = mcnemar_exact([True, False] * 10, [True, False] * 10)
    assert out["p_value"] == 1.0 and out["a_only"] == out["b_only"] == 0


def test_mcnemar_rejects_mismatched():
    with pytest.raises(ValueError):
        mcnemar_exact([True], [True, False])


def test_holm_adjust_monotone_and_bounded():
    adj = holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03)
    assert adj["c"] == pytest.approx(0.06)
    assert adj["b"] == pytest.approx(0.06)
    assert all(0 <= v <= 1 for v in adj.values())
    with pytest.raises(ValueError):
        holm_adjust({"x": 1.5})


def test_wilson_ci_contains_point_and_shrinks():
    lo, hi = wilson_ci(50, 100)
    assert lo < 0.5 < hi
    lo2, hi2 = wilson_ci(5000, 10000)
    assert (hi2 - lo2) < (hi - lo)
    assert wilson_ci(0, 10)[0] == 0.0
    with pytest.raises(ValueError):
        wilson_ci(11, 10)


def test_stratified_group_folds_partition_and_balance():
    types = {i: ["Cargo", "Fishing", "Pleasure"][i % 3]
             for i in range(194)}
    folds = stratified_group_folds(types, n_folds=5, seed=42)
    assert sorted(m for f in folds for m in f) == list(range(194))
    assert max(len(f) for f in folds) - min(len(f) for f in folds) <= 2
    # deterministic
    assert folds == stratified_group_folds(types, n_folds=5, seed=42)
    # each fold sees every ship type
    for f in folds:
        assert {types[m] for m in f} == {"Cargo", "Fishing", "Pleasure"}
    with pytest.raises(ValueError):
        stratified_group_folds(types, n_folds=1)


def test_segments_for_track_feeds_extended_features():
    segs = segments_for_track(1, _track(30))
    X = extended_features(segs)
    assert X.shape == (29, 23)
    assert math.isfinite(float(X.sum()))


def test_rank_ensemble_calibration_and_separation():
    from trajectory_features import fit_rank_ensemble
    X = _clean_matrix()
    rng = np.random.default_rng(2)
    inj = extended_features(
        [_seg(sog1=float(25 + rng.normal(0, 1)), implied=10.0,
              mismatch=15.0) for _ in range(300)])
    cfg = V2Config(autoencoder_max_iter=40)
    members = [fit_supervised(X, inj, cfg, kind="hgb"),
               fit_autoencoder(X, cfg)]
    ens = fit_rank_ensemble(members, X, cfg)
    assert ens.flags(X).mean() == pytest.approx(0.01, abs=0.005)
    assert ens.flags(inj).mean() > 0.8
    assert ((ens.scores(X) >= 0) & (ens.scores(X) <= 1)).all()
    with pytest.raises(ValueError):
        fit_rank_ensemble(members[:1], X, cfg)
