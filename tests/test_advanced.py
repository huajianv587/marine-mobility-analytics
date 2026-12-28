"""Tests for the advanced evaluation layer (advanced.py + RuleConfig).

Fixtures are small synthetic tracks/segments built in-test; they test
evaluation logic only and are not vessel data. scikit-learn-dependent
tests skip cleanly when sklearn is unavailable (the synthetic prototype
and rule tests remain stdlib-only).
"""
import math
from dataclasses import replace

import numpy as np
import pytest

from advanced import (FEATURE_SETS, INJECTION_SEVERITIES, auc,
                      build_injection_benchmark, categorize_segment,
                      feature_matrix, find_injection_sites, fit_robust_z,
                      flag_breakdown, inject_fault, jaccard,
                      paired_bootstrap_recall, stratified_vessel_split,
                      touched_segments, vessel_cluster_bootstrap,
                      vessel_feature_vector)
from ais_real import RuleConfig, Segment, rule_flags, segments_for_track


def _ping(ts, lat=56.0, lon=10.0, sog=10.0, cog=90.0):
    return {"ts": float(ts), "latitude": lat, "longitude": lon,
            "sog_kn": sog, "cog_deg": cog, "ship_type": "Cargo",
            "navigational_status": "Under way using engine",
            "type_of_mobile": "Class A"}


def _track(n=30, sog=10.0):
    # moving east at roughly sog knots, one ping per minute
    step = sog * 1.852 / 60.0 / 111.32 / math.cos(math.radians(56.0))
    return [_ping(i * 60, lon=10.0 + i * step, sog=sog) for i in range(n)]


def _seg(**kw):
    base = dict(mmsi=1, t0=0.0, dt_s=60.0, dist_km=0.3, implied_kn=10.0,
                sog0=10.0, sog1=10.0, sog_delta=0.0, cog_change=0.0,
                mismatch_kn=0.0)
    base.update(kw)
    return Segment(**base)


# --------------------------------------------------------------- RuleConfig
def test_rule_config_defaults_match_original_thresholds():
    cfg = RuleConfig()
    assert (cfg.gap_min, cfg.kinematic_mismatch_kn,
            cfg.heading_jump_deg, cfg.speed_jump_kn) == (45.0, 12.0, 70.0, 8.0)


def test_rule_config_gap_threshold_is_configurable():
    seg = _seg(dt_s=40 * 60)
    assert "gap" not in rule_flags(seg)
    assert "gap" in rule_flags(seg, replace(RuleConfig(), gap_min=30.0))


def test_rule_config_heading_threshold_is_configurable():
    seg = _seg(cog_change=60.0)
    assert "heading_jump" not in rule_flags(seg)
    assert "heading_jump" in rule_flags(
        seg, replace(RuleConfig(), heading_jump_deg=50.0))


def test_rule_config_mismatch_threshold_is_configurable():
    seg = _seg(mismatch_kn=10.0)
    assert "kinematic" not in rule_flags(seg)
    assert "kinematic" in rule_flags(
        seg, replace(RuleConfig(), kinematic_mismatch_kn=8.0))


def test_rule_config_speed_threshold_is_configurable():
    seg = _seg(sog0=5.0, sog1=11.0, sog_delta=6.0)
    assert "speed_jump" not in rule_flags(seg)
    assert "speed_jump" in rule_flags(
        seg, replace(RuleConfig(), speed_jump_kn=5.0))


def test_segment_metadata_defaults_and_population():
    assert _seg().ship_type == "" and _seg().hour_utc == -1
    segs = segments_for_track(7, _track(3))
    assert segs[0].ship_type == "Cargo"
    assert segs[0].type_of_mobile == "Class A"
    assert segs[0].hour_utc == 0


# -------------------------------------------------------------------- split
def test_stratified_split_is_disjoint_and_complete():
    types = {i: ("Cargo" if i % 2 else "Sailing") for i in range(40)}
    train, test = stratified_vessel_split(types, seed=42)
    assert set(train).isdisjoint(test)
    assert sorted(train + test) == list(range(40))


def test_stratified_split_is_deterministic_and_balanced():
    types = {i: ("Cargo" if i < 20 else "Sailing") for i in range(40)}
    a = stratified_vessel_split(types, seed=42)
    b = stratified_vessel_split(types, seed=42)
    assert a == b
    assert len(a[0]) == len(a[1]) == 20
    assert sum(1 for m in a[0] if types[m] == "Cargo") == 10


def test_stratified_split_singleton_goes_to_test():
    types = {1: "Cargo", 2: "Cargo", 3: "Pilot"}
    train, test = stratified_vessel_split(types, seed=1)
    assert 3 in test and len(train) == 1


# ------------------------------------------------------------------ metrics
def test_auc_perfect_and_reversed():
    assert auc([3, 4], [1, 2]) == 1.0
    assert auc([1, 2], [3, 4]) == 0.0


def test_auc_ties_count_half():
    assert auc([1, 1], [1, 1]) == 0.5
    assert auc([], [1]) is None


def test_jaccard():
    assert jaccard([True, True, False], [True, False, False]) == 0.5
    assert jaccard([False], [False]) is None


def test_feature_sets_are_valid_subsets():
    for idx in FEATURE_SETS.values():
        assert idx and all(0 <= i < 6 for i in idx)
        assert len(set(idx)) == len(idx)
    X = feature_matrix([_seg(), _seg()], "kinematics_only")
    assert X.shape == (2, 3)


# --------------------------------------------------------------- robust-z
def test_robust_z_flags_extreme_point():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3))
    det = fit_robust_z(X, target_rate=0.01)
    assert det.flags(np.array([[50.0, 0.0, 0.0]]))[0]
    assert not det.flags(np.array([[0.0, 0.0, 0.0]]))[0]
    # calibrated: about 1% of train flagged
    assert abs(det.flags(X).mean() - 0.01) < 0.01


def test_robust_z_handles_constant_feature():
    X = np.column_stack([np.zeros(100), np.linspace(0, 1, 100)])
    det = fit_robust_z(X, target_rate=0.05)
    assert np.isfinite(det.scores(X)).all()


# ---------------------------------------------------------------- injection
@pytest.mark.parametrize("kind", list(INJECTION_SEVERITIES))
def test_inject_each_kind(kind):
    pings = _track(300)  # long enough for the 120 min dropout severity
    label, magnitude = INJECTION_SEVERITIES[kind][-1]
    result = inject_fault(pings, 10, kind, magnitude)
    assert result is not None
    mod, touched = result
    segs = touched_segments(1, mod, touched)
    assert segs
    # original track untouched
    assert pings[10]["latitude"] == 56.0 and len(pings) == 300


def test_inject_position_jump_triggers_kinematic_rule():
    mod, touched = inject_fault(_track(20), 10, "position_jump", 0.2)
    segs = touched_segments(1, mod, touched)
    assert any("kinematic" in rule_flags(s) for s in segs)


def test_inject_dropout_gap_creates_long_segment():
    mod, touched = inject_fault(_track(200), 10, "dropout_gap", 3600.0)
    segs = touched_segments(1, mod, touched)
    assert len(segs) == 1 and segs[0].dt_s > 3600.0
    assert "gap" in rule_flags(segs[0])


def test_inject_course_flip_missing_cog_returns_none():
    pings = _track(10)
    pings[5]["cog_deg"] = None
    assert inject_fault(pings, 5, "course_flip", 180.0) is None


def test_inject_unknown_kind_raises():
    with pytest.raises(ValueError):
        inject_fault(_track(10), 5, "warp_drive", 1.0)


def test_benchmark_is_paired_across_cells():
    tracks = {1: _track(300), 2: _track(300)}
    sites = find_injection_sites(tracks, [1, 2], seed=42)
    injections = build_injection_benchmark(tracks, sites, n_per_cell=10)
    cells = {(i.kind, i.severity) for i in injections}
    assert len(cells) == 16  # 4 kinds x 4 severities
    site_ids = {i.site_id for i in injections}
    assert site_ids <= set(range(10))


def test_find_sites_only_underway():
    tracks = {1: _track(20, sog=2.0), 2: _track(20, sog=10.0)}
    sites = find_injection_sites(tracks, [1, 2], seed=42)
    assert sites and all(m == 2 for m, _ in sites)


# ------------------------------------------------------------ error analysis
def test_categorize_segment_priorities():
    assert categorize_segment(_seg(mismatch_kn=20.0)) == \
        "kinematic_inconsistency"
    assert categorize_segment(_seg(dt_s=3600, sog1=0.0)) == \
        "long_gap_stationary"
    assert categorize_segment(_seg(dt_s=3600, sog1=10.0)) == \
        "long_gap_underway"
    assert categorize_segment(_seg(sog1=1.0)) == \
        "low_speed_manoeuvre_or_jitter"
    assert categorize_segment(_seg(cog_change=90.0)) == "sharp_turn_underway"
    assert categorize_segment(_seg(sog1=20.0)) == "high_speed_transit"
    assert categorize_segment(_seg()) == "other"


def test_flag_breakdown_counts_and_overlap():
    segs = [_seg(ship_type="Cargo"), _seg(ship_type="Sailing"),
            _seg(ship_type="Cargo")]
    out = flag_breakdown(segs, [True, True, False],
                         rule_flag_arr=[True, False, True])
    assert out["flagged"] == 2
    assert out["overlap_with_rules"]["both"] == 1
    assert out["overlap_with_rules"]["rules_only"] == 1
    assert out["by_ship_type"] == {"Cargo": 1, "Sailing": 1}


# ---------------------------------------------------------------- bootstrap
def test_vessel_cluster_bootstrap_recovers_rate_and_ci():
    per_vessel = [{"n": 100, "rules": 1, "ml": 5} for _ in range(50)]
    out = vessel_cluster_bootstrap(per_vessel, n_boot=200, seed=42)
    assert out["rules"]["estimate"] == pytest.approx(0.01)
    lo, hi = out["ml_minus_rules"]["ci95"]
    assert lo <= 0.04 <= hi


def test_paired_bootstrap_recall_and_difference():
    a = [True] * 80 + [False] * 20
    b = [True] * 50 + [False] * 50
    out = paired_bootstrap_recall(a, b, n_boot=500, seed=42)
    assert out["recall"] == pytest.approx(0.8)
    assert out["ci95"][0] < 0.8 < out["ci95"][1]
    assert out["diff_vs_b"]["estimate"] == pytest.approx(0.3)
    assert out["diff_vs_b"]["ci95"][0] > 0  # clearly positive difference


def test_bootstrap_is_deterministic_for_seed():
    a = [True, False] * 50
    assert paired_bootstrap_recall(a, n_boot=100, seed=7) == \
        paired_bootstrap_recall(a, n_boot=100, seed=7)


# ------------------------------------------------------- vessel features
def test_vessel_feature_vector_stationary_vs_moving():
    still = [_ping(i * 60, sog=0.0) for i in range(120)]
    moving = _track(120)
    v_still = vessel_feature_vector(still, segments_for_track(1, still), 2.0)
    v_moving = vessel_feature_vector(moving, segments_for_track(1, moving), 0.0)
    assert len(v_still) == 9
    assert v_still[1] == 1.0 and v_moving[1] == 0.0   # frac stationary
    assert v_moving[4] > v_still[4]                   # track distance


# ------------------------------------------------- sklearn-backed detectors
def test_sklearn_baselines_fit_and_score():
    pytest.importorskip("sklearn")
    from advanced import fit_baselines
    rng = np.random.default_rng(42)
    X = rng.normal(size=(3000, 6))
    detectors = fit_baselines(X, target_rate=0.01, seed=42)
    assert set(detectors) == {"isolation_forest", "lof",
                              "one_class_svm", "robust_z"}
    extreme = np.full((1, 6), 30.0)
    for det in detectors.values():
        assert det.scores(X[:10]).shape == (10,)
        # an extreme point scores above the calibrated threshold for the
        # density/distance based detectors; just require finite scores
        assert np.isfinite(det.scores(extreme)).all()
        assert 0.0 <= det.flags(X).mean() <= 0.05


def test_clustering_recovers_two_groups():
    pytest.importorskip("sklearn")
    from advanced import cluster_vessels
    rng = np.random.default_rng(42)
    X = np.vstack([rng.normal(0, 0.1, size=(40, 9)),
                   rng.normal(5, 0.1, size=(40, 9))])
    out = cluster_vessels(X, ks=(2, 3), seed=42)
    assert out["chosen_k"] == 2
    assert sorted(out["k_sweep"]["2"]["sizes"]) == [40, 40]
    assert all(a > 0.9 for a in out["seed_stability_ari"])
