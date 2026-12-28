"""Tests for the v1.2.0 sequence/trajectory model layer."""
from __future__ import annotations

import math

import numpy as np
import pytest

from ais_real import Segment
from sequence_models import (
    FEATURE_GROUPS,
    N_MARKOV_STATES,
    MarkovTransitionDetector,
    SeqConfig,
    constant_velocity_scores,
    fit_next_step_residual,
    fit_sequence_supervised,
    injected_sequence_rows,
    markov_state,
    sequence_feature_names,
    sequence_features,
    sequence_matrix_by_vessel,
)


def make_segments(n: int = 30, mmsi: int = 111, sog: float = 10.0,
                  cog_change: float = 2.0, dt_s: float = 60.0,
                  ) -> list[Segment]:
    segs = []
    for i in range(n):
        segs.append(Segment(
            mmsi=mmsi, t0=1_700_000_000.0 + i * dt_s, dt_s=dt_s,
            dist_km=sog * 1.852 * dt_s / 3600.0, implied_kn=sog,
            sog0=sog, sog1=sog, sog_delta=0.0, cog_change=cog_change,
            mismatch_kn=0.0, ship_type="Cargo"))
    return segs


def make_pings(n: int = 30, sog: float = 10.0) -> list[dict]:
    # Steaming due north at constant speed: ~0.3087 km per 60 s ping.
    step_deg = (sog * 1.852 / 60.0) / 111.195
    return [{
        "ts": 1_700_000_000.0 + i * 60.0,
        "latitude": 55.0 + i * step_deg,
        "longitude": 10.0,
        "sog_kn": sog, "cog_deg": 0.0, "ship_type": "Cargo",
    } for i in range(n)]


def test_seq_config_validation():
    SeqConfig()
    with pytest.raises(ValueError):
        SeqConfig(target_rate=0.9)
    with pytest.raises(ValueError):
        SeqConfig(window=-1)
    with pytest.raises(ValueError):
        SeqConfig(groups=("nope",))
    with pytest.raises(ValueError):
        SeqConfig(groups=())
    with pytest.raises(ValueError):
        SeqConfig(residual_kind="lstm")
    with pytest.raises(ValueError):
        SeqConfig(markov_alpha=0.0)


def test_sequence_features_shape_and_names():
    segs = make_segments(20)
    for window, groups in [(8, FEATURE_GROUPS), (0, ("current",)),
                           (3, ("lags",)), (5, ("current", "summary")),
                           (1, ("summary",))]:
        X = sequence_features(segs, window=window, groups=groups)
        names = sequence_feature_names(window, groups)
        assert X.shape == (20, len(names))
        assert np.isfinite(X).all()
    assert sequence_features([], window=8).shape[0] == 0
    with pytest.raises(ValueError):
        sequence_features(segs, groups=("bogus",))


def test_sequence_features_causal():
    """Changing a later segment must not change earlier rows."""
    segs = make_segments(20)
    X1 = sequence_features(segs, window=8)
    segs2 = make_segments(20)
    segs2[15] = Segment(mmsi=111, t0=segs2[15].t0, dt_s=3600.0,
                        dist_km=50.0, implied_kn=27.0, sog0=10.0,
                        sog1=25.0, sog_delta=15.0, cog_change=180.0,
                        mismatch_kn=9.5, ship_type="Cargo")
    X2 = sequence_features(segs2, window=8)
    np.testing.assert_allclose(X1[:15], X2[:15])
    assert not np.allclose(X1[15], X2[15])
    # The fault also appears in the next row's lag block.
    assert not np.allclose(X1[16], X2[16])


def test_sequence_lags_are_previous_rows():
    segs = make_segments(10)
    segs[4] = Segment(mmsi=111, t0=segs[4].t0, dt_s=60.0, dist_km=1.0,
                      implied_kn=32.4, sog0=10.0, sog1=10.0,
                      sog_delta=0.0, cog_change=2.0, mismatch_kn=22.4)
    X = sequence_features(segs, window=3, groups=("lags",))
    names = sequence_feature_names(3, ("lags",))
    lag1_implied = X[:, names.index("lag1_implied_kn")]
    assert lag1_implied[5] == pytest.approx(32.4)
    assert lag1_implied[4] == pytest.approx(10.0)
    assert lag1_implied[0] == 0.0  # zero-filled start of track


def test_sequence_summary_diff_detects_jump():
    segs = make_segments(12, sog=10.0)
    segs[10] = Segment(mmsi=111, t0=segs[10].t0, dt_s=60.0, dist_km=0.3,
                       implied_kn=10.0, sog0=10.0, sog1=25.0,
                       sog_delta=15.0, cog_change=2.0, mismatch_kn=7.5)
    X = sequence_features(segs, window=8, groups=("summary",))
    names = sequence_feature_names(8, ("summary",))
    diff = X[:, names.index("ctx_diff_sog_kn")]
    assert diff[10] == pytest.approx(15.0)
    assert abs(diff[5]) < 1e-9


def test_sequence_matrix_by_vessel():
    by_vessel = {111: make_segments(10, 111), 222: make_segments(7, 222)}
    X, flat = sequence_matrix_by_vessel(by_vessel, [111, 222, 333],
                                        window=4)
    assert X.shape[0] == 17 == len(flat)
    X0, flat0 = sequence_matrix_by_vessel(by_vessel, [333], window=4)
    assert X0.shape[0] == 0 and flat0 == []


def _clean_and_injected(n_clean: int = 400, n_inj: int = 60, dim_seed=0):
    rng = np.random.default_rng(dim_seed)
    segs = make_segments(50)
    base = sequence_features(segs, window=8)
    X_clean = np.vstack([base + rng.normal(0, 0.01, base.shape)
                         for _ in range(n_clean // 50 + 1)])[:n_clean]
    X_inj = X_clean[:n_inj].copy()
    X_inj[:, 1] += 60.0   # implied_kn current
    X_inj[:, 5] += 50.0   # mismatch current
    return X_clean, X_inj


def test_fit_sequence_hgb_calibrated():
    X_clean, X_inj = _clean_and_injected()
    det = fit_sequence_supervised(X_clean, X_inj, SeqConfig(), kind="hgb")
    assert det.name == "sequence_hgb"
    # Matched budget: about 1% of clean train flagged (ties allowed).
    assert det.flags(X_clean).mean() <= 0.03
    assert det.flags(X_inj).mean() > 0.9
    with pytest.raises(ValueError):
        fit_sequence_supervised(X_clean, X_inj, SeqConfig(), kind="svm")


def test_fit_sequence_mlp_smoke():
    X_clean, X_inj = _clean_and_injected(n_clean=300, n_inj=40)
    cfg = SeqConfig(mlp_max_clean_train=200, mlp_hidden=(16,),
                    mlp_max_iter=5)
    det = fit_sequence_supervised(X_clean, X_inj, cfg, kind="mlp")
    scores = det.scores(X_clean)
    assert scores.shape == (300,)
    assert np.isfinite(scores).all()


def test_next_step_residual_flags_injected():
    vessels = {}
    for v in range(12):
        sog = 6.0 + v
        segs = []
        for i in range(60):
            s = sog + math.sin(i / 5.0)
            segs.append(Segment(
                mmsi=v, t0=float(i * 60), dt_s=60.0,
                dist_km=s * 1.852 / 60.0, implied_kn=s, sog0=s, sog1=s,
                sog_delta=0.2, cog_change=3.0, mismatch_kn=0.0))
        vessels[v] = segs
    X, _ = sequence_matrix_by_vessel(vessels, list(vessels), window=8)
    det = fit_next_step_residual(X, SeqConfig(residual_kind="ridge"))
    assert det.flags(X).mean() <= 0.03
    X_bad = X[:50].copy()
    X_bad[:, 1] += 80.0  # implied speed teleport
    X_bad[:, 5] += 70.0
    assert det.flags(X_bad).mean() > 0.9
    assert np.isfinite(det.scores(X)).all()
    with pytest.raises(ValueError):
        fit_next_step_residual(X, SeqConfig(groups=("lags",)))
    with pytest.raises(ValueError):
        fit_next_step_residual(X, SeqConfig(window=0,
                                            groups=("current",)))


def test_markov_state_bounds_and_detector():
    for sog in (0.0, 1.0, 5.0, 10.0, 20.0):
        for cog in (0.0, 20.0, 50.0, 120.0):
            for dt in (60.0, 300.0, 1200.0, 4000.0):
                seg = Segment(mmsi=1, t0=0.0, dt_s=dt, dist_km=1.0,
                              implied_kn=sog, sog0=sog, sog1=sog,
                              sog_delta=0.0, cog_change=cog,
                              mismatch_kn=0.0)
                assert 0 <= markov_state(seg) < N_MARKOV_STATES
    by_vessel = {v: make_segments(80, mmsi=v) for v in range(6)}
    det = MarkovTransitionDetector(alpha=0.5, target_rate=0.01).fit(
        by_vessel, list(by_vessel))
    normal = det.scores_segments(make_segments(10))
    weird = make_segments(10)
    weird[5] = Segment(mmsi=1, t0=weird[5].t0, dt_s=7200.0, dist_km=1.0,
                       implied_kn=0.3, sog0=10.0, sog1=0.0,
                       sog_delta=-10.0, cog_change=175.0,
                       mismatch_kn=5.0)
    weird_scores = det.scores_segments(weird)
    assert weird_scores[5] > normal[5]
    assert det.train_n == 480
    with pytest.raises(RuntimeError):
        MarkovTransitionDetector().scores_segments(make_segments(3))


def test_constant_velocity_scores():
    pings = make_pings(20)
    scores = constant_velocity_scores(pings)
    assert len(scores) == 19
    assert scores[0] == 0.0
    assert scores.max() < 0.5  # steady steaming: near-zero error
    jumped = make_pings(20)
    jumped[10] = dict(jumped[10], latitude=jumped[10]["latitude"] + 0.2)
    scores_j = constant_velocity_scores(jumped)
    assert scores_j[9] > 50.0   # segment into the teleport
    assert scores_j[10] > 50.0  # segment out of it
    # Long gap segment is still scored (dt <= 6 h) and aligned.
    gapped = make_pings(5) + [dict(make_pings(1)[0],
                                   ts=1_700_000_000.0 + 4 * 60 + 3600,
                                   latitude=55.05)]
    assert len(constant_velocity_scores(gapped)) == 5


def test_injected_sequence_rows_paired_design():
    tracks = {111: make_pings(200), 222: make_pings(200, sog=8.0)}
    sites = [(111, 50 + i) for i in range(10)] + \
            [(222, 60 + i) for i in range(10)]
    rows = injected_sequence_rows(tracks, sites, n_per_cell=10, window=8)
    kinds = {(r["kind"], r["severity"]) for r in rows}
    assert len(kinds) == 16  # 4 kinds x 4 severities
    for row in rows:
        assert row["X"].shape[0] == len(row["segments"]) >= 1
        assert row["X"].shape[1] == len(
            sequence_feature_names(8, FEATURE_GROUPS))
        assert len(row["touched_idx"]) == len(row["segments"])
        # Touched segments are inside the window segment list.
        for j, seg in zip(row["touched_idx"], row["segments"],
                          strict=True):
            assert row["window_segments"][j].t0 == seg.t0
    # Position jump must show up as extreme implied speed (the
    # feature column is capped at 100 kn; the segment value is not).
    jumps = [r for r in rows if r["kind"] == "position_jump"
             and r["severity"] == "22km"]
    assert jumps
    assert max(float(r["X"][:, 1].max()) for r in jumps) == 100.0
    assert max(seg.implied_kn for r in jumps
               for seg in r["segments"]) > 100.0


def test_next_step_residual_no_current_leakage():
    """Scores must not depend on current-segment columns other than
    the prediction targets themselves (diff/z summary columns and the
    rest of the current block would leak the target)."""
    vessels = {v: make_segments(60, mmsi=v, sog=6.0 + v)
               for v in range(10)}
    X, _ = sequence_matrix_by_vessel(vessels, list(vessels), window=8)
    det = fit_next_step_residual(X, SeqConfig(residual_kind="ridge"))
    names = sequence_feature_names(8, FEATURE_GROUPS)
    X_perturbed = X.copy()
    for j, name in enumerate(names):
        if name.startswith(("ctx_diff_", "ctx_z_")) or (
                name.startswith("cur_")
                and j not in (0, 1, 2, 3, 4, 5)):
            X_perturbed[:, j] += 1000.0
    np.testing.assert_allclose(det.scores(X), det.scores(X_perturbed))
    assert "held-out" in det.note
