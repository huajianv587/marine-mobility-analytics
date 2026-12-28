import math
from collections import Counter

import pytest

from marine_mobility import (
    EXPECTED,
    EXPECTED_HELDOUT,
    PORT_HIGH,
    PORT_LOW,
    PROTECTED,
    DetectorConfig,
    Ping,
    VesselTrack,
    Zone,
    angle_diff_deg,
    bearing_deg,
    biosecurity_risk,
    destination,
    detect_all,
    detect_gap_anomalies,
    detect_heading_anomalies,
    detect_incursions,
    detect_kinematic_anomalies,
    detect_loitering,
    detect_speed_anomalies,
    distance_to_polygon_km,
    evaluate,
    generate_heldout_scene,
    generate_scene,
    haversine_km,
    point_in_polygon,
    segment_intersects_polygon,
    sort_pings,
    zone_crossing_fraction,
)


def track(pings, scenario="test", last_port=None, hull=30.0):
    return VesselTrack(
        "512000001",
        scenario,
        pings=pings,
        last_port=last_port,
        days_since_hull_clean=hull,
    )


def ping(t, lat, lon, sog=8.0, cog=90.0):
    return Ping("512000001", t, lat, lon, sog, cog)


# --- geo primitives -------------------------------------------------------
def test_haversine_known_distance():
    assert abs(haversine_km((-36.0, 174.0), (-35.0, 174.0)) - 111.19) < 0.1


def test_haversine_zero_symmetric_and_antipodal():
    a, b = (-36.85, 174.95), (-36.70, 174.75)
    assert haversine_km(a, a) == 0.0
    assert math.isclose(haversine_km(a, b), haversine_km(b, a))
    # Should never raise domain error on near-antipodal points.
    assert haversine_km((0.0, 0.0), (0.0, 180.0)) > 20000.0


def test_bearing_cardinal_and_identical():
    assert bearing_deg((-36.0, 174.0), (-36.0, 174.0)) == 0.0
    assert abs(bearing_deg((-36.0, 174.0), (-35.0, 174.0))) < 0.1
    assert abs(bearing_deg((-36.0, 174.0), (-36.0, 175.0)) - 90) < 0.5
    assert abs(bearing_deg((-36.0, 174.0), (-37.0, 174.0)) - 180) < 0.1


def test_angle_diff_wraps():
    assert angle_diff_deg(350, 10) == 20
    assert angle_diff_deg(0, 180) == 180
    assert angle_diff_deg(90, 90) == 0


def test_destination_roundtrip_and_lon_wrap():
    lat, lon = destination(-36.85, 174.95, 90.0, 10.0)
    assert abs(haversine_km((-36.85, 174.95), (lat, lon)) - 10.0) < 0.01
    assert lon > 174.95
    _, wrapped = destination(0.0, 179.9, 90.0, 50.0)
    assert -180.0 <= wrapped < 180.0


def test_point_in_polygon_boundary_closed_and_holes():
    assert point_in_polygon(-36.85, 174.95, PROTECTED.polygon)
    assert not point_in_polygon(-36.75, 174.95, PROTECTED.polygon)
    assert not point_in_polygon(-36.85, 174.80, PROTECTED.polygon)
    # Deterministic boundary handling
    assert point_in_polygon(-36.80, 174.95, PROTECTED.polygon, include_boundary=True)
    assert not point_in_polygon(-36.80, 174.95, PROTECTED.polygon, include_boundary=False)
    # Closed ring (first == last) works identically
    closed = [*PROTECTED.polygon, PROTECTED.polygon[0]]
    assert point_in_polygon(-36.85, 174.95, closed)
    # Hole exclusion
    hole = [(-36.83, 174.93), (-36.83, 174.97), (-36.87, 174.97), (-36.87, 174.93)]
    assert not point_in_polygon(-36.85, 174.95, PROTECTED.polygon, holes=[hole])
    assert point_in_polygon(-36.81, 174.95, PROTECTED.polygon, holes=[hole])
    # Validation
    with pytest.raises(ValueError):
        point_in_polygon(0.0, 0.0, [(0.0, 0.0), (1.0, 1.0)])


def test_distance_to_polygon():
    assert distance_to_polygon_km(-36.85, 174.95, PROTECTED.polygon) == 0.0
    # 0.01 deg north of -36.80 is ~1.11 km
    d = distance_to_polygon_km(-36.79, 174.95, PROTECTED.polygon)
    assert 1.05 < d < 1.18


def test_segment_intersects_and_crossing_fraction():
    # Straight across the reserve from west to east
    a, b = (-36.85, 174.85), (-36.85, 175.05)
    assert segment_intersects_polygon(a, b, PROTECTED.polygon)
    frac = zone_crossing_fraction(a, b, PROTECTED.polygon)
    assert frac is not None and 0.2 < frac < 0.3
    # Clips NW corner while both endpoints are outside
    assert segment_intersects_polygon((-36.82, 174.88), (-36.78, 174.94), PROTECTED.polygon)
    # Entirely north of reserve
    assert not segment_intersects_polygon((-36.75, 174.80), (-36.75, 175.10), PROTECTED.polygon)


def test_segment_exiting_hole_detects_crossing():
    hole = [(-36.83, 174.93), (-36.83, 174.97), (-36.87, 174.97), (-36.87, 174.93)]
    # Start inside hole, end inside hole -> no intersection
    assert not segment_intersects_polygon((-36.85, 174.94), (-36.85, 174.96), PROTECTED.polygon, holes=[hole])
    # Start inside hole, end outside zone -> must cross solid band
    assert segment_intersects_polygon((-36.85, 174.95), (-36.85, 175.05), PROTECTED.polygon, holes=[hole])


def test_sort_pings_non_mutating():
    ps = [ping(20, -36.85, 174.95), ping(0, -36.85, 174.90), ping(10, -36.85, 174.93)]
    sp = sort_pings(ps)
    assert [p.t_min for p in sp] == [0, 10, 20]
    assert [p.t_min for p in ps] == [20, 0, 10]


# --- detectors ------------------------------------------------------------
def test_incursion_single_event_per_stay_and_out_of_order():
    t = track([
        ping(20, -36.85, 174.97),
        ping(0, -36.85, 174.85),
        ping(30, -36.85, 175.05),
        ping(10, -36.85, 174.93),
    ])
    events = detect_incursions(t)
    assert len(events) == 1
    assert events[0].t_min == 10
    assert events[0].metadata["mode"] == "ping"
    assert events[0].metadata["n_pings"] == 2


def test_incursion_segment_crossing_toggle():
    t = track([ping(0, -36.82, 174.88), ping(25, -36.78, 174.94)])
    assert detect_incursions(t, use_segment_crossing=False) == []
    evs = detect_incursions(t, use_segment_crossing=True)
    assert len(evs) == 1
    assert evs[0].metadata["mode"] == "segment_crossing"


def test_incursion_buffer_flags_near_miss():
    # ~0.25 km north of -36.80
    t = track([ping(0, -36.7978, 174.92), ping(10, -36.7978, 174.98)])
    assert detect_incursions(t, buffer_km=0.0) == []
    assert len(detect_incursions(t, buffer_km=0.5)) == 1


def test_loitering_duration_radius_and_implied_speed():
    slow = [ping(i * 10, -36.85, 174.95, sog=0.5) for i in range(6)]  # 50 min
    ev = detect_loitering(track(slow))
    assert len(ev) == 1 and ev[0].metadata["source"] == "reported_sog"

    brief = [ping(i * 10, -36.85, 174.95, sog=0.5) for i in range(3)]  # 20 min
    assert detect_loitering(track(brief)) == []

    # Slow straight-line transit covering > 4 km radius should NOT be loitering
    wide = [
        ping(i * 20, -36.85, 174.91 + i * 0.015, sog=1.2)
        for i in range(5)
    ]
    assert detect_loitering(track(wide), max_radius_km=2.0, use_implied_speed=False) == []

    # Spoofed high SOG while stationary inside reserve -> caught via implied speed
    spoofed = [ping(i * 10, -36.85, 174.95, sog=14.0) for i in range(6)]
    ev_sp = detect_loitering(track(spoofed), use_implied_speed=True)
    assert len(ev_sp) == 1 and ev_sp[0].metadata["source"] == "implied_speed"
    assert detect_loitering(track(spoofed), use_implied_speed=False) == []


def test_loitering_breaks_across_long_gap():
    pings = [
        ping(0, -36.85, 174.95, sog=0.5),
        ping(10, -36.85, 174.95, sog=0.5),
        ping(90, -36.85, 174.95, sog=0.5),  # 80 min gap > 45 min max_gap_min
        ping(100, -36.85, 174.95, sog=0.5),
    ]
    assert detect_loitering(track(pings), max_gap_min=45.0, use_implied_speed=False) == []


def test_speed_anomaly_rate_and_underway():
    t = track([
        ping(0, -36.75, 174.85, sog=9),
        ping(10, -36.75, 174.90, sog=23),
        ping(20, -36.75, 174.95, sog=9),
    ])
    assert len(detect_speed_anomalies(t)) == 2
    # Stopping should not trigger
    stopping = track([ping(0, -36.75, 174.85, sog=9), ping(10, -36.75, 174.90, sog=0.5)])
    assert detect_speed_anomalies(stopping) == []
    # Gradual change over 60 min fails rate check
    gradual = track([ping(0, -36.75, 174.85, sog=8), ping(60, -36.75, 174.95, sog=18)])
    assert detect_speed_anomalies(gradual) == []


def test_heading_anomaly_rate_and_slow_drift():
    t = track([ping(0, -36.75, 174.85, cog=90), ping(10, -36.75, 174.90, cog=180)])
    assert len(detect_heading_anomalies(t)) == 1
    slow = track([
        ping(0, -36.85, 174.95, sog=0.5, cog=90),
        ping(10, -36.85, 174.95, sog=0.5, cog=270),
    ])
    assert detect_heading_anomalies(slow) == []
    gradual = track([ping(0, -36.75, 174.85, cog=90), ping(40, -36.75, 174.95, cog=170)])
    assert detect_heading_anomalies(gradual) == []


def test_gap_anomaly_and_protected_crossing():
    t = track([ping(0, -36.85, 174.85), ping(60, -36.85, 175.05)])
    evs = detect_gap_anomalies(t, min_gap_min=45.0)
    assert len(evs) == 1 and evs[0].metadata["crosses_protected"] is True

    open_water = track([ping(0, -36.70, 174.85), ping(60, -36.70, 175.05)])
    assert len(detect_gap_anomalies(open_water)) == 1
    assert detect_gap_anomalies(open_water, require_protected_crossing=True) == []


def test_kinematic_anomaly_teleport_and_sog_mismatch():
    # ~22 km jump in 10 min -> ~71 kn implied speed
    lat2, lon2 = destination(-36.60, 174.85, 0.0, 22.0)
    t = track([ping(0, -36.60, 174.85, sog=9.0), ping(10, lat2, lon2, sog=9.0)])
    evs = detect_kinematic_anomalies(t)
    assert len(evs) == 1 and evs[0].metadata["reason"] == "impossible_speed"

    # Stationary with spoofed 15 kn SOG
    sp = track([ping(0, -36.85, 174.95, sog=15.0), ping(10, -36.85, 174.95, sog=15.0)])
    evs_sp = detect_kinematic_anomalies(sp)
    assert len(evs_sp) == 1 and evs_sp[0].metadata["reason"] == "sog_mismatch"


def test_detect_all_respects_custom_zones_and_config():
    custom = Zone(
        "Custom Reserve", "protected",
        [(-36.0, 174.0), (-36.0, 174.1), (-36.1, 174.1), (-36.1, 174.0)],
    )
    t = track([ping(0, -36.05, 174.05, sog=8.0)])
    assert detect_all(t, zones=[custom])[0].kind == "incursion"
    assert detect_all(t, zones=[PROTECTED]) == []


# --- risk scoring ---------------------------------------------------------
def test_risk_breakdown_sums_bounds_and_custom_zones():
    t = track(
        [ping(0, -36.85, 174.95)],
        last_port=PORT_HIGH.name,
        hull=730,
    )
    score, breakdown = biosecurity_risk(t)
    assert 0 <= score <= 100
    assert abs(score - min(sum(breakdown.values()), 100)) < 0.01
    assert breakdown["previous_port"] == 31.5
    assert breakdown["hull_age"] == 22.0
    assert breakdown["incursion"] == 18.0
    assert "kinematic_anomaly" not in breakdown

    # Custom zone with incursion must score incursion points
    custom = Zone(
        "Custom Protected", "protected",
        [(-36.0, 174.0), (-36.0, 174.1), (-36.1, 174.1), (-36.1, 174.0)],
    )
    tc = track([ping(0, -36.05, 174.05)], last_port=PORT_LOW.name, hull=-10)
    _, bc = biosecurity_risk(tc, zones=[custom])
    assert bc["incursion"] == 18.0
    assert bc["hull_age"] == 0.0


def test_risk_high_port_exceeds_low_port():
    hi = track([ping(0, -36.75, 174.85)], last_port=PORT_HIGH.name, hull=600)
    lo = track([ping(0, -36.75, 174.85)], last_port=PORT_LOW.name, hull=10)
    assert biosecurity_risk(hi)[0] > biosecurity_risk(lo)[0]


def test_risk_unknown_port_scores_zero_for_that_rule():
    t = track([ping(0, -36.75, 174.85)], last_port="Nowhere")
    assert biosecurity_risk(t)[1]["previous_port"] == 0.0


def test_risk_weights_max_sum_is_100():
    # Construct track hitting every rule at max
    max_port = Zone(
        "Max Port", "port",
        [(-36.70, 174.70), (-36.70, 174.78), (-36.77, 174.78), (-36.77, 174.70)],
        risk=1.0,
    )
    t = track(
        [
            ping(0, -36.73, 174.73, sog=8.0, cog=90.0),
            ping(10, -36.85, 174.95, sog=22.0, cog=180.0),
            ping(20, -36.85, 174.95, sog=0.5, cog=180.0),
            ping(30, -36.85, 174.95, sog=0.5, cog=180.0),
            ping(40, -36.85, 174.95, sog=0.5, cog=180.0),
            ping(50, -36.85, 174.95, sog=0.5, cog=180.0),
            ping(60, -36.85, 174.95, sog=0.5, cog=180.0),
            ping(120, -36.85, 174.95, sog=0.5, cog=180.0),
        ],
        last_port=max_port.name,
        hull=1000.0,
    )
    score, breakdown = biosecurity_risk(t, zones=[PROTECTED, max_port])
    assert score == 100.0
    assert math.isclose(sum(breakdown.values()), 100.0)


# --- synthetic scenes + evaluation ----------------------------------------
def test_scene_deterministic_and_balanced():
    a, b = generate_scene(seed=42), generate_scene(seed=42)
    assert [(t.mmsi, t.scenario, len(t.pings)) for t in a] == [
        (t.mmsi, t.scenario, len(t.pings)) for t in b
    ]
    assert a[0].pings[0].lat == b[0].pings[0].lat

    counts = Counter(t.scenario for t in generate_scene(seed=1, n_per_scenario=5))
    assert len(counts) == 8 and set(counts.values()) == {5}

    ho = generate_heldout_scene(seed=2026, n_per_case=4)
    ho_counts = Counter(t.scenario for t in ho)
    assert len(ho_counts) == 12 and set(ho_counts.values()) == {4}


def test_evaluation_clean_and_heldout():
    rep = evaluate(generate_scene(seed=42, n_per_scenario=12), expected=EXPECTED)
    assert rep["n_vessels"] == 96
    for kind in EXPECTED:
        assert rep[kind]["recall"] == 1.0
        assert rep[kind]["fp"] == 0
        assert rep[kind]["f1"] == 1.0
    assert rep["risk_auc_high_vs_low_port"] == 1.0
    assert rep["risk_auc_risky_vs_benign"] == 1.0

    ho_rep = evaluate(
        generate_heldout_scene(seed=2026, n_per_case=10), expected=EXPECTED_HELDOUT
    )
    assert ho_rep["n_vessels"] == 120
    # Segment-crossing outperforms ping-only on held-out incursion
    ping_only = evaluate(
        generate_heldout_scene(seed=2026, n_per_case=10),
        expected={"incursion": EXPECTED_HELDOUT["incursion"]},
        config=DetectorConfig(use_segment_crossing=False),
    )["incursion"]
    assert ho_rep["incursion"]["recall"] > ping_only["recall"]
    assert ho_rep["risk_auc_risky_vs_benign"] > 0.9
