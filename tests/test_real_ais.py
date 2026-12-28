"""Tests for the real-AIS pipeline using small hand-made DMA-format rows.

These fixtures are synthetic test strings in DMA CSV format -- they test
parsing/features/rules only and are not claimed to be real vessel data.
"""
import csv

from ais_real import (angle_diff_deg, downsample, dwell_episodes,
                      haversine_km, parse_dma_row, rule_flags,
                      segment_features, segments_for_track)

DMA_ROW = ("15/06/2024 00:00:00,Class A,219018682,56.716557,10.126195,"
           "Under way using engine,0.0,10.0,90.0,91,Unknown,Unknown,TEST,"
           "Cargo,,,,Undefined,,Unknown,,AIS,,,,")


def test_parse_dma_row():
    row = parse_dma_row(next(csv.reader([DMA_ROW])))
    assert row["mmsi"] == 219018682
    assert row["sog_kn"] == 10.0 and row["cog_deg"] == 90.0
    assert row["timestamp"].startswith("2024-06-15T00:00:00")
    assert row["ship_type"] == "Cargo"


def test_parse_rejects_bad_rows():
    assert parse_dma_row(["too", "short"]) is None
    bad = DMA_ROW.replace("56.716557", "999")
    assert parse_dma_row(next(csv.reader([bad]))) is None
    zero = DMA_ROW.replace("56.716557,10.126195", "0,0")
    assert parse_dma_row(next(csv.reader([zero]))) is None


def _ping(ts, lat, lon, sog=10.0, cog=90.0):
    return {"ts": ts, "latitude": lat, "longitude": lon,
            "sog_kn": sog, "cog_deg": cog}


def test_haversine_and_angle():
    assert 110 < haversine_km(56.0, 10.0, 57.0, 10.0) < 112
    assert angle_diff_deg(350, 10) == 20
    assert angle_diff_deg(0, 180) == 180


def test_segments_and_kinematic_rule_on_teleport():
    pings = [_ping(0, 56.0, 10.0), _ping(60, 56.001, 10.0),
             _ping(120, 56.5, 10.0)]  # ~55 km in 60 s
    segs = segments_for_track(1, pings)
    assert len(segs) == 2
    assert "kinematic" not in rule_flags(segs[0])
    assert "kinematic" in rule_flags(segs[1])
    assert len(segment_features(segs[1])) == 6


def test_gap_and_speed_rules():
    pings = [_ping(0, 56.0, 10.0, sog=10.0),
             _ping(3600, 56.1, 10.0, sog=10.0)]
    assert "gap" in rule_flags(segments_for_track(1, pings)[0])
    pings = [_ping(0, 56.0, 10.0, sog=5.0), _ping(120, 56.01, 10.0, sog=20.0)]
    assert "speed_jump" in rule_flags(segments_for_track(1, pings)[0])


def test_downsample_and_dwell():
    pings = [_ping(t * 10, 56.0, 10.0, sog=0.0) for t in range(400)]
    assert len(downsample(pings, 60)) == 67
    eps = dwell_episodes(downsample(pings, 60))
    assert len(eps) == 1 and eps[0][1] - eps[0][0] >= 1800
    moving = [_ping(t * 60, 56.0, 10.0, sog=8.0) for t in range(120)]
    assert dwell_episodes(moving) == []
