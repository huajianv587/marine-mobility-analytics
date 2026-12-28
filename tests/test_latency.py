"""Tests for latency profiling helpers (structure, not absolute times)."""
import numpy as np
import pytest

from latency import (
    machine_info,
    median_of,
    model_size_bytes,
    profile_callable,
    profile_detector,
    time_fit,
)


def test_machine_info_keys():
    info = machine_info()
    assert info["python"]
    assert info["cpu_count"] >= 1
    assert "note" in info


def test_profile_callable_structure():
    X = np.random.default_rng(0).normal(size=(500, 4))
    out = profile_callable(lambda Z: Z.sum(axis=1), X,
                           batch_sizes=(1, 32), repeats=3, warmup=1)
    assert set(out) == {"batch_1", "batch_32"}
    for batch, row in ((1, out["batch_1"]), (32, out["batch_32"])):
        assert row["batch_size"] == batch
        assert row["repeats"] == 3
        assert row["median_ms_per_batch"] >= 0
        assert row["p95_ms_per_batch"] >= row["median_ms_per_batch"] * 0.5
        assert row["throughput_segments_per_s"] > 0
        # per-segment and throughput are consistent with the median
        assert row["median_us_per_segment"] == pytest.approx(
            row["median_ms_per_batch"] * 1000.0 / batch, rel=1e-6)


def test_profile_callable_wraparound_batch_larger_than_X():
    X = np.ones((10, 2))
    out = profile_callable(lambda Z: Z[:, 0], X, batch_sizes=(64,),
                           repeats=2, warmup=0)
    assert out["batch_64"]["batch_size"] == 64


def test_profile_validation():
    with pytest.raises(ValueError):
        profile_callable(lambda Z: Z, np.empty((0, 3)))
    with pytest.raises(ValueError):
        profile_callable(lambda Z: Z, np.ones((5, 2)), repeats=0)
    with pytest.raises(ValueError):
        profile_callable(lambda Z: Z, np.ones((5, 2)), batch_sizes=(0,))


class _FakeDetector:
    def scores(self, X):
        return np.asarray(X, dtype=float)[:, 0]


def test_profile_detector_uses_scores():
    X = np.random.default_rng(1).normal(size=(100, 3))
    out = profile_detector(_FakeDetector(), X, batch_sizes=(8,),
                           repeats=2, warmup=1)
    assert out["batch_8"]["throughput_segments_per_s"] > 0


def test_model_size_bytes():
    assert model_size_bytes(None) is None
    size = model_size_bytes({"a": [1, 2, 3]})
    assert isinstance(size, int) and size > 0
    assert model_size_bytes(lambda x: x) is None  # unpicklable -> None


def test_time_fit_returns_result_and_seconds():
    result, seconds = time_fit(lambda: 41 + 1)
    assert result == 42
    assert seconds >= 0


def test_median_of():
    assert median_of([3.0, 1.0, 2.0]) == 2.0
    assert median_of([1.0, 3.0]) == 2.0
