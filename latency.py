"""Latency and size profiling for detectors and featurisation.

Timings are wall-clock (``time.perf_counter``) on whatever machine runs
the analysis; they are reported with the machine description and must
not be read as hardware-independent constants. The protocol is fixed:
warm-up calls first (excluded), then repeated timed calls per batch
size, summarised as median/p95 per batch, median per segment and
throughput. Batch-1 latency matters for streaming use; large-batch
throughput matters for archive reprocessing -- both are reported
because tree ensembles and MLPs scale very differently between them.
"""
from __future__ import annotations

import pickle
import platform
import statistics
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np


def machine_info() -> dict[str, Any]:
    """Machine description recorded alongside every timing table."""
    import os

    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "note": "wall-clock timings on this machine only; shared/cloud "
                "CPUs vary, so treat values as order-of-magnitude",
    }


def _summarise(times_s: list[float], batch: int) -> dict[str, Any]:
    arr = np.asarray(times_s, dtype=float)
    median = float(np.median(arr))
    return {
        "batch_size": int(batch),
        "repeats": int(len(arr)),
        "median_ms_per_batch": median * 1000.0,
        "p95_ms_per_batch": float(np.quantile(arr, 0.95)) * 1000.0,
        "median_us_per_segment": median / batch * 1e6,
        "throughput_segments_per_s": batch / median if median > 0 else None,
    }


def profile_callable(fn: Callable[[np.ndarray], Any], X: np.ndarray,
                     batch_sizes: Sequence[int] = (1, 32, 256, 4096),
                     repeats: int = 20, warmup: int = 3,
                     seed: int = 42) -> dict[str, Any]:
    """Time ``fn`` on row batches drawn (with wraparound) from ``X``.

    Rows are sampled once per batch size so every repeat scores the
    same batch; only the call itself is timed.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or len(X) == 0:
        raise ValueError("X must be a non-empty 2-D array")
    if repeats < 1 or warmup < 0:
        raise ValueError("repeats must be >= 1 and warmup >= 0")
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {}
    for batch in batch_sizes:
        if batch < 1:
            raise ValueError("batch sizes must be >= 1")
        idx = rng.integers(0, len(X), size=batch)
        batch_X = X[idx]
        for _ in range(warmup):
            fn(batch_X)
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn(batch_X)
            times.append(time.perf_counter() - t0)
        out[f"batch_{batch}"] = _summarise(times, batch)
    return out


def profile_detector(detector: Any, X: np.ndarray,
                     batch_sizes: Sequence[int] = (1, 32, 256, 4096),
                     repeats: int = 20, warmup: int = 3,
                     seed: int = 42) -> dict[str, Any]:
    """Latency profile of a ``ScoredDetector``-like object (.scores)."""
    return profile_callable(detector.scores, X, batch_sizes, repeats,
                            warmup, seed)


def model_size_bytes(model: Any) -> int | None:
    """Pickled size of a fitted model (None if unpicklable/None)."""
    if model is None:
        return None
    try:
        return len(pickle.dumps(model, protocol=4))
    except Exception:  # noqa: BLE001 - size is descriptive only
        return None


def time_fit(fit_fn: Callable[[], Any]) -> tuple[Any, float]:
    """Run a fit callable, returning (result, wall-clock seconds)."""
    t0 = time.perf_counter()
    result = fit_fn()
    return result, time.perf_counter() - t0


def median_of(values: Sequence[float]) -> float:
    """Small helper kept for report code (statistics.median wrapper)."""
    return float(statistics.median(values))
