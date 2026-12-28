"""Paired statistical tests for detector comparisons.

Comparisons are paired: every detector sees the *same* injected faults
(same sites), so per-injection detected/not outcomes are paired binary
data. We use the exact McNemar test (binomial test on discordant
pairs) and Holm step-down correction across the family of comparisons.
These tests concern injected faults only -- there is no real-world
anomaly ground truth.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np


def mcnemar_exact(a_detected: Sequence[bool],
                  b_detected: Sequence[bool]) -> dict[str, float | int]:
    """Exact two-sided McNemar test for paired binary outcomes.

    Returns discordant counts (``a_only`` = a detected, b missed;
    ``b_only`` = vice versa), the recall difference a-b, and the exact
    binomial p-value under H0: discordant pairs split 50/50.
    """
    a = np.asarray(a_detected, dtype=bool)
    b = np.asarray(b_detected, dtype=bool)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("paired outcomes must be non-empty and equal length")
    a_only = int((a & ~b).sum())
    b_only = int((~a & b).sum())
    n_disc = a_only + b_only
    if n_disc == 0:
        p_value = 1.0
    else:
        from scipy.stats import binomtest

        p_value = float(binomtest(min(a_only, b_only), n_disc, 0.5,
                                  alternative="two-sided").pvalue)
    return {
        "n": int(a.size),
        "a_only": a_only,
        "b_only": b_only,
        "recall_a": float(a.mean()),
        "recall_b": float(b.mean()),
        "recall_diff_a_minus_b": float(a.mean() - b.mean()),
        "p_value": p_value,
    }


def holm_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values, keyed like the input."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(items):
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p-value out of range for {name}: {p}")
        running_max = max(running_max, (m - rank) * p)
        adjusted[name] = min(1.0, running_max)
    return adjusted


def wilson_ci(successes: int, n: int,
              z: float = 1.959963984540054) -> list[float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0 or not 0 <= successes <= n:
        raise ValueError("need 0 <= successes <= n and n > 0")
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def stratified_group_folds(vessel_types: Mapping[int, str], n_folds: int = 5,
                           seed: int = 42) -> list[list[int]]:
    """Stratified folds over vessels (groups), balanced by ship type.

    Vessels are shuffled within each ship-type stratum (seeded) and
    dealt round-robin across folds, so every vessel is in exactly one
    fold and each fold's type mix mirrors the fleet. Used for
    cross-validation *by vessel*: no vessel's segments appear on both
    sides of any fold.
    """
    import random
    from collections import defaultdict

    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    rng = random.Random(seed)
    by_type: dict[str, list[int]] = defaultdict(list)
    for mmsi in sorted(vessel_types):
        by_type[vessel_types[mmsi] or "(blank)"].append(mmsi)
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    offset = 0
    for label in sorted(by_type):
        members = by_type[label][:]
        rng.shuffle(members)
        for j, mmsi in enumerate(members):
            folds[(offset + j) % n_folds].append(mmsi)
        offset = (offset + len(members)) % n_folds
    return [sorted(f) for f in folds]
