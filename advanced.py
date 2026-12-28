"""Advanced evaluation layer for the real-AIS pipeline.

Adds, on top of ``ais_real`` (parsing / segments / rules):

* matched-calibration unsupervised baselines (IsolationForest, Local
  Outlier Factor, One-Class SVM, robust-z) next to the transparent rules;
* a stratified held-out-vessel split (train and test vessels are disjoint,
  so no vessel contributes segments to both sides);
* an injected-anomaly benchmark with several fault kinds at several
  severities, injected only into held-out vessels;
* feature-set and rule-threshold ablations, score-threshold sweeps;
* flagged-segment error analysis (heuristic categories -- there is no
  real-world ground truth, so these are *candidate* benign explanations,
  not verified false positives);
* vessel behaviour clustering (KMeans with a silhouette sweep);
* vessel-cluster bootstrap confidence intervals.

Honesty constraints (same as the rest of the project): real AIS here has
no anomaly labels. Flag rates on real segments are descriptive only.
Recall/AUC numbers come solely from faults injected into real tracks and
do not estimate real-world detection accuracy.
"""
from __future__ import annotations

import copy
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, replace

import numpy as np

from ais_real import FEATURE_NAMES, rule_flags, segment_features, segments_for_track

SEED = 42

# ---------------------------------------------------------------- features
# Indices into FEATURE_NAMES = [log_dt_s, implied_kn, sog_kn,
#                               abs_sog_delta, cog_change_deg, mismatch_kn]
FEATURE_SETS = {
    "full_6": [0, 1, 2, 3, 4, 5],
    "no_course": [0, 1, 2, 3, 5],
    "no_dt": [1, 2, 3, 4, 5],
    "kinematics_only": [0, 1, 5],
    "speed_only": [2, 3],
    "implied_mismatch_only": [1, 5],
}


def feature_matrix(segments, feature_set="full_6"):
    idx = FEATURE_SETS[feature_set]
    X = np.array([segment_features(s) for s in segments], dtype=float)
    return X[:, idx] if len(X) else np.empty((0, len(idx)))


# ------------------------------------------------------------------- split
def stratified_vessel_split(vessel_types, seed=SEED, train_frac=0.5):
    """Split vessels into train/test, stratified by ship type.

    ``vessel_types``: mapping mmsi -> ship-type label. Deterministic for a
    given seed; every vessel lands on exactly one side. Within each type
    stratum, ``round(train_frac * n)`` vessels go to train (at least the
    split is exact for strata of size >= 2; singletons go to test so rare
    types are still represented in evaluation).
    """
    rng = random.Random(seed)
    by_type = defaultdict(list)
    for mmsi in sorted(vessel_types):
        by_type[vessel_types[mmsi] or "(blank)"].append(mmsi)
    train, test = [], []
    for label in sorted(by_type):
        members = by_type[label][:]
        rng.shuffle(members)
        if len(members) == 1:
            test.extend(members)
            continue
        n_train = min(len(members) - 1, max(1, round(train_frac * len(members))))
        train.extend(members[:n_train])
        test.extend(members[n_train:])
    return sorted(train), sorted(test)


# --------------------------------------------------------------- detectors
@dataclass
class Detector:
    """Score-based detector: higher score = more anomalous.

    ``threshold`` is calibrated on train-vessel scores so every ML
    baseline flags the same nominal fraction (``target_rate``) of train
    segments; comparisons then differ in *which* segments they flag, not
    in how many they are allowed to flag.
    """
    name: str
    score_fn: object  # callable(X) -> np.ndarray, higher = more anomalous
    threshold: float
    train_n: int
    note: str = ""

    def scores(self, X):
        return np.asarray(self.score_fn(X), dtype=float)

    def flags(self, X):
        return self.scores(X) > self.threshold


def _calibrate(name, score_fn, X_train, target_rate, note=""):
    train_scores = np.asarray(score_fn(X_train), dtype=float)
    threshold = float(np.quantile(train_scores, 1.0 - target_rate))
    return Detector(name, score_fn, threshold, len(X_train), note)


def fit_robust_z(X_train, target_rate=0.01):
    med = np.median(X_train, axis=0)
    mad = np.median(np.abs(X_train - med), axis=0) * 1.4826
    mad = np.where(mad == 0, 1.0, mad)

    def score(Z):
        return np.max(np.abs((np.asarray(Z, dtype=float) - med) / mad), axis=1)

    return _calibrate("robust_z", score, X_train, target_rate,
                      "max |median/MAD z| over features")


def fit_isolation_forest_det(X_train, target_rate=0.01, seed=SEED,
                             n_estimators=200):
    from sklearn.ensemble import IsolationForest
    model = IsolationForest(n_estimators=n_estimators,
                            contamination=target_rate, random_state=seed,
                            n_jobs=-1)
    model.fit(X_train)
    return _calibrate("isolation_forest",
                      lambda Z: -model.decision_function(Z),
                      X_train, target_rate,
                      f"{n_estimators} trees, contamination={target_rate}")


def _robust_scaler(X_train):
    from sklearn.preprocessing import RobustScaler
    scaler = RobustScaler()
    scaler.fit(X_train)
    return scaler


def fit_lof(X_train, target_rate=0.01, seed=SEED, max_train=20000,
            n_neighbors=20):
    """Local Outlier Factor in novelty mode (needed to score new vessels)."""
    from sklearn.neighbors import LocalOutlierFactor
    rng = np.random.default_rng(seed)
    X_fit = X_train
    note = f"novelty=True, k={n_neighbors}, RobustScaler"
    if len(X_train) > max_train:
        idx = np.sort(rng.choice(len(X_train), max_train, replace=False))
        X_fit = X_train[idx]
        note += f", train subsampled to {max_train} segments"
    scaler = _robust_scaler(X_fit)
    model = LocalOutlierFactor(n_neighbors=n_neighbors, novelty=True,
                               contamination=target_rate, n_jobs=-1)
    model.fit(scaler.transform(X_fit))
    return _calibrate("lof",
                      lambda Z: -model.decision_function(scaler.transform(Z)),
                      X_train, target_rate, note)


def fit_one_class_svm(X_train, target_rate=0.01, seed=SEED, max_train=10000):
    from sklearn.svm import OneClassSVM
    rng = np.random.default_rng(seed)
    X_fit = X_train
    note = f"RBF kernel, nu={target_rate}, gamma='scale', RobustScaler"
    if len(X_train) > max_train:
        idx = np.sort(rng.choice(len(X_train), max_train, replace=False))
        X_fit = X_train[idx]
        note += f", train subsampled to {max_train} segments"
    scaler = _robust_scaler(X_fit)
    model = OneClassSVM(kernel="rbf", nu=target_rate, gamma="scale")
    model.fit(scaler.transform(X_fit))
    return _calibrate("one_class_svm",
                      lambda Z: -model.decision_function(scaler.transform(Z)),
                      X_train, target_rate, note)


BASELINE_FITTERS = {
    "isolation_forest": fit_isolation_forest_det,
    "lof": fit_lof,
    "one_class_svm": fit_one_class_svm,
    "robust_z": lambda X, target_rate=0.01, seed=SEED: fit_robust_z(X, target_rate),
}


def fit_baselines(X_train, target_rate=0.01, seed=SEED):
    return {name: fitter(X_train, target_rate=target_rate, seed=seed)
            for name, fitter in BASELINE_FITTERS.items()}


# ------------------------------------------------------------------ metrics
def auc(pos_scores, neg_scores):
    """ROC AUC via the Mann-Whitney rank statistic (ties count 0.5)."""
    pos = np.asarray(pos_scores, dtype=float)
    neg = np.asarray(neg_scores, dtype=float)
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order), dtype=float)
    ranks[order] = np.arange(1, len(order) + 1)
    # average ranks for ties
    all_scores = np.concatenate([pos, neg])
    sorted_scores = all_scores[order]
    i = 0
    sorted_ranks = ranks[order]
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            sorted_ranks[i:j + 1] = sorted_ranks[i:j + 1].mean()
        i = j + 1
    ranks[order] = sorted_ranks
    rank_pos = ranks[:len(pos)].sum()
    return float((rank_pos - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))


def jaccard(a_flags, b_flags):
    a = np.asarray(a_flags, dtype=bool)
    b = np.asarray(b_flags, dtype=bool)
    union = int((a | b).sum())
    return float((a & b).sum() / union) if union else None


# --------------------------------------------------------- injected faults
# kind -> list of (severity label, magnitude). Magnitudes are in the unit
# named by the label; severities run mild -> severe.
INJECTION_SEVERITIES = {
    "position_jump": [("2.2km", 0.02), ("5.6km", 0.05),
                      ("11km", 0.10), ("22km", 0.20)],      # degrees latitude
    "sog_spike": [("+3kn", 3.0), ("+6kn", 6.0),
                  ("+10kn", 10.0), ("+15kn", 15.0)],
    "course_flip": [("+30deg", 30.0), ("+60deg", 60.0),
                    ("+120deg", 120.0), ("+180deg", 180.0)],
    "dropout_gap": [("15min", 900.0), ("30min", 1800.0),
                    ("60min", 3600.0), ("120min", 7200.0)],  # seconds removed
}


def inject_fault(pings, i, kind, magnitude):
    """Return (modified_pings, touched_segment_t0s) for one injected fault.

    The fault is applied at ping index ``i`` (for ``dropout_gap``, pings
    after ``i`` within ``magnitude`` seconds are deleted). Touched
    segments are identified by their start timestamp ``t0`` so callers can
    find them after segment filtering. Returns ``None`` when the fault
    cannot be applied (e.g. missing COG, or no ping survives the gap).
    """
    if kind == "dropout_gap":
        keep = [p for j, p in enumerate(pings)
                if j <= i or p["ts"] - pings[i]["ts"] > magnitude]
        if len(keep) <= i + 1:
            return None
        return keep, {pings[i]["ts"]}
    mod = copy.deepcopy(pings)
    if kind == "position_jump":
        mod[i]["latitude"] += magnitude
    elif kind == "sog_spike":
        if mod[i]["sog_kn"] is None:
            return None
        mod[i]["sog_kn"] += magnitude
    elif kind == "course_flip":
        if mod[i]["cog_deg"] is None:
            return None
        mod[i]["cog_deg"] = (mod[i]["cog_deg"] + magnitude) % 360.0
    else:
        raise ValueError(f"unknown injection kind {kind!r}")
    touched = set()
    if i > 0:
        touched.add(mod[i - 1]["ts"])
    touched.add(mod[i]["ts"])
    return mod, touched


def touched_segments(mmsi, pings, touched_t0s):
    return [s for s in segments_for_track(mmsi, pings) if s.t0 in touched_t0s]


def find_injection_sites(tracks, vessels, seed=SEED, min_sog_kn=5.0):
    """Underway ping sites (mmsi, index) in the given vessels, shuffled."""
    sites = []
    for m in vessels:
        pings = tracks[m]
        for i in range(1, len(pings) - 1):
            if pings[i]["sog_kn"] is not None and pings[i]["sog_kn"] >= min_sog_kn:
                sites.append((m, i))
    random.Random(seed).shuffle(sites)
    return sites


@dataclass
class Injection:
    kind: str
    severity: str
    site_id: int
    mmsi: int
    segments: list  # touched segments after fault injection


def build_injection_benchmark(tracks, sites, n_per_cell=150):
    """Paired benchmark: the same sites are reused across kinds/severities
    (site_id identifies the shared site), so detector comparisons are
    paired rather than confounded by site difficulty. Cells whose fault
    cannot be applied at a site are simply absent for that site.
    """
    chosen = sites[:n_per_cell]
    injections = []
    for kind, severities in INJECTION_SEVERITIES.items():
        for label, magnitude in severities:
            for site_id, (mmsi, i) in enumerate(chosen):
                result = inject_fault(tracks[mmsi], i, kind, magnitude)
                if result is None:
                    continue
                mod_pings, touched = result
                segs = touched_segments(mmsi, mod_pings, touched)
                if segs:
                    injections.append(Injection(kind, label, site_id, mmsi, segs))
    return injections


def injection_outcomes(injections, flag_fn):
    """flag_fn(segments) -> bool per injection; returns {(kind, sev): [bool]}."""
    out = defaultdict(list)
    for inj in injections:
        out[(inj.kind, inj.severity)].append(bool(flag_fn(inj.segments)))
    return dict(out)


# ------------------------------------------------------------ error analysis
def categorize_segment(seg):
    """Heuristic category for a flagged segment.

    These are candidate benign explanations for a flag, assigned by the
    first matching rule below -- NOT verified false positives (no ground
    truth exists). Order matters and is documented in the README.
    """
    sog = seg.sog1 if seg.sog1 is not None else 0.0
    if seg.mismatch_kn is not None and seg.mismatch_kn >= 12.0:
        return "kinematic_inconsistency"
    if seg.dt_s >= 45 * 60 and sog <= 0.5:
        return "long_gap_stationary"
    if seg.dt_s >= 45 * 60:
        return "long_gap_underway"
    if sog < 3.0:
        return "low_speed_manoeuvre_or_jitter"
    if seg.cog_change is not None and seg.cog_change >= 70.0:
        return "sharp_turn_underway"
    if sog >= 15.0:
        return "high_speed_transit"
    if seg.sog_delta is not None and abs(seg.sog_delta) >= 8.0:
        return "speed_change_underway"
    return "other"


def flag_breakdown(segments, flags, rule_flag_arr=None):
    """Category / ship-type / hour counts among flagged segments."""
    flagged = [s for s, f in zip(segments, flags) if f]
    out = {
        "flagged": len(flagged),
        "by_category": dict(Counter(categorize_segment(s) for s in flagged)
                            .most_common()),
        "by_ship_type": dict(Counter(s.ship_type or "(blank)"
                                     for s in flagged).most_common(8)),
        "by_type_of_mobile": dict(Counter(s.type_of_mobile or "(blank)"
                                          for s in flagged).most_common()),
        "by_hour_utc": dict(sorted(Counter(s.hour_utc for s in flagged).items())),
    }
    if rule_flag_arr is not None:
        flags_arr = np.asarray(flags, dtype=bool)
        rules_arr = np.asarray(rule_flag_arr, dtype=bool)
        out["overlap_with_rules"] = {
            "both": int((flags_arr & rules_arr).sum()),
            "this_detector_only": int((flags_arr & ~rules_arr).sum()),
            "rules_only": int((~flags_arr & rules_arr).sum()),
            "jaccard": jaccard(flags_arr, rules_arr),
        }
    return out


# ---------------------------------------------------------------- bootstrap
def _percentile_ci(values, alpha=0.05):
    lo, hi = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return [float(lo), float(hi)]


def vessel_cluster_bootstrap(per_vessel, n_boot=1000, seed=SEED):
    """Cluster bootstrap over vessels for flag-rate-like quantities.

    ``per_vessel``: list of dicts with ``n`` (segments) and one count key
    per detector. Resampling whole vessels (not segments) respects the
    within-vessel correlation of segments. Returns point estimate and
    95% percentile CI per detector, plus pairwise differences vs the
    first detector key when ``diff_vs`` is given via keys order.
    """
    rng = np.random.default_rng(seed)
    keys = [k for k in per_vessel[0] if k != "n"]
    n_arr = np.array([v["n"] for v in per_vessel], dtype=float)
    counts = {k: np.array([v[k] for v in per_vessel], dtype=float) for k in keys}
    point = {k: float(counts[k].sum() / n_arr.sum()) for k in keys}
    boot = {k: np.empty(n_boot) for k in keys}
    m = len(per_vessel)
    for b in range(n_boot):
        idx = rng.integers(0, m, m)
        denom = n_arr[idx].sum()
        for k in keys:
            boot[k][b] = counts[k][idx].sum() / denom if denom else np.nan
    result = {k: {"estimate": point[k], "ci95": _percentile_ci(boot[k])}
              for k in keys}
    if len(keys) > 1:
        base = keys[0]
        for k in keys[1:]:
            diff = boot[k] - boot[base]
            result[f"{k}_minus_{base}"] = {
                "estimate": point[k] - point[base],
                "ci95": _percentile_ci(diff)}
    return result


def paired_bootstrap_recall(outcomes_a, outcomes_b=None, n_boot=1000,
                            seed=SEED):
    """Bootstrap CI for a recall (list of bool), and optionally the paired
    recall difference a - b on the same injections."""
    rng = np.random.default_rng(seed)
    a = np.asarray(outcomes_a, dtype=float)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    boot_a = a[idx].mean(axis=1)
    result = {"n": int(len(a)), "recall": float(a.mean()),
              "ci95": _percentile_ci(boot_a)}
    if outcomes_b is not None:
        b = np.asarray(outcomes_b, dtype=float)
        assert len(b) == len(a)
        diff = boot_a - b[idx].mean(axis=1)
        result["diff_vs_b"] = {"estimate": float(a.mean() - b.mean()),
                               "ci95": _percentile_ci(diff)}
    return result


# ------------------------------------------------------- behaviour clusters
VESSEL_FEATURE_NAMES = [
    "log_n_pings", "frac_stationary", "median_sog_underway_kn",
    "p90_sog_kn", "log_track_distance_km", "dwell_hours",
    "median_dt_s", "lat_extent_deg", "lon_extent_deg",
]


def vessel_feature_vector(pings, segments, dwell_hours):
    sogs = np.array([p["sog_kn"] for p in pings if p["sog_kn"] is not None],
                    dtype=float)
    underway = sogs[sogs >= 3.0]
    lats = [p["latitude"] for p in pings]
    lons = [p["longitude"] for p in pings]
    return [
        math.log1p(len(pings)),
        float((sogs <= 0.5).mean()) if len(sogs) else 0.0,
        float(np.median(underway)) if len(underway) else 0.0,
        float(np.percentile(sogs, 90)) if len(sogs) else 0.0,
        math.log1p(sum(s.dist_km for s in segments)),
        float(dwell_hours),
        float(np.median([s.dt_s for s in segments])) if segments else 0.0,
        max(lats) - min(lats) if lats else 0.0,
        max(lons) - min(lons) if lons else 0.0,
    ]


def cluster_vessels(X, ks=(2, 3, 4, 5, 6), seed=SEED):
    """KMeans sweep; returns per-k silhouette and the best-k labels.

    Features are standardised (mean/SD) before clustering. With ~200
    vessels this is descriptive segmentation, not a validated taxonomy.
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler
    X = np.asarray(X, dtype=float)
    Xs = StandardScaler().fit_transform(X)
    sweep = {}
    best = None
    for k in ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=seed)
        labels = km.fit_predict(Xs)
        sil = float(silhouette_score(Xs, labels)) if len(set(labels)) > 1 else None
        sweep[k] = {"silhouette": sil, "inertia": float(km.inertia_),
                    "sizes": sorted(Counter(labels.tolist()).values(),
                                    reverse=True)}
        if sil is not None and (best is None or sil > sweep[best]["silhouette"]):
            best = k
    km = KMeans(n_clusters=best, n_init=20, random_state=seed)
    labels = km.fit_predict(Xs)
    # seed stability: adjusted Rand index vs other seeds at the chosen k
    from sklearn.metrics import adjusted_rand_score
    aris = []
    for other_seed in (1, 7, 123, 2024):
        other = KMeans(n_clusters=best, n_init=20,
                       random_state=other_seed).fit_predict(Xs)
        aris.append(float(adjusted_rand_score(labels, other)))
    return {"k_sweep": {str(k): v for k, v in sweep.items()},
            "chosen_k": best, "labels": labels,
            "seed_stability_ari": aris}
