"""Real AIS data pipeline: Danish Maritime Authority (DMA) historical AIS.

Source: Danish Maritime Authority / Danish Emergency Management Agency,
historical AIS archives at http://aisdata.ais.dk/ (free download, no signup;
re-use under the Danish PSI Act -- see README "Real data" section).
Daily archives are ~0.5-0.8 GB zipped (~3.5 GB CSV, ~20M rows). This module
streams the zip over HTTP and inflates it incrementally, keeping only a
deterministic vessel subsample (hash(MMSI) % modulus == 0), so the full archive is
never stored on disk. Raw/sampled data are NOT committed to the repository
(see .gitignore); only aggregate results are.

No GeoAI / marine-science expertise is claimed. Detectors are transparent
rules plus one unsupervised model (IsolationForest when scikit-learn is
available, otherwise a robust-z fallback that is labelled as such).
"""
from __future__ import annotations

import csv
import math
import struct
import urllib.request
import zlib
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

DMA_BASE = "http://aisdata.ais.dk"
KEEP_COLUMNS = [
    "timestamp", "type_of_mobile", "mmsi", "latitude", "longitude",
    "navigational_status", "sog_kn", "cog_deg", "heading_deg",
    "ship_type", "name",
]
# DMA header (26 cols): # Timestamp,Type of mobile,MMSI,Latitude,Longitude,
# Navigational status,ROT,SOG,COG,Heading,IMO,Callsign,Name,Ship type,...
_IDX = {"timestamp": 0, "type_of_mobile": 1, "mmsi": 2, "latitude": 3,
        "longitude": 4, "navigational_status": 5, "sog_kn": 7, "cog_deg": 8,
        "heading_deg": 9, "name": 12, "ship_type": 13}
EARTH_R_KM = 6371.0088
KNOT_KMH = 1.852


def dma_url(date: str) -> str:
    """date = YYYY-MM-DD (daily archives exist from 2024-03 onwards)."""
    year = date[:4]
    return f"{DMA_BASE}/{year}/aisdk-{date}.zip"


def _f(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def parse_dma_row(fields: Sequence[str]) -> dict[str, Any] | None:
    """Parse one DMA CSV row (list of strings) -> dict or None if unusable."""
    if len(fields) < 14:
        return None
    mmsi_s = fields[_IDX["mmsi"]].strip()
    if not mmsi_s.isdigit():
        return None
    lat, lon = _f(fields[_IDX["latitude"]]), _f(fields[_IDX["longitude"]])
    if lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    if lat == 0.0 and lon == 0.0:
        return None
    try:
        ts = datetime.strptime(fields[_IDX["timestamp"]].strip(),
                               "%d/%m/%Y %H:%M:%S").replace(tzinfo=UTC)
    except ValueError:
        return None
    sog = _f(fields[_IDX["sog_kn"]])
    if sog is not None and not (0.0 <= sog <= 102.2):  # AIS SOG sentinel range
        sog = None
    cog = _f(fields[_IDX["cog_deg"]])
    if cog is not None and not (0.0 <= cog < 360.0):
        cog = None
    return {
        "timestamp": ts.isoformat(),
        "type_of_mobile": fields[_IDX["type_of_mobile"]].strip(),
        "mmsi": int(mmsi_s),
        "latitude": lat, "longitude": lon,
        "navigational_status": fields[_IDX["navigational_status"]].strip(),
        "sog_kn": sog, "cog_deg": cog,
        "heading_deg": _f(fields[_IDX["heading_deg"]]),
        "ship_type": fields[_IDX["ship_type"]].strip(),
        "name": fields[_IDX["name"]].strip(),
    }


def stream_sample(url: str, out_path: str, modulus: int = 25,
                  max_kept: int | None = None,
                  progress: Callable[[dict[str, Any]], None] | None = None
                  ) -> dict[str, Any]:
    """Stream a DMA daily zip, keep rows with hash(MMSI) % modulus == 0.

    Returns stats dict. Only Class A/B mobiles are kept. The archive itself
    is never written to disk; decompression stops early if max_kept is hit.
    """
    req = urllib.request.Request(url, headers={"User-Agent": "marine-mobility-analytics/1.0"})
    stats: dict[str, Any] = {"url": url, "modulus": modulus, "rows_scanned": 0, "rows_kept": 0,
             "compressed_bytes_read": 0, "content_length": None, "truncated": False}
    with urllib.request.urlopen(req, timeout=120) as resp, \
            open(out_path, "w", newline="", encoding="utf-8") as fh:
        stats["content_length"] = resp.headers.get("Content-Length")
        writer = csv.DictWriter(fh, fieldnames=KEEP_COLUMNS)
        writer.writeheader()
        buf = resp.read(65536)
        stats["compressed_bytes_read"] += len(buf)
        if buf[:4] != b"PK\x03\x04":
            raise ValueError("not a zip stream")
        method = struct.unpack("<H", buf[8:10])[0]
        if method != 8:
            raise ValueError(f"unsupported zip method {method}")
        nlen, elen = struct.unpack("<HH", buf[26:30])
        while len(buf) < 30 + nlen + elen:
            chunk = resp.read(65536)
            stats["compressed_bytes_read"] += len(chunk)
            buf += chunk
        pending = buf[30 + nlen + elen:]
        decomp = zlib.decompressobj(-zlib.MAX_WBITS)
        leftover = b""
        done = False
        last_progress = 0
        while not done:
            raw = leftover + decomp.decompress(pending)
            pending = b""
            lines = raw.split(b"\n")
            leftover = lines.pop()
            for line in lines:
                if not line or line[:1] == b"#":
                    continue
                stats["rows_scanned"] += 1
                # cheap bytes pre-filter: fields 0..2 are timestamp, type, MMSI
                # (none contain commas/quotes), so split only 3 times and
                # decode only kept lines -- ~5x faster than decoding all rows
                parts = line.split(b",", 3)
                if len(parts) < 4 or not parts[2].isdigit():
                    continue
                # multiplicative hash: raw MMSI % k is biased (many ship
                # MMSIs end in 000), so mix bits before taking the modulus
                if (int(parts[2]) * 2654435761 >> 16) % modulus != 0:
                    continue
                if parts[1] not in (b"Class A", b"Class B"):
                    continue
                row = parse_dma_row(
                    next(csv.reader([line.decode("utf-8", "replace")])))
                if row is None:
                    continue
                writer.writerow(row)
                stats["rows_kept"] += 1
                if max_kept and stats["rows_kept"] >= max_kept:
                    stats["truncated"] = True
                    done = True
                    break
            if done:
                break
            nxt = resp.read(262144)
            if not nxt:
                break
            stats["compressed_bytes_read"] += len(nxt)
            pending = nxt
            if progress and stats["rows_scanned"] - last_progress >= 2000000:
                last_progress = stats["rows_scanned"]
                progress(stats)
    return stats


def load_sample(path: str) -> dict[int, list[dict[str, Any]]]:
    """Load sampled CSV -> dict mmsi -> list of ping dicts sorted by time."""
    tracks: dict[int, list[dict[str, Any]]] = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as fh:
        for raw in csv.DictReader(fh):
            r: dict[str, Any] = dict(raw)
            r["mmsi"] = int(r["mmsi"])
            for k in ("latitude", "longitude", "sog_kn", "cog_deg", "heading_deg"):
                r[k] = _f(r[k])
            r["ts"] = datetime.fromisoformat(r["timestamp"]).timestamp()
            tracks[r["mmsi"]].append(r)
    for pings in tracks.values():
        pings.sort(key=lambda p: p["ts"])
    return dict(tracks)


def downsample(pings: Sequence[dict[str, Any]],
               min_interval_s: float = 60.0) -> list[dict[str, Any]]:
    """Keep at most one ping per min_interval_s (first ping always kept)."""
    out, last = [], None
    for p in pings:
        if last is None or p["ts"] - last >= min_interval_s:
            out.append(p)
            last = p["ts"]
    return out


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians((lon2 - lon1 + 180.0) % 360.0 - 180.0)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R_KM * math.asin(min(1.0, math.sqrt(a)))


def angle_diff_deg(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


@dataclass
class Segment:
    mmsi: int
    t0: float
    dt_s: float
    dist_km: float
    implied_kn: float
    sog0: float | None
    sog1: float | None
    sog_delta: float | None
    cog_change: float | None
    mismatch_kn: float | None
    # Optional metadata copied from the first ping (for error analysis);
    # defaults keep hand-built segments in tests working.
    ship_type: str = ""
    navigational_status: str = ""
    type_of_mobile: str = ""
    hour_utc: int = -1


def segments_for_track(mmsi: int, pings: Sequence[dict[str, Any]],
                       max_dt_s: float = 6 * 3600.0) -> list[Segment]:
    segs = []
    for a, b in zip(pings, pings[1:], strict=False):
        dt = b["ts"] - a["ts"]
        if dt <= 0 or dt > max_dt_s:
            continue
        dist = haversine_km(a["latitude"], a["longitude"],
                            b["latitude"], b["longitude"])
        implied = dist / (dt / 3600.0) / KNOT_KMH
        sog_delta = (b["sog_kn"] - a["sog_kn"]) if (
            a["sog_kn"] is not None and b["sog_kn"] is not None) else None
        cog_change = angle_diff_deg(a["cog_deg"], b["cog_deg"]) if (
            a["cog_deg"] is not None and b["cog_deg"] is not None) else None
        mismatch = abs(implied - (a["sog_kn"] + b["sog_kn"]) / 2.0) if (
            a["sog_kn"] is not None and b["sog_kn"] is not None) else None
        segs.append(Segment(
            mmsi, a["ts"], dt, dist, implied,
            a["sog_kn"], b["sog_kn"], sog_delta, cog_change, mismatch,
            ship_type=a.get("ship_type") or "",
            navigational_status=a.get("navigational_status") or "",
            type_of_mobile=a.get("type_of_mobile") or "",
            hour_utc=datetime.fromtimestamp(a["ts"], UTC).hour))
    return segs


# ---- transparent rules (thresholds adapted from the synthetic prototype) ----
@dataclass(frozen=True)
class RuleConfig:
    """Rule thresholds; defaults reproduce the original hand-set values.

    Exposed as a config (rather than literals) so threshold-sensitivity
    ablations vary one threshold at a time without editing code.
    """
    gap_min: float = 45.0
    kinematic_implied_kn: float = 35.0
    kinematic_mismatch_kn: float = 12.0
    speed_jump_kn: float = 8.0
    speed_jump_rate_kn_per_min: float = 0.5
    heading_jump_deg: float = 70.0
    heading_jump_rate_deg_per_min: float = 4.0
    underway_kn: float = 3.0


DEFAULT_RULES = RuleConfig()


def rule_flags(seg: Segment, config: RuleConfig = DEFAULT_RULES) -> set[str]:
    """Return set of rule names firing on one segment."""
    flags = set()
    if seg.dt_s >= config.gap_min * 60:
        flags.add("gap")
    if seg.dt_s >= 60 and (seg.implied_kn > config.kinematic_implied_kn or
                           (seg.mismatch_kn is not None
                            and seg.mismatch_kn >= config.kinematic_mismatch_kn)):
        flags.add("kinematic")
    underway = (seg.sog0 is not None and seg.sog1 is not None
                and seg.sog0 >= config.underway_kn
                and seg.sog1 >= config.underway_kn)
    if (underway and seg.sog_delta is not None
            and abs(seg.sog_delta) >= config.speed_jump_kn
            and abs(seg.sog_delta) / (seg.dt_s / 60.0)
            >= config.speed_jump_rate_kn_per_min):
        flags.add("speed_jump")
    if (underway and seg.cog_change is not None
            and seg.cog_change >= config.heading_jump_deg
            and seg.cog_change / (seg.dt_s / 60.0)
            >= config.heading_jump_rate_deg_per_min):
        flags.add("heading_jump")
    return flags


def dwell_episodes(pings: Iterable[dict[str, Any]], sog_max: float = 0.5,
                   min_duration_s: float = 1800.0,
                   max_gap_s: float = 1800.0) -> list[tuple[float, float]]:
    """Contiguous slow/stopped episodes (port stay / anchorage proxy).

    This is a speed-based proxy only: no port polygons are used, so an
    episode may be at anchor, moored, or drifting slowly.
    """
    episodes: list[tuple[float, float]] = []
    start: float | None = None
    last: float | None = None
    for p in pings:
        slow = p["sog_kn"] is not None and p["sog_kn"] <= sog_max
        if slow and start is not None and last is not None and p["ts"] - last <= max_gap_s:
            last = p["ts"]
        elif slow:
            if start is not None and last is not None and last - start >= min_duration_s:
                episodes.append((start, last))
            start = last = p["ts"]
        else:
            if start is not None and last is not None and last - start >= min_duration_s:
                episodes.append((start, last))
            start = last = None
    if start is not None and last is not None and last - start >= min_duration_s:
        episodes.append((start, last))
    return episodes


def segment_features(seg: Segment) -> list[float]:
    """Numeric feature vector for unsupervised detection (None -> 0 + flag)."""
    return [
        math.log1p(seg.dt_s),
        min(seg.implied_kn, 100.0),
        seg.sog1 if seg.sog1 is not None else 0.0,
        abs(seg.sog_delta) if seg.sog_delta is not None else 0.0,
        seg.cog_change if seg.cog_change is not None else 0.0,
        min(seg.mismatch_kn, 100.0) if seg.mismatch_kn is not None else 0.0,
    ]


FEATURE_NAMES = ["log_dt_s", "implied_kn", "sog_kn", "abs_sog_delta",
                 "cog_change_deg", "mismatch_kn"]


def fit_isolation_forest(X: Any, contamination: float = 0.01,
                         random_state: int = 42) -> tuple[str, Callable, Callable]:
    """Return (model_name, predict_fn, score_fn) or robust-z fallback."""
    try:
        from sklearn.ensemble import IsolationForest
    except ImportError:
        import numpy as np
        med = np.median(X, axis=0)
        mad = np.median(np.abs(X - med), axis=0) * 1.4826
        mad[mad == 0] = 1.0
        def score(Z):
            return -np.max(np.abs((Z - med) / mad), axis=1)
        thresh = float(np.quantile(score(X), contamination))
        return ("robust_z_fallback (scikit-learn unavailable)",
                lambda Z: score(Z) < thresh, score)
    model = IsolationForest(n_estimators=200, contamination=contamination,
                            random_state=random_state, n_jobs=-1)
    model.fit(X)
    return ("IsolationForest (scikit-learn)",
            lambda Z: model.predict(Z) == -1,
            lambda Z: model.decision_function(Z))
