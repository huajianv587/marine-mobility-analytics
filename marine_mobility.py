"""Marine vessel trajectory analytics prototype (synthetic AIS-like data).

Transparent rule-based detection of:
  - protected-area (geofence) incursions, including segment-crossing checks
    for sparse/dropped pings and optional boundary buffers
  - loitering (duration + spatial compactness + optional implied-speed check)
  - speed anomalies (jump magnitude and acceleration rate)
  - heading anomalies (turn magnitude and turn rate)
  - AIS-like reporting gaps (with protected-zone crossing check)
  - kinematic / data-integrity anomalies (impossible implied speed or
    reported-vs-implied SOG mismatch)
  - port-visit biosecurity risk scoring (additive 0-100, fully explained rules)

Pure Python standard library. No machine learning, no real AIS data, no
geodetic GIS claims: geometry uses spherical point helpers and a local
equirectangular tangent-plane projection adequate at the few-km scale of
these fictional coastal zones.
"""
from __future__ import annotations

import math
import random
import statistics
import time
from dataclasses import asdict, dataclass, field

EARTH_R_KM = 6371.0088
KNOT_KMH = 1.852
KM_PER_DEG_LAT = math.radians(1.0) * EARTH_R_KM
_BOUNDARY_TOL_KM = 1e-9

__all__ = [
    "EARTH_R_KM",
    "KNOT_KMH",
    "Ping",
    "Zone",
    "VesselTrack",
    "Event",
    "DetectorConfig",
    "PROTECTED",
    "PORT_HIGH",
    "PORT_LOW",
    "ZONES",
    "haversine_km",
    "bearing_deg",
    "angle_diff_deg",
    "destination",
    "km_per_deg_lon",
    "point_in_polygon",
    "distance_to_polygon_km",
    "segment_intersects_polygon",
    "zone_crossing_fraction",
    "sort_pings",
    "generate_scene",
    "generate_heldout_scene",
    "detect_incursions",
    "detect_loitering",
    "detect_speed_anomalies",
    "detect_heading_anomalies",
    "detect_gap_anomalies",
    "detect_kinematic_anomalies",
    "detect_all",
    "biosecurity_risk",
    "EXPECTED",
    "EXPECTED_HELDOUT",
    "evaluate",
]


# ---------------------------------------------------------------- geo utils
def _wrap_dlon(dlon: float) -> float:
    """Wrap longitude difference into [-180, 180)."""
    return (dlon + 180.0) % 360.0 - 180.0


def _wrap_lon(lon: float) -> float:
    """Normalize longitude into [-180, 180)."""
    return (lon + 180.0) % 360.0 - 180.0


def km_per_deg_lon(lat: float) -> float:
    """Approximate km per degree of longitude at latitude lat."""
    return max(1e-6, KM_PER_DEG_LAT * math.cos(math.radians(lat)))


def _to_local_xy(
    lat: float, lon: float, ref_lat: float, ref_lon: float
) -> tuple[float, float]:
    """Local equirectangular tangent-plane coordinates (east_km, north_km).

    Approximation only; intended for few-km coastal prototype zones, not
    authoritative GIS or high-latitude navigation.
    """
    scale_x = km_per_deg_lon(ref_lat)
    return _wrap_dlon(lon - ref_lon) * scale_x, (lat - ref_lat) * KM_PER_DEG_LAT


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Great-circle distance between (lat, lon) points, in km."""
    lat1, lon1 = map(math.radians, a)
    lat2, lon2 = map(math.radians, b)
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    )
    h = min(1.0, max(0.0, h))
    return 2.0 * EARTH_R_KM * math.asin(math.sqrt(h))


def bearing_deg(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Initial bearing from a to b, degrees clockwise from north, [0, 360)."""
    if a == b:
        return 0.0
    lat1, lon1 = map(math.radians, a)
    lat2, lon2 = map(math.radians, b)
    x = math.sin(lon2 - lon1) * math.cos(lat2)
    y = (
        math.cos(lat1) * math.sin(lat2)
        - math.sin(lat1) * math.cos(lat2) * math.cos(lon2 - lon1)
    )
    return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0


def angle_diff_deg(x: float, y: float) -> float:
    """Smallest absolute difference between two headings, [0, 180]."""
    d = abs((x - y) % 360.0)
    return min(d, 360.0 - d)


def destination(
    lat: float, lon: float, bearing: float, dist_km: float
) -> tuple[float, float]:
    """Move dist_km from (lat, lon) along bearing (degrees)."""
    d = dist_km / EARTH_R_KM
    br = math.radians(bearing)
    lat1, lon1 = math.radians(lat), math.radians(lon)
    sin_lat2 = math.sin(lat1) * math.cos(d) + math.cos(lat1) * math.sin(d) * math.cos(br)
    sin_lat2 = min(1.0, max(-1.0, sin_lat2))
    lat2 = math.asin(sin_lat2)
    lon2 = lon1 + math.atan2(
        math.sin(br) * math.sin(d) * math.cos(lat1),
        math.cos(d) - math.sin(lat1) * math.sin(lat2),
    )
    return math.degrees(lat2), _wrap_lon(math.degrees(lon2))


def _normalize_ring(ring: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return unclosed polygon ring vertices, validating at least 3 vertices."""
    if len(ring) >= 2 and ring[0] == ring[-1]:
        ring = ring[:-1]
    if len(ring) < 3:
        raise ValueError(f"Polygon ring requires at least 3 distinct vertices, got {len(ring)}")
    return ring


def _point_to_segment_dist_xy(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    if denom == 0.0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _point_on_segment_xy(
    px: float, py: float, ax: float, ay: float, bx: float, by: float,
    tol: float = _BOUNDARY_TOL_KM,
) -> bool:
    return _point_to_segment_dist_xy(px, py, ax, ay, bx, by) <= tol


def _segment_intersection_t(
    ax: float, ay: float, bx: float, by: float,
    cx: float, cy: float, dx: float, dy: float,
    tol: float = _BOUNDARY_TOL_KM,
) -> float | None:
    """Return earliest parameter t in [0, 1] where AB intersects CD, else None."""
    rx, ry = bx - ax, by - ay
    sx, sy = dx - cx, dy - cy
    denom = rx * sy - ry * sx
    qpx, qpy = cx - ax, cy - ay
    if abs(denom) <= 1e-12:
        # Parallel or collinear: check distance / endpoint overlap.
        cross = qpx * ry - qpy * rx
        r_len = math.hypot(rx, ry)
        if r_len == 0.0:
            return 0.0 if _point_on_segment_xy(ax, ay, cx, cy, dx, dy, tol) else None
        if abs(cross) > tol * r_len:
            return None
        r2 = rx * rx + ry * ry
        t0 = (qpx * rx + qpy * ry) / r2
        t1 = ((dx - ax) * rx + (dy - ay) * ry) / r2
        lo, hi = min(t0, t1), max(t0, t1)
        if hi < -tol / r_len or lo > 1.0 + tol / r_len:
            return None
        return max(0.0, min(1.0, lo))
    t = (qpx * sy - qpy * sx) / denom
    u = (qpx * ry - qpy * rx) / denom
    if -1e-10 <= t <= 1.0 + 1e-10 and -1e-10 <= u <= 1.0 + 1e-10:
        return max(0.0, min(1.0, t))
    return None


def _point_in_ring(
    lat: float, lon: float, ring: list[tuple[float, float]],
    *, include_boundary: bool = True,
) -> bool:
    """Ray-casting in local tangent-plane coordinates with deterministic boundary handling."""
    verts = _normalize_ring(ring)
    xy = [_to_local_xy(vlat, vlon, lat, lon) for vlat, vlon in verts]
    n = len(xy)
    if include_boundary:
        for i in range(n):
            ax, ay = xy[i]
            bx, by = xy[(i + 1) % n]
            if _point_on_segment_xy(0.0, 0.0, ax, ay, bx, by):
                return True
    else:
        for i in range(n):
            ax, ay = xy[i]
            bx, by = xy[(i + 1) % n]
            if _point_on_segment_xy(0.0, 0.0, ax, ay, bx, by):
                return False
    inside = False
    for i in range(n):
        xi, yi = xy[i]
        xj, yj = xy[(i + 1) % n]
        if (xi > 0.0) != (xj > 0.0):
            y_at = yi + (0.0 - xi) * (yj - yi) / (xj - xi)
            if y_at > 0.0:
                inside = not inside
    return inside


def point_in_polygon(
    lat: float,
    lon: float,
    polygon: list[tuple[float, float]],
    *,
    include_boundary: bool = True,
    holes: list[list[tuple[float, float]]] | None = None,
) -> bool:
    """Test whether (lat, lon) lies inside a polygon (with optional holes).

    Uses a local tangent-plane projection and deterministic boundary checks.
    Points on the outer boundary follow ``include_boundary``; points strictly
    inside any hole are excluded (hole boundaries count as part of the zone
    when ``include_boundary=True``).
    """
    if not _point_in_ring(lat, lon, polygon, include_boundary=include_boundary):
        return False
    if holes:
        for hole in holes:
            if _point_in_ring(lat, lon, hole, include_boundary=not include_boundary):
                return False
    return True


def distance_to_polygon_km(
    lat: float,
    lon: float,
    polygon: list[tuple[float, float]],
    *,
    holes: list[list[tuple[float, float]]] | None = None,
) -> float:
    """Approximate minimum distance in km from (lat, lon) to a polygon (0.0 if inside)."""
    if point_in_polygon(lat, lon, polygon, include_boundary=True, holes=holes):
        return 0.0
    rings = [polygon, *(holes or [])]
    best = math.inf
    for ring in rings:
        verts = _normalize_ring(ring)
        xy = [_to_local_xy(vlat, vlon, lat, lon) for vlat, vlon in verts]
        n = len(xy)
        for i in range(n):
            ax, ay = xy[i]
            bx, by = xy[(i + 1) % n]
            d = _point_to_segment_dist_xy(0.0, 0.0, ax, ay, bx, by)
            if d < best:
                best = d
    return best


def zone_crossing_fraction(
    a: tuple[float, float],
    b: tuple[float, float],
    polygon: list[tuple[float, float]],
    *,
    holes: list[list[tuple[float, float]]] | None = None,
) -> float | None:
    """Return earliest fraction s in [0, 1] where segment a->b enters polygon, else None."""
    if point_in_polygon(a[0], a[1], polygon, include_boundary=True, holes=holes):
        return 0.0
    ref_lat = 0.5 * (a[0] + b[0])
    ref_lon = _wrap_lon(a[1] + 0.5 * _wrap_dlon(b[1] - a[1]))
    ax, ay = _to_local_xy(a[0], a[1], ref_lat, ref_lon)
    bx, by = _to_local_xy(b[0], b[1], ref_lat, ref_lon)
    verts = _normalize_ring(polygon)
    xy = [_to_local_xy(vlat, vlon, ref_lat, ref_lon) for vlat, vlon in verts]
    n = len(xy)
    earliest: float | None = None
    for i in range(n):
        cx, cy = xy[i]
        dx, dy = xy[(i + 1) % n]
        t = _segment_intersection_t(ax, ay, bx, by, cx, cy, dx, dy)
        if t is not None and (earliest is None or t < earliest):
            earliest = t
    if earliest is not None:
        return earliest
    if point_in_polygon(b[0], b[1], polygon, include_boundary=True, holes=holes):
        return 1.0
    # Handle a segment starting strictly inside a hole and exiting to the solid band.
    if holes:
        for hole in holes:
            if _point_in_ring(a[0], a[1], hole, include_boundary=False):
                hverts = _normalize_ring(hole)
                hxy = [_to_local_xy(vlat, vlon, ref_lat, ref_lon) for vlat, vlon in hverts]
                m = len(hxy)
                for i in range(m):
                    cx, cy = hxy[i]
                    dx, dy = hxy[(i + 1) % m]
                    t = _segment_intersection_t(ax, ay, bx, by, cx, cy, dx, dy)
                    if t is not None and (earliest is None or t < earliest):
                        earliest = t
    return earliest


def segment_intersects_polygon(
    a: tuple[float, float],
    b: tuple[float, float],
    polygon: list[tuple[float, float]],
    *,
    holes: list[list[tuple[float, float]]] | None = None,
) -> bool:
    """True if great-circle-like local segment a->b touches or enters polygon."""
    return zone_crossing_fraction(a, b, polygon, holes=holes) is not None


# ---------------------------------------------------------------- data model
@dataclass
class Ping:
    mmsi: str
    t_min: float          # minutes since scene start
    lat: float
    lon: float
    sog_kn: float         # speed over ground, knots
    cog_deg: float        # course over ground, degrees


@dataclass
class Zone:
    name: str
    kind: str             # "protected" | "port"
    polygon: list[tuple[float, float]]
    risk: float = 0.0     # ports only: fictional biosecurity risk 0..1
    holes: list[list[tuple[float, float]]] = field(default_factory=list)

    def contains(self, lat: float, lon: float, *, include_boundary: bool = True) -> bool:
        return point_in_polygon(
            lat, lon, self.polygon, include_boundary=include_boundary, holes=self.holes
        )

    def distance_km(self, lat: float, lon: float) -> float:
        return distance_to_polygon_km(lat, lon, self.polygon, holes=self.holes)

    def contains_or_within(self, lat: float, lon: float, buffer_km: float = 0.0) -> bool:
        if buffer_km <= 0.0:
            return self.contains(lat, lon)
        return self.distance_km(lat, lon) <= buffer_km

    def crossing_fraction(
        self, a: tuple[float, float], b: tuple[float, float], buffer_km: float = 0.0
    ) -> float | None:
        if buffer_km <= 0.0:
            return zone_crossing_fraction(a, b, self.polygon, holes=self.holes)
        if self.contains_or_within(a[0], a[1], buffer_km):
            return 0.0
        frac = zone_crossing_fraction(a, b, self.polygon, holes=self.holes)
        if frac is not None:
            return frac
        # Sample segment endpoints / midpoint proximity for buffer crossings.
        if self.contains_or_within(b[0], b[1], buffer_km):
            return 1.0
        # Local edge-to-segment distance check approximated with fine sampling.
        dist_ab = haversine_km(a, b)
        steps = max(4, min(64, int(math.ceil(dist_ab / max(buffer_km * 0.5, 0.25)))))
        for i in range(1, steps):
            s = i / steps
            lat = a[0] + s * (b[0] - a[0])
            lon = _wrap_lon(a[1] + s * _wrap_dlon(b[1] - a[1]))
            if self.distance_km(lat, lon) <= buffer_km:
                return s
        return None


@dataclass
class VesselTrack:
    mmsi: str
    scenario: str                       # ground-truth label (synthetic only)
    pings: list[Ping] = field(default_factory=list)
    last_port: str | None = None        # declared previous port (synthetic)
    days_since_hull_clean: float = 30.0


@dataclass(frozen=True)
class DetectorConfig:
    """Explicit, serializable rule thresholds for all trajectory detectors."""
    use_segment_crossing: bool = True
    geofence_buffer_km: float = 0.0
    loiter_max_speed_kn: float = 1.5
    loiter_min_minutes: float = 40.0
    loiter_max_gap_min: float = 45.0
    loiter_max_radius_km: float = 2.0
    loiter_use_implied_speed: bool = True
    speed_jump_kn: float = 8.0
    speed_min_rate_kn_per_min: float = 0.5
    speed_min_kn: float = 3.0
    heading_turn_deg: float = 70.0
    heading_min_rate_deg_per_min: float = 4.0
    heading_min_speed_kn: float = 3.0
    gap_min_minutes: float = 45.0
    gap_require_protected_crossing: bool = False
    kinematic_max_feasible_kn: float = 35.0
    kinematic_speed_diff_kn: float = 12.0
    kinematic_min_dt_min: float = 1.0


def sort_pings(pings: list[Ping]) -> list[Ping]:
    """Return a time-sorted copy of pings without mutating the input list."""
    return sorted(pings, key=lambda p: p.t_min)


# Fictional scene: a marine reserve, two ports (one high-risk), open water.
PROTECTED = Zone(
    "Fictional Marine Reserve",
    "protected",
    [(-36.80, 174.90), (-36.80, 175.00), (-36.90, 175.00), (-36.90, 174.90)],
)
PORT_HIGH = Zone(
    "Port Kestrel (fictional, high-risk)",
    "port",
    [(-36.95, 174.70), (-36.95, 174.78), (-37.02, 174.78), (-37.02, 174.70)],
    risk=0.9,
)
PORT_LOW = Zone(
    "Port Heron (fictional, low-risk)",
    "port",
    [(-36.70, 174.70), (-36.70, 174.78), (-36.77, 174.78), (-36.77, 174.70)],
    risk=0.2,
)
ZONES = [PROTECTED, PORT_HIGH, PORT_LOW]


# ---------------------------------------------------------------- synthetic data
def _jitter_lat_lon(
    rng: random.Random, lat: float, lon: float, jitter_km: float
) -> tuple[float, float]:
    if jitter_km <= 0.0:
        return lat, lon
    dlat = rng.uniform(-jitter_km, jitter_km) / KM_PER_DEG_LAT
    dlon = rng.uniform(-jitter_km, jitter_km) / km_per_deg_lon(lat)
    return lat + dlat, _wrap_lon(lon + dlon)


def _track(
    rng: random.Random,
    mmsi: str,
    scenario: str,
    waypoints: list[tuple[float, float]],
    speed_kn: float,
    last_port: str | None,
    hull_days: float,
    jitter_km: float = 0.05,
    step_min: float = 10.0,
    loiter_at: int | None = None,
    loiter_steps: int = 0,
    loiter_sog_kn: float = 0.6,
    speed_profile: list[float] | None = None,
) -> VesselTrack:
    """Sail through waypoints at speed_kn, emitting a ping every step_min."""
    track = VesselTrack(
        mmsi, scenario, last_port=last_port, days_since_hull_clean=hull_days
    )
    t = 0.0
    pos = waypoints[0]
    seg = 0
    speeds = speed_profile or []
    step_idx = 0
    loiter_done = False

    def emit_loiter(anchor: tuple[float, float]) -> None:
        nonlocal t, loiter_done
        loiter_done = True
        cur_lat, cur_lon = anchor
        for _ in range(loiter_steps):
            t += step_min
            cur_lat += rng.uniform(-0.002, 0.002)
            cur_lon += rng.uniform(-0.002, 0.002)
            track.pings.append(
                Ping(mmsi, t, cur_lat, cur_lon, loiter_sog_kn, rng.uniform(0, 360))
            )

    while seg < len(waypoints) - 1:
        target = waypoints[seg + 1]
        dist = haversine_km(pos, target)
        sog = speeds[min(step_idx, len(speeds) - 1)] if speeds else speed_kn
        step_km = sog * KNOT_KMH * step_min / 60.0
        cog = bearing_deg(pos, target)
        lat, lon = _jitter_lat_lon(rng, pos[0], pos[1], jitter_km)
        track.pings.append(Ping(mmsi, t, lat, lon, sog, cog))

        if (
            loiter_steps > 0
            and not loiter_done
            and loiter_at is None
            and PROTECTED.contains(pos[0], pos[1])
        ):
            emit_loiter((lat, lon))

        if dist <= step_km:
            pos = target
            seg += 1
            if loiter_steps > 0 and not loiter_done and loiter_at == seg:
                t += step_min
                wlat, wlon = _jitter_lat_lon(rng, pos[0], pos[1], jitter_km)
                track.pings.append(Ping(mmsi, t, wlat, wlon, loiter_sog_kn, cog))
                emit_loiter((wlat, wlon))
        else:
            pos = destination(pos[0], pos[1], cog, step_km)
        t += step_min
        step_idx += 1
        if step_idx > 500:
            break

    last = track.pings[-1] if track.pings else None
    track.pings.append(
        Ping(
            mmsi,
            t,
            waypoints[-1][0],
            waypoints[-1][1],
            last.sog_kn if last else 0.0,
            last.cog_deg if last else 0.0,
        )
    )
    return track


def generate_scene(seed: int = 42, n_per_scenario: int = 12) -> list[VesselTrack]:
    """Deterministic labelled standard synthetic scene (8 scenarios).

    Scenarios (ground truth):
      normal_transit   - sails past the reserve, never enters
      incursion        - crosses the protected area
      loitering        - stops/drifts inside the protected area
      speed_anomaly    - transits legally but with abrupt speed jumps
      heading_anomaly  - transits legally with a sharp course reversal/turn
      dark_gap         - AIS blackout crossing the protected area
      high_risk_port   - arrives from the fictional high-risk port, old hull
      low_risk_port    - arrives from the fictional low-risk port, clean hull
    """
    rng = random.Random(seed)
    tracks: list[VesselTrack] = []
    counter = 0

    def mmsi() -> str:
        nonlocal counter
        counter += 1
        return f"512{counter:06d}"

    for _ in range(n_per_scenario):
        off = rng.uniform(-0.02, 0.02)
        tracks.append(
            _track(
                rng, mmsi(), "normal_transit",
                [(-36.75 + off, 174.80), (-36.75 + off, 175.10)],
                rng.uniform(8, 12), PORT_LOW.name, rng.uniform(10, 60),
            )
        )
        tracks.append(
            _track(
                rng, mmsi(), "incursion",
                [(-36.85 + off, 174.82), (-36.85 + off, 175.08)],
                rng.uniform(6, 10), PORT_LOW.name, rng.uniform(10, 60),
            )
        )
        tracks.append(
            _track(
                rng, mmsi(), "loitering",
                [(-36.85 + off, 174.82), (-36.85 + off, 174.95), (-36.85 + off, 175.08)],
                rng.uniform(6, 9), PORT_LOW.name, rng.uniform(10, 60),
                loiter_at=1, loiter_steps=8,
            )
        )
        base = rng.uniform(8, 10)
        profile = [base] * 4 + [base + 14] * 2 + [base] * 3 + [base - 5] * 2 + [base] * 6
        tracks.append(
            _track(
                rng, mmsi(), "speed_anomaly",
                [(-36.72 + off, 174.80), (-36.72 + off, 175.10)],
                base, PORT_LOW.name, rng.uniform(10, 60), speed_profile=profile,
            )
        )
        tracks.append(
            _track(
                rng, mmsi(), "heading_anomaly",
                [(-36.71 + off, 174.82), (-36.71 + off, 174.94), (-36.60 + off, 174.94)],
                rng.uniform(8, 11), PORT_LOW.name, rng.uniform(10, 60),
            )
        )
        # Dark gap: explicit blackout crossing the reserve between t=10 and t=80.
        gap_track = VesselTrack(
            mmsi(), "dark_gap", last_port=PORT_LOW.name,
            days_since_hull_clean=rng.uniform(10, 60),
        )
        gap_lat = -36.85 + off
        for t_min, lon in [(0.0, 174.83), (10.0, 174.87), (80.0, 175.03), (90.0, 175.07)]:
            lat_j, lon_j = _jitter_lat_lon(rng, gap_lat, lon, 0.05)
            gap_track.pings.append(Ping(gap_track.mmsi, t_min, lat_j, lon_j, 7.5, 90.0))
        tracks.append(gap_track)

        tracks.append(
            _track(
                rng, mmsi(), "high_risk_port",
                [(-36.98, 174.74), (-36.94 + off, 174.85), (-36.93 + off, 175.08)],
                rng.uniform(7, 10), PORT_HIGH.name, rng.uniform(300, 700),
            )
        )
        tracks.append(
            _track(
                rng, mmsi(), "low_risk_port",
                [(-36.735, 174.74), (-36.74 + off, 174.90), (-36.74 + off, 175.08)],
                rng.uniform(7, 10), PORT_LOW.name, rng.uniform(5, 40),
            )
        )
    return tracks


def generate_heldout_scene(seed: int = 2026, n_per_case: int = 10) -> list[VesselTrack]:
    """Held-out labelled synthetic stress-test scene (12 cases).

    Uses a different seed and distinct edge-case geometries/hard negatives
    that were NOT used to tune default thresholds:
      near_miss_boundary      - transits ~0.25 km north of reserve (neg: incursion)
      corner_cut_sparse       - pings outside reserve, segment clips NW corner
                                (pos: incursion)
      brief_slow_stop         - 20 min slow stop inside reserve (pos: incursion,
                                neg: loitering)
      borderline_loiter       - 50 min slow drift inside reserve (pos: incursion,
                                loitering)
      spoofed_sog_loiter      - stationary drift inside reserve reporting 14 kn
                                (pos: incursion, loitering, kinematic_anomaly)
      gradual_acceleration    - +4 kn/10 min ramp (neg: speed_anomaly, kinematic)
      abrupt_speed_spike      - +11 kn jump in 10 min (pos: speed_anomaly)
      gradual_course_turn     - 30 deg/10 min smooth arc (neg: heading_anomaly)
      sharp_evasive_turn      - 90 deg turn in 10 min (pos: heading_anomaly)
      dark_crossing_gap       - 65 min blackout crossing reserve (pos: gap, incursion)
      benign_sparse_open      - 35 min reporting interval open water (neg: gap)
      teleport_glitch         - single 20 km jump with normal SOG (pos: kinematic)
    """
    rng = random.Random(seed)
    tracks: list[VesselTrack] = []
    counter = 0

    def mmsi() -> str:
        nonlocal counter
        counter += 1
        return f"599{counter:06d}"

    for _ in range(n_per_case):
        # 1. Near-miss boundary (~0.25 km north of -36.80)
        lat_nm = -36.80 + rng.uniform(0.0018, 0.0032)
        tracks.append(
            _track(
                rng, mmsi(), "near_miss_boundary",
                [(lat_nm, 174.84), (lat_nm, 175.06)],
                rng.uniform(7, 10), PORT_LOW.name, rng.uniform(10, 50),
                jitter_km=0.02,
            )
        )

        # 2. Corner cut sparse: NW corner of PROTECTED is (-36.80, 174.90).
        # Straight segment from (-36.82, 174.88) to (-36.78, 174.94) cuts inside.
        cc = VesselTrack(mmsi(), "corner_cut_sparse", last_port=PORT_LOW.name)
        jitter = rng.uniform(-0.002, 0.002)
        cc_pts = [
            (0.0, -36.84 + jitter, 174.86),
            (25.0, -36.82 + jitter, 174.88),
            (50.0, -36.78 + jitter, 174.94),
            (75.0, -36.76 + jitter, 174.97),
        ]
        cog = bearing_deg((cc_pts[1][1], cc_pts[1][2]), (cc_pts[2][1], cc_pts[2][2]))
        for t_min, lat, lon in cc_pts:
            cc.pings.append(Ping(cc.mmsi, t_min, lat, lon, 9.5, cog))
        tracks.append(cc)

        # 3. Brief slow stop inside reserve (20 min slow < 40 min threshold)
        tracks.append(
            _track(
                rng, mmsi(), "brief_slow_stop",
                [(-36.84, 174.85), (-36.84, 174.95), (-36.84, 175.05)],
                rng.uniform(7, 9), PORT_LOW.name, rng.uniform(10, 60),
                loiter_at=1, loiter_steps=2, loiter_sog_kn=0.6,
            )
        )

        # 4. Borderline loiter (~50 min slow inside reserve)
        tracks.append(
            _track(
                rng, mmsi(), "borderline_loiter",
                [(-36.86, 174.85), (-36.86, 174.95), (-36.86, 175.05)],
                rng.uniform(7, 9), PORT_LOW.name, rng.uniform(20, 80),
                loiter_at=1, loiter_steps=5, loiter_sog_kn=0.7,
            )
        )

        # 5. Spoofed SOG loiter (stationary inside reserve, reports 14 kn)
        sp = VesselTrack(mmsi(), "spoofed_sog_loiter", last_port=PORT_LOW.name)
        sp_lat, sp_lon = -36.85 + rng.uniform(-0.01, 0.01), 174.95 + rng.uniform(-0.01, 0.01)
        for i in range(7):
            jlat, jlon = _jitter_lat_lon(rng, sp_lat, sp_lon, 0.04)
            sp.pings.append(Ping(sp.mmsi, i * 10.0, jlat, jlon, 14.0, 90.0))
        tracks.append(sp)

        # 6. Gradual acceleration (+4 kn per 10 min step, well below jump & rate)
        ga = VesselTrack(mmsi(), "gradual_acceleration", last_port=PORT_LOW.name)
        pos = (-36.68 + rng.uniform(-0.01, 0.01), 174.80)
        ga_speeds = [6.0, 10.0, 14.0, 18.0, 22.0, 20.0, 16.0, 12.0]
        for i, spd in enumerate(ga_speeds):
            lat_j, lon_j = _jitter_lat_lon(rng, pos[0], pos[1], 0.03)
            ga.pings.append(Ping(ga.mmsi, i * 10.0, lat_j, lon_j, spd, 90.0))
            pos = destination(pos[0], pos[1], 90.0, spd * KNOT_KMH * 10.0 / 60.0)
        tracks.append(ga)

        # 7. Abrupt speed spike (+11 kn in 10 min)
        ab = VesselTrack(mmsi(), "abrupt_speed_spike", last_port=PORT_LOW.name)
        pos = (-36.66 + rng.uniform(-0.01, 0.01), 174.80)
        jump = rng.uniform(10.0, 13.0)
        ab_speeds = [8.0, 8.0, 8.0 + jump, 8.0 + jump, 8.0, 8.0]
        for i, spd in enumerate(ab_speeds):
            lat_j, lon_j = _jitter_lat_lon(rng, pos[0], pos[1], 0.03)
            ab.pings.append(Ping(ab.mmsi, i * 10.0, lat_j, lon_j, spd, 90.0))
            pos = destination(pos[0], pos[1], 90.0, spd * KNOT_KMH * 10.0 / 60.0)
        tracks.append(ab)

        # 8. Gradual course turn (30 deg per 10 min step, total 120 deg)
        gt = VesselTrack(mmsi(), "gradual_course_turn", last_port=PORT_LOW.name)
        pos = (-36.64 + rng.uniform(-0.01, 0.01), 174.82)
        cog = 90.0
        for i in range(6):
            lat_j, lon_j = _jitter_lat_lon(rng, pos[0], pos[1], 0.03)
            gt.pings.append(Ping(gt.mmsi, i * 10.0, lat_j, lon_j, 9.0, cog % 360.0))
            pos = destination(pos[0], pos[1], cog % 360.0, 9.0 * KNOT_KMH * 10.0 / 60.0)
            cog += 30.0
        tracks.append(gt)

        # 9. Sharp evasive turn (~85-105 deg in one 10 min step)
        sh = VesselTrack(mmsi(), "sharp_evasive_turn", last_port=PORT_LOW.name)
        pos = (-36.62 + rng.uniform(-0.01, 0.01), 174.82)
        turn = rng.uniform(85.0, 105.0)
        for i, c in enumerate([90.0, 90.0, (90.0 - turn) % 360.0, (90.0 - turn) % 360.0]):
            lat_j, lon_j = _jitter_lat_lon(rng, pos[0], pos[1], 0.03)
            sh.pings.append(Ping(sh.mmsi, i * 10.0, lat_j, lon_j, 9.5, c))
            pos = destination(pos[0], pos[1], c, 9.5 * KNOT_KMH * 10.0 / 60.0)
        tracks.append(sh)

        # 10. Dark crossing gap (65 min blackout straight across reserve)
        dg = VesselTrack(mmsi(), "dark_crossing_gap", last_port=PORT_LOW.name)
        d_lat = -36.85 + rng.uniform(-0.02, 0.02)
        for t_min, lon in [(0.0, 174.84), (10.0, 174.88), (75.0, 175.02), (85.0, 175.06)]:
            lat_j, lon_j = _jitter_lat_lon(rng, d_lat, lon, 0.03)
            dg.pings.append(Ping(dg.mmsi, t_min, lat_j, lon_j, 6.5, 90.0))
        tracks.append(dg)

        # 11. Benign sparse open-water pings (35 min interval < 45 min threshold)
        bs = VesselTrack(mmsi(), "benign_sparse_open", last_port=PORT_LOW.name)
        b_lat = -36.60 + rng.uniform(-0.01, 0.01)
        pos = (b_lat, 174.80)
        for i in range(4):
            lat_j, lon_j = _jitter_lat_lon(rng, pos[0], pos[1], 0.03)
            bs.pings.append(Ping(bs.mmsi, i * 35.0, lat_j, lon_j, 9.0, 90.0))
            pos = destination(pos[0], pos[1], 90.0, 9.0 * KNOT_KMH * 35.0 / 60.0)
        tracks.append(bs)

        # 12. Teleport glitch (one ping jumped ~20 km north far from reserve)
        tp = VesselTrack(mmsi(), "teleport_glitch", last_port=PORT_LOW.name)
        t_lat = -36.55 + rng.uniform(-0.01, 0.01)
        pos = (t_lat, 174.80)
        for i in range(5):
            if i == 2:
                gl_lat, gl_lon = destination(pos[0], pos[1], 0.0, rng.uniform(18.0, 24.0))
                tp.pings.append(Ping(tp.mmsi, i * 10.0, gl_lat, gl_lon, 9.0, 90.0))
            else:
                lat_j, lon_j = _jitter_lat_lon(rng, pos[0], pos[1], 0.03)
                tp.pings.append(Ping(tp.mmsi, i * 10.0, lat_j, lon_j, 9.0, 90.0))
            pos = destination(pos[0], pos[1], 90.0, 9.0 * KNOT_KMH * 10.0 / 60.0)
        tracks.append(tp)

    return tracks


# ---------------------------------------------------------------- detection
@dataclass
class Event:
    mmsi: str
    kind: str             # incursion | loitering | speed_anomaly | heading_anomaly | gap_anomaly | kinematic_anomaly
    t_min: float
    detail: str
    metadata: dict[str, float | str | bool] = field(default_factory=dict)


def detect_incursions(
    track: VesselTrack,
    zones: list[Zone] = ZONES,
    *,
    use_segment_crossing: bool = True,
    buffer_km: float = 0.0,
) -> list[Event]:
    """Detect protected-zone incursions (one event per contiguous stay or crossing).

    When ``use_segment_crossing=True``, also flags segments whose endpoints
    are both outside the zone if the connecting segment crosses the zone
    (catching corner cuts and AIS blackouts across protected areas).
    """
    events: list[Event] = []
    pings = sort_pings(track.pings)
    if not pings:
        return events

    for zone in zones:
        if zone.kind != "protected":
            continue
        inside_since: float | None = None
        last_inside_t = 0.0
        count = 0
        min_dist = math.inf
        mode = "buffer" if buffer_km > 0.0 else "ping"

        for idx, ping in enumerate(pings):
            in_zone = zone.contains_or_within(ping.lat, ping.lon, buffer_km)
            if in_zone:
                d = zone.distance_km(ping.lat, ping.lon)
                min_dist = min(min_dist, d)
                if inside_since is None:
                    inside_since = ping.t_min
                    count = 0
                    mode = "ping" if zone.contains(ping.lat, ping.lon) else "buffer"
                count += 1
                last_inside_t = ping.t_min
            else:
                if inside_since is not None:
                    dur = last_inside_t - inside_since
                    events.append(
                        Event(
                            track.mmsi,
                            "incursion",
                            inside_since,
                            f"{zone.name}: {count} pings inside ({dur:.0f} min)",
                            {
                                "zone_name": zone.name,
                                "mode": mode,
                                "n_pings": count,
                                "duration_min": round(dur, 2),
                                "exit_t_min": round(last_inside_t, 2),
                                "min_dist_km": round(min_dist, 4),
                            },
                        )
                    )
                    inside_since = None
                    min_dist = math.inf
                if use_segment_crossing and idx > 0:
                    prev = pings[idx - 1]
                    if not zone.contains_or_within(prev.lat, prev.lon, buffer_km):
                        frac = zone.crossing_fraction(
                            (prev.lat, prev.lon), (ping.lat, ping.lon), buffer_km
                        )
                        if frac is not None:
                            t_cross = prev.t_min + frac * (ping.t_min - prev.t_min)
                            dt = ping.t_min - prev.t_min
                            events.append(
                                Event(
                                    track.mmsi,
                                    "incursion",
                                    round(t_cross, 2),
                                    f"{zone.name}: segment crossing between "
                                    f"t={prev.t_min:.0f} and t={ping.t_min:.0f} min",
                                    {
                                        "zone_name": zone.name,
                                        "mode": "segment_crossing",
                                        "n_pings": 0,
                                        "duration_min": round(dt, 2),
                                        "exit_t_min": round(ping.t_min, 2),
                                        "min_dist_km": 0.0,
                                    },
                                )
                            )
        if inside_since is not None:
            dur = last_inside_t - inside_since
            events.append(
                Event(
                    track.mmsi,
                    "incursion",
                    inside_since,
                    f"{zone.name}: {count} pings inside (track ends inside)",
                    {
                        "zone_name": zone.name,
                        "mode": mode,
                        "n_pings": count,
                        "duration_min": round(dur, 2),
                        "exit_t_min": round(last_inside_t, 2),
                        "min_dist_km": round(min_dist, 4),
                    },
                )
            )
    return events


def _cluster_radius_km(pings: list[Ping]) -> float:
    """Maximum distance from the cluster's mean position to any ping in km."""
    if len(pings) <= 1:
        return 0.0
    c_lat = sum(p.lat for p in pings) / len(pings)
    c_lon = sum(p.lon for p in pings) / len(pings)
    return max(haversine_km((c_lat, c_lon), (p.lat, p.lon)) for p in pings)


def _mean_implied_speed_kn(pings: list[Ping]) -> float:
    total_km = 0.0
    total_hr = 0.0
    for prev, cur in zip(pings, pings[1:], strict=False):
        dt_hr = (cur.t_min - prev.t_min) / 60.0
        if dt_hr > 0.0:
            total_km += haversine_km((prev.lat, prev.lon), (cur.lat, cur.lon))
            total_hr += dt_hr
    return (total_km / KNOT_KMH) / total_hr if total_hr > 0.0 else 0.0


def _emit_loiter_if_valid(
    events: list[Event],
    mmsi: str,
    zone: Zone,
    run: list[Ping],
    max_speed_kn: float,
    min_minutes: float,
    max_radius_km: float,
    source: str,
) -> None:
    if len(run) < 2:
        return
    dur = run[-1].t_min - run[0].t_min
    if dur < min_minutes:
        return
    radius_km = _cluster_radius_km(run)
    if radius_km > max_radius_km:
        return
    mean_sog = sum(p.sog_kn for p in run) / len(run)
    implied_kn = _mean_implied_speed_kn(run)
    events.append(
        Event(
            mmsi,
            "loitering",
            run[0].t_min,
            f"{zone.name}: {dur:.0f} min (radius {radius_km:.2f} km, "
            f"{'implied' if source == 'implied_speed' else 'reported'} slow)",
            {
                "zone_name": zone.name,
                "source": source,
                "duration_min": round(dur, 2),
                "n_pings": len(run),
                "radius_km": round(radius_km, 4),
                "mean_sog_kn": round(mean_sog, 2),
                "mean_implied_kn": round(implied_kn, 2),
                "max_speed_kn": max_speed_kn,
            },
        )
    )


def detect_loitering(
    track: VesselTrack,
    zones: list[Zone] = ZONES,
    max_speed_kn: float = 1.5,
    min_minutes: float = 40.0,
    *,
    max_gap_min: float = 45.0,
    max_radius_km: float = 2.0,
    use_implied_speed: bool = True,
) -> list[Event]:
    """Slow, spatially compact stay for >= min_minutes inside a protected zone.

    Breaks runs across gaps > ``max_gap_min`` and rejects wide slow transits
    whose radius exceeds ``max_radius_km``. When ``use_implied_speed=True``,
    also flags stationary drift inside a protected zone even if reported SOG
    is inflated/spoofed.
    """
    events: list[Event] = []
    pings = sort_pings(track.pings)
    if not pings:
        return events

    for zone in zones:
        if zone.kind != "protected":
            continue
        # Pass 1: reported slow SOG inside the zone.
        run: list[Ping] = []
        covered_intervals: list[tuple[float, float]] = []
        for ping in pings:
            slow_inside = ping.sog_kn <= max_speed_kn and zone.contains(ping.lat, ping.lon)
            if slow_inside:
                if run and (ping.t_min - run[-1].t_min) > max_gap_min:
                    before = len(events)
                    _emit_loiter_if_valid(
                        events, track.mmsi, zone, run, max_speed_kn,
                        min_minutes, max_radius_km, "reported_sog",
                    )
                    if len(events) > before:
                        covered_intervals.append((run[0].t_min, run[-1].t_min))
                    run = []
                run.append(ping)
            else:
                if run:
                    before = len(events)
                    _emit_loiter_if_valid(
                        events, track.mmsi, zone, run, max_speed_kn,
                        min_minutes, max_radius_km, "reported_sog",
                    )
                    if len(events) > before:
                        covered_intervals.append((run[0].t_min, run[-1].t_min))
                    run = []
        if run:
            before = len(events)
            _emit_loiter_if_valid(
                events, track.mmsi, zone, run, max_speed_kn,
                min_minutes, max_radius_km, "reported_sog",
            )
            if len(events) > before:
                covered_intervals.append((run[0].t_min, run[-1].t_min))

        # Pass 2: implied slow drift inside the zone (catches spoofed high SOG).
        if use_implied_speed and len(pings) >= 2:
            imp_run: list[Ping] = []
            for prev, cur in zip(pings, pings[1:], strict=False):
                dt_min = cur.t_min - prev.t_min
                in_both = zone.contains(prev.lat, prev.lon) and zone.contains(cur.lat, cur.lon)
                if not in_both or dt_min <= 0.0 or dt_min > max_gap_min:
                    if imp_run:
                        if not _overlaps(imp_run[0].t_min, imp_run[-1].t_min, covered_intervals):
                            _emit_loiter_if_valid(
                                events, track.mmsi, zone, imp_run, max_speed_kn,
                                min_minutes, max_radius_km, "implied_speed",
                            )
                        imp_run = []
                    continue
                implied_kn = haversine_km((prev.lat, prev.lon), (cur.lat, cur.lon)) / (
                    KNOT_KMH * dt_min / 60.0
                )
                if implied_kn <= max_speed_kn:
                    if not imp_run:
                        imp_run = [prev, cur]
                    else:
                        imp_run.append(cur)
                else:
                    if imp_run:
                        if not _overlaps(imp_run[0].t_min, imp_run[-1].t_min, covered_intervals):
                            _emit_loiter_if_valid(
                                events, track.mmsi, zone, imp_run, max_speed_kn,
                                min_minutes, max_radius_km, "implied_speed",
                            )
                        imp_run = []
            if imp_run and not _overlaps(imp_run[0].t_min, imp_run[-1].t_min, covered_intervals):
                _emit_loiter_if_valid(
                    events, track.mmsi, zone, imp_run, max_speed_kn,
                    min_minutes, max_radius_km, "implied_speed",
                )
    return events


def _overlaps(start: float, end: float, intervals: list[tuple[float, float]]) -> bool:
    return any(not (end < a or start > b) for a, b in intervals)


def detect_speed_anomalies(
    track: VesselTrack,
    jump_kn: float = 8.0,
    min_speed_kn: float = 3.0,
    *,
    min_rate_kn_per_min: float = 0.5,
) -> list[Event]:
    """Abrupt SOG change between consecutive pings while underway.

    Requires both pings >= ``min_speed_kn``, ``abs(dv) >= jump_kn``, and
    acceleration rate ``abs(dv) / dt_min >= min_rate_kn_per_min``.
    """
    events: list[Event] = []
    pings = sort_pings(track.pings)
    for prev, cur in zip(pings, pings[1:], strict=False):
        dt = cur.t_min - prev.t_min
        if dt <= 0.0:
            continue
        if prev.sog_kn < min_speed_kn or cur.sog_kn < min_speed_kn:
            continue
        dv = abs(cur.sog_kn - prev.sog_kn)
        rate = dv / dt
        if dv >= jump_kn and rate >= min_rate_kn_per_min:
            events.append(
                Event(
                    track.mmsi,
                    "speed_anomaly",
                    cur.t_min,
                    f"SOG {prev.sog_kn:.1f} -> {cur.sog_kn:.1f} kn ({rate:.2f} kn/min)",
                    {
                        "prev_sog_kn": round(prev.sog_kn, 2),
                        "cur_sog_kn": round(cur.sog_kn, 2),
                        "delta_kn": round(cur.sog_kn - prev.sog_kn, 2),
                        "dt_min": round(dt, 2),
                        "rate_kn_per_min": round(rate, 3),
                    },
                )
            )
    return events


def detect_heading_anomalies(
    track: VesselTrack,
    turn_deg: float = 70.0,
    min_speed_kn: float = 3.0,
    *,
    min_rate_deg_per_min: float = 4.0,
) -> list[Event]:
    """Sharp course change while underway (excludes slow drift and gradual arcs).

    Requires both pings >= ``min_speed_kn``, heading change >= ``turn_deg``,
    and turn rate ``turn / dt_min >= min_rate_deg_per_min``.
    """
    events: list[Event] = []
    pings = sort_pings(track.pings)
    for prev, cur in zip(pings, pings[1:], strict=False):
        dt = cur.t_min - prev.t_min
        if dt <= 0.0:
            continue
        if prev.sog_kn < min_speed_kn or cur.sog_kn < min_speed_kn:
            continue
        turn = angle_diff_deg(prev.cog_deg, cur.cog_deg)
        rate = turn / dt
        if turn >= turn_deg and rate >= min_rate_deg_per_min:
            events.append(
                Event(
                    track.mmsi,
                    "heading_anomaly",
                    cur.t_min,
                    f"COG {prev.cog_deg:.0f} -> {cur.cog_deg:.0f} deg ({rate:.1f} deg/min)",
                    {
                        "prev_cog_deg": round(prev.cog_deg, 2),
                        "cur_cog_deg": round(cur.cog_deg, 2),
                        "turn_deg": round(turn, 2),
                        "dt_min": round(dt, 2),
                        "rate_deg_per_min": round(rate, 3),
                    },
                )
            )
    return events


def detect_gap_anomalies(
    track: VesselTrack,
    zones: list[Zone] = ZONES,
    min_gap_min: float = 45.0,
    *,
    require_protected_crossing: bool = False,
) -> list[Event]:
    """Detect reporting blackouts (dt >= min_gap_min) and flag protected crossings."""
    events: list[Event] = []
    pings = sort_pings(track.pings)
    protected = [z for z in zones if z.kind == "protected"]
    for prev, cur in zip(pings, pings[1:], strict=False):
        dt = cur.t_min - prev.t_min
        if dt < min_gap_min:
            continue
        crosses = any(
            z.crossing_fraction((prev.lat, prev.lon), (cur.lat, cur.lon)) is not None
            for z in protected
        )
        if require_protected_crossing and not crosses:
            continue
        gap_km = haversine_km((prev.lat, prev.lon), (cur.lat, cur.lon))
        suffix = " (crosses protected zone)" if crosses else ""
        events.append(
            Event(
                track.mmsi,
                "gap_anomaly",
                cur.t_min,
                f"Reporting gap {dt:.0f} min, {gap_km:.1f} km{suffix}",
                {
                    "gap_start_min": round(prev.t_min, 2),
                    "gap_min": round(dt, 2),
                    "gap_km": round(gap_km, 3),
                    "crosses_protected": crosses,
                },
            )
        )
    return events


def detect_kinematic_anomalies(
    track: VesselTrack,
    max_feasible_kn: float = 35.0,
    speed_diff_kn: float = 12.0,
    *,
    min_dt_min: float = 1.0,
) -> list[Event]:
    """Detect impossible implied speeds or large implied-vs-reported SOG mismatches.

    Intended as a data-integrity / spoofing signal (separate from biosecurity
    risk scoring so noisy GPS pings do not inflate environmental risk).
    """
    events: list[Event] = []
    pings = sort_pings(track.pings)
    for prev, cur in zip(pings, pings[1:], strict=False):
        dt = cur.t_min - prev.t_min
        if dt < min_dt_min:
            continue
        dist_km = haversine_km((prev.lat, prev.lon), (cur.lat, cur.lon))
        implied_kn = dist_km / (KNOT_KMH * dt / 60.0)
        mean_reported_kn = 0.5 * (prev.sog_kn + cur.sog_kn)
        diff_kn = abs(implied_kn - mean_reported_kn)
        if implied_kn > max_feasible_kn or diff_kn >= speed_diff_kn:
            reason = "impossible_speed" if implied_kn > max_feasible_kn else "sog_mismatch"
            events.append(
                Event(
                    track.mmsi,
                    "kinematic_anomaly",
                    cur.t_min,
                    f"Implied {implied_kn:.1f} kn vs reported {mean_reported_kn:.1f} kn ({reason})",
                    {
                        "reason": reason,
                        "implied_kn": round(implied_kn, 2),
                        "reported_mean_kn": round(mean_reported_kn, 2),
                        "diff_kn": round(diff_kn, 2),
                        "dist_km": round(dist_km, 3),
                        "dt_min": round(dt, 2),
                    },
                )
            )
    return events


def detect_all(
    track: VesselTrack,
    zones: list[Zone] = ZONES,
    config: DetectorConfig | None = None,
) -> list[Event]:
    """Run all configured rule-based detectors and return events ordered by time."""
    cfg = config or DetectorConfig()
    events = (
        detect_incursions(
            track,
            zones=zones,
            use_segment_crossing=cfg.use_segment_crossing,
            buffer_km=cfg.geofence_buffer_km,
        )
        + detect_loitering(
            track,
            zones=zones,
            max_speed_kn=cfg.loiter_max_speed_kn,
            min_minutes=cfg.loiter_min_minutes,
            max_gap_min=cfg.loiter_max_gap_min,
            max_radius_km=cfg.loiter_max_radius_km,
            use_implied_speed=cfg.loiter_use_implied_speed,
        )
        + detect_speed_anomalies(
            track,
            jump_kn=cfg.speed_jump_kn,
            min_speed_kn=cfg.speed_min_kn,
            min_rate_kn_per_min=cfg.speed_min_rate_kn_per_min,
        )
        + detect_heading_anomalies(
            track,
            turn_deg=cfg.heading_turn_deg,
            min_speed_kn=cfg.heading_min_speed_kn,
            min_rate_deg_per_min=cfg.heading_min_rate_deg_per_min,
        )
        + detect_gap_anomalies(
            track,
            zones=zones,
            min_gap_min=cfg.gap_min_minutes,
            require_protected_crossing=cfg.gap_require_protected_crossing,
        )
        + detect_kinematic_anomalies(
            track,
            max_feasible_kn=cfg.kinematic_max_feasible_kn,
            speed_diff_kn=cfg.kinematic_speed_diff_kn,
            min_dt_min=cfg.kinematic_min_dt_min,
        )
    )
    return sorted(events, key=lambda e: (e.t_min, e.kind))


# ---------------------------------------------------------------- risk scoring
def biosecurity_risk(
    track: VesselTrack,
    zones: list[Zone] = ZONES,
    config: DetectorConfig | None = None,
    events: list[Event] | None = None,
) -> tuple[float, dict[str, float]]:
    """Transparent additive score in [0, 100] with per-rule breakdown.

    Rules (max points, summing to 100.0):
      previous_port       : 35 x previous port fictional risk rating
      hull_age            : 22 x clamp(days_since_hull_clean, 0, 730) / 730
      incursion           : 18 if protected-area incursion detected
      loitering           :  9 if protected-area loitering detected
      speed_anomaly       :  4 if speed anomaly detected
      heading_anomaly     :  3 if heading anomaly detected
      gap_anomaly         :  4 if reporting gap detected
      port_visit_in_track :  5 x highest risk rating of any port zone visited

    Note: ``kinematic_anomaly`` is intentionally excluded because it flags
    data-integrity / GPS-glitch / spoofing artifacts rather than biosecurity
    exposure directly.
    """
    breakdown: dict[str, float] = {}
    port_risk = {z.name: z.risk for z in zones if z.kind == "port"}
    breakdown["previous_port"] = round(
        35.0 * port_risk.get(track.last_port or "", 0.0), 4
    )
    hull_days = min(max(track.days_since_hull_clean, 0.0), 730.0)
    breakdown["hull_age"] = round(22.0 * hull_days / 730.0, 4)

    ev = events if events is not None else detect_all(track, zones=zones, config=config)
    kinds = {e.kind for e in ev}
    breakdown["incursion"] = 18.0 if "incursion" in kinds else 0.0
    breakdown["loitering"] = 9.0 if "loitering" in kinds else 0.0
    breakdown["speed_anomaly"] = 4.0 if "speed_anomaly" in kinds else 0.0
    breakdown["heading_anomaly"] = 3.0 if "heading_anomaly" in kinds else 0.0
    breakdown["gap_anomaly"] = 4.0 if "gap_anomaly" in kinds else 0.0

    visited = 0.0
    for zone in zones:
        if zone.kind == "port" and any(zone.contains(p.lat, p.lon) for p in track.pings):
            visited = max(visited, 5.0 * zone.risk)
    breakdown["port_visit_in_track"] = round(visited, 4)

    total = round(min(100.0, max(0.0, sum(breakdown.values()))), 2)
    return total, breakdown


# ---------------------------------------------------------------- evaluation
EXPECTED: dict[str, set[str]] = {
    "incursion": {"incursion", "loitering", "dark_gap"},
    "loitering": {"loitering"},
    "speed_anomaly": {"speed_anomaly"},
    "heading_anomaly": {"heading_anomaly"},
    "gap_anomaly": {"dark_gap"},
}

EXPECTED_HELDOUT: dict[str, set[str]] = {
    "incursion": {
        "corner_cut_sparse",
        "brief_slow_stop",
        "borderline_loiter",
        "spoofed_sog_loiter",
        "dark_crossing_gap",
    },
    "loitering": {"borderline_loiter", "spoofed_sog_loiter"},
    "speed_anomaly": {"abrupt_speed_spike"},
    "heading_anomaly": {"sharp_evasive_turn"},
    "gap_anomaly": {"dark_crossing_gap"},
    "kinematic_anomaly": {"spoofed_sog_loiter", "teleport_glitch"},
}

_RISKY_SCENARIOS = {
    "incursion", "loitering", "dark_gap", "high_risk_port",
    "corner_cut_sparse", "brief_slow_stop", "borderline_loiter",
    "spoofed_sog_loiter", "dark_crossing_gap",
}
_BENIGN_SCENARIOS = {
    "normal_transit", "low_risk_port", "near_miss_boundary",
    "gradual_acceleration", "gradual_course_turn", "benign_sparse_open",
}


def _pairwise_auc(positives: list[float], negatives: list[float]) -> float | None:
    if not positives or not negatives:
        return None
    wins = sum(
        1.0 if p > n else 0.5 if p == n else 0.0
        for p in positives
        for n in negatives
    )
    return round(wins / (len(positives) * len(negatives)), 3)


def evaluate(
    tracks: list[VesselTrack],
    *,
    expected: dict[str, set[str]] | None = None,
    zones: list[Zone] = ZONES,
    config: DetectorConfig | None = None,
) -> dict:
    """Per-detector vessel-level precision/recall/F1/FPR + risk-score separation."""
    cfg = config or DetectorConfig()
    exp = expected if expected is not None else EXPECTED

    t0 = time.perf_counter()
    events_by_mmsi = {t.mmsi: detect_all(t, zones=zones, config=cfg) for t in tracks}
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    n_pings = sum(len(t.pings) for t in tracks)

    report: dict = {
        "n_vessels": len(tracks),
        "n_pings": n_pings,
        "elapsed_ms": round(elapsed_ms, 2),
        "pings_per_sec": round(n_pings / (elapsed_ms / 1000.0), 0) if elapsed_ms > 0 else None,
        "config": asdict(cfg),
    }

    detected = {mmsi: {e.kind for e in evs} for mmsi, evs in events_by_mmsi.items()}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []

    for kind, positives in exp.items():
        tp = sum(1 for t in tracks if t.scenario in positives and kind in detected[t.mmsi])
        fp = sum(1 for t in tracks if t.scenario not in positives and kind in detected[t.mmsi])
        fn = sum(1 for t in tracks if t.scenario in positives and kind not in detected[t.mmsi])
        tn = len(tracks) - tp - fp - fn
        prec = round(tp / (tp + fp), 3) if (tp + fp) else None
        rec = round(tp / (tp + fn), 3) if (tp + fn) else None
        f1 = (
            round(2 * prec * rec / (prec + rec), 3)
            if (prec is not None and rec is not None and (prec + rec) > 0)
            else (0.0 if (prec is not None and rec is not None) else None)
        )
        fpr = round(fp / (fp + tn), 3) if (fp + tn) else None
        report[kind] = {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": prec, "recall": rec, "f1": f1, "fpr": fpr,
        }
        if prec is not None:
            precisions.append(prec)
        if rec is not None:
            recalls.append(rec)
        if f1 is not None:
            f1s.append(f1)

    report["macro_avg"] = {
        "precision": round(sum(precisions) / len(precisions), 3) if precisions else None,
        "recall": round(sum(recalls) / len(recalls), 3) if recalls else None,
        "f1": round(sum(f1s) / len(f1s), 3) if f1s else None,
    }

    scores_by_scenario: dict[str, list[float]] = {}
    risky_scores: list[float] = []
    benign_scores: list[float] = []
    for t in tracks:
        score = biosecurity_risk(
            t, zones=zones, config=cfg, events=events_by_mmsi[t.mmsi]
        )[0]
        scores_by_scenario.setdefault(t.scenario, []).append(score)
        if t.scenario in _RISKY_SCENARIOS:
            risky_scores.append(score)
        elif t.scenario in _BENIGN_SCENARIOS:
            benign_scores.append(score)

    report["risk_mean_by_scenario"] = {
        k: round(sum(v) / len(v), 2) for k, v in sorted(scores_by_scenario.items())
    }
    report["risk_stats_by_scenario"] = {
        k: {
            "mean": round(statistics.mean(v), 2),
            "std": round(statistics.stdev(v), 2) if len(v) > 1 else 0.0,
            "min": round(min(v), 2),
            "max": round(max(v), 2),
        }
        for k, v in sorted(scores_by_scenario.items())
    }
    auc_ports = _pairwise_auc(
        scores_by_scenario.get("high_risk_port", []),
        scores_by_scenario.get("low_risk_port", []),
    )
    if auc_ports is not None:
        report["risk_auc_high_vs_low_port"] = auc_ports
    auc_rb = _pairwise_auc(risky_scores, benign_scores)
    if auc_rb is not None:
        report["risk_auc_risky_vs_benign"] = auc_rb

    return report
