"""Near-real orbit simulation for the RPi satellite-constellation testbed.

S1, S2, ... SN fly consecutive *Iridium-NEXT satellites* (an in-plane train) propagated with
SGP4 from real NORAD TLEs (CelesTrak; cached copy shipped in sim_data/), the
constellation EmRL was fine-tuned on. The Ground Station sits at a real ground
station site (default ISRO ISTRAC Bengaluru; override with EMION_GS_LAT /
EMION_GS_LON / EMION_GS_NAME).

Physics kept:
  * SGP4 (TEME) -> ECEF via GMST rotation -> geodetic lat/lon/alt (WGS-84)
  * GS contact = elevation above ELEV_MASK_DEG
  * ISL contact = line of sight above the atmosphere (R+100 km) and range
    below ISL_MAX_KM (Iridium in-plane neighbours: about 4,000 km)
  * Sun direction from a low-precision almanac; cylindrical Earth shadow
  * Mission clock with time acceleration (passes are minutes long and hours
    apart): "auto" runs fast between passes and near real time around them.

Simplifications (all documented in the demo runbook): no polar motion or
nutation (sub-km errors, irrelevant here), spherical-Earth shadow, and
contact windows sampled every STEP_S seconds.
"""

from __future__ import annotations

import math
import os
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
from sgp4.api import Satrec, SatrecArray, jday

R_EARTH = 6378.137          # km (WGS-84 equatorial)
F_WGS84 = 1 / 298.257223563
ELEV_MASK_DEG = 10.0
ISL_MAX_KM = 5000.0
STEP_S = 10.0
HORIZON_S = 24 * 3600.0
TLE_URL = "https://celestrak.org/NORAD/elements/gp.php?GROUP=iridium-NEXT&FORMAT=tle"
TLE_CACHE = Path(__file__).parent / "sim_data" / "iridium-NEXT.tle"

GS_DEFAULT = {"name": os.environ.get("EMION_GS_NAME", "GS · ISTRAC Bengaluru"),
              "lat": float(os.environ.get("EMION_GS_LAT", 13.0344)),
              "lon": float(os.environ.get("EMION_GS_LON", 77.5116)),
              "alt_km": float(os.environ.get("EMION_GS_ALT_KM", 0.84))}

SPEEDS = {"1x": 1.0, "10x": 10.0, "60x": 60.0, "300x": 300.0}
AUTO_PASS_SPEED = 10.0       # inside / just before a pass
AUTO_IDLE_SPEED = 600.0      # between passes


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------

def jd_of(t_unix: np.ndarray | float):
    """Julian date split (jd, fr) for sgp4, vectorised."""
    t = np.atleast_1d(np.asarray(t_unix, dtype=float))
    jd_total = t / 86400.0 + 2440587.5
    jd = np.floor(jd_total)
    return jd, jd_total - jd


def gmst_rad(t_unix):
    d = np.asarray(t_unix, dtype=float) / 86400.0 + 2440587.5 - 2451545.0
    return np.radians((280.46061837 + 360.98564736629 * d) % 360.0)


def teme_to_ecef(r, t_unix):
    """r: (..., 3) TEME km at times t (broadcastable) -> ECEF."""
    g = gmst_rad(t_unix)
    c, s = np.cos(g), np.sin(g)
    x = c * r[..., 0] + s * r[..., 1]
    y = -s * r[..., 0] + c * r[..., 1]
    return np.stack([x, y, r[..., 2]], axis=-1)


def ecef_to_geodetic(p):
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    lon = np.degrees(np.arctan2(y, x))
    e2 = F_WGS84 * (2 - F_WGS84)
    rho = np.hypot(x, y)
    lat = np.arctan2(z, rho * (1 - e2))
    for _ in range(4):
        n = R_EARTH / np.sqrt(1 - e2 * np.sin(lat) ** 2)
        alt = rho / np.cos(lat) - n
        lat = np.arctan2(z, rho * (1 - e2 * n / (n + alt)))
    n = R_EARTH / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    alt = rho / np.cos(lat) - n
    return np.degrees(lat), lon, alt


def geodetic_to_ecef(lat, lon, alt_km):
    la, lo = math.radians(lat), math.radians(lon)
    e2 = F_WGS84 * (2 - F_WGS84)
    n = R_EARTH / math.sqrt(1 - e2 * math.sin(la) ** 2)
    return np.array([(n + alt_km) * math.cos(la) * math.cos(lo),
                     (n + alt_km) * math.cos(la) * math.sin(lo),
                     (n * (1 - e2) + alt_km) * math.sin(la)])


def sun_dir_ecef(t_unix):
    """Unit vector to the Sun in ECEF (low-precision almanac, ~0.01 deg)."""
    t = np.asarray(t_unix, dtype=float)
    n = t / 86400.0 + 2440587.5 - 2451545.0
    L = np.radians((280.460 + 0.9856474 * n) % 360)
    g = np.radians((357.528 + 0.9856003 * n) % 360)
    lam = L + np.radians(1.915) * np.sin(g) + np.radians(0.020) * np.sin(2 * g)
    eps = np.radians(23.439 - 0.0000004 * n)
    eci = np.stack([np.cos(lam), np.cos(eps) * np.sin(lam), np.sin(eps) * np.sin(lam)], -1)
    return teme_to_ecef(eci, t)


def subsolar_point(t_unix):
    s = sun_dir_ecef(t_unix)
    return float(np.degrees(np.arcsin(s[2]))), float(np.degrees(np.arctan2(s[1], s[0])))


def sunlit(p_ecef, s_ecef):
    proj = np.sum(p_ecef * s_ecef, axis=-1)
    perp = np.linalg.norm(p_ecef - proj[..., None] * s_ecef, axis=-1)
    return (proj > 0) | (perp > R_EARTH)


def los_clear(a, b, clearance_km=100.0):
    """Segment a-b stays above R_EARTH + clearance (vectorised)."""
    d = b - a
    t = np.clip(-np.sum(a * d, -1) / np.maximum(np.sum(d * d, -1), 1e-9), 0, 1)
    closest = a + t[..., None] * d
    return np.linalg.norm(closest, axis=-1) > R_EARTH + clearance_km


def footprint_deg(alt_km, elev_deg=ELEV_MASK_DEG):
    """Earth-central half-angle of the visibility circle."""
    e = math.radians(elev_deg)
    return math.degrees(math.acos(R_EARTH / (R_EARTH + alt_km) * math.cos(e)) - e)


def windows_from_mask(times, mask, extra=None):
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if (not m or i == len(mask) - 1) and start is not None:
            end = i if m else i - 1
            w = {"start": float(times[start]), "end": float(times[end] + (STEP_S if m else 0))}
            if extra is not None:
                w["peak"] = round(float(np.max(extra[start:end + 1])), 1)
            out.append(w)
            start = None
    return out


# ---------------------------------------------------------------------------
# TLE handling
# ---------------------------------------------------------------------------

def load_tles(refresh: bool = True) -> tuple[list[tuple[str, str, str]], str]:
    text, source = None, "cache"
    if refresh:
        try:
            with urllib.request.urlopen(TLE_URL, timeout=6) as r:
                t = r.read().decode()
            if t.count("\n1 ") > 10:
                text, source = t, "CelesTrak (live)"
                TLE_CACHE.parent.mkdir(parents=True, exist_ok=True)
                TLE_CACHE.write_text(t)
        except Exception:
            pass
    if text is None:
        text = TLE_CACHE.read_text()
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    tles = []
    for i in range(0, len(lines) - 2, 3):
        if lines[i + 1].startswith("1 ") and lines[i + 2].startswith("2 "):
            tles.append((lines[i].strip(), lines[i + 1], lines[i + 2]))
    return tles, source


# ---------------------------------------------------------------------------
# simulation
# ---------------------------------------------------------------------------

class OrbitSim:
    """N satellites (one per testbed node) flown on real Iridium-NEXT orbits.

    Nodes are assigned as a *train*: S1 leads, every next node is the next
    satellite behind it in the same orbital plane (in-plane ISL neighbours,
    about 4,000 km apart). When a plane is full the train continues in the
    adjacent plane (cross-plane ISL). Adding or removing a node keeps the
    orbits of the others, so the constellation can grow during the demo.

    `topology` (control_center.topology.Topology) decides which satellite
    pairs may form an ISL and whether an ISL is gated by SGP4 geometry or is
    a scheduled always-on contact.
    """

    def __init__(self, sat_ids=("S1", "S2"), gs: dict | None = None, refresh_tle=True,
                 topology=None):
        self.lock = threading.RLock()
        self.topology = topology
        self.gs = dict(gs or GS_DEFAULT)
        self.gs_ecef = geodetic_to_ecef(self.gs["lat"], self.gs["lon"], self.gs["alt_km"])
        la, lo = math.radians(self.gs["lat"]), math.radians(self.gs["lon"])
        self.gs_up = np.array([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])
        self.tles, self.tle_source = load_tles(refresh_tle)
        # mission clock
        self.mode = "auto"
        self.speed = AUTO_IDLE_SPEED
        self.base_real = time.time()
        self.base_sim = time.time()
        self._build_planes()
        self.sat_ids: list[str] = []
        self.assign: dict[str, tuple] = {}      # sid -> (name, l1, l2)
        self.sats: dict[str, Satrec] = {}
        self.names: dict[str, str] = {}
        self.battery: dict[str, float] = {}
        self.plan = {}
        self.plan_t0 = None
        self._last_tick = None
        train = self._select_train(len(sat_ids))
        for sid, tle in zip(sat_ids, train):
            self._assign(sid, tle)
        self.sat_ids = list(sat_ids)
        self.recompute_plan()

    # -- constellation -------------------------------------------------------
    def _build_planes(self):
        recs = [(t, Satrec.twoline2rv(t[1], t[2])) for t in self.tles]
        mm = np.median([s.no_kozai for _, s in recs])
        self.ops = [(t, s) for t, s in recs if abs(s.no_kozai - mm) / mm < 0.002]
        planes = {}
        for t, s in self.ops:
            key = round(math.degrees(s.nodeo) / 30.0) % 12  # 6 planes ~30 deg apart
            planes.setdefault(key, []).append((t, s))
        # within a plane: leader first. Order by the argument of latitude at one
        # common instant (TLE epochs differ, so argpo + mo is not comparable).
        t = np.array([self.now()])
        for members in planes.values():
            jd, fr = jd_of(t)
            _, r, v = SatrecArray([s for _, s in members]).sgp4(jd, fr)
            r, v = r[:, 0], v[:, 0]
            h = np.cross(r, v)
            node = np.cross(np.array([0.0, 0.0, 1.0]), h)
            u = [math.atan2(float(np.dot(np.cross(node[k], r[k]), h[k]) / np.linalg.norm(h[k])),
                            float(np.dot(node[k], r[k]))) % (2 * math.pi)
                 for k in range(len(members))]
            order = sorted(range(len(members)), key=lambda k: -u[k])
            members[:] = [members[k] for k in order]
        self.planes = planes

    def _plane_of(self, tle):
        for key, members in self.planes.items():
            if any(t[0] == tle[0] for t, _ in members):
                return key
        return None

    def _assign(self, sid, tle):
        self.assign[sid] = tle
        self.sats[sid] = Satrec.twoline2rv(tle[1], tle[2])
        self.names[sid] = tle[0]
        self.battery.setdefault(sid, 78.0 + (7 * len(self.battery)) % 20)

    def _select_train(self, n: int) -> list[tuple]:
        """n consecutive in-plane satellites whose first GS pass is earliest."""
        if n <= 0:
            return []
        t0 = self.now()
        times = t0 + np.arange(0, 12 * 3600.0, 30.0)
        best, best_t = None, float("inf")
        for members in self.planes.values():
            if len(members) < 2:
                continue
            r, _, _ = self._propagate([s for _, s in members], times)
            el = self._elev(r)
            first = [times[np.argmax(e > ELEV_MASK_DEG)] if np.any(e > ELEV_MASK_DEG)
                     else float("inf") for e in el]
            m = len(members)
            for i in range(m):
                idx = [(i + k) % m for k in range(min(n, m))]
                if any(np.linalg.norm(r[idx[k], 0] - r[idx[k + 1], 0]) >= ISL_MAX_KM
                       for k in range(len(idx) - 1)):
                    continue
                ft = min(first[k] for k in idx)
                if ft < best_t:
                    best_t, best = ft, [members[k][0] for k in idx]
        if best is None:
            best = [t for t, _ in self.ops[:max(n, 2)]]
        train = list(best)
        while len(train) < n:              # plane full: continue in the next one
            nxt = self._next_free(train)
            if nxt is None:
                break
            train.append(nxt)
        return train[:n]

    def _next_free(self, taken: list[tuple]):
        """Next satellite for a new node: behind the train's tail in the same
        plane, else the nearest satellite of an adjacent plane."""
        used = {t[0] for t in taken}
        if not taken:
            tr = self._select_train(1)
            return tr[0] if tr else None
        tail = taken[-1]
        key = self._plane_of(tail)
        members = self.planes.get(key, [])
        names = [t[0] for t, _ in members]
        if tail[0] in names:
            i = names.index(tail[0])
            for k in range(1, len(members)):
                cand = members[(i + k) % len(members)][0]
                if cand[0] not in used:
                    return cand
        # adjacent plane: closest unused satellite to the tail right now
        t = np.array([self.now()])
        tail_r, _, _ = self._propagate([Satrec.twoline2rv(tail[1], tail[2])], t)
        best, best_d = None, float("inf")
        for k, mem in self.planes.items():
            if k == key:
                continue
            for tle, s in mem:
                if tle[0] in used:
                    continue
                r, _, _ = self._propagate([s], t)
                d = float(np.linalg.norm(r[0, 0] - tail_r[0, 0]))
                if d < best_d:
                    best, best_d = tle, d
        return best

    def set_sat_ids(self, ids: list[str]) -> bool:
        """Grow/shrink the constellation; existing nodes keep their orbits."""
        ids = list(ids)
        with self.lock:
            if ids == self.sat_ids:
                return False
            for sid in list(self.assign):
                if sid not in ids:
                    for d in (self.assign, self.sats, self.names, self.battery):
                        d.pop(sid, None)
            for sid in ids:
                if sid not in self.assign:
                    order = [self.assign[s] for s in ids if s in self.assign]
                    tle = self._next_free(order)
                    if tle is None:
                        continue
                    self._assign(sid, tle)
            self.sat_ids = [s for s in ids if s in self.assign]
        self.recompute_plan()
        return True

    def isl_edges(self) -> list[list[str]]:
        if self.topology is None:
            ids = self.sat_ids
            return [[ids[i], ids[j]] for i in range(len(ids)) for j in range(i + 1, len(ids))]
        return self.topology.edges(self.sat_ids)

    # -- clock ---------------------------------------------------------------
    def now(self) -> float:
        with self.lock:
            return self.base_sim + (time.time() - self.base_real) * self.speed

    def _rebase(self, speed):
        t = self.now()
        self.base_real, self.base_sim, self.speed = time.time(), t, float(speed)

    def set_mode(self, mode: str):
        with self.lock:
            if mode == "auto":
                self.mode = "auto"
            elif mode in SPEEDS:
                self.mode = mode
                self._rebase(SPEEDS[mode])
            else:
                raise ValueError(mode)

    def jump(self, t_sim: float):
        with self.lock:
            self.base_real, self.base_sim = time.time(), float(t_sim)
            if self.plan_t0 is None or not (self.plan_t0 <= t_sim < self.plan_t0 + HORIZON_S / 2):
                self.recompute_plan(t_sim)

    def skip_to_next_pass(self, lead_s=90.0):
        t = self.now()
        nxt = [w["start"] for k, ws in self.plan.items() if k.startswith("GS|")
               for w in ws if w["start"] > t + lead_s]
        if not nxt:  # beyond the current plan: re-plan from now and look again
            self.recompute_plan(t)
            nxt = [w["start"] for k, ws in self.plan.items() if k.startswith("GS|")
                   for w in ws if w["start"] > t + lead_s]
        if nxt:
            self.jump(min(nxt) - lead_s)
            return min(nxt)
        return None

    def auto_speed(self):
        if self.mode != "auto":
            return
        t = self.now()
        busy = any(w["start"] - 150 <= t <= w["end"] + 30
                   for k, ws in self.plan.items() if k.startswith("GS|") for w in ws)
        want = AUTO_PASS_SPEED if busy else AUTO_IDLE_SPEED
        if want != self.speed:
            with self.lock:
                self._rebase(want)

    # -- propagation -----------------------------------------------------------
    def _propagate(self, satrecs, times):
        jd, fr = jd_of(times)
        arr = SatrecArray(satrecs)
        e, r, v = arr.sgp4(jd, fr)
        r_ecef = teme_to_ecef(r, times[None, :])
        return r_ecef, v, e

    def _elev(self, r_ecef):
        rho = r_ecef - self.gs_ecef
        rng = np.linalg.norm(rho, axis=-1)
        return np.degrees(np.arcsin(np.sum(rho * self.gs_up, -1) / rng))

    def recompute_plan(self, t0: float | None = None):
        t0 = self.now() if t0 is None else t0
        times = t0 + np.arange(0, HORIZON_S, STEP_S)
        with self.lock:
            ids = list(self.sat_ids)
            recs = [self.sats[s] for s in ids]
        plan = {}
        if ids:
            r, _, _ = self._propagate(recs, times)
            el = self._elev(r)
            for i, sid in enumerate(ids):
                plan[f"GS|{sid}"] = windows_from_mask(times, el[i] > ELEV_MASK_DEG, el[i])
            gating = getattr(self.topology, "isl_gating", "geometry")
            for a, b in self.isl_edges():
                if a not in ids or b not in ids:
                    continue
                i, j = ids.index(a), ids.index(b)
                key = "|".join(sorted((a, b)))
                if gating == "always":
                    plan[key] = [{"start": float(times[0]), "end": float(times[-1] + STEP_S)}]
                    continue
                rng = np.linalg.norm(r[i] - r[j], axis=-1)
                ok = los_clear(r[i], r[j]) & (rng < ISL_MAX_KM)
                plan[key] = windows_from_mask(times, ok)
        with self.lock:
            self.plan, self.plan_t0 = plan, t0

    def maybe_refresh_plan(self):
        if self.plan_t0 is None or self.now() > self.plan_t0 + HORIZON_S / 2 \
                or self.now() < self.plan_t0:
            self.recompute_plan()

    # -- state -----------------------------------------------------------------
    def link_up(self, a: str, b: str, t: float | None = None, grace_s: float = 0.0) -> bool:
        t = self.now() if t is None else t
        key = "|".join(sorted((a, b))) if "GS" not in (a, b) else \
            f"GS|{b if a == 'GS' else a}"
        return any(w["start"] - grace_s <= t <= w["end"] + grace_s
                   for w in self.plan.get(key, []))

    def state(self) -> dict:
        t = self.now()
        with self.lock:
            ids = list(self.sat_ids)
            recs = [self.sats[s] for s in ids]
            plan = self.plan
        sub = subsolar_point(t)
        base = {"t": t, "speed": self.speed, "mode": self.mode,
                "subsolar": {"lat": round(sub[0], 2), "lon": round(sub[1], 2)},
                "gs": self.gs, "tle_source": self.tle_source}
        if not ids:
            return dict(base, sats={}, links={})
        times = np.array([t, t + 1.0])
        r, v, _ = self._propagate(recs, times)
        lat, lon, alt = ecef_to_geodetic(r[:, 0])
        sun = sun_dir_ecef(t)
        lit = sunlit(r[:, 0], sun)
        el = self._elev(r[:, 0])
        rng_gs = np.linalg.norm(r[:, 0] - self.gs_ecef, axis=-1)
        dt_real = 0.0 if self._last_tick is None else time.time() - self._last_tick
        self._last_tick = time.time()
        sats = {}
        for i, sid in enumerate(ids):
            in_gs = self.link_up("GS", sid, t)
            dt_min = dt_real * self.speed / 60.0
            drain = 0.35 + (0.25 if in_gs else 0.0)
            gain = 0.9 if lit[i] else 0.0
            self.battery[sid] = float(min(100.0, max(5.0, self.battery.get(sid, 80.0) + (gain - drain) * dt_min)))
            nxt = self.next_window(f"GS|{sid}", t)
            sats[sid] = {
                "name": self.names[sid], "lat": round(float(lat[i]), 3),
                "lon": round(float(lon[i]), 3), "alt_km": round(float(alt[i]), 1),
                "speed_kms": round(float(np.linalg.norm(v[i, 0])), 3),
                "sunlit": bool(lit[i]), "battery": round(self.battery[sid], 1),
                "elev_gs": round(float(el[i]), 1), "range_gs_km": round(float(rng_gs[i]), 0),
                "gs_contact": in_gs, "footprint_deg": round(footprint_deg(float(alt[i])), 2),
                "next_aos": nxt["start"] if nxt else None,
                "next_los": nxt["end"] if nxt else None,
            }
        links = {}
        for key in plan:
            a, b = key.split("|")
            if b not in ids or (a != "GS" and a not in ids):
                continue
            up = self.link_up(a, b, t)
            if a == "GS":
                rng = sats[b]["range_gs_km"]
            else:
                rng = float(np.linalg.norm(r[ids.index(a), 0] - r[ids.index(b), 0]))
            links[key] = {"up": up, "range_km": round(rng, 0)}
        return dict(base, sats=sats, links=links)

    def next_window(self, key, t):
        for w in self.plan.get(key, []):
            if w["end"] >= t:
                return w
        return None

    def ground_tracks(self, back_s=2400.0, fwd_s=6000.0, step=30.0) -> dict:
        t = self.now()
        times = t + np.arange(-back_s, fwd_s, step)
        with self.lock:
            ids = list(self.sat_ids)
            recs = [self.sats[s] for s in ids]
        if not ids:
            return {}
        r, _, _ = self._propagate(recs, times)
        lat, lon, _ = ecef_to_geodetic(r)
        return {sid: {"t0": float(times[0]), "step": step,
                      "lat": np.round(lat[i], 2).tolist(), "lon": np.round(lon[i], 2).tolist()}
                for i, sid in enumerate(ids)}

    def plan_snapshot(self) -> dict:
        return {"t0": self.plan_t0, "horizon_s": HORIZON_S, "windows": self.plan,
                "pair": {sid: self.names[sid] for sid in self.sat_ids},
                "planes": {sid: self._plane_of(self.assign[sid]) for sid in self.sat_ids},
                "isl_gating": getattr(self.topology, "isl_gating", "geometry"),
                "elev_mask_deg": ELEV_MASK_DEG, "isl_max_km": ISL_MAX_KM}
