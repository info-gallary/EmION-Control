"""Rolling history for the analytics dashboard (Algorithm XIV step 13 logging).

Keeps in memory:
  * per-node telemetry time-series (cpu/mem/temp/disk/net_err/auth_fail)
  * per-node anomaly-score series with severity labels
  * per-node packet counters by severity
  * a unified log of events, model updates, rejections and role changes

Also appends the log to disk (JSON Lines) so mission runs survive a restart
and can be post-analysed. Memory is bounded; disk is append-only.
"""

from __future__ import annotations

import json
import threading
import time
from collections import defaultdict, deque

from .paths import DATA_DIR

LOG_FILE = DATA_DIR / "swarm_log.jsonl"

MAX_POINTS = 720      # ~1 h per node at one heartbeat / 5 s
MAX_LOG = 2000        # in-memory log lines


class History:
    def __init__(self):
        self._lock = threading.RLock()
        self.telemetry: dict[str, deque] = defaultdict(lambda: deque(maxlen=MAX_POINTS))
        self.scores: dict[str, deque] = defaultdict(lambda: deque(maxlen=MAX_POINTS))
        self.counts: dict[str, dict] = defaultdict(
            lambda: {"NORMAL": 0, "SUSPICIOUS": 0, "CRITICAL": 0})
        self.log: deque = deque(maxlen=MAX_LOG)
        self.started = time.time()

    # -- writers -----------------------------------------------------------
    def add_telemetry(self, node_id: str, telemetry: dict, ts: float | None = None):
        ts = ts or time.time()
        point = {"t": round(ts, 1)}
        for k in ("cpu_load", "mem_used", "temp", "disk_used", "net_err", "auth_fail"):
            v = telemetry.get(k)
            if v is not None:
                point[k] = round(float(v), 4)
        with self._lock:
            self.telemetry[node_id].append(point)

    def add_score(self, node_id: str, score: float, label: str,
                  ts: float | None = None):
        """Continuous inference series — fed by heartbeats, so the dashboard
        shows every local inference, not only packets routed to the ground."""
        with self._lock:
            self.scores[node_id].append({"t": round(ts or time.time(), 1),
                                         "score": float(score), "label": label})

    def set_counts(self, node_id: str, counts: dict):
        """Absolute per-node inference counters reported by the agent."""
        with self._lock:
            for k in ("NORMAL", "SUSPICIOUS", "CRITICAL"):
                if k in counts:
                    self.counts[node_id][k] = int(counts[k])

    def add_log(self, kind: str, node: str | None, detail: str,
                severity: str = "info", ts: float | None = None):
        entry = {"t": round(ts or time.time(), 1), "kind": kind,
                 "node": node or "-", "detail": str(detail)[:500],
                 "severity": severity}
        with self._lock:
            self.log.append(entry)
        try:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except OSError:
            pass  # logging must never break the control loop

    # -- readers -----------------------------------------------------------
    def snapshot(self, node: str | None = None, since: float = 0.0) -> dict:
        with self._lock:
            nodes = [node] if node else list(
                set(self.telemetry) | set(self.scores) | set(self.counts))
            return {
                "uptime_s": round(time.time() - self.started, 1),
                "telemetry": {n: [p for p in self.telemetry.get(n, ()) if p["t"] > since]
                              for n in nodes},
                "scores": {n: [p for p in self.scores.get(n, ()) if p["t"] > since]
                           for n in nodes},
                "counts": {n: dict(self.counts.get(n, {})) for n in nodes},
                "log": [e for e in self.log if e["t"] > since][-400:],
            }

    def totals(self) -> dict:
        with self._lock:
            out = {"NORMAL": 0, "SUSPICIOUS": 0, "CRITICAL": 0}
            for c in self.counts.values():
                for k in out:
                    out[k] += c.get(k, 0)
            return out


HISTORY = History()
