"""Fleet registry: known RPi5 nodes, their roles, trust scores and liveness.

Persisted to control_center/data/fleet.json so the swarm survives restarts.
Roles follow Algorithm XIV topology:
  GROUND               - ground/global authority (this laptop or a Jetson Orin)
  CLUSTER_HEAD_PRIMARY - verifies/fuses packets into cluster summaries
  CLUSTER_HEAD_BACKUP  - takes over when primary is unreachable
  NODE                 - edge RPi5 running ONNX inference on local telemetry
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field, asdict

from .paths import DATA_DIR

FLEET_FILE = DATA_DIR / "fleet.json"

ROLES = ["NODE", "CLUSTER_HEAD_PRIMARY", "CLUSTER_HEAD_BACKUP", "GROUND"]

OFFLINE_AFTER_S = 20.0  # no heartbeat for this long => offline


@dataclass
class Node:
    node_id: str
    host: str
    ssh_user: str = "pi"
    ssh_port: int = 22
    agent_port: int = 8800
    role: str = "NODE"
    cluster: str = "cluster-1"
    trust: float = 1.0
    model_version: str = "-"
    last_seen: float = 0.0
    telemetry: dict = field(default_factory=dict)
    deployed: bool = False
    notes: str = ""
    route: dict = field(default_factory=dict)   # EmRL next hop + stats (heartbeat)
    emad: dict = field(default_factory=dict)    # EmAD model / ESA replay status
    active: bool = True      # part of the simulated constellation (else parked)
    virtual: bool = False    # agent runs on the GS (virtual satellite)

    @property
    def online(self) -> bool:
        return (time.time() - self.last_seen) < OFFLINE_AFTER_S

    def to_dict(self) -> dict:
        d = asdict(self)
        d["online"] = self.online
        return d


class Fleet:
    def __init__(self):
        self._lock = threading.RLock()
        self.nodes: dict[str, Node] = {}
        self.load()

    # -- persistence -------------------------------------------------------
    def load(self):
        if FLEET_FILE.exists():
            try:
                raw = json.loads(FLEET_FILE.read_text())
                for d in raw.get("nodes", []):
                    d.pop("online", None)
                    n = Node(**{k: v for k, v in d.items() if k in Node.__dataclass_fields__})
                    self.nodes[n.node_id] = n
            except Exception:
                pass

    def save(self):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with self._lock:
            data = {"nodes": [asdict(n) for n in self.nodes.values()]}
        FLEET_FILE.write_text(json.dumps(data, indent=2))

    # -- CRUD --------------------------------------------------------------
    def add(self, host: str, node_id: str | None = None, **kw) -> Node:
        with self._lock:
            node_id = node_id or f"rpi-{len(self.nodes) + 1:02d}"
            if node_id in self.nodes:
                node = self.nodes[node_id]
                node.host = host
                for k, v in kw.items():
                    if hasattr(node, k) and v is not None:
                        setattr(node, k, v)
            else:
                node = Node(node_id=node_id, host=host,
                            **{k: v for k, v in kw.items()
                               if k in Node.__dataclass_fields__ and v is not None})
                self.nodes[node_id] = node
            self.save()
            return node

    def remove(self, node_id: str) -> bool:
        with self._lock:
            ok = self.nodes.pop(node_id, None) is not None
            self.save()
            return ok

    def set_active(self, node_id: str, active: bool) -> Node | None:
        with self._lock:
            n = self.nodes.get(node_id)
            if n:
                n.active = bool(active)
                self.save()
            return n

    def get(self, node_id: str) -> Node | None:
        return self.nodes.get(node_id)

    def all(self) -> list[dict]:
        with self._lock:
            return [n.to_dict() for n in self.nodes.values()]

    # -- role / trust ------------------------------------------------------
    def set_role(self, node_id: str, role: str, cluster: str | None = None) -> Node | None:
        if role not in ROLES:
            return None
        with self._lock:
            n = self.nodes.get(node_id)
            if not n:
                return None
            n.role = role
            if cluster:
                n.cluster = cluster
            self.save()
            return n

    def adjust_trust(self, node_id: str, delta: float):
        """Trust registry updates (step 8/9): clamp to [0, 1]."""
        with self._lock:
            n = self.nodes.get(node_id)
            if n:
                n.trust = max(0.0, min(1.0, n.trust + delta))
                self.save()

    def heartbeat(self, node_id: str, telemetry: dict, model_version: str, role: str | None = None):
        with self._lock:
            n = self.nodes.get(node_id)
            if not n:
                # auto-register nodes that announce themselves (sim mode / DHCP);
                # they show up as *available* and join the constellation from the GUI
                host = telemetry.get("host", "unknown")
                n = Node(node_id=node_id, host=host, active=False)
                self.nodes[node_id] = n
            n.last_seen = time.time()
            n.telemetry = telemetry
            n.model_version = model_version or n.model_version
            if role:
                n.role = role
            return n

    # -- topology helpers --------------------------------------------------
    def cluster_heads(self, cluster: str) -> dict:
        """Return primary/backup cluster-head addresses for a cluster."""
        primary = backup = None
        with self._lock:
            for n in self.nodes.values():
                if n.cluster != cluster:
                    continue
                if n.role == "CLUSTER_HEAD_PRIMARY":
                    primary = f"{n.host}:{n.agent_port}"
                elif n.role == "CLUSTER_HEAD_BACKUP":
                    backup = f"{n.host}:{n.agent_port}"
        return {"primary": primary, "backup": backup}

    def trusted_neighbour(self, node_id: str) -> str | None:
        """Highest-trust online peer in the same cluster (step 6/7 fallback)."""
        me = self.nodes.get(node_id)
        if not me:
            return None
        peers = [n for n in self.nodes.values()
                 if n.node_id != node_id and n.cluster == me.cluster
                 and n.role == "NODE" and n.online]
        peers.sort(key=lambda n: n.trust, reverse=True)
        return f"{peers[0].host}:{peers[0].agent_port}" if peers else None
