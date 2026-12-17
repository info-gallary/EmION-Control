"""EmRL routing at the Ground Station (GS) — "ground computes, nodes execute".

Every few seconds the GS:
  1. builds a DTN contact plan over {GS, S1, S2, ...} from the live fleet:
     one contact per direction per link, with AACR reliability derived from
     link state (jammed or clear), the receiver's latest EmAD anomaly score
     and its trust score;
  2. runs the EmRL contact-attention PPO actor (exported to ONNX from
     EmRL/checkpoints/final/emrl_main_k16.pt) for every Pi, with the bundle
     destined to GS, building the observation exactly like EmRL's
     PPORoutingAdapter._build_obs;
  3. pushes the ranked next-hop list to each agent through the signed /config
     endpoint ("routing" key). The agent then forwards its knowledge packets
     along that route (direct to GS, relayed through a peer Pi, or held in
     store-carry-forward).

Policies: "emrl" (learned policy), "direct" (baseline: always send straight
to GS, which is what the stock agent does).

Link emulation: all nodes share one Wi-Fi hotspot, so a "jammed" link is
emulated: the receiving side drops packets on that link with probability
1 - JAMMED_RELIABILITY. The GS enforces this on its own ingest; agents enforce
it on /relay using the link table pushed with the routing config.

EmRL's own src/env package (ContactPlan, Bundle) is not in the public EmRL
repo, so the small Contact/ContactPlan/Bundle classes below re-implement just
the interface the adapter needs (get_contacts_from, delivery_potential_to,
hop_distance_to).
"""

from __future__ import annotations

import json
import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path

try:
    import numpy as np
    import onnxruntime as ort
except ImportError:  # the GS still runs; routing falls back to the encoder
    np = None
    ort = None

from .paths import HOME

GS_ID = "GS"
K = 16                       # EmRL final model: K = 16 contacts
GLOBAL_FEATURES = 6
CONTACT_FEATURES = 9
# node indices are normalised by the plan size, as EmRL's evaluation does
# (PPORoutingAdapter(n_nodes=len(plan.node_ids)))
SIM_DURATION = 86400.0
MAX_DATA_RATE = 2_000_000.0
MAX_ENERGY_COST = 3.0
MAX_CONTACT_DURATION = 7200.0
MAX_HOPS = 20
MAX_TTL = 3600.0 * 24
BUNDLE_TTL = 3600.0
JAMMED_RELIABILITY = 0.05
# Reliability shield: EmRL's PPO was trained on 12-100 node constellations; on
# a 3-node testbed its learned preference for "contact to the destination"
# dominates the AACR reliability feature. The shield keeps the policy's
# ranking and hold decision but never executes a contact below this AACR
# reliability (classic RL safety shielding). Both the raw policy choice and
# the shielded choice are reported to the GUI.
SHIELD_MIN_RELIABILITY = 0.2
POTENTIAL_DISCOUNT = 0.9

MODEL_CANDIDATES = [
    HOME / "models" / "emrl_actor_k16.onnx",
    HOME / "emrl_actor_k16.onnx",
]


# ---------------------------------------------------------------------------
# minimal contact-plan model (interface of EmRL's src/env)
# ---------------------------------------------------------------------------

@dataclass
class Contact:
    sender: int
    receiver: int
    start_time: float
    end_time: float
    data_rate: float
    energy_cost: float
    reliability: float


@dataclass
class Bundle:
    destination: int
    deadline: float
    hops: int = 0


class ContactPlan:
    def __init__(self, contacts: list[Contact], n_nodes: int):
        self.contacts = contacts
        self.n_nodes = n_nodes

    def get_contacts_from(self, node: int, t: float, window: float) -> list[Contact]:
        return [c for c in self.contacts
                if c.sender == node and c.end_time > t and c.start_time <= t + window]

    def delivery_potential_to(self, dest: int) -> dict[int, float]:
        """Analytic reachability encoder: value iteration of
        P(u) = max_c rel(c) * gamma * P(v), P(dest) = 1."""
        pot = {i: 0.0 for i in range(self.n_nodes)}
        pot[dest] = 1.0
        for _ in range(self.n_nodes + 1):
            changed = False
            for c in self.contacts:
                if c.sender == dest:
                    continue
                v = c.reliability * POTENTIAL_DISCOUNT * pot[c.receiver]
                if v > pot[c.sender] + 1e-9:
                    pot[c.sender] = v
                    changed = True
            if not changed:
                break
        return pot

    def hop_distance_to(self, dest: int) -> dict[int, int]:
        dist = {dest: 0}
        frontier = [dest]
        while frontier:
            nxt = []
            for c in self.contacts:
                if c.receiver in frontier and c.sender not in dist:
                    dist[c.sender] = dist[c.receiver] + 1
                    nxt.append(c.sender)
            frontier = nxt
        return dist


# ---------------------------------------------------------------------------
# router
# ---------------------------------------------------------------------------

class EmRLRouter:
    def __init__(self):
        self.lock = threading.RLock()
        self.policy = "emrl"
        self.links: dict[str, dict] = {}       # "A|B" (sorted) -> {"jammed": bool}
        self.decisions: dict[str, dict] = {}
        self.stats: dict[str, dict] = {}
        self.session = None
        self.model_path: Path | None = None
        self.model_error = ""
        self.last_pushed: dict[str, tuple] = {}
        self.shield = True
        self.t0 = time.time()
        self.load_model()

    # -- model -------------------------------------------------------------
    def load_model(self):
        if ort is None:
            self.model_error = "onnxruntime/numpy not installed on GS"
            return
        for p in MODEL_CANDIDATES:
            if p.exists():
                try:
                    self.session = ort.InferenceSession(
                        str(p), providers=["CPUExecutionProvider"])
                    self.model_path = p
                    self.model_error = ""
                    return
                except Exception as e:  # noqa: BLE001
                    self.model_error = f"failed to load {p.name}: {e}"
        if not self.model_error:
            self.model_error = "emrl_actor_k16.onnx not found in models/"

    @property
    def engine(self) -> str:
        return "EmRL PPO (ONNX)" if self.session is not None else \
            "EmRL reachability encoder only (policy model missing)"

    # -- link state --------------------------------------------------------
    @staticmethod
    def link_key(a: str, b: str) -> str:
        return "|".join(sorted((a, b)))

    def set_link(self, a: str, b: str, jammed: bool):
        with self.lock:
            self.links[self.link_key(a, b)] = {"jammed": bool(jammed)}

    def link_reliability(self, a: str, b: str) -> float:
        st = self.links.get(self.link_key(a, b), {})
        return JAMMED_RELIABILITY if st.get("jammed") else 1.0

    def link_table(self) -> dict:
        with self.lock:
            return {k: dict(v) for k, v in self.links.items()}

    def should_drop(self, sender: str, receiver: str) -> bool:
        """Jammed-link emulation on the receiving side."""
        return random.random() > self.link_reliability(sender, receiver)

    # -- stats -------------------------------------------------------------
    def count(self, node_id: str, key: str):
        with self.lock:
            s = self.stats.setdefault(node_id, {"delivered": 0, "relayed": 0, "lost": 0})
            s[key] = s.get(key, 0) + 1

    # -- contact plan --------------------------------------------------------
    def build_plan(self, nodes: list[dict], health: dict[str, float]):
        """nodes: fleet dicts (online Pis); health: node_id -> anomaly score."""
        names = [GS_ID] + sorted(n["node_id"] for n in nodes)
        idx = {n: i for i, n in enumerate(names)}
        trust = {n["node_id"]: float(n.get("trust", 1.0)) for n in nodes}
        now = (time.time() - self.t0) % SIM_DURATION
        contacts = []
        for a in names:
            for b in names:
                if a == b:
                    continue
                ground_link = GS_ID in (a, b)
                link_rel = self.link_reliability(a, b)
                if b == GS_ID:
                    node_rel = 1.0
                else:  # AACR: a suspect receiver is an unreliable relay
                    score = float(health.get(b, 0.0) or 0.0)
                    node_rel = max(0.02, (1.0 - score)) * max(0.05, trust.get(b, 1.0))
                contacts.append(Contact(
                    sender=idx[a], receiver=idx[b],
                    start_time=now, end_time=now + 3600.0,
                    data_rate=1_000_000.0 if ground_link else 2_000_000.0,
                    energy_cost=1.0 if ground_link else 0.5,
                    reliability=round(link_rel * node_rel, 4)))
        return names, idx, ContactPlan(contacts, len(names)), now

    def _obs(self, plan: ContactPlan, node: int, dest: int, now: float):
        """Mirror of EmRL PPORoutingAdapter._build_obs (K = 16)."""
        bundle = Bundle(destination=dest, deadline=now + BUNDLE_TTL)
        n1 = max(plan.n_nodes - 1, 1)
        ttl = max(0.0, bundle.deadline - now)
        g = [node / n1, dest / n1, min(now / SIM_DURATION, 1.0), 0.0,
             min(bundle.hops, MAX_HOPS) / MAX_HOPS, min(ttl / MAX_TTL, 1.0)]
        upcoming = plan.get_contacts_from(node, now, window=min(ttl, 7200.0))
        pot = plan.delivery_potential_to(dest)
        upcoming = sorted(upcoming, key=lambda c: (c.start_time > now,
                                                   -pot.get(c.receiver, 0.0),
                                                   c.start_time, -c.data_rate))[:K]
        dist = plan.hop_distance_to(dest)
        feats = [[0.0] * CONTACT_FEATURES for _ in range(K)]
        mask = [False] * (K + 2)
        mask[K] = mask[K + 1] = True
        for k, c in enumerate(upcoming):
            dur = max(c.end_time - c.start_time, 1.0)
            feats[k] = [1.0, c.receiver / n1, min(c.start_time / SIM_DURATION, 1.0),
                        min(dur / MAX_CONTACT_DURATION, 1.0),
                        min(c.data_rate / MAX_DATA_RATE, 1.0),
                        min(c.energy_cost / MAX_ENERGY_COST, 1.0),
                        float(c.reliability),
                        min(dist.get(c.receiver, plan.n_nodes) / max(plan.n_nodes, 1), 1.0),
                        float(pot.get(c.receiver, 0.0))]
            mask[k] = True
        obs = g + [v for row in feats for v in row]
        obs = [min(1.0, max(0.0, v)) for v in obs]
        return obs, mask, upcoming, pot

    def _policy_probs(self, obs, mask, upcoming, pot):
        """Action probabilities over [contact_0..K-1, hold, drop]."""
        if self.session is not None and np is not None:
            x = np.asarray([obs], dtype=np.float32)
            logits = self.session.run(None, {self.session.get_inputs()[0].name: x})[0][0]
            logits = np.where(np.asarray(mask), logits, -1e9).astype(np.float64)
            e = np.exp(logits - logits.max())
            return (e / e.sum()).tolist()
        # encoder-only fallback: softmax over delivery potential
        import math
        probs = [0.0] * (K + 2)
        vals = [pot.get(c.receiver, 0.0) * c.reliability for c in upcoming]
        if vals:
            ex = [math.exp(8 * v) for v in vals]
            s = sum(ex)
            for i, v in enumerate(ex):
                probs[i] = v / s
        else:
            probs[K] = 1.0
        return probs

    # -- main entry --------------------------------------------------------
    def compute(self, nodes: list[dict], health: dict[str, float]) -> dict:
        online = [n for n in nodes if n.get("online") and n.get("role") != "GROUND"]
        names, idx, plan, now = self.build_plan(online, health)
        hosts = {n["node_id"]: f"{n['host']}:{n['agent_port']}" for n in online}
        decisions = {}
        for n in online:
            nid = n["node_id"]
            if self.policy == "direct":
                decisions[nid] = {"policy": "direct", "next_hop": GS_ID,
                                  "route": [{"id": GS_ID, "addr": "ground", "p": 1.0}],
                                  "path": [nid, GS_ID], "options": []}
                continue
            obs, mask, upcoming, pot = self._obs(plan, idx[nid], 0, now)
            probs = self._policy_probs(obs, mask, upcoming, pot)
            options = []
            for k, c in enumerate(upcoming):
                rid = names[c.receiver]
                # end-to-end reliability: this contact x the relay's onward potential
                onward = 1.0 if c.receiver == 0 else pot.get(c.receiver, 0.0) / POTENTIAL_DISCOUNT
                options.append({"id": rid, "p": round(probs[k], 4),
                                "reliability": c.reliability,
                                "path_reliability": round(c.reliability * onward, 4),
                                "potential": round(pot.get(c.receiver, 0.0), 4),
                                "addr": "ground" if rid == GS_ID else hosts.get(rid)})
            options.sort(key=lambda o: -o["p"])
            p_hold, p_drop = probs[K], probs[K + 1]
            best = options[0] if options else None
            policy_choice = "HOLD" if best is None or p_hold > best["p"] else best["id"]
            if self.shield:
                allowed = [o for o in options
                           if o["path_reliability"] >= SHIELD_MIN_RELIABILITY]
            else:
                allowed = options
            if policy_choice == "HOLD" or not allowed:
                next_hop = "HOLD"
            else:
                next_hop = allowed[0]["id"]
            for o in options:
                o["shielded"] = o not in allowed
            path = [nid] + ([next_hop] if next_hop != "HOLD" else ["(hold)"])
            if next_hop not in (GS_ID, "HOLD"):
                path.append(GS_ID)  # relay forwards straight to ground
            decisions[nid] = {
                "policy": "emrl", "next_hop": next_hop,
                "route": [{"id": o["id"], "addr": o["addr"], "p": o["p"]}
                          for o in allowed if o["addr"]],
                "policy_choice": policy_choice,
                "shield_overrode": next_hop != policy_choice,
                "options": options, "p_hold": round(p_hold, 4),
                "p_drop": round(p_drop, 4), "path": path,
                "potential": round(pot.get(idx[nid], 0.0), 4),
            }
        with self.lock:
            self.decisions = decisions
        return decisions

    def agent_routing_config(self, node_id: str) -> dict | None:
        d = self.decisions.get(node_id)
        if not d:
            return None
        return {"policy": d["policy"], "next_hop": d["next_hop"],
                "route": d["route"], "links": self.link_table(),
                "updated": round(time.time(), 1)}

    def needs_push(self, node_id: str, force_every_s: float = 30.0) -> bool:
        d = self.decisions.get(node_id)
        if not d:
            return False
        sig = (d["next_hop"], tuple(o["id"] for o in d["route"]),
               json.dumps(self.link_table(), sort_keys=True))
        last = self.last_pushed.get(node_id)
        if last is None or last[0] != sig or time.time() - last[1] > force_every_s:
            self.last_pushed[node_id] = (sig, time.time())
            return True
        return False

    def snapshot(self) -> dict:
        with self.lock:
            return {"policy": self.policy, "engine": self.engine,
                    "shield": self.shield, "shield_min_reliability": SHIELD_MIN_RELIABILITY,
                    "model": self.model_path.name if self.model_path else None,
                    "model_error": self.model_error,
                    "links": self.link_table(), "decisions": self.decisions,
                    "stats": self.stats, "gs_id": GS_ID,
                    "jammed_reliability": JAMMED_RELIABILITY}


ROUTER = EmRLRouter()
