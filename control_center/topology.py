"""Constellation topology for the RPi satellite testbed.

Which satellite pairs may form an inter-satellite link (ISL). The GS link is
always "pass-based" (SGP4 elevation). Topologies follow EmION
(github.com/info-gallary/emion):

  * presets ported from emion/experiments/scenarios.py::_edge_list
    (line, ring, star, mesh) plus "orbital" (any pair, geometry decides)
  * import of EmION scenario XML: the custom format (<nodes>/<links>,
    docs/scenario_format.md) and CORE-style XML (<devices>/<links>; WLAN
    members are linked when within the basic_range radius, as in EmION)
  * free editing: toggle any S_i - S_j edge from the GUI

isl_gating:
  "geometry" - an edge has contact only while SGP4 says line of sight and
               range <= ISL_MAX_KM (near-real)
  "always"   - an edge is always in contact (lab topology, EmION-style
               scheduled contact for the whole horizon)
"""

from __future__ import annotations

import json
import re
import threading
import xml.etree.ElementTree as ET

from .paths import DATA_DIR

TOPO_FILE = DATA_DIR / "topology.json"
PRESETS = ["orbital", "line", "ring", "star", "mesh"]


def natural_key(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def preset_edges(kind: str, sats: list[str]) -> list[list[str]]:
    """EmION _edge_list() mapped onto satellite ids (1-based order)."""
    n = len(sats)
    if kind == "line":
        return [[sats[i], sats[i + 1]] for i in range(n - 1)]
    if kind == "ring":
        e = [[sats[i], sats[i + 1]] for i in range(n - 1)]
        if n > 2:
            e.append([sats[-1], sats[0]])
        return e
    if kind == "star":
        return [[sats[0], s] for s in sats[1:]]
    if kind in ("mesh", "orbital"):
        return [[sats[i], sats[j]] for i in range(n) for j in range(i + 1, n)]
    raise ValueError(f"unknown topology preset {kind}")


def _num(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _range_mesh(members: list[int], pos: dict[int, tuple], rng: float) -> set:
    """EmION WLAN semantics (basic_range model): two WLAN members have a link
    when their canvas distance is within the WLAN range."""
    out = set()
    for x in range(len(members)):
        for y in range(x + 1, len(members)):
            a, b = members[x], members[y]
            (ax, ay), (bx, by) = pos.get(a, (0, 0)), pos.get(b, (0, 0))
            if ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 <= rng:
                out.add(tuple(sorted((a, b))))
    return out


def parse_emion_xml(text: str) -> dict:
    """Return {"name", "nodes": [labels in file order], "edges": [[i, j], ...]}
    with 0-based node indices, from EmION custom or CORE-style scenario XML.

    Point-to-point links / add_contact events become ISLs. Members of a
    wireless LAN are linked when within the WLAN range of each other at their
    initial canvas positions (EmION's basic_range model): hex_ring.xml is a
    6-ring, chain_relay.xml a 5-node chain."""
    root = ET.fromstring(text)
    name = root.get("name") or "EmION scenario"
    edges, pos = set(), {}
    kids = lambda tag: list(root.find(tag)) if root.find(tag) is not None else []
    if root.find("nodes") is not None:                       # EmION custom format
        ids = [n.get("id") for n in kids("nodes")]
        for i, n in enumerate(kids("nodes")):
            pos[i] = (_num(n.get("x")), _num(n.get("y")))
        wlan = {n.get("id") for n in kids("nodes") if n.get("wlan") == "true"}
        wlan |= {m.get("node") for m in kids("wlan")}
        for ln in kids("links"):
            a = ln.get("from") or ln.get("node1")
            b = ln.get("to") or ln.get("node2")
            if ln.get("kind") == "wlan":
                wlan |= {a, b}
            elif a in ids and b in ids and a != b:
                edges.add(tuple(sorted((ids.index(a), ids.index(b)))))
        for ev in kids("events"):
            a, b = ev.get("from"), ev.get("to")
            if ev.get("action") == "add_contact" and a in ids and b in ids and a != b:
                edges.add(tuple(sorted((ids.index(a), ids.index(b)))))
        members = sorted(ids.index(x) for x in wlan if x in ids)
        edges |= _range_mesh(members, pos, _num(root.get("wlan_range"), 200.0))
        nodes = [f"n{i}" for i in ids]
    elif root.find("devices") is not None:                   # CORE-style XML
        devs = kids("devices")
        ids = [d.get("id") for d in devs]
        nodes = [d.get("name") or f"n{d.get('id')}" for d in devs]
        for i, d in enumerate(devs):
            p = d.find("position")
            pos[i] = (_num(p.get("x")), _num(p.get("y"))) if p is not None else (0.0, 0.0)
        nets = {n.get("id"): [] for n in kids("networks")}
        ranges = {}
        for mc in kids("mobility_configurations"):
            if mc.get("model") == "basic_range":
                for c in mc:
                    if c.get("name") == "range":
                        ranges[mc.get("node")] = _num(c.get("value"), 200.0)
        for ln in kids("links"):
            a, b = ln.get("node1"), ln.get("node2")
            if a in nets and b in ids:
                nets[a].append(ids.index(b))
            elif b in nets and a in ids:
                nets[b].append(ids.index(a))
            elif a in ids and b in ids and a != b:
                edges.add(tuple(sorted((ids.index(a), ids.index(b)))))
        for net, members in nets.items():
            edges |= _range_mesh(sorted(set(members)), pos, ranges.get(net, float("inf")))
    else:
        raise ValueError("not an EmION scenario: expected <nodes> or <devices>")
    return {"name": name, "nodes": nodes, "edges": sorted(list(e) for e in edges)}


class Topology:
    def __init__(self):
        self.lock = threading.RLock()
        self.mode = "orbital"
        self.custom_edges: list[list[str]] = []
        self.isl_gating = "geometry"
        self.source = "preset: orbital"
        self.load()

    def load(self):
        if TOPO_FILE.exists():
            try:
                d = json.loads(TOPO_FILE.read_text())
                self.mode = d.get("mode", self.mode)
                self.custom_edges = d.get("custom_edges", [])
                self.isl_gating = d.get("isl_gating", self.isl_gating)
                self.source = d.get("source", self.source)
            except Exception:
                pass

    def save(self):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        TOPO_FILE.write_text(json.dumps({"mode": self.mode, "custom_edges": self.custom_edges,
                                         "isl_gating": self.isl_gating, "source": self.source},
                                        indent=2))

    def edges(self, sats: list[str]) -> list[list[str]]:
        sats = sorted(sats, key=natural_key)
        with self.lock:
            if self.mode == "custom":
                ok = set(sats)
                return [sorted(e, key=natural_key) for e in self.custom_edges
                        if e[0] in ok and e[1] in ok and e[0] != e[1]]
            return [sorted(e, key=natural_key) for e in preset_edges(self.mode, sats)]

    def set_preset(self, mode: str, sats: list[str]):
        if mode not in PRESETS:
            raise ValueError(mode)
        with self.lock:
            self.mode, self.source = mode, f"preset: {mode}"
            self.custom_edges = preset_edges(mode, sorted(sats, key=natural_key))
            self.save()

    def toggle_edge(self, a: str, b: str, sats: list[str]):
        with self.lock:
            if self.mode != "custom":
                self.custom_edges = self.edges(sats)
                self.mode = "custom"
            key = sorted((a, b), key=natural_key)
            if key in self.custom_edges:
                self.custom_edges.remove(key)
            else:
                self.custom_edges.append(key)
            self.source = "custom (edited)"
            self.save()

    def import_xml(self, text: str, filename: str, sats: list[str]) -> dict:
        sc = parse_emion_xml(text)
        sats = sorted(sats, key=natural_key)
        mapping = {i: sats[i] for i in range(min(len(sc["nodes"]), len(sats)))}
        with self.lock:
            self.mode = "custom"
            self.custom_edges = [[mapping[a], mapping[b]] for a, b in sc["edges"]
                                 if a in mapping and b in mapping]
            self.source = f"EmION XML: {filename}"
            self.save()
        return {"scenario": sc["name"], "xml_nodes": len(sc["nodes"]),
                "mapped": {sc["nodes"][i]: s for i, s in mapping.items()},
                "unmapped": sc["nodes"][len(mapping):], "edges": self.custom_edges}

    def set_gating(self, gating: str):
        if gating not in ("geometry", "always"):
            raise ValueError(gating)
        with self.lock:
            self.isl_gating = gating
            self.save()

    def snapshot(self, sats: list[str]) -> dict:
        return {"mode": self.mode, "edges": self.edges(sats), "isl_gating": self.isl_gating,
                "source": self.source, "presets": PRESETS}


TOPOLOGY = Topology()
