#!/usr/bin/env python3
"""EmION-RPi node agent — Algorithm XIV on a Raspberry Pi 5.

Single-file, Python 3 standard-library only (onnxruntime is optional and
used when installed). Deployed over SSH by the control center, or started
locally in simulation mode.

Implements, per Algorithm XIV (ONNX-Based Local-Global Knowledge Sharing
and Topology-Aware Inference):
  step 1-3 : init, telemetry collection/normalization, ONNX inference
  step 4   : signed compact knowledge packet
  step 5-7 : severity-based routing to Primary/Backup Cluster Head or
             trusted neighbour, with store-carry-forward fallback
  step 8   : cluster-head verification, dedup, fusion, signed summaries
  step 12  : verified model update with hash/signature/version check,
             rollback copy, test inference before activation
  step 13  : event logging + heartbeats to the Ground Authority

EmAD integration: when models/active.onnx is an EmAD window model (input
[1, F, W], metadata emad_*) and emad_replay.npz is present, the agent replays
real ESA mission telemetry through it (the Pi acts as the spacecraft OBC).
EmRL integration: the Ground Station pushes a "routing" config computed by
the EmRL policy; packets then follow that route (direct to GS, relayed via a
peer Pi through /relay, or held for store-carry-forward).

Roles (set in config.json, changeable live from the control center):
  NODE | CLUSTER_HEAD_PRIMARY | CLUSTER_HEAD_BACKUP
"""

import hashlib
import hmac
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CONFIG_FILE = BASE_DIR / "config.json"
MODELS_DIR = BASE_DIR / "models"
ACTIVE_MODEL = MODELS_DIR / "active.onnx"
BACKUP_MODEL = MODELS_DIR / "previous.onnx"
MODEL_META = MODELS_DIR / "active_meta.json"
REPLAY_FILE = BASE_DIR / "emad_replay.npz"

try:
    import onnxruntime as ort
except ImportError:
    ort = None

# --------------------------------------------------------------------------
# config / crypto helpers (mirrors control_center/security.py)
# --------------------------------------------------------------------------

DEFAULT_CONFIG = {
    "node_id": "rpi-unnamed",
    "role": "NODE",
    "cluster": "cluster-1",
    "swarm_key": "",
    "ground_url": "http://127.0.0.1:8000",
    "agent_port": 8800,
    "peers": {"primary": None, "backup": None, "neighbour": None},
    "thresholds": {"suspicious": 0.6, "critical": 0.85},
    "telemetry_interval_s": 3.0,
    "heartbeat_interval_s": 5.0,
    "contact_plan": {"always_on": True, "period_s": 60, "window_s": 20},
    "simulate": False,
    "routing": None,          # pushed by the GS EmRL router
}


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_FILE.exists():
        try:
            cfg.update(json.loads(CONFIG_FILE.read_text()))
        except Exception:
            pass
    return cfg


CFG = load_config()
LOCK = threading.RLock()


def save_config():
    with LOCK:
        CONFIG_FILE.write_text(json.dumps(CFG, indent=2))


def canonical(payload):
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()


def sign(payload):
    return hmac.new(CFG["swarm_key"].encode(), canonical(payload),
                    hashlib.sha256).hexdigest()


def verify(payload, sig):
    return bool(sig) and hmac.compare_digest(sign(payload), sig)


def envelope(kind, body):
    p = {"kind": kind, "ts": time.time(), "body": body}
    p["sig"] = sign({k: v for k, v in p.items() if k != "sig"})
    return p


def check_envelope(env, max_age_s=900.0):
    sig = env.get("sig", "")
    payload = {k: v for k, v in env.items() if k != "sig"}
    if not verify(payload, sig):
        return False
    return abs(time.time() - float(env.get("ts", 0))) <= max_age_s


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)


def http_post(url, obj, timeout=6):
    data = json.dumps(obj).encode()
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode() or "{}")


# --------------------------------------------------------------------------
# step 2 — telemetry collection & normalization
# --------------------------------------------------------------------------

_sim_state = {"anomaly_until": 0.0, "auth_fail": 0}


def inject_anomaly(seconds=30):
    _sim_state["anomaly_until"] = time.time() + seconds
    REPLAY.inject(seconds)


def collect_telemetry():
    """Normalized 0..1 feature dict from the local system (or simulation)."""
    if CFG.get("simulate") or not sys.platform.startswith("linux"):
        anomalous = time.time() < _sim_state["anomaly_until"]
        base = 0.65 if anomalous else 0.15
        jitter = lambda: max(0.0, min(1.0, base + random.gauss(0, 0.08)))
        if anomalous:
            _sim_state["auth_fail"] += random.random() < 0.5
        feats = {
            "cpu_load": jitter(), "mem_used": jitter(), "temp": jitter(),
            "disk_used": max(0.0, min(1.0, 0.3 + random.gauss(0, 0.02))),
            "net_err": jitter() if anomalous else abs(random.gauss(0, 0.02)),
            "auth_fail": min(1.0, _sim_state["auth_fail"] / 10.0),
        }
    else:
        try:
            load1 = float(Path("/proc/loadavg").read_text().split()[0])
            cpu_load = min(1.0, load1 / (os.cpu_count() or 4))
        except Exception:
            cpu_load = 0.0
        try:
            mem = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                k, v = line.split(":", 1)
                mem[k] = float(v.strip().split()[0])
            mem_used = 1.0 - (mem.get("MemAvailable", 0) / max(mem.get("MemTotal", 1), 1))
        except Exception:
            mem_used = 0.0
        try:
            temp_c = float(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000.0
            temp = max(0.0, min(1.0, (temp_c - 30.0) / 55.0))  # 30-85 C -> 0-1
        except Exception:
            temp = 0.0
        try:
            du = shutil.disk_usage("/")
            disk_used = du.used / du.total
        except Exception:
            disk_used = 0.0
        try:
            out = subprocess.run(
                ["journalctl", "-q", "--since", "-5min", "-t", "sshd",
                 "-g", "Failed password"],
                capture_output=True, text=True, timeout=5)
            auth_fail = min(1.0, len(out.stdout.splitlines()) / 10.0)
        except Exception:
            auth_fail = 0.0
        feats = {"cpu_load": cpu_load, "mem_used": mem_used, "temp": temp,
                 "disk_used": disk_used, "net_err": 0.0, "auth_fail": auth_fail}
    feats["host"] = local_ip()
    return feats


def local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


FEATURE_ORDER = ["cpu_load", "mem_used", "temp", "disk_used", "net_err", "auth_fail"]
EMAD_EVIDENCE = ["emad_class", "emad_conf", "esa_true", "esa_row"]


# --------------------------------------------------------------------------
# step 3 — inference (ONNX Runtime, heuristic fallback)
# --------------------------------------------------------------------------

_ort_session = None
_model_version = "-"
_model_info = {}     # EmAD metadata read from the ONNX model (classes, window)


class MissionReplay:
    """Replays real ESA mission telemetry (EmAD preprocessed features).

    emad_replay.npz holds X [T, F] (float16), y [T] (true ESA labels),
    nominal_ends / anomaly_ends (window end rows usable for nominal replay and
    for injected anomalies) and class_names. Each telemetry tick advances the
    cursor; inject() switches to the anomaly track for N seconds.
    """

    def __init__(self):
        self.ok = False
        self.err = ""
        try:
            import numpy
            d = numpy.load(REPLAY_FILE, allow_pickle=False)
            self.X = d["X"].astype(numpy.float32)
            self.y = d["y"].astype(int)
            self.nominal = [int(v) for v in d["nominal_ends"]]
            self.anomaly = [int(v) for v in d["anomaly_ends"]]
            self.names = [str(v) for v in d["class_names"]]
            self.window = int(d["window"])
            self.step = int(d["step"]) if "step" in d else 3
            seed = sum(ord(c) for c in CFG.get("node_id", "x"))
            self.ni = (seed * 37) % len(self.nominal)   # nodes start at different rows
            self.ai = 0
            self.anomaly_until = 0.0
            self.ok = True
        except FileNotFoundError:
            self.err = "no emad_replay.npz"
        except Exception as e:  # numpy missing or bad file
            self.err = str(e)

    def inject(self, seconds):
        if self.ok:
            self.anomaly_until = time.time() + seconds
            self.ai = 0

    def next_window(self):
        """Return (window [1, F, W] float32, end_row, true_label)."""
        if time.time() < self.anomaly_until:
            end = self.anomaly[self.ai % len(self.anomaly)]
            self.ai += self.step
        else:
            end = self.nominal[self.ni % len(self.nominal)]
            self.ni += self.step
        w = self.X[end - self.window + 1:end + 1].T[None, :, :]
        return w, end, int(self.y[end])


REPLAY = MissionReplay() if REPLAY_FILE.exists() else None


def load_model():
    global _ort_session, _model_version, _model_info
    _ort_session = None
    _model_version = "-"
    _model_info = {}
    if MODEL_META.exists():
        try:
            _model_version = json.loads(MODEL_META.read_text()).get("version", "-")
        except Exception:
            pass
    if ort and ACTIVE_MODEL.exists():
        try:
            _ort_session = ort.InferenceSession(str(ACTIVE_MODEL),
                                                providers=["CPUExecutionProvider"])
            _model_info = model_info(_ort_session)
            log(f"ONNX model {_model_version} loaded "
                f"({_model_info.get('name', 'generic')}, input {_model_info.get('shape')})")
        except Exception as e:
            log(f"ONNX load failed ({e}); using heuristic scorer")


def model_info(session):
    inp = session.get_inputs()[0]
    info = {"shape": inp.shape}
    try:
        meta = session.get_modelmeta().custom_metadata_map
    except Exception:
        meta = {}
    if meta.get("emad_classes"):
        info.update(name=meta.get("emad_model", "EmAD"),
                    classes=json.loads(meta["emad_classes"]),
                    nominal=json.loads(meta.get("emad_nominal", "[0]")),
                    window=int(meta.get("emad_window", 50)),
                    n_features=int(meta.get("emad_n_features", 0)))
    return info


def _softmax(v):
    m = max(v)
    e = [pow(2.718281828, x - m) for x in v]
    s = sum(e)
    return [x / s for x in e]


def run_inference(feats, session=None, info=None):
    """Return (score 0..1, label). Uses ONNX when available, else heuristic.

    EmAD window models consume a replayed ESA telemetry window; their class
    probabilities become the anomaly score (1 - P(nominal classes)) and the
    predicted / true ESA classes are added to `feats` as evidence.
    """
    session = session if session is not None else _ort_session
    info = info if info is not None else _model_info
    x = [float(feats.get(k, 0.0)) for k in FEATURE_ORDER]
    score = None
    if session is not None and info.get("classes"):
        try:
            import numpy
            if REPLAY is not None and REPLAY.ok and not feats.get("_test"):
                win, row, true_lbl = REPLAY.next_window()
            else:  # test inference / no replay data: neutral window
                win = numpy.zeros((1, info["n_features"], info["window"]), numpy.float32)
                row, true_lbl = -1, -1
            inp = session.get_inputs()[0]
            logits = session.run(None, {inp.name: win.astype(numpy.float32)})[0][0]
            probs = _softmax([float(v) for v in logits])
            names = info["classes"]
            pred = max(range(len(probs)), key=lambda i: probs[i])
            score = 1.0 - sum(probs[i] for i in info["nominal"] if i < len(probs))
            score = max(0.0, min(1.0, score))
            feats["emad_class"] = names[pred] if pred < len(names) else str(pred)
            feats["emad_conf"] = round(probs[pred], 4)
            if true_lbl >= 0:
                feats["esa_row"] = row
                feats["esa_true"] = names[true_lbl] if true_lbl < len(names) else str(true_lbl)
        except Exception as e:
            log(f"EmAD inference error, heuristic fallback: {e}")
    elif session is not None:
        try:
            import numpy  # onnxruntime ships numpy
            inp = session.get_inputs()[0]
            arr = numpy.array([x], dtype=numpy.float32)
            need = 1
            for d in inp.shape[1:]:
                if isinstance(d, int):
                    need *= d
            if need != len(x):  # pad/trim to model input size
                arr = numpy.resize(arr, (1, need)).astype(numpy.float32)
            out = session.run(None, {inp.name: arr.reshape([1, -1])})[0]
            flat = numpy.asarray(out).flatten().astype(float)
            score = float(1.0 / (1.0 + pow(2.718281828, -flat[0]))) \
                if flat[0] < 0 or flat[0] > 1 else float(flat[0])
        except Exception as e:
            log(f"inference error, heuristic fallback: {e}")
    if score is None:
        # heuristic: weighted anomaly evidence, matches EmAD feature intuition
        w = {"cpu_load": .2, "mem_used": .15, "temp": .2, "disk_used": .05,
             "net_err": .2, "auth_fail": .2}
        score = sum(w[k] * float(feats.get(k, 0.0)) for k in w)
        score = max(0.0, min(1.0, score * 1.6))
    th = CFG["thresholds"]
    label = ("CRITICAL" if score >= th["critical"] else
             "SUSPICIOUS" if score >= th["suspicious"] else "NORMAL")
    return score, label


# --------------------------------------------------------------------------
# steps 4-7 — knowledge packets & topology-aware routing
# --------------------------------------------------------------------------

_pkt_counter = 0
STORE_QUEUE = deque(maxlen=500)   # store-carry-forward buffer (step 7)
ROUTING_PENALTIES = {}            # node_id -> until_ts (step 6)

# reported in every heartbeat so the ground dashboard has a continuous view of
# local inference, not just the packets that were routed to it
INFER_COUNTS = {"NORMAL": 0, "SUSPICIOUS": 0, "CRITICAL": 0}
LAST_RESULT = {"score": None, "label": None, "t": 0.0}


def make_packet(feats, score, label):
    global _pkt_counter
    _pkt_counter += 1
    body = {
        "packet_id": f"{CFG['node_id']}-{int(time.time())}-{_pkt_counter}",
        "source": CFG["node_id"],
        "cluster": CFG["cluster"],
        "prediction": label,
        "score": round(score, 4),
        "confidence": round(abs(score - 0.5) * 2, 4),
        "evidence": dict({k: round(float(feats.get(k, 0)), 3) for k in FEATURE_ORDER},
                         **{k: feats[k] for k in EMAD_EVIDENCE if k in feats}),
        "model_version": _model_version,
    }
    st = sim_state()
    if st:  # mission time + orbital position at detection (on-board geotag)
        body["t_sim"] = round(sim_now(), 1)
        body["orbit"] = {"sat": st.get("name"), "lat": st.get("lat"), "lon": st.get("lon"),
                         "alt_km": st.get("alt_km"), "sunlit": st.get("sunlit")}
    return envelope("knowledge_packet", body)


def in_contact_window():
    cp = CFG["contact_plan"]
    if cp.get("always_on", True):
        return True
    return (time.time() % cp.get("period_s", 60)) < cp.get("window_s", 20)


def send_packet_to(addr, pkt):
    if not addr:
        return False
    try:
        http_post(f"http://{addr}/packet", pkt, timeout=4)
        return True
    except Exception:
        return False


def send_to_ground(path, obj):
    try:
        http_post(f"{CFG['ground_url']}{path}", obj, timeout=6)
        return True
    except Exception:
        return False


# ---- EmRL routing (pushed by the Ground Station) -------------------------

RELAY_QUEUE = deque(maxlen=500)   # packets relayed for other nodes (DTN custody)
ROUTE_STATS = {"direct": 0, "via_peer": 0, "held": 0, "relayed_for_peers": 0,
               "dropped_jammed": 0}


# ---- orbit simulation uplink (GS -> satellite, 1 Hz, signed) --------------
# The GS propagates this satellite's real orbit (SGP4) and sends its state:
# position, sunlight, battery, which links have a contact *now* (GS pass,
# cross-link) and the current EmRL route. In this mode every bundle is held in
# DTN custody and only moves when its EmRL next hop has a real contact.

SIM = {"state": None, "rx": 0.0}
DTN_QUEUE = deque(maxlen=3000)    # (packet, path) bundles in custody
DTN_RATE = 6                      # bundles per link per 0.5 s tick
_sim_links_prev = {}


def sim_state():
    st = SIM["state"]
    return st if st is not None and time.time() - SIM["rx"] < 10 else None


def sim_now():
    st = SIM["state"] or {}
    return float(st.get("t", time.time())) + (time.time() - SIM["rx"]) * float(st.get("speed", 1.0))


def on_sim_uplink(body):
    SIM["state"], SIM["rx"] = body, time.time()
    if body.get("routing") is not None:
        with LOCK:
            CFG["routing"] = body["routing"]
    for peer, ln in (body.get("links") or {}).items():
        up = bool(ln.get("up"))
        if _sim_links_prev.get(peer) is not None and _sim_links_prev[peer] != up:
            log(f"{'AOS' if up else 'LOS'} {CFG['node_id']}<->{peer} "
                f"({body.get('name')} lat {body.get('lat')} lon {body.get('lon')})")
        _sim_links_prev[peer] = up


def dtn_enqueue(pkt, path, urgent=False):
    if urgent:
        DTN_QUEUE.appendleft((pkt, path))
    else:
        DTN_QUEUE.append((pkt, path))


def dtn_step():
    """Move bundles along the EmRL next hop when that link has a contact."""
    st = sim_state()
    if not st or not DTN_QUEUE:
        return
    routing = CFG.get("routing") or {}
    nh = routing.get("next_hop")
    links = st.get("links") or {}
    me = CFG["node_id"]
    if nh in (None, "HOLD") or not links.get(nh, {}).get("up"):
        return
    sent, kept = 0, deque()
    while DTN_QUEUE and sent < DTN_RATE:
        pkt, path = DTN_QUEUE.popleft()
        if nh in path:                      # never bounce a bundle back
            kept.append((pkt, path))
            continue
        if nh == "GS":
            ok = send_to_ground(f"/ingest/packet?path={','.join(path)}", pkt)
            key = "direct"
        else:
            try:
                http_post(f"http://{links[nh]['addr']}/relay",
                          {"from": me, "pkt": pkt, "path": path}, timeout=3)
                ok, key = True, "via_peer"
            except Exception:
                ok = False
        if not ok:
            kept.append((pkt, path))
            break
        ROUTE_STATS[key] += 1
        sent += 1
    while kept:
        DTN_QUEUE.appendleft(kept.pop())


def dtn_loop():
    while True:
        try:
            dtn_step()
        except Exception as e:
            log(f"dtn error: {e}")
        time.sleep(0.5)


def emrl_routing():
    r = CFG.get("routing")
    return r if isinstance(r, dict) and r.get("route") is not None else None


def link_jammed(a, b):
    r = emrl_routing() or {}
    key = "|".join(sorted((a, b)))
    return bool((r.get("links") or {}).get(key, {}).get("jammed"))


def deliver_via_route(pkt, routing):
    """Forward along the GS-computed EmRL route. Returns a short description,
    or None when the packet must be held (store-carry-forward)."""
    if routing.get("next_hop") == "HOLD":
        return None
    me = CFG["node_id"]
    for hop in routing.get("route", []):
        addr = hop.get("addr")
        if not addr:
            continue
        if addr == "ground":
            if send_to_ground(f"/ingest/packet?hop={me}", pkt):
                ROUTE_STATS["direct"] += 1
                return "GS"
        else:
            try:
                http_post(f"http://{addr}/relay", {"from": me, "pkt": pkt}, timeout=4)
                ROUTE_STATS["via_peer"] += 1
                return f"{hop.get('id')}->GS"
            except Exception:
                continue
    return None


def route_packet(pkt, label):
    """Severity-based delivery per steps 5-7 (EmRL route when pushed by GS)."""
    if sim_state():                   # near-real orbit mode: DTN custody
        if CFG["role"].startswith("CLUSTER_HEAD"):
            CH.ingest(pkt)
        dtn_enqueue(pkt, [CFG["node_id"]], urgent=(label != "NORMAL"))
        return "custody (DTN)"
    routing = emrl_routing()
    if routing:
        if CFG["role"].startswith("CLUSTER_HEAD"):
            CH.ingest(pkt)            # still fuse own packets into summaries
        if label == "NORMAL":
            STORE_QUEUE.append(pkt)   # bulk data waits for the contact window
            return "queued"
        res = deliver_via_route(pkt, routing)
        if res is None:
            STORE_QUEUE.append(pkt)
            ROUTE_STATS["held"] += 1
            return "held (EmRL)"
        if label == "CRITICAL":
            ROUTING_PENALTIES[pkt["body"]["source"]] = time.time() + 120
        return res

    peers = CFG.get("peers", {})
    primary, backup = peers.get("primary"), peers.get("backup")
    neighbour = peers.get("neighbour")
    i_am_ch = CFG["role"].startswith("CLUSTER_HEAD")

    if i_am_ch:  # cluster heads ingest their own packets directly
        CH.ingest(pkt)
        return "self"

    if label == "NORMAL":
        STORE_QUEUE.append(pkt)
        return "queued"

    if label == "SUSPICIOUS":
        for addr in (primary, backup, neighbour):
            if send_packet_to(addr, pkt):
                return addr
        if send_to_ground("/ingest/packet", pkt):
            return "ground"
        STORE_QUEUE.append(pkt)
        return "stored"

    # CRITICAL: primary + backup + trusted neighbour (step 6)
    delivered = [a for a in (primary, backup, neighbour) if send_packet_to(a, pkt)]
    if not delivered and send_to_ground("/ingest/packet", pkt):
        delivered = ["ground"]
    if not delivered:
        STORE_QUEUE.append(pkt)
        return "stored"
    src = pkt["body"]["source"]
    ROUTING_PENALTIES[src] = time.time() + 120  # reduce routing preference
    return ",".join(delivered)


def flush_queue():
    """Transmit stored NORMAL packets during a contact window (step 5/7)."""
    # custody-transferred packets from peers go to the GS first
    while RELAY_QUEUE:
        if not send_to_ground(f"/ingest/packet?via={CFG['node_id']}", RELAY_QUEUE[0]):
            break
        RELAY_QUEUE.popleft()
    if not STORE_QUEUE or not in_contact_window():
        return
    routing = emrl_routing()
    if routing:
        sent = 0
        while STORE_QUEUE and sent < 20:
            if deliver_via_route(STORE_QUEUE[0], routing) is None:
                break
            STORE_QUEUE.popleft()
            sent += 1
        return
    peers = CFG.get("peers", {})
    target = peers.get("primary") or peers.get("backup") or peers.get("neighbour")
    sent = 0
    while STORE_QUEUE and sent < 20:
        pkt = STORE_QUEUE.popleft()
        ok = send_packet_to(target, pkt) if target else \
            send_to_ground("/ingest/packet", pkt)
        if not ok:
            STORE_QUEUE.appendleft(pkt)
            break
        sent += 1


# --------------------------------------------------------------------------
# step 8 — cluster-head aggregation
# --------------------------------------------------------------------------

class ClusterHead:
    def __init__(self):
        self.buffer = []
        self.seen = deque(maxlen=2000)
        self.lock = threading.Lock()

    def ingest(self, pkt):
        if not check_envelope(pkt):
            send_to_ground("/ingest/event", {
                "type": "packet_rejected", "node": CFG["node_id"],
                "detail": "bad signature or stale packet"})
            return False
        body = pkt["body"]
        with self.lock:
            if body["packet_id"] in self.seen:  # duplicate removal
                return True
            self.seen.append(body["packet_id"])
            self.buffer.append(body)
        if body["prediction"] == "CRITICAL":  # urgent forward
            send_to_ground("/ingest/packet", pkt)
        return True

    def fuse_and_report(self):
        with self.lock:
            batch, self.buffer = self.buffer, []
        if not batch:
            return
        by_src = {}
        for b in batch:
            by_src.setdefault(b["source"], []).append(b)
        summary = {
            "cluster": CFG["cluster"],
            "cluster_head": CFG["node_id"],
            "packet_count": len(batch),
            "nodes": {
                src: {
                    "count": len(items),
                    "mean_score": round(sum(i["score"] for i in items) / len(items), 4),
                    "worst": max(items, key=lambda i: i["score"])["prediction"],
                } for src, items in by_src.items()
            },
            "incidents": [b for b in batch if b["prediction"] != "NORMAL"][:20],
        }
        send_to_ground("/ingest/summary", envelope("cluster_summary", summary))


CH = ClusterHead()


# --------------------------------------------------------------------------
# step 12 — verified model update & rollback
# --------------------------------------------------------------------------

def apply_model_update(manifest):
    """Verify signature/hash/version, back up, test-infer, then activate."""
    required = {k: manifest.get(k) for k in ("version", "file", "sha256", "thresholds")}
    if not verify(required, manifest.get("sig", "")):
        return {"ok": False, "error": "manifest signature invalid"}
    if manifest["version"] == _model_version:
        return {"ok": True, "detail": "already on this version"}

    MODELS_DIR.mkdir(exist_ok=True)
    tmp = MODELS_DIR / "incoming.onnx"
    try:
        urllib.request.urlretrieve(manifest["url"], tmp)
    except Exception as e:
        return {"ok": False, "error": f"download failed: {e}"}

    h = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if h != manifest["sha256"]:
        tmp.unlink(missing_ok=True)
        return {"ok": False, "error": "hash mismatch — update rejected"}

    if ort:  # test inference before activation
        try:
            test = ort.InferenceSession(str(tmp), providers=["CPUExecutionProvider"])
            test_feats = dict({k: 0.1 for k in FEATURE_ORDER}, _test=1)
            run_inference(test_feats, session=test, info=model_info(test))
        except Exception as e:
            tmp.unlink(missing_ok=True)
            return {"ok": False, "error": f"test inference failed: {e}"}

    if ACTIVE_MODEL.exists():  # keep previous model for rollback
        shutil.copy2(ACTIVE_MODEL, BACKUP_MODEL)
    shutil.move(str(tmp), ACTIVE_MODEL)
    MODEL_META.write_text(json.dumps({"version": manifest["version"],
                                      "sha256": manifest["sha256"],
                                      "activated": time.time()}))
    with LOCK:
        CFG["thresholds"] = manifest.get("thresholds", CFG["thresholds"])
        save_config()
    load_model()
    send_to_ground("/ingest/event", {"type": "model_activated",
                                     "node": CFG["node_id"],
                                     "detail": f"version {manifest['version']}"})
    return {"ok": True, "detail": f"activated {manifest['version']}"}


def rollback_model():
    if not BACKUP_MODEL.exists():
        return {"ok": False, "error": "no previous model to roll back to"}
    shutil.copy2(BACKUP_MODEL, ACTIVE_MODEL)
    MODEL_META.write_text(json.dumps({"version": "rollback", "activated": time.time()}))
    load_model()
    send_to_ground("/ingest/event", {"type": "model_rollback",
                                     "node": CFG["node_id"], "detail": "rolled back"})
    return {"ok": True, "detail": "rolled back to previous model"}


# --------------------------------------------------------------------------
# agent HTTP API (control center + peer nodes talk to this)
# --------------------------------------------------------------------------

_last_hop = [None]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(n).decode() or "{}")

    def do_GET(self):
        if self.path == "/status":
            self._json({"node_id": CFG["node_id"], "role": CFG["role"],
                        "cluster": CFG["cluster"], "model_version": _model_version,
                        "queue": len(STORE_QUEUE), "onnx_runtime": ort is not None,
                        "penalties": ROUTING_PENALTIES,
                        "routing": CFG.get("routing"), "route_stats": ROUTE_STATS,
                        "emad": {"model": _model_info.get("name"),
                                 "replay": bool(REPLAY and REPLAY.ok),
                                 "replay_error": REPLAY.err if REPLAY else "no file"}})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        try:
            body = self._body()
        except Exception:
            return self._json({"error": "bad json"}, 400)

        if self.path == "/packet":            # peer -> cluster head
            ok = CH.ingest(body)
            return self._json({"ok": ok})

        if self.path == "/relay":             # EmRL: DTN relay toward the GS
            pkt, src = body.get("pkt") or {}, str(body.get("from", ""))
            if not check_envelope(pkt, max_age_s=6 * 3600):
                return self._json({"ok": False, "error": "bad signature"}, 403)
            st = sim_state()
            if st:                            # custody transfer over the cross-link
                ln = (st.get("links") or {}).get(src, {})
                if not ln.get("up") or (ln.get("jammed") and random.random() > 0.05):
                    ROUTE_STATS["dropped_jammed"] += 1   # no contact / jammed: lost
                    return self._json({"ok": True})
                ROUTE_STATS["relayed_for_peers"] += 1
                path = [str(x) for x in (body.get("path") or [src])] + [CFG["node_id"]]
                dtn_enqueue(pkt, path, urgent=pkt.get("body", {}).get("prediction") != "NORMAL")
                return self._json({"ok": True, "custody": CFG["node_id"]})
            if link_jammed(src, CFG["node_id"]) and random.random() > 0.05:
                ROUTE_STATS["dropped_jammed"] += 1   # emulated loss on jammed ISL
                return self._json({"ok": True})
            ROUTE_STATS["relayed_for_peers"] += 1
            if CFG["role"].startswith("CLUSTER_HEAD"):
                CH.ingest(pkt)
            if not send_to_ground(f"/ingest/packet?via={CFG['node_id']}", pkt):
                RELAY_QUEUE.append(pkt)      # custody: retry in flush_queue
            return self._json({"ok": True})

        if self.path == "/inject":            # demo: force an anomaly
            inject_anomaly(int(body.get("seconds", 30)))
            return self._json({"ok": True, "detail": "anomaly injected"})

        # everything below must be signed by the ground authority
        if not check_envelope(body):
            return self._json({"ok": False, "error": "signature check failed"}, 403)
        cmd = body.get("body", {})

        if self.path == "/sim":               # orbit state + EmRL route from GS
            on_sim_uplink(cmd)
            return self._json({"ok": True, "queue": len(DTN_QUEUE)})

        if self.path == "/config":            # live role/peer/threshold change
            with LOCK:
                for k in ("role", "cluster", "peers", "thresholds",
                          "contact_plan", "ground_url", "node_id", "routing"):
                    if k in cmd:
                        CFG[k] = cmd[k]
                save_config()
            if set(cmd) - {"routing"}:
                log(f"config updated: role={CFG['role']} peers={CFG.get('peers')}")
            elif (cmd.get("routing") or {}).get("next_hop") != _last_hop[0]:
                _last_hop[0] = (cmd.get("routing") or {}).get("next_hop")
                log(f"EmRL route update: next hop = {_last_hop[0]}")
            return self._json({"ok": True, "role": CFG["role"]})

        if self.path == "/model/update":
            return self._json(apply_model_update(cmd))

        if self.path == "/model/rollback":
            return self._json(rollback_model())

        if self.path == "/command":           # remote shell (signed only)
            try:
                r = subprocess.run(cmd.get("command", "true"), shell=True,
                                   capture_output=True, text=True, timeout=60)
                return self._json({"ok": True, "exit_code": r.returncode,
                                   "stdout": r.stdout[-8000:], "stderr": r.stderr[-4000:]})
            except Exception as e:
                return self._json({"ok": False, "error": str(e)})

        return self._json({"error": "not found"}, 404)


# --------------------------------------------------------------------------
# main loops
# --------------------------------------------------------------------------

def telemetry_loop():
    while True:
        try:
            feats = collect_telemetry()
            score, label = run_inference(feats)
            INFER_COUNTS[label] = INFER_COUNTS.get(label, 0) + 1
            LAST_RESULT.update(score=round(score, 4), label=label, t=time.time(),
                               **{k: feats.get(k) for k in EMAD_EVIDENCE})
            pkt = make_packet(feats, score, label)
            routed = route_packet(pkt, label)
            if label != "NORMAL":
                extra = f" EmAD={feats['emad_class']} (ESA truth: {feats.get('esa_true')})" \
                    if "emad_class" in feats else ""
                log(f"{label} score={score:.2f}{extra} -> {routed}")
            flush_queue()
        except Exception as e:
            log(f"telemetry loop error: {e}")
        time.sleep(float(CFG.get("telemetry_interval_s", 3)))


def heartbeat_loop():
    while True:
        try:
            feats = collect_telemetry()
            send_to_ground("/ingest/heartbeat", envelope("heartbeat", {
                "node_id": CFG["node_id"], "role": CFG["role"],
                "cluster": CFG["cluster"], "model_version": _model_version,
                "queue": len(STORE_QUEUE), "telemetry": feats,
                "agent_port": CFG["agent_port"],
                "inference": dict(LAST_RESULT), "counts": dict(INFER_COUNTS),
                "route": {"next_hop": (emrl_routing() or {}).get("next_hop"),
                          "stats": dict(ROUTE_STATS), "relay_queue": len(RELAY_QUEUE),
                          "dtn_queue": len(DTN_QUEUE),
                          "dtn_urgent": sum(1 for p, _ in list(DTN_QUEUE)
                                            if p.get("body", {}).get("prediction") != "NORMAL")},
                "emad": {"model": _model_info.get("name"),
                         "replay": bool(REPLAY and REPLAY.ok),
                         "last": {k: LAST_RESULT.get(k) for k in
                                  ("emad_class", "esa_true", "esa_row")}},
            }))
        except Exception:
            pass
        time.sleep(float(CFG.get("heartbeat_interval_s", 5)))


def fusion_loop():
    while True:
        try:
            if CFG["role"].startswith("CLUSTER_HEAD"):
                CH.fuse_and_report()
        except Exception as e:
            log(f"fusion error: {e}")
        time.sleep(10)


def main():
    log(f"agent starting: {CFG['node_id']} role={CFG['role']} "
        f"port={CFG['agent_port']} onnxruntime={'yes' if ort else 'no'} "
        f"esa_replay={'yes' if REPLAY and REPLAY.ok else (REPLAY.err if REPLAY else 'no file')}")
    MODELS_DIR.mkdir(exist_ok=True)
    load_model()
    for fn in (telemetry_loop, heartbeat_loop, fusion_loop, dtn_loop):
        threading.Thread(target=fn, daemon=True).start()
    server = ThreadingHTTPServer(("0.0.0.0", int(CFG["agent_port"])), Handler)
    log(f"agent HTTP API on :{CFG['agent_port']}")
    server.serve_forever()


if __name__ == "__main__":
    main()
