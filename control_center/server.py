"""EmION-RPi Swarm Control Center — FastAPI server (Ground/Global Authority).

Runs on any laptop. Serves the GUI, exposes the fleet/role/model REST API,
receives heartbeats, knowledge packets and cluster summaries from agents
(Algorithm XIV steps 8-11), and streams live events to the browser over
WebSocket.
"""

from __future__ import annotations

import asyncio
import json
import socket
import time
from collections import deque
from pathlib import Path

from fastapi import FastAPI, Request, UploadFile, File, Form, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
import concurrent.futures
import ipaddress
import os

from . import bootstrap
_BOOT = bootstrap.ensure_models()   # fresh clone: install bundled EmRL/EmAD models
if _BOOT:
    print("  First start: installed", ", ".join(_BOOT))
from . import discovery, models_registry, security, sshops, virtual_nodes
from .emrl_router import ROUTER, GS_ID
from .fleet import Fleet, ROLES
from .history import HISTORY
from .topology import TOPOLOGY, natural_key

app = FastAPI(title="EmION-RPi Swarm Control Center")
fleet = Fleet()

# ---------------------------------------------------------------------------
# The GUI and every control API open on the Ground Station machine only.
# Remote hosts (the Pis) may only use the agent-facing endpoints.
# Set EMION_GUI_ALLOW_REMOTE=1 to allow viewing from another machine.
# ---------------------------------------------------------------------------
AGENT_PATHS = ("/ingest/", "/api/models/download/")
ALLOW_REMOTE_GUI = os.environ.get("EMION_GUI_ALLOW_REMOTE") == "1"


def _is_local(host: str | None) -> bool:
    try:
        return host is not None and ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host in ("localhost", "testclient")


@app.middleware("http")
async def gs_only(request: Request, call_next):
    if not ALLOW_REMOTE_GUI and not request.url.path.startswith(AGENT_PATHS) \
            and not _is_local(request.client.host if request.client else None):
        return JSONResponse({"error": "the EmION GUI is available on the Ground Station only"},
                            status_code=403)
    return await call_next(request)

STATIC_DIR = Path(__file__).parent / "static"
EVENTS: deque = deque(maxlen=400)
PACKETS: deque = deque(maxlen=200)
SUMMARIES: deque = deque(maxlen=100)
_ws_clients: set[WebSocket] = set()
SERVER_PORT = 8000  # overwritten by main.py


ADVERTISE_HOST: str | None = None  # set by main.py --advertise-host / $EMION_GS_HOST


def local_ip() -> str:
    """Address agents use to reach the GS. On a Windows Mobile Hotspot the
    default route is the laptop's upstream link, so pass
    --advertise-host 192.168.137.1 (the hotspot address) there."""
    if ADVERTISE_HOST:
        return ADVERTISE_HOST
    try:  # prefer the Windows Mobile Hotspot address when this machine hosts it
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            if info[4][0].startswith("192.168.137."):
                return info[4][0]
    except OSError:
        pass
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def server_base() -> str:
    return f"http://{local_ip()}:{SERVER_PORT}"


async def broadcast(event_type: str, data: dict):
    evt = {"type": event_type, "ts": time.time(), "data": data}
    if event_type != "heartbeat":
        EVENTS.append(evt)
    if event_type == "event":
        sev = "critical" if "reject" in str(data.get("type", "")) or \
                            "rollback" in str(data.get("type", "")) else "info"
        HISTORY.add_log(data.get("type", "event"), data.get("node"),
                        data.get("detail", ""), sev, evt["ts"])
    dead = []
    for ws in list(_ws_clients):
        try:
            await ws.send_text(json.dumps(evt))
        except Exception:
            dead.append(ws)
    for ws in dead:
        _ws_clients.discard(ws)


def agent_http(node, path: str, body: dict, signed: bool = True, timeout: float = 8):
    """Send a (signed) command to a node agent's HTTP API."""
    import urllib.request
    payload = security.signed_envelope("command", body) if signed else body
    url = f"http://{node.host}:{node.agent_port}{path}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode() or "{}")


def agent_config(node) -> dict:
    """Build the per-node config.json (roles, peers, keys, thresholds)."""
    heads = fleet.cluster_heads(node.cluster)
    me = f"{node.host}:{node.agent_port}"
    manifest = models_registry.list_models()
    active = next((m for m in manifest["models"]
                   if m["version"] == manifest.get("active")), None)
    return {
        "node_id": node.node_id,
        "role": node.role,
        "cluster": node.cluster,
        "swarm_key": security.get_swarm_key(),
        "ground_url": server_base(),
        "agent_port": node.agent_port,
        "peers": {
            "primary": heads["primary"] if heads["primary"] != me else None,
            "backup": heads["backup"] if heads["backup"] != me else None,
            "neighbour": fleet.trusted_neighbour(node.node_id),
        },
        "thresholds": (active or {}).get("thresholds",
                                         {"suspicious": 0.6, "critical": 0.85}),
        "telemetry_interval_s": 3.0,
        "heartbeat_interval_s": 5.0,
        "contact_plan": {"always_on": True, "period_s": 60, "window_s": 20},
        "simulate": False,
        "routing": ROUTER.agent_routing_config(node.node_id),
    }


def sync_cluster(cluster: str) -> dict:
    """Push refreshed role/peer config to every online agent in a cluster."""
    results = {}
    for d in fleet.all():
        if d["cluster"] != cluster or not d["online"]:
            continue
        node = fleet.get(d["node_id"])
        cfg = agent_config(node)
        cfg.pop("swarm_key", None)  # never resend the key over HTTP
        try:
            results[node.node_id] = agent_http(node, "/config", cfg)
        except Exception as e:
            results[node.node_id] = {"ok": False, "error": str(e)}
    return results


# ---------------------------------------------------------------------------
# GUI + fleet API
# ---------------------------------------------------------------------------

@app.get("/")
async def mission():
    return FileResponse(STATIC_DIR / "mission.html")


@app.get("/ops")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/static/{name}")
async def static_file(name: str):
    path = STATIC_DIR / Path(name).name
    if not path.exists() or path.suffix not in (".json", ".js", ".css", ".svg", ".png"):
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(path)


@app.get("/api/fleet")
async def get_fleet():
    return {"nodes": fleet.all(), "roles": ROLES, "server": server_base(),
            "swarm_key_file": str(security.KEY_FILE)}


@app.post("/api/scan")
async def scan_network(req: Request):
    body = await req.json() if await req.body() else {}
    subnet = body.get("subnet") or (
        f"{ADVERTISE_HOST.rsplit('.', 1)[0]}.0/24" if ADVERTISE_HOST
        else discovery.local_subnet())
    found = await asyncio.to_thread(discovery.scan, subnet)
    known = {n["host"] for n in fleet.all()}
    for f in found:
        f["known"] = f["host"] in known
    return {"subnet": subnet, "found": found}


@app.post("/api/nodes/add")
async def add_node(req: Request):
    b = await req.json()
    node = fleet.add(host=b["host"], node_id=b.get("node_id"),
                     ssh_user=b.get("ssh_user", "pi"),
                     ssh_port=int(b.get("ssh_port", 22)),
                     agent_port=int(b.get("agent_port", 8800)),
                     role=b.get("role", "NODE"), cluster=b.get("cluster", "cluster-1"))
    await broadcast("fleet_changed", {"action": "add", "node": node.to_dict()})
    return node.to_dict()


@app.delete("/api/nodes/{node_id}")
async def delete_node(node_id: str):
    ok = fleet.remove(node_id)
    await broadcast("fleet_changed", {"action": "remove", "node_id": node_id})
    return {"ok": ok}


@app.post("/api/nodes/{node_id}/test")
async def test_node(node_id: str, req: Request):
    n = fleet.get(node_id)
    if not n:
        return JSONResponse({"error": "unknown node"}, status_code=404)
    b = await req.json() if await req.body() else {}
    try:
        res = await asyncio.to_thread(sshops.test_connection, n.host, n.ssh_user,
                                      n.ssh_port, b.get("password"))
    except sshops.SSHError as e:
        res = {"ok": False, "info": str(e)}
    return res


@app.post("/api/nodes/{node_id}/deploy")
async def deploy_node(node_id: str, req: Request):
    n = fleet.get(node_id)
    if not n:
        return JSONResponse({"error": "unknown node"}, status_code=404)
    b = await req.json() if await req.body() else {}
    cfg = agent_config(n)
    try:
        res = await asyncio.to_thread(sshops.deploy_agent, n.host, n.ssh_user,
                                      n.ssh_port, cfg, b.get("password"))
    except sshops.SSHError as e:
        res = {"ok": False, "detail": str(e)}
    n.deployed = bool(res.get("ok"))
    fleet.save()
    await broadcast("event", {"type": "deploy", "node": node_id,
                              "detail": res.get("detail", "")})
    return res


@app.post("/api/nodes/{node_id}/role")
async def set_role(node_id: str, req: Request):
    b = await req.json()
    node = fleet.set_role(node_id, b["role"], b.get("cluster"))
    if not node:
        return JSONResponse({"error": "bad role or unknown node"}, status_code=400)
    # roles changed => peer topology changed for the whole cluster
    sync = await asyncio.to_thread(sync_cluster, node.cluster)
    await broadcast("event", {"type": "role_assigned", "node": node_id,
                              "detail": f"{b['role']} ({node.cluster})"})
    await broadcast("fleet_changed", {"action": "role", "node": node.to_dict()})
    return {"node": node.to_dict(), "cluster_sync": sync}


@app.post("/api/nodes/{node_id}/command")
async def node_command(node_id: str, req: Request):
    n = fleet.get(node_id)
    if not n:
        return JSONResponse({"error": "unknown node"}, status_code=404)
    b = await req.json()
    command, via = b.get("command", ""), b.get("via", "http")
    if via == "ssh":
        try:
            res = await asyncio.to_thread(sshops.run_command, n.host, n.ssh_user,
                                          n.ssh_port, command, b.get("password"))
        except sshops.SSHError as e:
            res = {"exit_code": -1, "stdout": "", "stderr": str(e)}
    else:
        try:
            res = await asyncio.to_thread(agent_http, n, "/command",
                                          {"command": command})
        except Exception as e:
            res = {"ok": False, "error": str(e)}
    await broadcast("event", {"type": "command", "node": node_id, "detail": command})
    return res


@app.post("/api/nodes/{node_id}/inject")
async def inject_anomaly(node_id: str):
    n = fleet.get(node_id)
    if not n:
        return JSONResponse({"error": "unknown node"}, status_code=404)
    try:
        res = await asyncio.to_thread(agent_http, n, "/inject",
                                      {"seconds": 30}, False)
    except Exception as e:
        res = {"ok": False, "error": str(e)}
    await broadcast("event", {"type": "anomaly_injected", "node": node_id,
                              "detail": "30s synthetic anomaly"})
    return res


@app.post("/api/nodes/{node_id}/stop")
async def stop_node(node_id: str, req: Request):
    n = fleet.get(node_id)
    if not n:
        return JSONResponse({"error": "unknown node"}, status_code=404)
    b = await req.json() if await req.body() else {}
    try:
        return await asyncio.to_thread(sshops.stop_agent, n.host, n.ssh_user,
                                       n.ssh_port, b.get("password"))
    except sshops.SSHError as e:
        return {"ok": False, "detail": str(e)}


@app.post("/api/nodes/{node_id}/reboot")
async def reboot_node(node_id: str, req: Request):
    n = fleet.get(node_id)
    if not n:
        return JSONResponse({"error": "unknown node"}, status_code=404)
    b = await req.json() if await req.body() else {}
    try:
        return await asyncio.to_thread(sshops.reboot, n.host, n.ssh_user,
                                       n.ssh_port, b.get("password"))
    except sshops.SSHError as e:
        return {"ok": False, "detail": str(e)}


@app.get("/api/nodes/{node_id}/log")
async def node_log(node_id: str, password: str | None = None):
    n = fleet.get(node_id)
    if not n:
        return JSONResponse({"error": "unknown node"}, status_code=404)
    try:
        text = await asyncio.to_thread(sshops.fetch_agent_log, n.host, n.ssh_user,
                                       n.ssh_port, password)
    except sshops.SSHError as e:
        text = str(e)
    return {"log": text}


# ---------------------------------------------------------------------------
# model registry API (steps 9-12)
# ---------------------------------------------------------------------------

@app.get("/api/models")
async def get_models():
    return models_registry.list_models()


@app.post("/api/models/upload")
async def upload_model(file: UploadFile = File(...), version: str = Form(None),
                       suspicious: float = Form(0.6), critical: float = Form(0.85)):
    data = await file.read()
    entry = models_registry.register(data, file.filename, version,
                                     {"suspicious": suspicious, "critical": critical})
    await broadcast("event", {"type": "model_uploaded",
                              "detail": f"{entry['version']} ({entry['size']} bytes, "
                                        f"sha256 {entry['sha256'][:12]}…)"})
    return entry


@app.get("/api/models/download/{version}")
async def download_model(version: str):
    path = models_registry.file_path(version)
    if not path:
        return JSONResponse({"error": "unknown version"}, status_code=404)
    return FileResponse(path, media_type="application/octet-stream")


@app.post("/api/models/push")
async def push_model(req: Request):
    b = await req.json()
    version = b["version"]
    manifest = models_registry.update_manifest_for(version, server_base())
    if not manifest:
        return JSONResponse({"error": "unknown version"}, status_code=404)
    targets = b.get("targets") or [d["node_id"] for d in fleet.all() if d["online"]]
    results = {}
    for node_id in targets:
        n = fleet.get(node_id)
        if not n:
            results[node_id] = {"ok": False, "error": "unknown node"}
            continue
        try:
            results[node_id] = await asyncio.to_thread(
                agent_http, n, "/model/update", manifest, True, 60)
        except Exception as e:
            results[node_id] = {"ok": False, "error": str(e)}
    await broadcast("event", {"type": "model_push", "detail":
                    f"{version} -> {len(targets)} node(s)"})
    return {"version": version, "results": results}


@app.post("/api/nodes/{node_id}/model/rollback")
async def rollback_node_model(node_id: str):
    n = fleet.get(node_id)
    if not n:
        return JSONResponse({"error": "unknown node"}, status_code=404)
    try:
        res = await asyncio.to_thread(agent_http, n, "/model/rollback", {})
    except Exception as e:
        res = {"ok": False, "error": str(e)}
    await broadcast("event", {"type": "model_rollback", "node": node_id,
                              "detail": str(res)})
    return res


# ---------------------------------------------------------------------------
# ingest endpoints — agents report here (steps 5-9, 13)
# ---------------------------------------------------------------------------

@app.post("/ingest/heartbeat")
async def ingest_heartbeat(req: Request):
    env = await req.json()
    if not security.check_envelope(env):
        return JSONResponse({"ok": False, "error": "bad signature"}, status_code=403)
    b = env["body"]
    node = fleet.heartbeat(b["node_id"], b.get("telemetry", {}),
                           b.get("model_version", "-"), b.get("role"))
    if b.get("agent_port"):
        node.agent_port = int(b["agent_port"])
    node.route = b.get("route") or {}
    node.emad = b.get("emad") or {}
    HISTORY.add_telemetry(b["node_id"], b.get("telemetry", {}), env.get("ts"))
    inf = b.get("inference") or {}
    if inf.get("score") is not None:
        HISTORY.add_score(b["node_id"], inf["score"], inf.get("label", "NORMAL"),
                          inf.get("t") or env.get("ts"))
    if b.get("counts"):
        HISTORY.set_counts(b["node_id"], b["counts"])
    await broadcast("heartbeat", node.to_dict())
    return {"ok": True}


@app.post("/ingest/packet")
async def ingest_packet(req: Request, via: str | None = None, hop: str | None = None,
                        path: str | None = None):
    env = await req.json()
    if not security.check_envelope(env, max_age_s=6 * 3600):
        await broadcast("event", {"type": "packet_rejected",
                                  "detail": "invalid signature/stale packet"})
        return JSONResponse({"ok": False}, status_code=403)
    body = env["body"]
    src = body.get("source", "")
    hops = [h for h in (path or "").split(",") if h] or \
        ([src] + ([via] if via else []))
    last_hop = hops[-1] if hops else (hop or src)
    if src not in sat_ids():
        return {"ok": False, "dropped": "node is parked (not in the constellation)"}
    # physics: the last hop must have a real (SGP4) contact with the GS right now
    if SIM is not None and not SIM.link_up(last_hop, GS_ID, grace_s=3 * SIM.speed):
        ROUTER.count(src, "lost")
        return {"ok": False, "dropped": "no contact"}
    # emulated jammed link into the GS: silent loss, like a real RF link
    if ROUTER.should_drop(last_hop, GS_ID):
        ROUTER.count(src, "lost")
        return {"ok": False, "dropped": True}
    ROUTER.count(src, "delivered")
    if len(hops) > 1:
        ROUTER.count(src, "relayed")
    extra = {"path": hops + [GS_ID]}
    if SIM is not None and body.get("t_sim"):
        extra["latency_s"] = round(max(0.0, SIM.now() - float(body["t_sim"])), 0)
    body = dict(body, **extra)
    PACKETS.append(body)
    label = body.get("prediction")
    if label in ("SUSPICIOUS", "CRITICAL"):
        fleet.adjust_trust(body.get("source", ""), -0.02)
        HISTORY.add_log("anomaly", body.get("source"),
                        f"{label} score={body.get('score')} "
                        f"conf={body.get('confidence')} model={body.get('model_version')}",
                        "critical" if label == "CRITICAL" else "warning",
                        env.get("ts"))
    await broadcast("packet", body)
    return {"ok": True}


@app.post("/ingest/summary")
async def ingest_summary(req: Request):
    env = await req.json()
    if not security.check_envelope(env):
        return JSONResponse({"ok": False}, status_code=403)
    body = env["body"]
    SUMMARIES.append(body)
    fleet.adjust_trust(body.get("cluster_head", ""), +0.01)
    HISTORY.add_log("cluster_summary", body.get("cluster_head"),
                    f"{body.get('cluster')}: {body.get('packet_count')} packets fused, "
                    f"{len(body.get('incidents', []))} incident(s)",
                    "warning" if body.get("incidents") else "info", env.get("ts"))
    await broadcast("summary", body)
    return {"ok": True}


@app.post("/ingest/event")
async def ingest_event(req: Request):
    b = await req.json()
    if b.get("type") == "packet_rejected" and b.get("node"):
        fleet.adjust_trust(b["node"], -0.05)
    await broadcast("event", b)
    return {"ok": True}


@app.get("/api/events")
async def get_events():
    return {"events": list(EVENTS)[-100:], "packets": list(PACKETS)[-50:],
            "summaries": list(SUMMARIES)[-20:]}


# ---------------------------------------------------------------------------
# analytics dashboard — telemetry history, anomaly timeline, mission log
# ---------------------------------------------------------------------------

@app.get("/dashboard")
async def dashboard():
    return FileResponse(STATIC_DIR / "dashboard.html")


@app.get("/api/history")
async def get_history(node: str | None = None, since: float = 0.0):
    snap = HISTORY.snapshot(node, since)
    snap["totals"] = HISTORY.totals()
    snap["nodes"] = fleet.all()
    snap["models"] = models_registry.list_models()
    return snap


@app.get("/api/log/export")
async def export_log():
    """Download the full mission log (JSON Lines) for post-analysis."""
    from .history import LOG_FILE
    if not LOG_FILE.exists():
        return JSONResponse({"error": "no log yet"}, status_code=404)
    return FileResponse(LOG_FILE, media_type="application/x-ndjson",
                        filename="emion_swarm_log.jsonl")


# ---------------------------------------------------------------------------
# EmRL routing (ground computes, nodes execute)
# ---------------------------------------------------------------------------

def _node_health() -> dict:
    """Latest EmAD anomaly score per node (max of the last 3 inferences)."""
    snap = HISTORY.snapshot()
    return {n: max((p["score"] for p in pts[-3:]), default=0.0)
            for n, pts in snap["scores"].items()}


SIM = None                      # OrbitSim, created at startup
SIM_ERROR = ""
_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=8)
_SIM_STATE: dict = {}
CONSTELLATION_REV = [0]         # bumped on every node / topology change


def sat_ids() -> list[str]:
    """The simulated constellation: every active, non-ground node of the fleet."""
    return sorted((d["node_id"] for d in fleet.all()
                   if d.get("active", True) and d["role"] != "GROUND"), key=natural_key)


def _init_sim():
    global SIM, SIM_ERROR
    try:
        from .orbit_sim import OrbitSim
        SIM = OrbitSim(sat_ids(), refresh_tle=os.environ.get("EMION_TLE_REFRESH", "1") == "1",
                       topology=TOPOLOGY)
        print(f"  Orbit sim: {SIM.names} (TLE: {SIM.tle_source}) over {SIM.gs['name']}")
    except Exception as e:  # noqa: BLE001
        SIM_ERROR = f"{type(e).__name__}: {e}"
        print("  Orbit sim disabled:", SIM_ERROR)


def _constellation_changed():
    """Re-plan after a node joined/left or the topology changed (thread)."""
    if SIM is not None:
        if not SIM.set_sat_ids(sat_ids()):
            SIM.recompute_plan()
    ROUTER.last_pushed.clear()
    CONSTELLATION_REV[0] += 1


def _sim_push(node_id: str, body: dict):
    try:
        agent_http(fleet.get(node_id), "/sim", body, True, 1.5)
        return True
    except Exception:  # noqa: BLE001
        return False


def _sim_tick() -> dict:
    nodes = fleet.all()
    ids = sat_ids()
    nodes = [d for d in nodes if d["node_id"] in ids]
    health = _node_health()
    if SIM is None:
        ROUTER.compute(nodes, health, isl_edges=TOPOLOGY.edges(ids))
        for d in nodes:  # bench mode: classic signed route push
            if d["online"] and ROUTER.needs_push(d["node_id"]):
                cfg = ROUTER.agent_routing_config(d["node_id"])
                if not _sim_push(d["node_id"], {"routing": cfg}):
                    ROUTER.last_pushed.pop(d["node_id"], None)
        return {}
    if SIM.set_sat_ids(ids):            # a node joined / left (e.g. auto-registered)
        CONSTELLATION_REV[0] += 1
    SIM.auto_speed()
    SIM.maybe_refresh_plan()
    st = SIM.state()
    ROUTER.compute(nodes, health, SIM)
    hosts = {d["node_id"]: f"{d['host']}:{d['agent_port']}" for d in nodes}
    jams = ROUTER.link_table()
    futures = []
    for d in nodes:
        sid = d["node_id"]
        if not d["online"] or sid not in st["sats"]:
            continue
        sat = st["sats"][sid]
        links = {GS_ID: {"up": sat["gs_contact"],
                         "jammed": bool(jams.get(ROUTER.link_key(GS_ID, sid), {}).get("jammed"))}}
        for key, ln in st["links"].items():   # every ISL of the designed topology
            a, b = key.split("|")
            if GS_ID in (a, b) or sid not in (a, b):
                continue
            other = b if a == sid else a
            links[other] = {"up": ln["up"], "jammed": bool(jams.get(key, {}).get("jammed")),
                            "addr": hosts.get(other)}
        body = {"sat": sid, "name": sat["name"], "t": st["t"], "speed": st["speed"],
                "lat": sat["lat"], "lon": sat["lon"], "alt_km": sat["alt_km"],
                "sunlit": sat["sunlit"], "battery": sat["battery"],
                "elev_gs": sat["elev_gs"], "links": links,
                "routing": ROUTER.agent_routing_config(sid)}
        futures.append(_POOL.submit(_sim_push, sid, body))
    for f in futures:
        try:
            f.result(timeout=2)
        except Exception:  # noqa: BLE001
            pass
    return st


def _fleet_view() -> dict:
    return {d["node_id"]: {
        "online": d["online"], "host": d["host"], "agent_port": d["agent_port"],
        "telemetry": d.get("telemetry", {}), "route": d.get("route", {}),
        "emad": d.get("emad", {}), "model_version": d.get("model_version"),
        "trust": d.get("trust"), "active": d.get("active", True),
        "virtual": d.get("virtual", False), "ssh_user": d.get("ssh_user"),
        "deployed": d.get("deployed")} for d in fleet.all()}


def _topology_view() -> dict:
    ids = sat_ids()
    return dict(TOPOLOGY.snapshot(ids), sat_ids=ids, rev=CONSTELLATION_REV[0],
                orbits=(SIM.plan_snapshot().get("pair", {}) if SIM else {}),
                planes=(SIM.plan_snapshot().get("planes", {}) if SIM else {}))


async def sim_loop():
    await asyncio.to_thread(_init_sim)
    prev_hops, prev_links = {}, {}
    while True:
        t0 = time.time()
        try:
            st = await asyncio.to_thread(_sim_tick)
            _SIM_STATE.clear()
            _SIM_STATE.update(st)
            snap = ROUTER.snapshot()
            for nid, dec in snap["decisions"].items():
                if prev_hops.get(nid) != dec["next_hop"]:
                    HISTORY.add_log("emrl_route", nid, f"next hop -> {dec['next_hop']}", "info")
                    await broadcast("event", {"type": "emrl_route", "node": nid,
                                              "detail": f"next hop → {dec['next_hop']} "
                                                        f"({' → '.join(dec['path'])})"})
                prev_hops[nid] = dec["next_hop"]
            for key, ln in (st.get("links") or {}).items():
                if key in prev_links and prev_links[key] != ln["up"]:
                    a, b = key.split("|")
                    kind = "AOS" if ln["up"] else "LOS"
                    label = f"{kind} {a}↔{b}" + (f" · {st['sats'][b]['name']}" if a == GS_ID else " (cross-link)")
                    HISTORY.add_log(kind, b if a == GS_ID else None, label, "info")
                    await broadcast("event", {"type": kind, "node": b if a == GS_ID else "",
                                              "detail": label})
                prev_links[key] = ln["up"]
            await broadcast("sim", {"state": st, "routing": snap, "fleet": _fleet_view(),
                                    "topology": _topology_view()})
        except Exception as e:  # noqa: BLE001
            print("sim loop error:", e)
        await asyncio.sleep(max(0.2, 1.0 - (time.time() - t0)))


@app.on_event("startup")
async def _start_sim():
    await asyncio.to_thread(_restart_virtual_nodes)
    asyncio.create_task(sim_loop())


@app.on_event("shutdown")
async def _stop_virtual():
    await asyncio.to_thread(virtual_nodes._stop_all)


# ---------------------------------------------------------------------------
# constellation builder: available nodes, virtual satellites, topology
# ---------------------------------------------------------------------------

NODE_ID_RE = __import__("re").compile(r"^[A-Za-z][A-Za-z0-9_-]{0,15}$")
TOPO_EXAMPLES = Path(__file__).parent / "topologies"


def _virtual_config(node) -> dict:
    cfg = agent_config(node)
    cfg["ground_url"] = f"http://127.0.0.1:{SERVER_PORT}"
    cfg["heartbeat_interval_s"] = 3.0
    return cfg


def _restart_virtual_nodes():
    for d in fleet.all():
        if d.get("virtual"):
            n = fleet.get(d["node_id"])
            n.host = local_ip()   # the hotspot address may have changed
            try:
                print("  Virtual satellite:", virtual_nodes.start(n.node_id, n.agent_port,
                                                                    _virtual_config(n)))
            except Exception as e:  # noqa: BLE001
                print(f"  Virtual satellite {n.node_id} failed: {e}")
    fleet.save()


def _next_sat_id() -> str:
    used = {d["node_id"] for d in fleet.all()}
    i = 1
    while f"S{i}" in used:
        i += 1
    return f"S{i}"


async def _constellation_event(detail: str, node: str = ""):
    await asyncio.to_thread(_constellation_changed)
    HISTORY.add_log("constellation", node or None, detail, "info")
    await broadcast("event", {"type": "constellation", "node": node, "detail": detail})


@app.get("/api/constellation")
async def get_constellation():
    examples = sorted(p.name for p in TOPO_EXAMPLES.glob("*.xml"))
    return {"fleet": _fleet_view(), "topology": _topology_view(), "examples": examples,
            "next_id": _next_sat_id(), "gs_host": local_ip()}


@app.post("/api/constellation/add")
async def constellation_add(req: Request):
    """Add a satellite: a Raspberry Pi (optionally deployed over SSH now) or a
    virtual satellite that runs the same agent on the GS."""
    b = await req.json()
    kind = b.get("kind", "pi")
    nid = (b.get("node_id") or _next_sat_id()).strip()
    if not NODE_ID_RE.match(nid):
        return JSONResponse({"error": "node id: letter first, then letters/digits/_/-, max 16"},
                            status_code=400)
    existing = fleet.get(nid)
    if existing and existing.virtual != (kind == "virtual"):
        return JSONResponse({"error": f"{nid} already exists"}, status_code=409)
    if kind == "virtual":
        used = {d["agent_port"] for d in fleet.all()} | {SERVER_PORT}
        port = existing.agent_port if existing else virtual_nodes.free_port(used)
        node = fleet.add(host=local_ip(), node_id=nid, ssh_user="-", agent_port=port,
                         role="NODE", cluster=b.get("cluster", "cluster-1"))
        node.virtual, node.active, node.deployed = True, True, True
        fleet.save()
        try:
            detail = await asyncio.to_thread(virtual_nodes.start, nid, port,
                                             _virtual_config(node))
        except Exception as e:  # noqa: BLE001
            detail = f"failed to start: {e}"
        await _constellation_event(f"{nid} joined (virtual satellite on the GS) · {detail}", nid)
        return {"ok": True, "node": node.to_dict(), "detail": detail}
    host = (b.get("host") or "").strip()
    try:
        ipaddress.ip_address(host)
    except ValueError:
        if not __import__("re").match(r"^[A-Za-z0-9.-]{1,253}$", host):
            return JSONResponse({"error": "enter the Pi's IP address"}, status_code=400)
    node = fleet.add(host=host, node_id=nid, ssh_user=b.get("ssh_user") or "moss",
                     ssh_port=int(b.get("ssh_port") or 22), agent_port=int(b.get("agent_port") or 8800),
                     role="NODE", cluster=b.get("cluster", "cluster-1"))
    node.active, node.virtual = True, False
    fleet.save()
    detail = "registered; deploy the agent with a password, or run setup on the Pi"
    ok = True
    if b.get("deploy"):
        try:
            res = await asyncio.to_thread(sshops.deploy_agent, node.host, node.ssh_user,
                                          node.ssh_port, agent_config(node), b.get("password"))
        except sshops.SSHError as e:
            res = {"ok": False, "detail": str(e)}
        ok = bool(res.get("ok"))
        node.deployed = ok
        fleet.save()
        detail = ("agent deployed · " if ok else "deploy failed · ") + str(res.get("detail", ""))[-300:]
    await _constellation_event(f"{nid} joined (Raspberry Pi @ {host}) · "
                               f"{'deployed' if node.deployed else 'waiting for agent'}", nid)
    return {"ok": ok, "node": node.to_dict(), "detail": detail}


@app.post("/api/constellation/{node_id}/active")
async def constellation_active(node_id: str, req: Request):
    b = await req.json()
    n = fleet.set_active(node_id, bool(b.get("active")))
    if not n:
        return JSONResponse({"error": "unknown node"}, status_code=404)
    await _constellation_event(f"{node_id} {'joined' if n.active else 'left'} the constellation",
                               node_id)
    return {"ok": True, "node": n.to_dict()}


@app.delete("/api/constellation/{node_id}")
async def constellation_remove(node_id: str):
    n = fleet.get(node_id)
    if not n:
        return JSONResponse({"error": "unknown node"}, status_code=404)
    if n.virtual:
        await asyncio.to_thread(virtual_nodes.remove, node_id)
    fleet.remove(node_id)
    await _constellation_event(f"{node_id} removed"
                               + ("" if n.virtual else " (a running Pi agent re-appears as available)"),
                               node_id)
    return {"ok": True}


@app.get("/api/topology")
async def get_topology():
    return _topology_view()


@app.post("/api/topology/preset")
async def topology_preset(req: Request):
    b = await req.json()
    try:
        TOPOLOGY.set_preset(b.get("mode", "orbital"), sat_ids())
    except ValueError:
        return JSONResponse({"error": "unknown preset"}, status_code=400)
    await _constellation_event(f"topology preset: {TOPOLOGY.mode}")
    return _topology_view()


@app.post("/api/topology/edge")
async def topology_edge(req: Request):
    b = await req.json()
    a, c = str(b.get("a")), str(b.get("b"))
    ids = sat_ids()
    if a == c or a not in ids or c not in ids:
        return JSONResponse({"error": "pick two satellites of the constellation"}, status_code=400)
    TOPOLOGY.toggle_edge(a, c, ids)
    on = sorted((a, c), key=natural_key) in TOPOLOGY.edges(ids)
    await _constellation_event(f"ISL {a}↔{c} {'added' if on else 'removed'}")
    return _topology_view()


@app.post("/api/topology/gating")
async def topology_gating(req: Request):
    b = await req.json()
    try:
        TOPOLOGY.set_gating(b.get("gating", "geometry"))
    except ValueError:
        return JSONResponse({"error": "gating must be geometry or always"}, status_code=400)
    await _constellation_event("ISL contacts: " + ("SGP4 geometry (line of sight ≤ 5000 km)"
                                                   if TOPOLOGY.isl_gating == "geometry"
                                                   else "scheduled (always on, EmION-style)"))
    return _topology_view()


@app.post("/api/topology/import")
async def topology_import(req: Request):
    """EmION scenario XML: {"example": "<file in topologies/>"} or
    {"xml": "<scenario ...>", "filename": "..."}"""
    b = await req.json()
    if b.get("example"):
        path = TOPO_EXAMPLES / Path(str(b["example"])).name
        if not path.exists() or path.suffix != ".xml":
            return JSONResponse({"error": "unknown example"}, status_code=404)
        text, fname = path.read_text(encoding="utf-8"), path.name
    else:
        text, fname = str(b.get("xml", "")), Path(str(b.get("filename") or "scenario.xml")).name
    if len(text) > 2_000_000:
        return JSONResponse({"error": "file too large"}, status_code=413)
    try:
        res = TOPOLOGY.import_xml(text, fname, sat_ids())
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": f"could not read EmION scenario: {e}"}, status_code=400)
    if b.get("gating") in ("geometry", "always"):
        TOPOLOGY.set_gating(b["gating"])
    note = ""
    if res["unmapped"]:
        note = f" · {len(res['unmapped'])} scenario node(s) need more satellites: " \
               + ", ".join(res["unmapped"][:6])
    await _constellation_event(f"topology imported from {fname} ({res['scenario']}): "
                               f"{len(res['edges'])} ISL(s){note}")
    return dict(_topology_view(), imported=res)


@app.get("/api/sim")
async def get_sim():
    if SIM is None:
        return {"enabled": False, "error": SIM_ERROR or "starting"}
    return {"enabled": True, "state": _SIM_STATE or SIM.state(), "plan": SIM.plan_snapshot(),
            "sat_ids": SIM.sat_ids, "topology": _topology_view()}


@app.get("/api/sim/tracks")
async def get_tracks():
    if SIM is None:
        return {}
    return await asyncio.to_thread(SIM.ground_tracks)


@app.post("/api/sim/mode")
async def set_sim_mode(req: Request):
    b = await req.json()
    if SIM is None:
        return JSONResponse({"error": "sim not running"}, status_code=409)
    try:
        SIM.set_mode(b.get("mode", "auto"))
    except ValueError:
        return JSONResponse({"error": "mode must be auto, 1x, 10x, 60x or 300x"}, status_code=400)
    await broadcast("event", {"type": "clock", "detail": f"mission clock {SIM.mode}"})
    return {"mode": SIM.mode, "speed": SIM.speed}


@app.post("/api/sim/skip")
async def skip_pass():
    if SIM is None:
        return JSONResponse({"error": "sim not running"}, status_code=409)
    aos = await asyncio.to_thread(SIM.skip_to_next_pass)
    await broadcast("event", {"type": "clock", "detail": "skipped to 90 s before next AOS"})
    return {"next_aos": aos, "plan": SIM.plan_snapshot()}


@app.get("/api/routing")
async def get_routing():
    return ROUTER.snapshot()


@app.post("/api/routing/policy")
async def set_routing_policy(req: Request):
    b = await req.json()
    if b.get("policy") not in ("emrl", "direct"):
        return JSONResponse({"error": "policy must be emrl or direct"}, status_code=400)
    ROUTER.policy = b["policy"]
    ROUTER.last_pushed.clear()
    await broadcast("event", {"type": "routing_policy", "detail": b["policy"]})
    return ROUTER.snapshot()


@app.post("/api/routing/link")
async def set_link(req: Request):
    b = await req.json()
    ROUTER.set_link(b["a"], b["b"], bool(b.get("jammed")))
    state = "JAMMED" if b.get("jammed") else "clear"
    HISTORY.add_log("link", None, f"{b['a']}↔{b['b']} {state}",
                    "warning" if b.get("jammed") else "info")
    await broadcast("event", {"type": "link_state", "detail": f"{b['a']}↔{b['b']} {state}"})
    return ROUTER.snapshot()


@app.post("/api/routing/reset_stats")
async def reset_routing_stats():
    ROUTER.stats.clear()
    return ROUTER.snapshot()


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    if not ALLOW_REMOTE_GUI and not _is_local(ws.client.host if ws.client else None):
        await ws.close(code=1008)
        return
    await ws.accept()
    _ws_clients.add(ws)
    try:
        await ws.send_text(json.dumps({"type": "hello", "ts": time.time(),
                                       "data": {"nodes": fleet.all()}}))
        while True:
            await ws.receive_text()  # keepalive pings from browser
    except WebSocketDisconnect:
        pass
    finally:
        _ws_clients.discard(ws)
