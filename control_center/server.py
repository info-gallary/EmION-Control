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
from fastapi.responses import FileResponse, JSONResponse

from . import discovery, models_registry, security, sshops
from .emrl_router import ROUTER, GS_ID
from .fleet import Fleet, ROLES
from .history import HISTORY

app = FastAPI(title="EmION-RPi Swarm Control Center")
fleet = Fleet()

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
async def index():
    return FileResponse(STATIC_DIR / "index.html")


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
async def ingest_packet(req: Request, via: str | None = None, hop: str | None = None):
    env = await req.json()
    if not security.check_envelope(env):
        await broadcast("event", {"type": "packet_rejected",
                                  "detail": "invalid signature/stale packet"})
        return JSONResponse({"ok": False}, status_code=403)
    body = env["body"]
    src = body.get("source", "")
    last_hop = via or hop or src
    # emulated jammed link into the GS: silent loss, like a real RF link
    if ROUTER.should_drop(last_hop, GS_ID):
        ROUTER.count(src, "lost")
        return {"ok": False, "dropped": True}
    ROUTER.count(src, "delivered")
    if via:
        ROUTER.count(src, "relayed")
    body = dict(body, path=[src] + ([via] if via else []) + [GS_ID])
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


def _push_routes() -> dict:
    nodes = fleet.all()
    ROUTER.compute(nodes, _node_health())
    pushed = {}
    for d in nodes:
        if not d["online"] or not ROUTER.needs_push(d["node_id"]):
            continue
        cfg = ROUTER.agent_routing_config(d["node_id"])
        try:
            agent_http(fleet.get(d["node_id"]), "/config", {"routing": cfg}, True, 4)
            pushed[d["node_id"]] = cfg["next_hop"]
        except Exception as e:  # noqa: BLE001
            ROUTER.last_pushed.pop(d["node_id"], None)  # retry next round
            pushed[d["node_id"]] = f"push failed: {e}"
    return pushed


async def routing_loop():
    prev = {}
    while True:
        try:
            pushed = await asyncio.to_thread(_push_routes)
            snap = ROUTER.snapshot()
            hops = {k: v["next_hop"] for k, v in snap["decisions"].items()}
            for nid, hop in hops.items():
                if prev.get(nid) != hop:
                    HISTORY.add_log("emrl_route", nid,
                                    f"next hop -> {hop} ({snap['policy']})", "info")
                    await broadcast("event", {"type": "emrl_route", "node": nid,
                                              "detail": f"next hop -> {hop} "
                                                        f"path {' → '.join(snap['decisions'][nid]['path'])}"})
            prev = hops
            await broadcast("routing", snap)
        except Exception as e:  # noqa: BLE001
            print("routing loop error:", e)
        await asyncio.sleep(3)


@app.on_event("startup")
async def _start_routing():
    asyncio.create_task(routing_loop())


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
