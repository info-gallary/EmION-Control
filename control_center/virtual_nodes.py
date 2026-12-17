"""Virtual satellites: extra testbed nodes that run on the Ground Station.

A virtual satellite is the *same* node agent the Raspberry Pis run
(node_agent/agent.py: EmAD ONNX inference on the ESA replay, DTN custody,
signed GS uplink), started as a local process on its own port (8801+). It lets
the demo grow the constellation beyond the Pis on the bench and design
topologies that need more than two nodes. In the GUI it is marked "virtual".

The Pis reach a virtual satellite over the hotspot (GS address : its port),
so EmRL can relay Pi -> virtual -> GS and back. EmION_GS.bat opens those
ports in the Windows firewall.
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import urllib.request

from . import models_registry
from .paths import DATA_DIR, MODELS_DIR, agent_source

VDIR = DATA_DIR / "virtual"
BASE_PORT = 8801
_PROCS: dict[str, subprocess.Popen] = {}


def node_dir(node_id: str):
    return VDIR / node_id


def _port_free(port: int) -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("0.0.0.0", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def free_port(used: set[int]) -> int:
    port = BASE_PORT
    while port in used or not _port_free(port):
        port += 1
    return port


def alive(node_id: str, port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/status", timeout=1.5) as r:
            return json.loads(r.read().decode()).get("node_id") == node_id
    except Exception:  # noqa: BLE001
        return False


def _prepare(node_id: str, config: dict):
    d = node_dir(node_id)
    (d / "models").mkdir(parents=True, exist_ok=True)
    shutil.copy2(agent_source(), d / "agent.py")
    (d / "config.json").write_text(json.dumps(config, indent=2))
    replay = MODELS_DIR / "emad_replay.npz"
    if replay.exists():
        shutil.copy2(replay, d / "emad_replay.npz")
    active = models_registry.list_models().get("active")
    src = models_registry.file_path(active) if active else None
    meta = d / "models" / "active_meta.json"
    if src and src.exists():
        shutil.copy2(src, d / "models" / "active.onnx")
        meta.write_text(json.dumps({"version": active}))


def start(node_id: str, port: int, config: dict) -> str:
    if alive(node_id, port):
        return f"{node_id} already running on :{port}"
    _prepare(node_id, config)
    d = node_dir(node_id)
    log = open(d / "agent.log", "ab")
    proc = subprocess.Popen([sys.executable, "-u", str(d / "agent.py")], cwd=str(d),
                            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    _PROCS[node_id] = proc
    (d / "agent.pid").write_text(str(proc.pid))
    return f"{node_id} started on :{port} (pid {proc.pid})"


def stop(node_id: str):
    proc = _PROCS.pop(node_id, None)
    if proc is not None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        return
    pid_file = node_dir(node_id) / "agent.pid"
    if pid_file.exists():  # started by an earlier GS run
        try:
            os.kill(int(pid_file.read_text().strip()), signal.SIGTERM)
        except (OSError, ValueError):
            pass


def remove(node_id: str):
    stop(node_id)
    shutil.rmtree(node_dir(node_id), ignore_errors=True)


@atexit.register
def _stop_all():
    for nid in list(_PROCS):
        try:
            stop(nid)
        except Exception:  # noqa: BLE001
            pass
