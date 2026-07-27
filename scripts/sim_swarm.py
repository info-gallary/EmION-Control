#!/usr/bin/env python3
"""Launch a simulated RPi5 swarm on this laptop — no hardware needed.

Starts N copies of node_agent/agent.py as local processes, each with its own
config/port and `simulate: true` telemetry. They register with the control
center automatically via heartbeats, so the GUI fills up within seconds.

Usage (control center must be running first):
    python scripts/sim_swarm.py            # 5 nodes: 1 primary CH, 1 backup CH, 3 workers
    python scripts/sim_swarm.py -n 8       # 8 nodes
    python scripts/sim_swarm.py --ground http://127.0.0.1:8000
Stop with Ctrl+C (kills all agents).
"""

import argparse
import json
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AGENT = ROOT / "node_agent" / "agent.py"
SIM_DIR = ROOT / ".sim_swarm"

sys.path.insert(0, str(ROOT))
from control_center import security  # noqa: E402  (reuses the same swarm key)


def role_for(i: int) -> str:
    return {0: "CLUSTER_HEAD_PRIMARY", 1: "CLUSTER_HEAD_BACKUP"}.get(i, "NODE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", "--nodes", type=int, default=5)
    ap.add_argument("--ground", default="http://127.0.0.1:8000")
    ap.add_argument("--base-port", type=int, default=8800)
    ap.add_argument("--cluster", default="cluster-1")
    args = ap.parse_args()

    key = security.get_swarm_key()
    ports = {i: args.base_port + i for i in range(args.nodes)}
    primary = f"127.0.0.1:{ports[0]}"
    backup = f"127.0.0.1:{ports[1]}" if args.nodes > 1 else None

    if SIM_DIR.exists():
        shutil.rmtree(SIM_DIR)
    procs = []
    for i in range(args.nodes):
        node_dir = SIM_DIR / f"sim-{i+1:02d}"
        node_dir.mkdir(parents=True)
        shutil.copy2(AGENT, node_dir / "agent.py")
        me = f"127.0.0.1:{ports[i]}"
        cfg = {
            "node_id": f"sim-rpi-{i+1:02d}",
            "role": role_for(i),
            "cluster": args.cluster,
            "swarm_key": key,
            "ground_url": args.ground,
            "agent_port": ports[i],
            "peers": {
                "primary": primary if me != primary else None,
                "backup": backup if me != backup else None,
                "neighbour": None,
            },
            "thresholds": {"suspicious": 0.6, "critical": 0.85},
            "telemetry_interval_s": 3.0,
            "heartbeat_interval_s": 4.0,
            "contact_plan": {"always_on": True, "period_s": 60, "window_s": 20},
            "simulate": True,
        }
        (node_dir / "config.json").write_text(json.dumps(cfg, indent=2))
        p = subprocess.Popen([sys.executable, str(node_dir / "agent.py")],
                             cwd=node_dir)
        procs.append(p)
        print(f"  started {cfg['node_id']:<12} role={cfg['role']:<20} "
              f"http://{me}")

    print(f"\n{len(procs)} simulated nodes running -> ground {args.ground}")
    print("Open the control center GUI; nodes appear via heartbeat within ~5 s.")
    print("Ctrl+C to stop the swarm.\n")

    def shutdown(*_):
        for p in procs:
            p.terminate()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
