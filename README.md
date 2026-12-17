# EmION-RPi Swarm Control Center 🛰️

A lightweight, laptop-friendly **ground-station GUI** for controlling a swarm of
**Raspberry Pi 5 nodes** in a space-communication testbed. It implements
**Algorithm XIV — ONNX-Based Local–Global Knowledge Sharing and Topology-Aware
Inference** end-to-end, and acts as the common interface that ties together:

| Project | What it contributes here |
| --- | --- |
| [EmION](https://github.com/info-gallary/emion) | DTN topology concepts (contact plans, node scenarios, ground dashboard model) |
| [EmAD](https://github.com/info-gallary/EmAD) | Anomaly-detection models (CNN / VAE / hybrid) — exported to **ONNX** and pushed to the Pis |
| [EmRL](https://github.com/info-gallary/EmRL) | Anomaly-aware routing behaviour (routing-preference penalties for suspect nodes/links) |

Runs on **any laptop** (Windows / Linux / macOS) or on a **Jetson Orin ground
station** — the control center is pure Python + a browser GUI. The Raspberry Pi
agent is a **single stdlib-only Python file** (no `pip install` needed on the Pi;
`onnxruntime` is optional for real ONNX inference).

## ▶ Satellite-constellation testbed: clone and go

The laptop is the **Ground Station**. Every Raspberry Pi 5 is one **satellite**.

**One-time prerequisites**
* **Laptop:** Windows 10/11 with Python 3.10+ (or `uv`), internet for the first start, and the
  Mobile Hotspot on.
* **Each Pi:** Raspberry Pi OS with SSH enabled (user + password, e.g. `moss`), joined to the
  laptop's hotspot.
  * The first deploy installs `onnxruntime` + `numpy` on the Pi, so the hotspot needs internet
    once.
  * Without it the agent still runs, but with the heuristic scorer instead of EmAD.

**Run the demo**
1. Get the code onto the laptop, e.g. into `Downloads\EmION\GS`:

       git clone -b gs-s1-s2-demo https://github.com/info-gallary/EmION-Control.git GS

2. Double-click `GS\EmION_GS.bat`. The first run:
   * creates `.venv-gs` and installs the requirements;
   * opens TCP 8000 and 8801-8830 in the firewall (one UAC prompt);
   * installs the bundled EmRL / EmAD models.

   Mission Control then opens at http://127.0.0.1:8000/. The GUI is served to this machine only.
3. **Constellation builder → Add a satellite → 🔍 Scan hotspot.** Click a Pi, keep the id it
   suggests (S1, S2, …), type its SSH password and press **Add**. The GS:
   * copies the agent, EmAD model and ESA replay;
   * creates the Pi's venv and installs autostart;
   * starts the agent.

   The Pi appears ONLINE and starts flying the next Iridium-NEXT orbit. Repeat for every Pi.
   **Virtual (on GS)** adds satellites without hardware.
4. **Form the constellation:**
   * Choose a topology preset (Line / Ring / Star / Mesh), click two satellites to link them, or
     load or import an EmION scenario XML.
   * Choose how ISLs get contacts: SGP4 geometry or Scheduled.
5. **Show the models:** use the Demo script buttons:
   * pass and DTN dump;
   * EmAD anomaly on a satellite;
   * jam a ground link, so EmRL relays over the ISLs;
   * Direct baseline;
   * AACR avoiding a suspect relay.

   The map, contact plan, topology graph, EmRL panel and mission feed show it live.

Runbook, what is real and what is emulated, and the full demo script:
[docs/DEMO_GS_S1_S2.md](docs/DEMO_GS_S1_S2.md).

Project guide: **Pimal Khanpara** · **DRDO-funded project** with **Nirma University**.

---

---

## 1. What you get

```text
┌────────────────────────────  Laptop / Jetson Orin (Ground Authority)  ─────┐
│  control_center/  — FastAPI server + browser GUI (http://localhost:8000)   │
│   • network scan  • SSH deploy  • role assignment  • model registry        │
│   • live telemetry, knowledge packets, cluster summaries (WebSocket)       │
└──────────────────────────────────┬─────────────────────────────────────────┘
                        signed HTTP (HMAC-SHA256)  +  SSH (deploy/admin)
                                   │
        ┌──────────────────────────┼──────────────────────────┐
        ▼                          ▼                          ▼
┌───────────────┐        ┌──────────────────┐       ┌──────────────────┐
│ RPi5 — NODE   │  pkts  │ RPi5 — PRIMARY   │  Σ    │ RPi5 — BACKUP    │
│ telemetry →   │ ─────► │ CLUSTER HEAD     │ ────► │ CLUSTER HEAD     │
│ ONNX inference│        │ verify+dedupe+   │ ground│ (takes over when │
│ signed packets│        │ fuse → summary   │       │  primary is down)│
└───────────────┘        └──────────────────┘       └──────────────────┘
```

### Feature checklist (all verified working)

- ✅ **Connect to all RPi5s** — subnet scanner finds Pis (SSH/agent ports), or add by IP.
- ✅ **One-click agent deploy** over SSH (SFTP upload + start; agent needs no pip installs).
- ✅ **Assign roles from the GUI** — `NODE`, `CLUSTER_HEAD_PRIMARY`, `CLUSTER_HEAD_BACKUP`,
  `GROUND` — role changes re-sync peer topology on every node in the cluster, live.
- ✅ **Modify any Pi** — remote commands via signed agent HTTP *or* raw SSH, agent
  log viewer, stop/restart agent, reboot.
- ✅ **Algorithm XIV pipeline** — local ONNX inference → signed knowledge packets →
  severity-based routing → cluster-head fusion → ground aggregation.
- ✅ **Signed ONNX model distribution** — upload → SHA-256 + HMAC signing → push →
  on-Pi verification → test inference → activation, with **rollback** to the previous model.
- ✅ **Live GUI** — fleet table with CPU/mem/temp meters, topology map with packet
  pulses, event / packet / summary feeds, trust scores.
- ✅ **Telemetry dashboard** — health-over-time and anomaly-score charts,
  per-node inference counters, and a filterable, exportable mission log.
- ✅ **Simulation mode** — demo the entire system on one laptop with zero hardware.

---

## 2. Quick start

### A. On the laptop (control center) — with [uv](https://docs.astral.sh/uv/) (recommended)

```bash
uv sync                 # creates .venv from uv.lock (reproducible install)
uv run emion-swarm      # opens http://127.0.0.1:8000
```

or just double-click **`run_control_center.bat`** (Windows) /
run **`./run_control_center.sh`** (Linux/macOS/Jetson) — both prefer uv and
fall back to pip automatically.

No uv? Classic pip works too:

```bash
pip install -r requirements.txt     # Python 3.10+
python -m control_center
```

You can also install it as a tool, from anywhere, without cloning:

```bash
uv tool install /path/to/EmION-Rpi   # or: pipx install .
emion-swarm                          # runtime state goes to ~/.emion-rpi
```

The console prints the **swarm address** (e.g. `http://192.168.1.10:8000`) —
that's the URL agents report back to; the laptop and the Pis must share a
network (Wi-Fi router, switch, or a phone hotspot all work).

### B. Demo with zero hardware (simulated swarm)

```bash
# terminal 1
uv run emion-swarm
# terminal 2
uv run python scripts/sim_swarm.py -n 5
```

Five simulated "RPi5" agents start locally (1 primary CH, 1 backup CH, 3 nodes),
register via heartbeat within ~5 s and stream telemetry. In the GUI open
**⚙ Manage → ⚡ Inject anomaly** on any node and watch SUSPICIOUS/CRITICAL
packets flow to the cluster head and into the ground feed.

### C. With real Raspberry Pi 5s

1. Flash Raspberry Pi OS (64-bit), enable **SSH**, connect the Pi to the same
   network as the laptop.
2. *(Optional, for real ONNX inference)* on each Pi:
   `pip install onnxruntime numpy` — without it the agent still runs using a
   built-in heuristic scorer.
3. In the GUI: **🔍 Scan network** → **＋ add** the discovered Pis
   (or **＋ Add node** with the IP; default SSH user `pi`).
4. Open **⚙ Manage** on a node → enter the SSH password (or leave blank to use
   SSH keys) → **🚀 Deploy agent**. This uploads `agent.py` + a generated
   `config.json` (node ID, role, swarm key, ground URL, peers) to
   `~/emion_agent/` and starts it.
5. The node turns **online** within seconds and starts streaming telemetry.
6. Assign roles: make one Pi per cluster `CLUSTER_HEAD_PRIMARY`, another
   `CLUSTER_HEAD_BACKUP`, the rest stay `NODE`. Peer topology re-syncs
   automatically.

### D. Jetson Orin as the ground station

The control center is plain Python — run the exact same
`./run_control_center.sh` on the Jetson and open the GUI from any browser on
the network (`http://<jetson-ip>:8000`). The Jetson is also the natural place
to **retrain EmAD models** (it has the GPU) and export them to ONNX for
redistribution (step 9–10 of Algorithm XIV).

### E. Deployment options

**Auto-start agents on every Pi (systemd).** Each deploy uploads a templated
`emion-agent.service` next to the agent. To make the agent survive reboots,
run this once per Pi (e.g. from GUI → Manage → Remote command *via SSH*):

```bash
sudo cp ~/emion_agent/emion-agent.service /etc/systemd/system/ \
  && sudo systemctl daemon-reload && sudo systemctl enable --now emion-agent
```

A reference copy lives at [deploy/emion-agent.service](deploy/emion-agent.service).

**Control center in Docker** (server / headless ground station):

```bash
docker build -t emion-swarm .
docker run -p 8000:8000 -v emion_data:/data emion-swarm
# on Linux add --network host so subnet scanning can see the Pis
```

Runtime state (swarm key, fleet registry, models) lives in the `/data` volume
via `EMION_RPI_HOME`. Set that env var anywhere to relocate state; without it,
a source checkout uses `<repo>/data` + `<repo>/models`, and an installed
`emion-swarm` uses `~/.emion-rpi`.

**Build distributables:** `uv build` produces a wheel + sdist in `dist/`
(the GUI and the Pi agent are packaged inside the wheel — verified).

---

## 3. How Algorithm XIV maps to the code

| Algorithm XIV step | Where it happens |
| --- | --- |
| 1. Init node, load ONNX Runtime + signed model + config + trust + contact plan | `node_agent/agent.py` → `main()`, `load_model()` |
| 2. Collect & normalize telemetry (sensors, auth failures, health, storage, energy) | `agent.py` → `collect_telemetry()` — CPU load, memory, SoC temperature, disk, net errors, sshd auth failures, all normalized 0–1 |
| 3. ONNX inference → label, anomaly score, confidence, timestamp, model version | `agent.py` → `run_inference()` (onnxruntime; heuristic fallback) |
| 4. Create + digitally sign compact knowledge packet | `agent.py` → `make_packet()` + HMAC-SHA256 envelope |
| 5. NORMAL → store & transmit in contact window; SUSPICIOUS → Primary CH | `agent.py` → `route_packet()`, `flush_queue()`, `in_contact_window()` |
| 6. CRITICAL → Primary + Backup CH + trusted neighbour; reduce routing preference | `route_packet()` → `ROUTING_PENALTIES` (EmRL-style anomaly-aware routing bias) |
| 7. CH failover: primary → backup → trusted neighbour → store-carry-forward | `route_packet()` fallback chain + `STORE_QUEUE` |
| 8. CH verifies signatures/trust, rejects stale, dedupes, fuses → signed cluster summary | `agent.py` → `ClusterHead.ingest()` / `fuse_and_report()` |
| 9. Ground aggregates summaries, validates incidents, updates trust, retrains | `control_center/server.py` → `/ingest/*` endpoints, trust registry in `fleet.py`; retraining stays in EmAD (on laptop/Jetson) |
| 10. Export to ONNX, quantize, sign model + metadata, build global update | `scripts/export_emad_to_onnx.py` + `control_center/models_registry.py` (SHA-256 + HMAC signature + thresholds in the update) |
| 11. Distribute signed update via cluster heads by priority/bandwidth/energy | `POST /api/models/push` → signed manifest to each agent |
| 12. Pi verifies signature/version/hash, keeps previous model, test-inference, then activate | `agent.py` → `apply_model_update()` (+ `rollback_model()`) |
| 13. Log inference/topology/model/rollback events; repeat the cycle | agent heartbeats + `/ingest/event`, GUI event feed |

---

## 4. Using the GUI

The GUI has two pages: the **Control Center** (`/`) for operating the swarm,
and the **Telemetry Dashboard** (`/dashboard`, §5.1) for visualising it.

| Control Center panel | What it does |
| --- | --- |
| **Stat tiles** | Nodes online, cluster heads, alert count, packets received, active model version |
| **Fleet table** | Per node: online status, role badge, host, CPU/mem/temp meters, trust score, running model version, **⚙ Manage** |
| **⚙ Manage dialog** | Assign role + cluster · Test SSH · Deploy agent · Stop agent · View agent log · Reboot · run remote commands (via signed agent HTTP or SSH) · inject demo anomaly · rollback model · remove node |
| **Topology map** | Ground → cluster heads → nodes with live packet pulses; offline nodes drawn dashed/faded |
| **Feeds** | *Events* (deploys, role changes, model pushes, rejections) · *Knowledge packets* (severity, score, confidence, evidence) · *Cluster summaries* (fused per-CH reports) |
| **Model distribution** | Upload an `.onnx` → auto-versioned, hashed, signed · set suspicious/critical thresholds (ride along with the update, step 10) · **📤 Push to swarm** |

### 5.1 Telemetry Dashboard (`/dashboard`)

A second page — reachable from the **📊 Telemetry Dashboard →** link in the
header — visualises the mission over time instead of just "right now":

| Panel | What it shows |
| --- | --- |
| **Stat tiles** | Nodes reporting, cumulative ✔ normal / ⚠ suspicious / ⛔ critical inferences, active model version |
| **Node health over time** | CPU load, memory and SoC temperature as normalized 0–100% lines — per node, or the fleet mean; crosshair + tooltip, direct end labels |
| **Anomaly score timeline** | Live ONNX score per node (one line per node, up to 3), with shaded bands and labels for the suspicious / critical thresholds; anomalous points marked with status-colored dots |
| **Inference results by node** | Cumulative classification counts per node as stacked bars, icon + label so severity never rests on color alone |
| **Mission log** | Every anomaly, cluster summary, model update, rollback, role change and rejected packet — filterable by severity, node and free text |

Controls: **node filter** and **time range** (5 min / 15 min / 1 h / all),
**⏸ Pause live** to freeze the 3-second refresh while you inspect, **▦ Table
view** to read every chart as a data table, and **⬇ Export log** to download
the whole run as JSON Lines (`GET /api/log/export`) for post-mission analysis.
The log is also appended to `data/swarm_log.jsonl` as it happens, so a run
survives a control-center restart.

Data source: each agent's heartbeat now carries its latest inference result and
its cumulative NORMAL/SUSPICIOUS/CRITICAL counters, so the timeline stays
continuous even though NORMAL packets are store-carry-forwarded to the cluster
head rather than to the ground (Algorithm XIV step 5). The page is light/dark
aware and its palette is validated for color-vision deficiency.

Typical demo flow:

1. `uv run python scripts/sim_swarm.py -n 5` (or deploy to real Pis)
2. `uv run --extra export python scripts/export_emad_to_onnx.py --demo -o demo_v1.onnx`
3. GUI → Model distribution → upload `demo_v1.onnx` → **Push to swarm**
   → every node verifies, test-infers and reports `activated v1.0`
4. **⚡ Inject anomaly** on a worker node → watch SUSPICIOUS/CRITICAL packets
   route to the cluster head and surface as incidents in the summaries feed
5. Demote/promote cluster heads live and watch the topology + routing re-sync
6. Open **📊 Telemetry Dashboard** to see the anomaly as a spike over the
   critical threshold, the per-node counters climbing, and the mission log

---

## 5. Model lifecycle (EmAD → ONNX → swarm)

```text
EmAD training (laptop / Jetson, PyTorch)
        │  scripts/export_emad_to_onnx.py  (--demo or --checkpoint)
        ▼
model.onnx ──upload──► Ground registry  (models/, SHA-256 + HMAC signature, version, thresholds)
        │  POST /api/models/push  → signed manifest {version, sha256, sig, url, thresholds}
        ▼
RPi5 agent: download → verify hash → verify signature → skip if same version
        → keep previous model as models/previous.onnx → TEST INFERENCE
        → activate only if the test passes → report "model_activated"
        ▲
        └── /model/rollback restores previous.onnx at any time (GUI button)
```

Unsigned or tampered updates are rejected with HTTP 403 (**verified in testing** —
a forged manifest is refused with `signature check failed`, and a hash mismatch
aborts before activation).

Real EmAD checkpoint export example (EmAD repo on `PYTHONPATH`):

```bash
uv run --extra export python scripts/export_emad_to_onnx.py \
    --checkpoint EmAD/models/cnn1d_m1.pt \
    --model-class models.cnn1d.CNN1DClassifier \
    --input-shape 1,6,128 -o emad_cnn1d_v1.onnx
```

---

## 6. What YOU still need to plug in (bring-your-own assets)

The control center, agents, signing, routing and GUI are complete and tested —
but they ship with a *demo* model and *placeholder* policies. For the real
space-communication demonstration you supply these pieces:

| # | You provide | Where it goes | How |
| --- | --- | --- | --- |
| 1 | **Trained EmAD checkpoints** (per-mission 1D-CNN / VAE / hybrid `.pt`) | ONNX export → model registry | `scripts/export_emad_to_onnx.py` (below) |
| 2 | **Quantized ONNX models** for RPi5 (Algorithm XIV step 10) | GUI → Model distribution → upload + push | quantization snippet below |
| 3 | **EmRL routing policy** (`checkpoints/final/emrl_main_k16.pt`) | ground-side routing decisions / routing updates | integration notes below |
| 4 | **EmION contact plans** (CORE XML / ION contact graphs) | each node's `contact_plan` config | notes below |
| 5 | **Telemetry feature mapping** for your mission data | `FEATURE_ORDER` in `node_agent/agent.py` | match model input ↔ collected features |
| 6 | **Hardware** — RPi5s (SSH enabled) + optional Jetson Orin | fleet | Quick start §2C/§2D |
| 7 | *(optional)* production keys — Ed25519 instead of shared HMAC | `control_center/security.py` | swap `sign`/`verify` |

### 6.1 EmAD → quantized ONNX (items 1–2)

```bash
# 1. export a trained EmAD checkpoint (EmAD repo on PYTHONPATH)
uv run --extra export python scripts/export_emad_to_onnx.py \
    --checkpoint EmAD/models/cnn1d_m1.pt \
    --model-class models.cnn1d.CNN1DClassifier \
    --input-shape 1,6,128 -o emad_cnn1d_fp32.onnx

# 2. quantize INT8 for the Pi (Algorithm XIV step 10 — "apply required quantization")
uv run --extra export --extra onnx python -c "
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic('emad_cnn1d_fp32.onnx', 'emad_cnn1d_int8.onnx', weight_type=QuantType.QInt8)
print('quantized -> emad_cnn1d_int8.onnx')"

# 3. upload emad_cnn1d_int8.onnx in the GUI, set thresholds, Push to swarm
```

> Verified working, with one caveat: quantization only pays off on **real EmAD
> models**. On a toy network the added quant/dequant nodes make the file
> *bigger* (the demo model goes 1.9 KB → 4.4 KB); on the actual CNN/hybrid
> checkpoints you get the expected ~4× shrink and the Cortex-A76 speed-up.
> Always re-check accuracy after quantizing — the GUI keeps both versions, so
> you can push INT8 and roll back to FP32 if detection quality drops.

**Input-shape rule:** the agent feeds the model the 6 normalized features in
`FEATURE_ORDER` (`cpu_load, mem_used, temp, disk_used, net_err, auth_fail`).
A `1×6` input works out of the box (the demo model). An EmAD *window* model
(e.g. `1×6×128`) needs you to either export it with a 6-feature input head, or
extend `collect_telemetry()`/`run_inference()` in
[node_agent/agent.py](node_agent/agent.py) to buffer a window of your mission's
channels — the agent's auto-reshape is only a fallback, not a substitute for a
matching export. Every Pi that should run the real model needs
`pip install onnxruntime numpy` (item 6).

### 6.2 EmRL routing policy (item 3)

Today the swarm implements the *anomaly-aware* part of EmRL natively: CRITICAL
detections apply a routing-preference penalty (`ROUTING_PENALTIES` in
`agent.py`, step 6). To use the *learned* policy:

- Run EmRL inference at the **ground station** (laptop/Jetson — it has PyTorch)
  over the current contact plan + trust registry, and distribute the resulting
  next-hop preferences as part of the global update — the signed model manifest
  already carries a policy payload slot (`thresholds`; extend it with
  `routing` the same way, `models_registry.py` → `update_manifest_for`).
- Hook point on the node: `route_packet()` in `agent.py` chooses
  primary → backup → neighbour; replace that static order with the pushed
  preference list.
- Exporting the EmRL actor to ONNX for *on-node* routing also works
  (same export script pattern), but ground-side inference is simpler and
  matches Algorithm XIV's "ground computes, nodes execute" split.

### 6.3 EmION contact plans (item 4)

Each agent has a `contact_plan` config (`always_on` by default, or periodic
`period_s`/`window_s` windows honored by `in_contact_window()`). To demonstrate
real DTN behaviour, derive windows from your EmION scenario (CORE XML import /
ION contact graph) and set them per node — either at deploy time
(`agent_config()` in `control_center/server.py`) or live via the signed
`/config` endpoint. NORMAL packets will then genuinely store-carry-forward
between contact windows while SUSPICIOUS/CRITICAL bypass immediately.

## 7. Security model

- A **swarm key** is generated on first run at `data/swarm_key.txt` (under
  `EMION_RPI_HOME` / `~/.emion-rpi` when installed) and put on each Pi at
  deploy time.
- Every heartbeat, knowledge packet, cluster summary, config change, remote
  command and model manifest is wrapped in an **HMAC-SHA256 signed envelope**
  with a timestamp; agents and ground both reject bad signatures and **stale
  messages** (> 15 min).
- Model files are verified by **SHA-256 hash + signature** before activation;
  the previous model is always retained for rollback; a **test inference** must
  pass before a new model goes live (Algorithm XIV step 12).
- The trust registry (`fleet.py`) raises/lowers per-node trust on verified
  summaries vs. rejected packets/anomalies; the **trusted neighbour** fallback
  picks the highest-trust online peer.
- Swap-in point for production crypto: `control_center/security.py` — replace
  HMAC with Ed25519 signatures without touching call sites.

> ⚠️ This is a testbed tool: the signed `/command` endpoint executes shell
> commands on nodes by design (that's the "modify them" requirement). Keep the
> swarm key private and run on a trusted/lab network.

---

## 8. Project layout

```text
EmION-Rpi/
├── README.md                        ← you are here
├── Task.md                          ← original task statement
├── ONNX_RPi5_Local_Global_Algorithm.docx  ← Algorithm XIV source document
├── pyproject.toml / uv.lock         ← uv-managed packaging (emion-swarm CLI)
├── requirements.txt                 ← pip fallback for the control center
├── Dockerfile / .dockerignore       ← containerized ground station
├── run_control_center.bat / .sh     ← one-click launchers (uv-first)
├── control_center/                  ← GROUND AUTHORITY (laptop / Jetson)
│   ├── main.py                      ← entry point (emion-swarm / python -m control_center)
│   ├── server.py                    ← FastAPI: REST + WebSocket + ingest
│   ├── fleet.py                     ← node registry, roles, trust, topology
│   ├── sshops.py                    ← paramiko: test/deploy/commands/reboot
│   ├── discovery.py                 ← threaded subnet scanner (ports 22/8800)
│   ├── security.py                  ← swarm key, HMAC envelopes, file hashing
│   ├── models_registry.py           ← versioned, signed ONNX model store
│   ├── history.py                   ← telemetry/score time-series + mission log
│   ├── paths.py                     ← deployment-aware state dirs (EMION_RPI_HOME)
│   └── static/
│       ├── index.html               ← Control Center GUI (vanilla JS, light/dark)
│       └── dashboard.html           ← Telemetry Dashboard (charts + log viewer)
├── node_agent/
│   └── agent.py                     ← RPi5 agent — single file, stdlib-only,
│                                      implements Algorithm XIV steps 1-8 & 12-13
├── deploy/
│   └── emion-agent.service          ← systemd unit for Pi auto-start
├── data/                            ← runtime state (swarm key, fleet.json)
├── models/                          ← uploaded ONNX models + signed manifest
└── scripts/
    ├── sim_swarm.py                 ← hardware-free simulated swarm
    └── export_emad_to_onnx.py       ← EmAD checkpoint / demo model → ONNX
```

---

## 9. REST API (for scripting / integration)

| Method & path | Purpose |
| --- | --- |
| `GET  /api/fleet` | All nodes with role, trust, telemetry, liveness |
| `POST /api/scan` | Subnet scan `{subnet?}` → discovered hosts |
| `POST /api/nodes/add` | Register node `{host, node_id?, ssh_user?, agent_port?, cluster?}` |
| `DELETE /api/nodes/{id}` | Remove from registry |
| `POST /api/nodes/{id}/test` | SSH connectivity test `{password?}` |
| `POST /api/nodes/{id}/deploy` | SFTP agent + config, start it `{password?}` |
| `POST /api/nodes/{id}/role` | Assign role `{role, cluster?}` + live cluster re-sync |
| `POST /api/nodes/{id}/command` | Run command `{command, via: "http" or "ssh"}` |
| `POST /api/nodes/{id}/inject` | Inject 30 s synthetic anomaly (demo) |
| `POST /api/nodes/{id}/stop` / `reboot` | Agent stop / Pi reboot |
| `GET  /api/nodes/{id}/log` | Tail the agent log over SSH |
| `GET/POST /api/models`, `/api/models/upload` | List / upload+sign ONNX models |
| `POST /api/models/push` | Push signed update `{version, targets?}` |
| `POST /api/nodes/{id}/model/rollback` | Roll back to previous model |
| `GET  /api/events` | Recent events, packets, summaries |
| `GET  /api/history` | Dashboard data: telemetry + score series, counters, log (`?node=`, `?since=`) |
| `GET  /api/log/export` | Download the full mission log as JSON Lines |
| `WS   /ws` | Live event stream (what the GUI uses) |

Agent-side API (port `8800` on each Pi): `GET /status`, `POST /packet`,
`POST /inject`, and signed-only `POST /config`, `/model/update`,
`/model/rollback`, `/command`.

---

## 10. Verified test results (2026-07-27/28, Windows 11 laptop)

- `uv lock` / `uv sync` (69 packages) / `uv run emion-swarm` / `uv build` all
  pass; the built wheel contains the GUI and the Pi agent; a 3-node sim swarm
  under uv registered, heartbeated and **3/3 activated** a pushed model with
  state stored under the new `data/` + `models/` layout.

- 4-node simulated swarm auto-registered via signed heartbeats; roles, telemetry
  and liveness rendered in GUI within 5 s.
- NORMAL packets stored-and-forwarded to the primary CH; CH fused them into
  signed cluster summaries delivered to ground every 10 s.
- Injected anomaly produced SUSPICIOUS packets (score ≈ 0.80) that routed to the
  primary CH and appeared as incidents in summaries; CRITICAL packets applied a
  routing-preference penalty (visible in agent `/status`).
- Demo ONNX model exported, uploaded (auto-signed), pushed: **4/4 agents**
  verified hash+signature, passed real onnxruntime test inference, activated
  `v1.0`, and reported the new version in heartbeats.
- Live role changes (`CLUSTER_HEAD_BACKUP` ↔ `NODE`) re-synced all four agents.
- Forged model manifest rejected with HTTP 403; rollback correctly refused when
  no previous model existed.
- **Telemetry dashboard**: rendered in a headless browser in both light and dark
  mode with zero console errors; telemetry, per-node score series, cumulative
  counters and severity-classified log entries all populated from a live swarm;
  node filter, time range, table view and log filters verified; chart palette
  passes the colorblind-safety validator in both modes; end-label collision and
  cross-node line-joining defects found in review were fixed and re-verified.
- ONNX INT8 quantization (`quantize_dynamic`) verified end-to-end — output model
  loads and infers under onnxruntime.

---

## 11. Troubleshooting

| Symptom | Fix |
| --- | --- |
| Nodes never turn online | Laptop firewall blocking inbound port 8000 — allow Python/uvicorn, and check the printed *swarm address* is reachable from the Pi (`curl http://<laptop>:8000/api/fleet`) |
| Deploy fails with auth error | Wrong SSH password / user; on fresh Pi OS create the user in the imager, or leave password blank to use `ssh-copy-id` keys |
| Scan finds nothing | Some routers isolate Wi-Fi clients (AP isolation) — use a switch/hotspot, or add Pis by IP directly |
| Model push says `test inference failed` | The ONNX input shape doesn't match the 6-feature telemetry vector — export with `--input-shape 1,6` or adapt `FEATURE_ORDER` in `agent.py` |
| Pi has no onnxruntime | Fine — agent falls back to the built-in heuristic scorer; `pip install onnxruntime numpy` on the Pi to enable real inference |
| Port 8000/8800 busy | `python -m control_center --port 9000`; agent port is per-node in Add-node dialog |

## Credits

* Project guide: **Pimal Khanpara**
* **DRDO-funded project** with **Nirma University**
* Built on [EmION](https://github.com/info-gallary/emion), [EmRL](https://github.com/info-gallary/EmRL)
  and [EmAD](https://github.com/info-gallary/EmAD). Topology examples in `control_center/topologies/`
  come from EmION (MIT License).
* Satellite-constellation testbed runbook: [docs/DEMO_GS_S1_S2.md](docs/DEMO_GS_S1_S2.md)

