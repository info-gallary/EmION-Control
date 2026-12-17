# EmION · Raspberry Pi Satellite-Constellation Testbed 🛰️

A hardware testbed that simulates a **satellite constellation network** with Raspberry Pi 5 boards:

* A **laptop is the Ground Station (GS)** and runs Mission Control.
* **Each Raspberry Pi 5 is a satellite** flying a real Iridium-NEXT orbit (SGP4).
* You add satellites live, design the constellation topology, and watch DTN traffic move over real
  contact windows.

## Demo video (2 min)

[![EmION demo video: click to play](docs/demo/EmION_demo_poster.jpg)](docs/demo/EmION_demo_2min.mp4)

A two-minute walkthrough recorded on the Ground Station with two Raspberry Pi 5 satellites (S1, S2):
what EmION, EmAD and EmRL do here, how to start, and the five demo steps plus the constellation
builder. Click the image to open [docs/demo/EmION_demo_2min.mp4](docs/demo/EmION_demo_2min.mp4).

The testbed runs three projects together:

| project | role in the testbed |
|---|---|
| [EmION](https://github.com/info-gallary/emion) | DTN concepts, contact plans and topology scenarios (XML import) |
| [EmAD](https://github.com/info-gallary/EmAD) | on-board anomaly detection: a 1D-CNN (ONNX) on every satellite, fed with replayed ESA Mission-1 telemetry |
| [EmRL](https://github.com/info-gallary/EmRL) | learned DTN routing: a contact-attention PPO (ONNX) on the GS picks every satellite's next hop |

![flow](https://img.shields.io/badge/GS-laptop-fbbf24) ![sats](https://img.shields.io/badge/satellites-Raspberry%20Pi%205-38bdf8) ![models](https://img.shields.io/badge/models-ONNX-a78bfa)

---

## Quick start

1. **Laptop (Windows 10/11, Python 3.10+):**
   1. Turn on the Mobile Hotspot.
   2. Run:

          git clone https://github.com/info-gallary/EmION-Control.git
          cd EmION-Control

   3. Double-click **`EmION_GS.bat`** (Linux/macOS: `./EmION_GS.sh`). Mission Control opens at
      http://127.0.0.1:8000/.
2. **Raspberry Pis:** each needs Raspberry Pi OS with SSH enabled, joined to the laptop's hotspot.
3. **Mission Control → Constellation builder → Add a satellite → 🔍 Scan hotspot.**
   1. Pick a Pi and enter its SSH password.
   2. Press **Add**. The GS installs the agent, the EmAD model and autostart on the Pi.
   3. Repeat for every Pi. Use **Virtual (on GS)** for extra satellites without hardware.
4. **Form the constellation:** a topology preset, click-to-link, or an EmION scenario XML.
5. **Run the demo script:** a GS pass, an EmAD anomaly, a jammed link where EmRL relays over the
   ISLs, the Direct baseline, and AACR.

👉 Full step-by-step instructions, Pi preparation and troubleshooting: **[docs/SETUP_GUIDE.md](docs/SETUP_GUIDE.md)**
👉 Demo script and what is real or emulated: **[docs/DEMO_RUNBOOK.md](docs/DEMO_RUNBOOK.md)**

---

## What you see in Mission Control

| panel | shows |
|---|---|
| World map | live SGP4 positions, ground tracks, footprints, day/night, GS passes, ISLs, bundles in flight |
| Constellation builder | available nodes (Pis and virtual satellites), add / park / remove, topology graph with live contacts and EmRL next hops, presets, EmION XML import |
| Contact plan | the 24 h SGP4 contact windows of every GS pass and every designed ISL |
| EmRL routing | the PPO's action probabilities, reliability shield, delivered / relayed / lost, link jamming |
| Satellite cards | orbit, sunlight and battery, AOS/LOS countdown, EmAD score and class, DTN queue, Pi health |
| Mission feed | AOS / LOS, EmAD alerts with path and latency, EmRL route changes |

Other pages: `/ops` is the Ops console (SSH, roles, model push and rollback, remote commands);
`/dashboard` shows telemetry history.

## How it works

* **Ground Station (`control_center/`):**
  * FastAPI with Mission Control, served to the GS machine only.
  * SGP4 orbit simulation and contact plans (`orbit_sim.py`).
  * Topology presets and EmION XML import (`topology.py`).
  * The EmRL policy (`emrl_router.py`).
  * SSH deployment (`sshops.py`) and virtual satellites (`virtual_nodes.py`).
* **Satellite (`node_agent/agent.py`):** one Python file.
  * EmAD ONNX inference on the ESA replay.
  * Signed knowledge packets and DTN custody (bundles move only on a live contact).
  * Relays for its neighbours.
  * Its signed uplink from the GS carries orbit, contacts and route.
* **Security:** every message between the GS and the satellites is an HMAC-SHA256 signed
  envelope; models are hash-checked and signed. Details are in
  [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Repository layout

```
EmION_GS.bat / EmION_GS.sh   one-click Ground Station launcher
control_center/              Ground Station (FastAPI + Mission Control GUI)
  bundled_models/            EmAD + EmRL ONNX models and the ESA replay (installed on first start)
  topologies/                EmION scenario examples (hex ring, chain relay, ION Mars, custom)
  sim_data/                  cached Iridium-NEXT TLEs (refreshed from CelesTrak when online)
  static/                    mission.html (Mission Control), index.html (Ops), dashboard.html
node_agent/agent.py          the satellite agent deployed to every Pi
scripts/                     export EmAD / EmRL checkpoints to ONNX
docs/                        setup guide, demo runbook, architecture, Algorithm XIV document
```

## Credits

* Project guide: **Pimal Khanpara**
* **DRDO-funded project** with **Nirma University**
* Built on [EmION](https://github.com/info-gallary/emion), [EmRL](https://github.com/info-gallary/EmRL) and
  [EmAD](https://github.com/info-gallary/EmAD). The topology examples come from EmION (MIT License).
* Orbits: Iridium-NEXT TLEs from CelesTrak. Telemetry: ESA Mission-1 data as preprocessed by EmAD.

License: see [LICENCE.md](LICENCE.md).
