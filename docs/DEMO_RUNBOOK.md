# Demo runbook · EmION satellite-constellation testbed

Setup from scratch: [SETUP_GUIDE.md](SETUP_GUIDE.md).

Project guide: **Pimal Khanpara** · **DRDO-funded project** with **Nirma University**.
Built on EmION (DTN / ION scenarios), EmRL (learned DTN routing) and EmAD (on-board anomaly detection)
from github.com/info-gallary.

The laptop is the **Ground Station (GS)**. Each Raspberry Pi 5 is one **satellite** (S1, S2, …).
More satellites can be added live: further Pis, or *virtual satellites* that run the same agent
on the GS. The GUI opens on the GS only.

## Fresh setup (any laptop)

1. Clone: `git clone https://github.com/info-gallary/EmION-Control.git GS`.
2. Run `EmION_GS.bat`. On first start it installs the bundled models (`control_center/bundled_models/`)
   and creates a new swarm key in `data/`.
3. In Mission Control: **Add a satellite → 🔍 Scan hotspot**, pick each Pi, enter its SSH
   password, then **Add**. The agent, EmAD model, ESA replay, venv and autostart are installed
   over SSH.
4. A Pi that was set up by an earlier GS (a different swarm key) shows as offline or rejected
   until you deploy it again from this GUI (⤓ deploy). The deploy also sends the new key.

## Start (bundle already set up for S1 / S2)

1. Laptop: turn on the Mobile Hotspot (the Pis join it automatically).
2. Double-click `Downloads\EmION\GS\EmION_GS.bat`. The first run creates `.venv-gs`, installs the
   requirements, and asks once (UAC) to open TCP 8000 and 8801-8830 in the Windows firewall.
   Mission Control then opens at http://127.0.0.1:8000/.
3. The Pi agents start at boot (user crontab `@reboot`) and appear ONLINE within a few seconds.

| node | address | agent |
|---|---|---|
| GS | 192.168.137.1:8000 | `EmION_GS.bat` |
| S1 | 192.168.137.4:8800 | `~/Downloads/EmION/S1/agent.py` |
| S2 | 192.168.137.232:8800 | `~/Downloads/EmION/S2/agent.py` |

## What is simulated

* **Orbits:** real Iridium-NEXT TLEs (CelesTrak, cached copy included), propagated with SGP4. S1 leads;
  every next satellite is the next one behind it in the same orbital plane (about 4,000 km apart),
  continuing into the adjacent plane when a plane is full.
* **Contacts:** GS pass = elevation ≥ 10° over ISTRAC Bengaluru. ISL = a link of the designed
  topology, with either
  * **SGP4 geometry:** line of sight above 100 km altitude and range ≤ 5,000 km; or
  * **Scheduled:** always on, like an EmION scenario contact.
* **Mission clock:** AUTO runs ×10 around passes and ×600 between them. ⏭ Next pass jumps to 90 s
  before the next AOS.
* **On board (each Pi):** the EmAD 1D-CNN (ONNX) classifies replayed ESA Mission-1 telemetry.
  Bundles are held in DTN custody and move only over a link that has a contact right now.
* **On the ground:** the EmRL contact-attention PPO (ONNX) picks each satellite's next hop over the
  SGP4 contact plan. AACR reliability = link × EmAD health × trust; a reliability shield blocks
  paths below 0.2.
* **Jamming** is emulated: a jammed link drops 95 % of bundles.

## Constellation builder (Mission Control)

* **Available nodes:** every known Pi or virtual satellite.
  * The switch adds a node to the constellation or parks it.
  * A Pi that announces itself appears here as *parked*; switch it on to add it.
  * ✕ removes a node.
* **Add a satellite:**
  * **Raspberry Pi 5:** enter the IP, SSH user and password, keep "deploy" ticked. The GS copies the
    agent, the EmAD model and the ESA replay data, creates the venv, installs autostart and starts it.
    The password is used once and is not stored.
  * **Virtual (on GS):** starts another agent on the laptop (port 8801 and up). The Pis can relay
    through it.
* **Topology:**
  * Presets: Orbital (geometry decides), Line, Ring, Star (S1 hub), Mesh.
  * Click two satellites in the graph to add or remove an ISL.
  * **Load EmION example** or **Import EmION XML**: EmION custom or CORE-style scenario files.
    Scenario node *i* maps to satellite S*i*. Point-to-point links become ISLs, and WLAN members are
    linked within the WLAN range (EmION `basic_range`): `hex_ring.xml` becomes a 6-ring and
    `chain_relay.xml` a 5-chain.
  * SGP4 geometry or Scheduled decides when a designed ISL has a contact. Under SGP4 geometry only
    neighbouring satellites can see each other; use Scheduled to run any designed topology.
* The graph shows live contacts (violet), ISLs without line of sight (grey dashes), jammed links
  (red), and every satellite's EmRL next hop (amber arrow with moving bundle).

## Demo script (right column)

1. **Next pass:** AOS; stored bundles dump to the GS.
2. **Anomaly on S2:** the ESA thermal-anomaly segment; EmAD flags CRITICAL.
3. **Jam GS↔S2:** EmRL relays S2 → S1 → GS over the cross-link during S1's pass.
4. **Direct baseline:** no EmRL; S2's alerts are lost or delayed.
5. **Anomaly on S1:** AACR stops using the suspect relay.
6. **↺ Reset.**

**Topology demo:**
1. Add two virtual satellites (S3, S4).
2. Choose Ring, then Scheduled.
3. Jam GS↔S3 and GS↔S4, then inject on S4.
4. The alert travels S4 → S3 → S2 → GS (tested on the bench: 8 s mission time, 0 lost).

## Setting up S2 (once)

From the S1 terminal (asks for S2's password once):

    bash ~/Downloads/EmION/setup_S2.sh

or use Mission Control: Available nodes → S2 → ⤓ deploy, then enter the password.

## Honest limits

* All nodes share one Wi-Fi hotspot, so radio-link loss is emulated in software. Contact timing is
  enforced at the receiver.
* Orbits are real geometry, time-accelerated. Polar motion, nutation and atmospheric refraction
  are ignored.
* Telemetry is EmAD's ESA Mission-1 dataset, replayed. It is not live spacecraft data.
* EmRL's `src/env` package is not in its public repo. The minimal Contact / ContactPlan / Bundle
  interface was re-implemented in `control_center/emrl_router.py`.
