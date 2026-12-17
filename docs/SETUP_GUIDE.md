# Setup guide

From nothing to a running satellite-constellation demo: one laptop as the Ground Station (GS)
and any number of Raspberry Pi 5 boards as satellites.

---

## 1. What you need

| item | notes |
|---|---|
| Laptop (Ground Station) | Windows 10/11 (Linux/macOS also work). Needs **Python 3.10+** and **Git**, plus internet for the first start. |
| Raspberry Pi 5 boards | one per satellite, each with a microSD card (Raspberry Pi OS 64-bit, Lite or Desktop) and power |
| Network | the laptop's **Mobile Hotspot**. All Pis join it, so no router is needed. |

The Pis need **no** manual software install: the GS deploys everything over SSH.

---

## 2. Prepare each Raspberry Pi (once)

1. Open **Raspberry Pi Imager**, choose *Raspberry Pi 5* and *Raspberry Pi OS (64-bit)*, then
   **Edit settings**:
   * **Hostname:** a unique name per Pi, e.g. `s1`, `s2`, `s3`.
   * **Username / password:** e.g. `moss` / your password. You type this password once in the GUI.
   * **Wireless LAN:** the laptop hotspot's network name and password (Windows: Settings → Network
     & internet → Mobile hotspot).
   * **Services:** enable **SSH** with password authentication.
2. Flash the card, insert it and power the Pi. After about a minute it shows up under the
   hotspot's *connected devices* with an address `192.168.137.x`.

> One-time internet: the first deploy installs `onnxruntime` and `numpy` on the Pi through the
> hotspot. Make sure the laptop is online for that step. Without internet the satellite still
> works, but with a simple heuristic scorer instead of the EmAD model.

---

## 3. Set up the Ground Station (once)

1. Install **Python 3.10+** from python.org (tick *Add python.exe to PATH*) and **Git**.
2. Turn on the **Mobile Hotspot**.
3. Clone the repository wherever you like, e.g. `Downloads\EmION\GS`:

       git clone https://github.com/info-gallary/EmION-Control.git GS

4. Double-click **`GS\EmION_GS.bat`**. On the first run it:
   * creates the virtual environment `.venv-gs` and installs `requirements.txt` (uses `uv` if
     installed, else pip);
   * asks once for admin rights to open TCP **8000** (GS) and **8801-8830** (virtual satellites)
     in Windows Firewall;
   * installs the bundled models (EmRL policy, EmAD CNN, ESA replay) and creates the swarm key in
     `data\`;
   * starts the GS and opens **Mission Control** at http://127.0.0.1:8000/.

   Linux/macOS: `./EmION_GS.sh` (set `EMION_GS_HOST` to the address the Pis use to reach the
   laptop).

Later starts take a few seconds. Keep the console window open while you demo; closing it stops
the GS and every virtual satellite.

---

## 4. Add the satellites

In Mission Control, **Constellation builder → Add a satellite**:

1. Choose **🍓 Raspberry Pi 5** and press **🔍 Scan hotspot**. This takes about 10 s and lists
   every device with SSH open.
2. Click a Pi. Keep the suggested id (`S1`, `S2`, …) or type your own, enter the **SSH user** and
   **password**, keep **deploy** ticked, and press **＋ Add to constellation**. The GS then:
   * copies `agent.py`, its config, the active EmAD model and the ESA replay to
     `~/Downloads/EmION/<id>/` on the Pi;
   * creates a venv there and installs `onnxruntime` + `numpy`. This takes a few minutes the
     first time;
   * adds a `@reboot` crontab entry, so the satellite restarts itself after a power cycle;
   * starts the agent. The Pi shows **online** within a few seconds.

   The password is used for this SSH session only and is not stored.
3. Repeat for every Pi. Each new satellite flies the next Iridium-NEXT satellite behind the
   previous one in the same orbital plane.
4. **No hardware?** Choose **💻 Virtual (on GS)** and press Add. It runs the same agent on the
   laptop, so a 2-Pi bench can still show a 4-to-6-satellite constellation.

Managing the nodes in **Available nodes**:
* the switch parks a node or adds it back to the constellation;
* ✕ removes it;
* **⤓ deploy** redeploys an offline Pi.

A Pi that was set up some other way and is already running its agent appears as *parked*;
switch it on to use it.

---

## 5. Form the constellation

* **Topology presets:**
  * Orbital: any pair may link and geometry decides.
  * Line, Ring, Star (S1 is the hub), Mesh.
* **Custom:** click two satellites in the graph to add or remove an inter-satellite link (ISL).
* **EmION scenarios:**
  * **Load EmION example** offers hex ring, chain relay, ION Mars and custom relay.
  * **⬆ Import EmION XML** takes your own file.
  * Scenario node *i* maps to satellite S*i*. Point-to-point links become ISLs, and WLAN members
    within range become ISLs (EmION's `basic_range` model).
* **ISL contacts:**
  * **🛰 SGP4 geometry:** an ISL is up only with line of sight and ≤ 5,000 km. This is realistic:
    only orbital neighbours see each other.
  * **🔗 Scheduled:** every designed ISL is always up, like an EmION contact schedule. Use this to
    run any topology you draw.

The topology graph shows live ISLs (violet), designed ISLs without line of sight (grey dashes),
jammed links (red) and each satellite's **EmRL next hop** (amber arrow with a moving bundle).

---

## 6. Run the demo

Use the **Demo script** card (right column) and the steps in [DEMO_RUNBOOK.md](DEMO_RUNBOOK.md).
In short:
1. **Next pass**
2. **Anomaly on S2:** EmAD flags the ESA thermal fault.
3. **Jam GS↔S2:** EmRL relays over S1.
4. **Direct baseline:** what happens without EmRL.
5. **Anomaly on S1:** AACR avoids the suspect relay.

For a topology demo:
1. Add virtual S3 and S4.
2. Choose **Ring** and **Scheduled**.
3. Jam GS↔S3 and GS↔S4, then inject on S4.
4. The alert arrives as S4 → S3 → S2 → GS.

The mission clock runs **AUTO**: ×10 around passes, ×600 between them. Use **⏭ Next pass** to
jump to 90 s before the next ground-station pass.

---

## 7. Day-of-demo checklist

- [ ] Laptop hotspot on (and online if any Pi still needs its first deploy)
- [ ] All Pis powered and listed under the hotspot's connected devices
- [ ] `EmION_GS.bat` running; Mission Control shows every satellite **online**
- [ ] Demo script: ↺ Reset, then start at step 1

---

## 8. Configuration (environment variables, optional)

| variable | default | meaning |
|---|---|---|
| `EMION_GS_HOST` | `192.168.137.1` in the bat | address the Pis use to reach the GS |
| `EMION_GS_LAT` / `EMION_GS_LON` / `EMION_GS_NAME` | ISTRAC Bengaluru | ground-station site |
| `EMION_TLE_REFRESH` | `1` | fetch fresh Iridium-NEXT TLEs from CelesTrak on start (`0` = cached copy) |
| `EMION_EMRL_MODEL` | `emrl_actor_k16.onnx` | EmRL policy file in `models/` (`emrl_tle_ft_k16.onnx` = TLE fine-tune) |
| `EMION_GUI_ALLOW_REMOTE` | unset | `1` lets other machines open the GUI (default: GS only) |
| `EMION_RPI_HOME` | repo folder | where `data/` (swarm key, fleet, topology) and `models/` live |

---

## 9. Troubleshooting

| symptom | fix |
|---|---|
| Scan finds no Pi | Is the Pi under the hotspot's connected devices? Is SSH enabled (Imager → Services)? Wait 1-2 min after boot. |
| Deploy: authentication failed | Wrong user or password; the user is the one set in Imager. |
| Deployed, but stays **offline** | Firewall: rerun `EmION_GS.bat` and accept the admin prompt. Check that the Pi can reach `192.168.137.1:8000`, and read `~/Downloads/EmION/<id>/agent.log` on the Pi. |
| A Pi set up by another GS copy stays offline | Each GS clone has its own swarm key: press **⤓ deploy** once to send the new key. |
| EmAD shows `–`, or a heuristic score | The first deploy had no internet for `onnxruntime`: connect the laptop to the internet and **⤓ deploy** again. |
| GUI says *available on the Ground Station only* | Open it on the laptop itself (http://127.0.0.1:8000/), or set `EMION_GUI_ALLOW_REMOTE=1`. |
| Port 8000 already in use | Another GS is running: close its window, or start with `--port 8001`. |
| A virtual satellite is offline | It runs inside the GS: restart `EmION_GS.bat`. Its log is `data\virtual\<id>\agent.log`. |

On a Pi, everything lives in `~/Downloads/EmION/<id>/`:
* `agent.py`, `config.json`, `models/`, `agent.log`;
* the autostart line, shown by `crontab -l`;
* to restart the agent: `pkill -f "Downloads/EmION/[^ ]*/[a]gent.py"`, then reboot or redeploy.

---

## 10. Updating the models

`control_center/bundled_models/` holds the ONNX exports used by default. To rebuild them from the
EmAD and EmRL repositories:

    python scripts/export_emad_real.py    # EmAD cnn1d_anomaly.pt + ESA data -> emad_cnn1d_m1.onnx, emad_replay.npz
    python scripts/export_emrl_to_onnx.py # EmRL checkpoints -> emrl_actor_k16.onnx, emrl_tle_ft_k16.onnx

New EmAD versions can also be uploaded, signed, pushed and rolled back from the Ops console
(`/ops`).
