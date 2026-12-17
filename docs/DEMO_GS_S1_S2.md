# Demo runbook: GS (laptop) + S1 + S2 (Raspberry Pi 5)

EmION-Control ties the three projects together:

| Piece | Runs on | What it does in the demo |
|---|---|---|
| **EmAD** 1D-CNN (ESA Mission 1), exported to ONNX | S1, S2 | Each Pi replays **real ESA Mission-1 telemetry** (275 features, 50-step windows) through the real EmAD CNN, like an on-board computer. |
| **EmRL** contact-attention PPO (`emrl_main_k16.pt`), exported to ONNX | GS | Ground computes the next hop for every Pi over a live contact plan (GS, S1, S2) and pushes it, HMAC-signed, to the agents. |
| **EmION-Control** (Algorithm XIV) | GS + agents | Signed knowledge packets, model distribution, cluster logic, GUI. |

## Network

| Name | Device | IP (Windows Mobile Hotspot) |
|---|---|---|
| GS | laptop | 192.168.137.1 |
| S1 | Raspberry Pi 5 | 192.168.137.4 |
| S2 | Raspberry Pi 5 | 192.168.137.232 |

Folders: laptop `Downloads\EmION\GS`, Pis `~/Downloads/EmION/S1` and `~/Downloads/EmION/S2`
(the GS deploy puts the agent there automatically).

## Start the GS

```powershell
cd $env:USERPROFILE\Downloads\EmION\GS
uv run emion-swarm --advertise-host 192.168.137.1
```

`--advertise-host` matters on a hotspot: without it the GS advertises the
laptop's upstream Wi-Fi IP, and the Pis may not be able to reach it.
Windows Firewall must allow inbound TCP 8000.

GS needs these two files in `GS\models\`:
- `emrl_actor_k16.onnx`: the EmRL policy (the header shows "EmRL PPO (ONNX)" when it's loaded)
- `emad_replay.npz`: ESA Mission-1 replay data, uploaded to each Pi on deploy

## One-time setup in the GUI (http://127.0.0.1:8000)

1. **＋ Add node**: host `192.168.137.4`, node ID `S1`, SSH user `moss`.
   Then add `192.168.137.232`, node ID `S2`, SSH user `moss`.
2. **⚙ Manage → 🚀 Deploy agent** on each node and enter its SSH password.
   The first deploy creates a venv with onnxruntime + numpy on the Pi (about 1–3 minutes).
   The node turns *online* within about 5 s.
3. **Model distribution**: upload `emad_cnn1d_m1.onnx`, version `emad-m1-v1`, thresholds 0.6 / 0.85,
   then **📤 Push to swarm**. Each Pi verifies the hash and signature, runs a test inference and activates it.
   The agent log shows `ONNX model emad-m1-v1 loaded (EmAD 1D-CNN (ESA Mission 1), input [1, 275, 50])`.
4. Roles: leave both as `NODE` (the simplest story). Optionally make S1 `CLUSTER_HEAD_PRIMARY`
   to also show cluster summaries.

## Demo script (about 5 minutes)

| Step | Action | What the audience sees |
|---|---|---|
| 1 | Nothing, just wait | Both Pis online. EmAD scores about 0.00 on nominal ESA telemetry. EmRL routes S1→GS and S2→GS (thick arrows). |
| 2 | **⚙ Manage S2 → ⚡ Inject anomaly** | S2's replay jumps to the real ESA **Thermal anomaly** segment. EmAD: `CRITICAL score≈1.00 EmAD=Thermal (ESA truth: Thermal)`. Packets go straight to GS. |
| 3 | EmRL panel: click **📶 GS↔S2** to jam it | Red dashed link. EmRL recomputes: S2's next hop becomes **S1**, so the path is S2→S1→GS. The 🛡 note shows the PPO's raw choice. |
| 4 | Inject on S2 again | CRITICAL packets arrive with path `S2→S1→GS`. *Deliv / relay / lost* counters climb with no loss. |
| 5 | Click **➡ Direct (baseline)** and inject again | The route goes back to S2→GS over the jammed link. Packets are **lost** (the lost counter rises). Then switch back to **🧠 EmRL**. |
| 6 | Unjam GS↔S2. Jam **GS↔S1** instead | The PPO **itself** picks S2 as S1's relay (no shield override): S1→S2→GS. |
| 7 | Jam GS↔S2 and inject on S1 | S1 is now anomalous (EmAD), so AACR reliability into S1 drops and S2 **holds** (store-carry-forward) instead of relaying through a suspect node. |
| 8 | Open **📊 Telemetry Dashboard** | Anomaly score timeline spikes over the critical threshold. Mission log shows EmRL route changes and link jams. |

## How it works / what is real vs emulated

- **Real:** EmAD CNN weights and ESA Mission-1 data (Git LFS objects from the EmAD repo, SHA-256 verified),
  EmRL PPO weights (`emrl_main_k16.pt`, ONNX output matches torch to 3e-6), ONNX inference on the Pis,
  HMAC-signed model push, route push and packets, real HTTP relaying between the Pis.
- **Emulated:** all three devices share one Wi-Fi hotspot, so a *jammed link* is emulated as 95% silent
  packet loss on the receiving side (GS ingest, or the relay Pi). Heartbeats are treated as the TT&C
  channel and are not jammed.
- **Replay data is training data.** The only Normal/Thermal rows in Mission 1 (rows 0–1242) fall inside
  EmAD's training split, so the demo shows the deployed pipeline, not a held-out accuracy result.
  Scores on export: nominal windows 0% flagged, thermal windows 100% CRITICAL.
- **EmRL on a 3-node graph.** EmRL was trained on 12–100-node constellations. With EmRL's own
  normalisation, on this 3-node testbed the PPO strongly prefers the contact that reaches the destination
  directly. A **reliability shield** therefore keeps the PPO's ranking and its hold decision, but never
  executes a contact whose end-to-end AACR reliability is below 0.2. The GUI shows when the shield
  overrode the PPO (🛡). Scenario 6 is a case where the PPO detours on its own.
- EmRL's `src/env` package (ContactPlan, Bundle) is missing from the public EmRL repo: its `.gitignore`
  `env/` rule excluded it. `control_center/emrl_router.py` re-implements the interface the adapter needs
  (contacts, value-iteration delivery potential, hop distance), mirroring `PPORoutingAdapter._build_obs`.

## Regenerating the models (needs torch, run on any machine)

```bash
python scripts/export_emad_real.py --emad ../EmAD --out models      # emad_cnn1d_m1.onnx + emad_replay.npz
python scripts/export_emrl_to_onnx.py --emrl ../EmRL --out models/emrl_actor_k16.onnx
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| Nodes never turn online | Check the firewall on port 8000, and that `--advertise-host 192.168.137.1` was passed. From a Pi: `curl http://192.168.137.1:8000/api/fleet` |
| Header says "reachability encoder only" | `emrl_actor_k16.onnx` is not in `GS\models\`, or onnxruntime is not installed on the GS |
| Agent log says `esa_replay=no file` | `emad_replay.npz` was not in `GS\models\` at deploy time. Copy it there and redeploy |
| Deploy hangs for minutes | First deploy installs onnxruntime on the Pi. Check the Pi has internet through the hotspot |
| Agent log on a Pi | `tail -f ~/Downloads/EmION/S1/agent.log` (or S2) |
