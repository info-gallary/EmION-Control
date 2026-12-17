# Architecture

## Components

```
 ┌──────────────────────── Ground Station (laptop) ────────────────────────┐
 │ Mission Control GUI (loopback only)                                      │
 │ orbit_sim.py   SGP4 orbits · GS passes · ISL contacts (topology-gated)   │
 │ topology.py    presets · custom edges · EmION XML import                 │
 │ emrl_router.py EmRL PPO (ONNX) → next hop per satellite + shield         │
 │ server.py      /sim uplink 1 Hz · /ingest · fleet · models · SSH deploy  │
 │ virtual_nodes  extra satellites = local agent processes (8801+)          │
 └───────────────▲─────────────────────────────▲───────────────────────────┘
      signed /sim uplink, /config      signed heartbeats, packets (ingest)
 ┌───────────────┴──────────┐   ISL relay  ┌────┴─────────────────────────┐
 │ Satellite S1 (RPi 5)     │◄────────────►│ Satellite S2 (RPi 5)          │
 │ agent.py · EmAD ONNX     │  /relay      │ agent.py · EmAD ONNX          │
 │ ESA replay · DTN custody │              │ ESA replay · DTN custody      │
 └──────────────────────────┘              └───────────────────────────────┘
```

## Simulation model

* **Orbits:** Iridium-NEXT TLEs (CelesTrak, cached) → SGP4 (TEME) → ECEF (GMST) → geodetic.
  * Satellites are assigned as an in-plane train ordered by argument of latitude. New nodes extend
    the train, and the next plane is used once the current one is full.
* **Contacts:**
  * GS pass: elevation ≥ 10°.
  * ISL: an edge of the designed topology. Under *geometry* it needs line of sight above
    R + 100 km and range ≤ 5,000 km; under *scheduled* it is always up.
  * A 24 h plan is computed in 10 s steps.
* **Mission clock:** AUTO runs ×10 within 150 s of a pass and ×600 otherwise. Skip-to-next-pass
  is available.
* **DTN:**
  * Agents hold bundles in custody and forward them only when their EmRL next hop has a live
    contact.
  * Relays take custody (`/relay`) and the path is carried along.
  * The GS rejects bundles whose last hop has no contact.
  * Jammed links drop 95 %.
* **EmRL:**
  * The observation is built exactly like EmRL's `PPORoutingAdapter._build_obs` (K = 16 contacts,
    6 + 16 × 9 features).
  * AACR reliability = link × (1 − EmAD score) × trust.
  * Shield: the end-to-end path reliability must be ≥ 0.2.
  * Paths are shown by following each relay's own decision.
* **EmAD:**
  * A 1D-CNN over 50-step windows of 275 ESA Mission-1 features gives 6 classes.
  * Anomaly score = 1 − P(Normal) − P(Rare-Event).
  * Inject switches the replay to the ESA thermal-anomaly segment.

## Algorithm XIV mapping

The full specification is in [Algorithm_XIV_ONNX_RPi5.docx](Algorithm_XIV_ONNX_RPi5.docx).

| step | where |
|---|---|
| 1 Init node, ONNX Runtime, signed model, config | `node_agent/agent.py` `main()`, `load_model()` |
| 2 Collect and normalise telemetry | `collect_telemetry()` (Pi health) + `MissionReplay` (ESA features) |
| 3 ONNX inference → label, score, confidence | `run_inference()` |
| 4 Signed knowledge packet | `make_packet()` + HMAC-SHA256 envelope |
| 5-7 Routing, CH fail-over, store-carry-forward | `route_packet()`, `DTN_QUEUE`, EmRL route from the GS (`dtn_step()`, `/relay`) |
| 8 CH verify / fuse → cluster summary | `ClusterHead.ingest()` / `fuse_and_report()` |
| 9 Ground aggregation, trust | `server.py` `/ingest/*`, `fleet.py` trust registry |
| 10 Export, sign, global update | `scripts/export_emad_real.py`, `models_registry.py` |
| 11 Distribute signed update | `POST /api/models/push`; SSH deploy ships the active model |
| 12 Verify hash/signature, test inference, keep previous | `apply_model_update()`, `rollback_model()` |
| 13 Log events | heartbeats, `/ingest/event`, Mission feed, `/api/log/export` |

## Security

* A **swarm key** is created on the GS's first start (`data/swarm_key.txt`) and delivered to each
  satellite at deploy time.
* Heartbeats, packets, summaries, config, the `/sim` uplink, commands and model manifests are all
  **HMAC-SHA256 signed envelopes** with timestamps; stale or invalid ones are rejected.
* Models are verified by SHA-256 hash and signature before activation; the previous model is kept
  for rollback.
* The GUI and every control API answer **loopback clients only**. The Pis can reach only
  `/ingest/*` and `/api/models/download/*`.
* Testbed caveat: the signed `/command` endpoint runs shell commands on nodes by design. Keep the
  swarm key private and use a lab network.

## REST API (GS, loopback)

| endpoint | purpose |
|---|---|
| `GET /api/constellation` | fleet, topology, examples, suggested next id |
| `POST /api/constellation/add` | `{kind: "pi"\|"virtual", node_id?, host, ssh_user, password?, deploy}` |
| `POST /api/constellation/{id}/active` | `{active}`: join or park |
| `DELETE /api/constellation/{id}` | remove (stops a virtual satellite) |
| `GET /api/topology` | current topology snapshot |
| `POST /api/topology/preset` | `{mode: orbital\|line\|ring\|star\|mesh}` |
| `POST /api/topology/edge` | toggle the ISL `{a, b}` |
| `POST /api/topology/gating` | `{gating: geometry\|always}` |
| `POST /api/topology/import` | `{example}` or `{xml, filename}` (EmION scenario XML) |
| `GET /api/sim`, `/api/sim/tracks` | state, contact plan, ground tracks |
| `POST /api/sim/mode`, `/api/sim/skip` | mission clock (`auto`, `1x`, `10x`, `60x`, `300x`), skip to next pass |
| `GET /api/routing` | EmRL decisions, statistics and links |
| `POST /api/routing/policy`, `/api/routing/link`, `/api/routing/reset_stats` | `emrl` or `direct`, jam / clear a link, reset counters |
| `POST /api/scan` | find devices with SSH or agent ports |
| `GET /api/fleet`, `/api/nodes/*` | Ops console: deploy, roles, inject, stop, reboot, log, commands |
| `GET/POST /api/models*` | upload, sign, push, roll back EmAD models |
| `GET /api/events`, `/api/history`, `/api/log/export` | feed, dashboard series, JSON Lines log |
| `WS /ws` | live stream used by the GUI |

**Agent API** (port 8800 on each Pi):
* `GET /status`
* `POST /packet`, `/relay` (DTN custody), `/inject`
* signed only: `/sim`, `/config`, `/model/update`, `/model/rollback`, `/command`.
