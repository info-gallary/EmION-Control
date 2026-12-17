# Topology examples

Load these from the Mission Control GUI (Constellation → Topology → EmION example)
or import your own EmION scenario XML. Node *i* of the scenario is mapped to the
*i*-th satellite of the testbed (S1, S2, ... in natural order). Nodes on a shared
`WIRELESS_LAN` / `wlan="true"` become a full mesh; `<link>` / `add_contact`
entries become point-to-point ISLs.

| file | source |
|---|---|
| `emion_hex_ring.xml` | EmION `examples/complex_scenarios/hex_ring.xml` (CORE-style, 6 nodes on one WLAN) |
| `emion_chain_relay.xml` | EmION `examples/complex_scenarios/chain_relay.xml` (CORE-style, 5 nodes) |
| `emion_ion_mars.xml` | EmION `examples/ion_mars/mars.xml` (CORE-style ION Mars scenario, 6 nodes) |
| `emion_custom_relay.xml` | EmION custom format (`docs/scenario_format.md`), 4-node relay chain |

The first three files are from https://github.com/info-gallary/emion
(MIT License, Copyright (c) 2025 EmION Contributors).
