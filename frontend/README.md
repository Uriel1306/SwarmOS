# SwarmOS client

Scaffold only. Implemented in Phase 1 of `docs/swarmos_mves_architecture_sections_4_to_8.md`
section 8, after the deterministic core passes its tests.

Layout mirrors section 6.3 and 6.4:

- `src/protocol/` - binary `SnapshotFrameSchema` decoder into preallocated typed arrays
- `src/layers/` - Three.js layers (drone instances, transmission glow, ekf covariance
  spheres, drift vectors, ranging beams, link graph, interference bubbles,
  gnss outage zones, waypoint markers, trajectory trails)
- `src/panels/` - telemetry inspector, swarm summary, link matrix, energy budget,
  event log, simulation control, slot timeline strip
- `src/state/` - `visualizationViewState` store and the `useSnapshotStream` hook

No layer allocates a typed array or builds geometry after mount; buffers are sized at
`drone_capacity_counts` and drawn with `setDrawRange`, mirroring the engine's
zero-allocation rule.
