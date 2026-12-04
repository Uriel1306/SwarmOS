# SwarmOS Simulation Engine — Architecture Specification, Sections 4–8

**Scope:** Minimal Viable Engineering Subset (MVES). 3D point-mass kinematics, deterministic local waypoint assignment, SX1280 + nRF21540 link physics with tdma and two-way ranging, ICM-42688-P and optical-flow aided 17-state error-state ekf, Radxa Zero 3W (RK3566) visual verification, and a decoupled FastAPI WebSocket + React/Three.js client.

---

## 0. Temporal lattice and two findings that constrain everything below

Integer nanoseconds throughout. The MVES makes one simplifying choice that pays for itself everywhere: **one compiled frame is exactly one tdma slot**, so the only boundary Python crosses is also the only boundary at which radio state changes.

| Constant | Value | Meaning |
| --- | --- | --- |
| `BASE_TICK_PERIOD_NS` | 500 000 | Scheduling quantum, 2 kHz. Every cadence is an integer multiple. |
| `TDMA_SLOT_PERIOD_NS` | 12 500 000 | One slot, 25 base ticks. |
| `FRAME_PERIOD_NS` | 12 500 000 | One compiled frame = one slot. |
| `SCHEDULING_HYPERPERIOD_NS` | 1 000 000 000 | 2000 base ticks = 80 slots; all lane phases repeat here. |
| `GUARD_TIME_NS` | 500 000 | 250 µs at each slot edge. |
| `LINK_FALLBACK_TIMEOUT_NS` | 2 000 000 000 | No valid packet for 2.0 s → long-range rung. |

Cadence lanes, all exact multiples of the base tick:

| Lane | Period | Base ticks |
| --- | --- | --- |
| `step_point_mass_integrator` | 1 kHz | 2 |
| `sample_imu_measurement` | 400 Hz | 5 |
| `sample_optical_flow_measurement` | 200 Hz | 10 |
| `update_error_state_ekf` | on delivery | event-driven |
| `advance_tdma_frame_state` | 80 Hz | 25 (frame boundary) |
| `sample_visual_waypoint_detector` | 16 Hz | 125 (RK3566, 62.5 ms ≈ datasheet 50–66.7 ms) |
| `resolve_local_waypoint_assignment` | 20 Hz | 100 |
| `integrate_battery_discharge` | 100 Hz | 20 |
| `publish_snapshot_frame` | 25 Hz | 80 |

### Finding 1 — the SF12 fallback does not fit a 12.5 ms slot

Time on air for the specified 16-byte state packet (CR 4/5, 8-symbol preamble, explicit header, low-data-rate optimisation where the datasheet requires it):

| Configuration | Symbol time | Payload symbols | Time on air | Fits a 12.5 ms slot? |
| --- | --- | --- | --- | --- |
| SF7 @ 1625 kHz | 78.77 µs | 38 | **3.958 ms** | Yes, 8.0 ms slack |
| SF8 @ 1625 kHz | 157.54 µs | 33 | **7.129 ms** | Yes, 4.9 ms slack |
| SF9 @ 1625 kHz | 315.08 µs | 28 | 12.682 ms | **No**, over by 0.18 ms |
| SF10 @ 1625 kHz | 630.15 µs | 28 | 25.364 ms | No |
| SF9 @ 406.25 kHz | 1260.31 µs | 28 | 50.727 ms | No |
| **SF12 @ 203.125 kHz** | 20 164.92 µs | 28 | **811.638 ms** | **No — 65× the slot** |

A single SF12 symbol at 203.125 kHz is 20.16 ms, already longer than the whole slot. The `SF7 → SF12` fallback in the protocol brief therefore **cannot be a spreading-factor switch alone**; it is a frame-layout change. The architecture resolves this with a three-rung link ladder in §5.4 in which rungs 0 and 1 (SF7, SF8) keep the 12.5 ms layout and rung 2 switches to `long_range_frame_layout`: one 1000 ms slot granted round-robin, so each node transmits once every `drone_count × 1.0 s`. `ERR_PACKET_EXCEEDS_SLOT_AIRTIME` is raised by `SimulationAssembler` for any (spreading factor, bandwidth, payload, slot) combination that does not fit, which makes this a configuration error caught before the run rather than a silent truncation during it.

The design consequence is worth stating plainly: the −132 dBm sensitivity is real and reachable, but it costs a factor of 80 in position-update rate, and that trade is the subject of the degradation study rather than a free win.

### Finding 2 — two-way ranging is limited by *residual* clock skew, not by the ranging engine

`two_way_ranging_error_meters ≈ speed_of_light_mps × residual_skew_ppm × 1e-6 × round_trip_duration_seconds`. With an SF7 ranging exchange the round trip is ≈3.5 ms:

| Residual skew | Range error at 3.5 ms round trip |
| --- | --- |
| 10 ppm (raw tcxo) | 10.50 m |
| 1 ppm | 1.05 m |
| 0.1 ppm | 0.105 m |
| 0.01 ppm | 0.011 m |

Raw oscillator skew gives metre-to-decametre errors, which is unusable. This is the entire justification for carrying clock offset and clock skew as ekf states 15 and 16: the ranging claim stands or falls on `estimate_clock_offset_and_skew` driving residual skew below ≈0.1 ppm. `test_ranging_error_scales_with_clock_skew` asserts the 1.05 m-per-ppm slope directly.

**Link budget context.** nRF21540 at +20 dBm, 2 dBi antennas each end, 2.44 GHz: free-space path loss is `20·log₁₀(d_meters) + 40.2 dB`, giving `p_rx` of −36.2 dBm at 10 m, −56.2 dBm at 100 m and −76.2 dBm at 1000 m. Against the SF12 floor that is 55.8 dB of margin at a kilometre. The MVES is therefore **interference-limited, not range-limited**, which is why the rf model's fidelity budget is spent on interference aggregation rather than on propagation.

Thermal floors with the nRF21540's 2.7 dB noise figure (Nordic PS v1.2), `−174 + 10·log₁₀(B) + 2.7`:

| Bandwidth | Thermal floor | Datasheet sensitivity | Implied required snr |
| --- | --- | --- | --- |
| 203.125 kHz | −118.22 dBm | −132 dBm @ SF12 | −13.8 dB |
| 406.25 kHz | −115.21 dBm | −126 dBm @ SF10 | −10.8 dB |
| 812.5 kHz | −112.20 dBm | −114 dBm @ SF8 | −1.8 dB |
| 1625 kHz | −109.19 dBm | −103 dBm @ SF7 | +6.2 dB |

The derived `required_signal_to_noise_ratios_db` column folds in implementation loss and so is not a pure demodulation threshold. `evaluate_packet_error_probability` therefore applies **both** gates and takes the more conservative: absolute received power against `receiver_sensitivity_floors_dbm`, and snr margin against the aggregate noise floor. On a clean channel the first gate binds and the engine reproduces the datasheet exactly; under interference the second binds and the engine models the degradation. `should_ReproduceDatasheetSensitivity_When_ChannelIsClean` pins the first behaviour.

---

## 4. Data-Oriented SoA & ECS Memory Schemas

### 4.0 Allocation rules

`EntityComponentRegistry` owns every mutable buffer; `ParameterTableSet` owns every read-only datasheet table. `SimulationAssembler` writes both once, at startup, and never again.

| Rule | Statement |
| --- | --- |
| Capacity, not length | Allocated at `drone_capacity_counts`; `active_drone_count_counts` bounds the loop. A dead drone never shifts another drone's index, because indices are baked into the pair matrices and the journalled commands. |
| Structure of arrays | One contiguous array per field. No record `dtype`. |
| 64-byte alignment | Every buffer base is 64-byte aligned; rows are padded to a 64-byte multiple via a named `cache_line_padding_bytes` field, never an unnamed gap. |
| Zero allocation below the seam | `execute_simulation_frame` allocates nothing; scratch carries an explicit `_workspace` suffix. |
| `float64` for integrated and inverted state | Position, velocity, covariance, battery electrical state. `float32` only for fields whose sole consumer is the WebSocket client. |
| Integer time only | Every temporal field is `int64` ns. No `float` seconds field exists in the registry. |

Symbols: `N = drone_capacity_counts` (32 reference), `M = neighbour_capacity_counts` (8), `J = interference_emitter_capacity_counts` (8), `W = waypoint_capacity_counts` (64), `S = slot_capacity_counts` (64), `Z = gnss_outage_zone_capacity_counts` (8).

**Per-node broadcast rate is set by swarm size, not by link quality.** One slot per node per frame gives `1 / (drone_count × 12.5 ms)`: 5.0 Hz at N=16, 2.5 Hz at N=32, 1.6 Hz at N=50. That rate, not the link budget, governs how fast `neighbour_state_staleness_ns` grows, and therefore how fast the ekf covariance and the avoidance radius inflate. It is the first thing a reviewer should be shown.

### 4.1 Entity lifecycle — `EntityHandleTable`

| Field | dtype | Shape | Unit | Rationale |
| --- | --- | --- | --- | --- |
| `entity_generation_counts` | `uint32` | `(N,)` | counts | Incremented on slot release; a command naming a recycled slot fails loudly instead of addressing a different drone. |
| `is_slot_occupied_flags` | `uint8` | `(N,)` | — | Byte per slot, not a bitset: a bitset saves 28 bytes and costs a shift-and-mask in every hot loop. |
| `is_alive_flags` | `uint8` | `(N,)` | — | A destroyed drone keeps its index and its telemetry history to the end of the run. |
| `free_slot_indices` | `int32` | `(N,)` | counts | Pre-allocated lifo free list; spawning allocates nothing. |
| `free_slot_count_counts` | `int32` | `()` | counts | Held in a one-element array so a jitted kernel can mutate it. |
| `active_drone_count_counts` | `int32` | `()` | counts | The loop bound; updated only at frame boundaries. |
| `entity_spawn_timestamps_ns` | `int64` | `(N,)` | ns | — |
| `entity_termination_timestamps_ns` | `int64` | `(N,)` | ns | `−1` sentinel for alive; avoids an `Optional` that cannot cross into a kernel. |

### 4.2 3D point-mass kinematics

The MVES motion model is a velocity-commanded point mass with first-order acceleration lag — enough to produce realistic traverse times, overshoot and formation shear, and far cheaper than 6-DoF. Attitude is still carried kinematically, because the ICM-42688-P mechanisation and the ekf attitude-error states require it; it is propagated, not dynamically integrated.

| Field | dtype | Shape | Unit | Rationale |
| --- | --- | --- | --- | --- |
| `drone_positions_meters` | `float64` | `(N, 3)` | m | Local tangent plane, north-east-down. `(N, 3)` not `(3, N)`: every consumer reads all three components of one drone together, so this is one 24-byte read instead of three strided ones. |
| `drone_velocities_mps` | `float64` | `(N, 3)` | m·s⁻¹ | World frame. |
| `drone_accelerations_mps2` | `float64` | `(N, 3)` | m·s⁻² | Output of the first-order lag; also the ICM-42688-P specific-force input. |
| `commanded_velocities_mps` | `float64` | `(N, 3)` | m·s⁻¹ | From `resolve_local_waypoint_assignment`, after avoidance clamping. |
| `acceleration_time_constants_seconds` | `float64` | `(N,)` | s | The lag. A parameter in the registry, not the table set, because a payload change alters it. |
| `maximum_speeds_mps` | `float64` | `(N,)` | m·s⁻¹ | — |
| `maximum_accelerations_mps2` | `float64` | `(N,)` | m·s⁻² | — |
| `drone_orientation_quaternions` | `float64` | `(N, 4)` | — | Body-to-world, scalar-first. Advanced by exponential map so unit norm holds to machine precision with no renormalisation. |
| `drone_angular_rates_radps` | `float64` | `(N, 3)` | rad·s⁻¹ | Body frame; the gyro input. |
| `height_above_ground_meters` | `float64` | `(N,)` | m | Computed once per tick and cached: both optical flow and the detector read it. |
| `drone_collision_radii_meters` | `float64` | `(N,)` | m | Hard geometric radius, distinct from the inflated avoidance radius. |
| `pair_separation_previous_tick_meters` | `float64` | `(N, M)` | m | A sign change against the combined radius is the bracket `bisect_contact_nanosecond` refines. Without the retained value there is nothing to bracket. |
| `point_mass_integration_workspace` | `float64` | `(N, 8)` | mixed | Pre-allocated scratch. |

### 4.3 Battery and power

Single-resistor Thevenin equivalent — the cheapest model that reproduces voltage sag under burst current, which is the failure mode that ends missions.

| Field | dtype | Shape | Unit | Rationale |
| --- | --- | --- | --- | --- |
| `battery_state_of_charge_fractions` | `float64` | `(N,)` | — | Coulomb-counted with a peukert exponent. |
| `battery_open_circuit_volts` | `float64` | `(N,)` | V | Interpolated from the ocv curve. |
| `battery_terminal_volts` | `float64` | `(N,)` | V | **The quantity failsafes test, never state of charge alone.** Also the value broadcast in the 16-byte state packet. |
| `battery_polarisation_volts` | `float64` | `(N,)` | V | Integrated rc state; the reason the battery lane runs at 100 Hz rather than on demand. |
| `battery_pack_currents_amps` | `float64` | `(N,)` | A | Smaller root of the power quadratic. |
| `battery_series_resistances_ohms` | `float64` | `(N,)` | Ω | `R₀(soc, temperature)`, bilinear. |
| `battery_discriminant_values_volts_squared` | `float64` | `(N,)` | V² | Retained so the invariant monitor can report *how far* negative it went, not merely that it did. |
| `battery_delivered_energy_joules` | `float64` | `(N,)` | J | One term of `EnergyConservationInvariant`. |
| `battery_ohmic_loss_joules` | `float64` | `(N,)` | J | The other term. Separating them is what makes the conservation test falsifiable rather than tautological. |
| `propulsion_power_watts` | `float64` | `(N,)` | W | From the speed–power curve. |
| `avionics_power_watts` | `float64` | `(N,)` | W | Constant SX1280 + nRF21540 + RK3566 load; the NPU term is not negligible at 0.8 TOPS. |
| `energy_failsafe_level_codes` | `uint8` | `(N,)` | — | nominal / return-recommended / return-mandatory / land-immediately. |

### 4.4 Sensors — ICM-42688-P, optical flow, RK3566 detector

Sampled and *delivered* measurements are separate concerns. The delivery queue is a first-class structure, not a shift register, because latencies differ per channel and interleave arbitrarily — and the RK3566's 50–66.7 ms inference latency is larger than most control time constants.

| Field | dtype | Shape | Unit | Rationale |
| --- | --- | --- | --- | --- |
| `imu_specific_force_measurements_mps2` | `float64` | `(N, 3)` | m·s⁻² | ICM-42688-P, 400 Hz. |
| `imu_angular_rate_measurements_radps` | `float64` | `(N, 3)` | rad·s⁻¹ | — |
| `accelerometer_bias_states_mps2` | `float64` | `(N, 3)` | m·s⁻² | Velocity-random-walk state, from the datasheet vrw. Persistent — the drift under gnss outage *is* this buffer. |
| `gyroscope_bias_states_radps` | `float64` | `(N, 3)` | rad·s⁻¹ | Angle-random-walk state, from the datasheet arw. Ground truth; never aliased with the ekf's estimate. |
| `imu_scale_factor_drift_fractions` | `float64` | `(N, 3)` | — | Datasheet scale-factor drift, drawn once per run per drone. |
| `imu_bias_instability_states_mps2` | `float64` | `(N, 3)` | m·s⁻² | In-run bias instability, distinct from the random walk. |
| `optical_flow_rate_measurements_radps` | `float64` | `(N, 2)` | rad·s⁻¹ | **Angular** flow, two axes. Deliberately not stored as a velocity: the height multiplication happens in the estimator, where its uncertainty can be propagated. |
| `optical_flow_quality_fractions` | `float64` | `(N,)` | — | From the ground-texture map; below threshold the sample is never scheduled for delivery. |
| `has_valid_optical_flow_lock_flags` | `uint8` | `(N,)` | — | — |
| `gnss_position_measurements_meters` | `float64` | `(N, 3)` | m | — |
| `gnss_correlated_error_states_meters` | `float64` | `(N, 3)` | m | First-order gauss-markov state. Without persistence the error becomes white, which makes the outage study meaningless. |
| `is_gps_denied_flags` | `uint8` | `(N,)` | — | Set by 3D zone containment. Published in every snapshot. |
| `gnss_drift_injection_vectors_meters` | `float64` | `(N, 3)` | m | Drift-zone offset. The point is that nothing downstream can tell. |
| `visual_waypoint_detection_confidence_fractions` | `float64` | `(N, W)` | — | RK3566 YOLOv8 output per waypoint. `(N, W)` dense is accepted because the lane runs at 16 Hz. |
| `visual_waypoint_pixels_on_target_counts` | `float64` | `(N, W)` | counts | Fractional; the logistic argument. |
| `visual_inference_latency_ns` | `int64` | `(N,)` | ns | Drawn in the datasheet 50 000 000–66 700 000 ns band. |
| `sensor_sample_timestamps_ns` | `int64` | `(N, 4)` | ns | One column per channel, fixed order: imu, optical flow, gnss, detector. One 2-D buffer, because the scheduler sweeps all channels of one drone together. |
| `pending_measurement_drone_identifiers` | `int32` | `(measurement_queue_capacity_counts,)` | — | Flat slab with a free list; overflow raises `ERR_MEASUREMENT_QUEUE_OVERFLOW` rather than reallocating in a kernel. |
| `pending_measurement_channel_codes` | `uint8` | `(measurement_queue_capacity_counts,)` | — | — |
| `pending_measurement_sample_timestamps_ns` | `int64` | `(measurement_queue_capacity_counts,)` | ns | When the physics was true — the residual uses this. |
| `pending_measurement_delivery_timestamps_ns` | `int64` | `(measurement_queue_capacity_counts,)` | ns | `sample + latency` — the ordering uses this. Both must be retained. |
| `pending_measurement_payload_values` | `float64` | `(measurement_queue_capacity_counts, 4)` | mixed | Fixed width keeps the queue rectangular. |
| `pending_measurement_sequence_numbers` | `int64` | `(measurement_queue_capacity_counts,)` | counts | The tiebreak that makes replay bit-exact when two deliveries share a nanosecond. |

### 4.5 SX1280 / nRF21540 rf, tdma and local clock

Dense `(N, N)` pair matrices: at N=32 a `float64` matrix is 8 KiB and sits in L1, so a sparse structure would buy an indirection in the innermost loop for no saving. Convention is `[transmitter_index, receiver_index]`.

| Field | dtype | Shape | Unit | Rationale |
| --- | --- | --- | --- | --- |
| `pair_slant_ranges_meters` | `float64` | `(N, N)` | m | Evaluated at the exact transmission nanosecond by `sample_state_at_nanosecond`, not at the tick boundary. |
| `pair_propagation_delays_ns` | `int64` | `(N, N)` | ns | Integer: 300 m is 1000 ns, which would vanish in `float32`. |
| `pair_free_space_path_losses_db` | `float64` | `(N, N)` | dB | `20·log₁₀(d) + 40.2` at 2.44 GHz. |
| `pair_antenna_gains_db` | `float64` | `(N, N)` | dB | Pattern lookup in relative geometry. A node directly above another sits in the dipole null and loses the link for reasons no power budget fixes. |
| `pair_received_powers_dbm` | `float64` | `(N, N)` | dBm | `+20` PA, gains, minus path loss and fading. |
| `pair_fading_attenuations_db` | `float64` | `(N, N)` | dB | Rician, geometry-dependent K factor. |
| `pair_fading_filter_states_db` | `float64` | `(N, N)` | dB | Temporal-correlation memory; the reason fading cannot be drawn on demand. |
| `pair_signal_to_noise_ratios_db` | `float64` | `(N, N)` | dB | Against `receiver_aggregate_noise_floors_dbm`. |
| `pair_signal_to_noise_margins_db` | `float64` | `(N, N)` | dB | Margin over `required_signal_to_noise_ratios_db`. Retained so the client can plot margin, not just outcome. |
| `pair_sensitivity_margins_db` | `float64` | `(N, N)` | dB | `p_rx −` `receiver_sensitivity_floors_dbm`. The second, conservative gate of §0. |
| `pair_packet_error_probabilities_fractions` | `float64` | `(N, N)` | — | Calibrated logistic in the binding margin. |
| `is_link_eligible_flags` | `uint8` | `(N, N)` | — | Both alive, same channel, in range. Lets the loop skip most pairs in a dispersed swarm. |
| `link_quality_matrix_db` | `float32` | `(N, N)` | dB | The decimated client copy. |
| `receiver_thermal_noise_floors_dbm` | `float64` | `(N,)` | dBm | `−174 + 10·log₁₀(B) + 2.5`; constant per bandwidth, cached rather than recomputed per link. |
| `receiver_aggregate_noise_floors_dbm` | `float64` | `(N,)` | dBm | Linear-domain sum of thermal plus every emitter, converted back once. |
| `receiver_interference_contributions_dbm` | `float64` | `(N, J)` | dBm | Per receiver per emitter, retained so the client can attribute degradation to a specific bubble. |
| `interference_emitter_positions_meters` | `float64` | `(J, 3)` | m | Mobile emitters permitted, so this is state. |
| `interference_emitter_transmit_powers_dbm` | `float64` | `(J,)` | dBm | — |
| `interference_emitter_bandwidths_hz` | `float64` | `(J,)` | Hz | With the next field, this makes the wideband-versus-narrowband argument quantitative: only the fraction of spectral density inside the SX1280 filter width contributes. |
| `interference_emitter_spectral_densities_dbm_per_hz` | `float64` | `(J,)` | dBm·Hz⁻¹ | — |
| `is_interference_emitter_active_flags` | `uint8` | `(J,)` | — | Toggled at a frame boundary, never mid-slot. |
| `slot_owner_drone_identifiers` | `int32` | `(S,)` | — | — |
| `slot_start_offsets_ns` | `int64` | `(S,)` | ns | Global timebase. Each transmitter opens at its own *local estimate* of this, which is how clock error becomes window misalignment. |
| `slot_transmission_start_timestamps_ns` | `int64` | `(S,)` | ns | Actual. The difference from the nominal offset is the misalignment the study reports. |
| `slot_time_on_air_ns` | `int64` | `(S,)` | ns | Checked against the slot budget at assembly; see Finding 1. |
| `is_slot_contended_flags` | `uint8` | `(S,)` | — | Set when windows overlap beyond `GUARD_TIME_NS`. |
| `slot_capture_winner_identifiers` | `int32` | `(S,)` | — | `−1` when the capture threshold was not met and both transmissions were lost. |
| `spreading_factor_indices` | `uint8` | `(N,)` | — | Current link rung. |
| `channel_bandwidth_indices` | `uint8` | `(N,)` | — | 203.125 / 406.25 / 812.5 / 1625 kHz. |
| `is_transmitting_flags` | `uint8` | `(N,)` | — | True for the duration of the broadcast. **Drives the client's transmission glow**, so it must be a published field and not inferred from the slot table. |
| `can_transmit_packet_flags` | `uint8` | `(N,)` | — | Composite: slot owned, clock state permits transmit, not in rx-only protection. |
| `last_valid_packet_timestamps_ns` | `int64` | `(N,)` | ns | `LINK_FALLBACK_TIMEOUT_NS` is measured from here, never from a decrementing counter, so it replays exactly. |
| `transmitted_packet_counts` | `int64` | `(N,)` | counts | With the next three, closes `PacketConservationInvariant`. |
| `delivered_packet_counts` | `int64` | `(N,)` | counts | — |
| `dropped_packet_counts` | `int64` | `(N,)` | counts | — |
| `collided_packet_counts` | `int64` | `(N,)` | counts | Distinct from dropped: lost to collision and lost to margin are different findings. |
| `local_clock_offsets_ns` | `int64` | `(N,)` | ns | True offset. Integer, because its nanosecond value *is* the physics. |
| `local_clock_skews_ppm` | `float64` | `(N,)` | ppm | True skew. `float64`: 0.1 ppm matters, per Finding 2. |
| `local_clock_skew_random_walk_states_ppm` | `float64` | `(N,)` | ppm | Persistent driving term. |
| `local_clock_tick_quantisation_ns` | `int64` | `(N,)` | ns | SX1280 ranging timestamp granularity. Applied *after* offset and skew, in that order — part of the schema contract. |
| `transceiver_turnaround_delays_ns` | `int64` | `(N,)` | ns | SX1280 rx/tx turnaround. Consumes guard budget and biases ranging if unmodelled. |
| `clock_synchronization_state_codes` | `uint8` | `(N,)` | — | The §5.3 machine. Published. |
| `clock_last_synchronization_timestamps_ns` | `int64` | `(N,)` | ns | Holdover elapsed is derived from this. |
| `clock_estimated_offsets_ns` | `int64` | `(N,)` | ns | What the filter believes; the gap to truth is the residual. |
| `clock_estimated_skews_ppm` | `float64` | `(N,)` | ppm | The quantity Finding 2 depends on. |
| `clock_synchronization_retry_counts` | `int32` | `(N,)` | counts | — |

### 4.6 Seventeen-state error-state ekf, covariance and two-way ranging

State ordering is fixed once, published here as a schema rather than buried in a kernel comment, because every Jacobian depends on it.

| Index | Sub-state | Unit |
| --- | --- | --- |
| 0–2 | position error | m |
| 3–5 | velocity error | m·s⁻¹ |
| 6–8 | attitude error vector | rad |
| 9–11 | accelerometer bias error | m·s⁻² |
| 12–14 | gyroscope bias error | rad·s⁻¹ |
| 15 | clock offset error | ns |
| 16 | clock skew error | ppm |

Index 15 carries nanoseconds and index 16 parts per million inside one covariance, so the state vector is dimensionally heterogeneous and the condition number would otherwise span ~18 orders of magnitude. `state_scaling_factors`, a `(17,)` `float64` non-dimensionalising vector, is applied before every matrix operation and removed after; without it `detect_covariance_divergence` fires on arithmetic rather than on physics.

| Field | dtype | Shape | Unit | Rationale |
| --- | --- | --- | --- | --- |
| `estimated_positions_meters` | `float64` | `(N, 3)` | m | Nominal state. A separate buffer from truth, which is what makes `position_estimate_error_meters` computable and the client's drift vector honest. |
| `estimated_velocities_mps` | `float64` | `(N, 3)` | m·s⁻¹ | — |
| `estimated_orientation_quaternions` | `float64` | `(N, 4)` | — | The filter estimates only the 3-vector error about this. |
| `estimated_accelerometer_biases_mps2` | `float64` | `(N, 3)` | m·s⁻² | — |
| `estimated_gyroscope_biases_radps` | `float64` | `(N, 3)` | rad·s⁻¹ | — |
| `error_state_vectors` | `float64` | `(N, 17)` | mixed | Zeroed after injection into the nominal state. 136 B per drone, padded to 192 B so each drone's row owns its lines and the `prange` has no false sharing. |
| `error_state_covariance_matrices` | `float64` | `(N, 17, 17)` | mixed | 2312 B per drone, 72 KiB at N=32. Drone-major: the update is dense per drone and must not stride across drones. Rows padded 136→192 B so no row straddles a line. |
| `covariance_row_padding_bytes` | `uint8` | `(N, 17, 56)` | bytes | Named, and asserted by `test_component_buffer_layout`. |
| `process_noise_covariance_matrices` | `float64` | `(N, 17, 17)` | mixed | Per drone, so a mixed-imu-grade study needs no layout change. |
| `covariance_update_workspace` | `float64` | `(N, 17, 17)` | mixed | A second full-size buffer is the price of zero allocation, and it buys the symmetric Joseph-form update that keeps the matrix positive definite. |
| `innovation_vectors_workspace` | `float64` | `(N, 4)` | mixed | Widest single measurement is gnss position; ranging is scalar. |
| `kalman_gain_workspace` | `float64` | `(N, 17, 4)` | mixed | — |
| `ekf_position_std_meters` | `float64` | `(N, 3)` | m | Square root of the position diagonal. **The radius of the client's covariance sphere**, so it is a first-class published field. |
| `covariance_traces` | `float64` | `(N,)` | mixed | Cached divergence input. |
| `normalised_innovation_squared_values` | `float64` | `(N,)` | — | Chi-square gate, and the overconfidence detector. |
| `measurement_gating_rejection_counts` | `int64` | `(N,)` | counts | A filter that rejects everything looks converged; this is how that is caught. |
| `is_covariance_positive_definite_flags` | `uint8` | `(N,)` | — | Checked once per frame, not per update: a cholesky at 400 Hz is not affordable and 12.5 ms is soon enough. |
| `position_estimate_error_meters` | `float64` | `(N,)` | m | Against truth. A metric, computed engine-side because only the engine has both. |
| `position_estimate_normalised_errors_fractions` | `float64` | `(N,)` | — | Error over predicted standard deviation. Detects the overconfidence raw error hides. |
| `two_way_ranging_measured_ranges_meters` | `float64` | `(N, M)` | m | Truncated to the `M` nearest; one exchange per slot. |
| `two_way_ranging_neighbour_identifiers` | `int32` | `(N, M)` | — | The indirection that makes truncation meaningful. |
| `two_way_ranging_exchange_timestamps_ns` | `int64` | `(N, M, 4)` | ns | All four SX1280 hardware timestamps, each quantised. Storing four rather than a round-trip scalar is what lets the test suite reconstruct the Finding 2 slope analytically. |
| `two_way_ranging_round_trip_durations_ns` | `int64` | `(N, M)` | ns | — |
| `two_way_ranging_residual_skew_errors_meters` | `float64` | `(N, M)` | m | The engine's own Finding 2 number, retained so the validation test asserts on it. |
| `two_way_ranging_staleness_ns` | `int64` | `(N, M)` | ns | Age of the neighbour position used in the residual. Drives covariance inflation and the avoidance radius. |
| `is_ranging_beam_active_flags` | `uint8` | `(N, M)` | — | **Drives the client's twr beam layer**; published. |
| `covariance_intersection_weights_fractions` | `float64` | `(N, M)` | — | The ω minimising the fused trace. A weight pinned at 0 or 1 means fusion has stopped being conservative — worth reporting. |
| `neighbour_reported_positions_meters` | `float64` | `(N, M, 3)` | m | What arrived in a 16-byte packet, not what is true. |
| `neighbour_reported_position_variances_m2` | `float64` | `(N, M, 3)` | m² | Diagonal only. The MVES broadcasts a 16-byte packet; a full 3×3 does not fit, and pretending otherwise would be the kind of quiet dishonesty this document exists to avoid. |
| `neighbour_state_staleness_ns` | `int64` | `(N, N)` | ns | Per originator. The §4.0 broadcast-rate consequence lives here. |
| `is_neighbour_reachable_flags` | `uint8` | `(N, N)` | — | The adjacency the partition detector reduces over. |

**Packet budget check.** The 16-byte state packet carries: `drone_id` (1 B), waypoint id (1 B), ekf position as three `int16` decimetre offsets from the scenario origin (6 B), position standard deviation as one `uint8` decimetre scalar (1 B), `battery_terminal_volts` as `uint8` in 20 mV steps (1 B), sequence number (1 B), flags including `is_gps_denied` and the link rung (1 B), crc (2 B) — 14 B used, 2 B reserved. `should_FitStatePacketInSixteenBytes_When_SerialisedAtMaximumSwarmSize` pins it, because a packet that grows by one byte silently changes every airtime number in Finding 1.

### 4.7 Deterministic local waypoint assignment

No CBBA, no auction, no consensus. Every node runs the same pure function over its own neighbour table, and determinism comes from a total ordering rather than from agreement — which is exactly why it cannot deadlock and why it degrades predictably.

| Field | dtype | Shape | Unit | Rationale |
| --- | --- | --- | --- | --- |
| `waypoint_positions_meters` | `float64` | `(W, 3)` | m | — |
| `waypoint_priority_values_fractions` | `float64` | `(W,)` | — | Normalised, so achieved value is a pure ratio. |
| `is_waypoint_serviced_flags` | `uint8` | `(W,)` | — | — |
| `waypoint_service_timestamps_ns` | `int64` | `(W,)` | ns | — |
| `assigned_waypoint_identifiers` | `int32` | `(N,)` | — | The id broadcast in the state packet. `−1` for unassigned. |
| `assignment_cost_values` | `float64` | `(N, W)` | mixed | Distance over priority, plus an energy term from the speed–power curve. |
| `assignment_tiebreak_keys` | `int64` | `(N, W)` | counts | `(cost quantised to 1e-6, waypoint_id, drone_id)` packed into one integer. Deterministic ties are the whole mechanism: two nodes with identical information reach the identical answer with no messages exchanged. |
| `assignment_change_counts` | `int64` | `(N,)` | counts | Churn. Rises as staleness rises, which is the measurable cost of degraded links. |
| `assignment_conflict_counts` | `int64` | `()` | counts | Distinct waypoints claimed by more than one node. Under full connectivity this is provably zero; it becomes non-zero only through staleness, which makes it a clean measurement of information loss. |
| `is_waypoint_visually_verified_flags` | `uint8` | `(N, W)` | — | Set by the RK3566 detector; the terminal rung's authority. |
| `combined_avoidance_radii_meters` | `float64` | `(N, M)` | m | `own + neighbour + safety_factor × relative_position_standard_deviation`. Grows as neighbour information goes stale, so the swarm spreads under blackout without being told to. |
| `relative_position_standard_deviations_meters` | `float64` | `(N, M)` | m | From the fused covariance, inflated by staleness. |

### 4.8 `ParameterTableSet` — datasheet tables, read-only for the run

| Table | dtype | Shape | Source |
| --- | --- | --- | --- |
| `receiver_sensitivity_floors_dbm` | `float64` | `(spreading_factor_counts, bandwidth_counts)` | SX1280 Rev 3.2 sensitivity table; −132 dBm at SF12/203.125 kHz is one cell of it. |
| `required_signal_to_noise_ratios_db` | `float64` | `(spreading_factor_counts,)` | Derived as sensitivity minus thermal floor; see §0 for why both gates exist. |
| `symbol_time_tables_ns` | `int64` | `(spreading_factor_counts, bandwidth_counts)` | `2^SF / B`, integer ns. |
| `time_on_air_tables_ns` | `int64` | `(spreading_factor_counts, bandwidth_counts, payload_size_counts)` | Precomputed from the datasheet symbol equations so no kernel does a `ceil` in a hot loop. |
| `low_data_rate_optimisation_flags` | `uint8` | `(spreading_factor_counts, bandwidth_counts)` | Where the datasheet mandates it; it changes the payload-symbol divisor and therefore Finding 1. |
| `transceiver_turnaround_delay_bounds_ns` | `int64` | `(2,)` | SX1280 rx/tx turnaround. |
| `ranging_engine_calibration_offsets_ns` | `int64` | `(spreading_factor_counts, bandwidth_counts)` | SX1280 ranging calibration per configuration; omitting it is a fixed range bias. |
| `transmit_powers_dbm` | `float64` | `(1,)` | nRF21540 PA, +20 dBm. |
| `receiver_noise_figures_db` | `float64` | `(1,)` | nRF21540 LNA, 2.7 dB. |
| `antenna_gain_pattern_tables_db` | `float32` | `(elevation_bin_counts, azimuth_bin_counts)` | `float32`: read `O(N²)` times per slot, so halving the footprint keeps it in L2. The dipole null is a real zero in this table. |
| `imu_error_parameter_table` | `float64` | `(10,)` | ICM-42688-P: arw, vrw, bias instability, scale-factor drift, noise density, bandwidth, saturation, quantisation. |
| `optical_flow_parameter_table` | `float64` | `(6,)` | Flow noise, quality threshold, field of view, maximum rate. |
| `visual_detector_parameter_table` | `float64` | `(6,)` | RK3566 / YOLOv8: inference latency bounds, pixels-on-target threshold, logistic coefficients, class confusion rate. |
| `battery_open_circuit_voltage_curves_volts` | `float64` | `(soc_breakpoint_counts,)` | Uniform breakpoints, so lookup is index arithmetic rather than a search. |
| `battery_series_resistance_maps_ohms` | `float64` | `(soc_breakpoint_counts, temperature_breakpoint_counts)` | — |
| `speed_power_curve_watts` | `float64` | `(speed_breakpoint_counts,)` | Couples assignment to energy. |
| `tdma_frame_layout_table` | `int64` | `(S, 4)` | Owner, start offset ns, duration ns, guard ns. |
| `long_range_frame_layout_table` | `int64` | `(S, 4)` | The Finding 1 resolution: 1000 ms slots for the SF12 rung. |
| `crystal_oscillator_parameter_table` | `float64` | `(5,)` | Initial offset bound, skew bound, random-walk intensity, temperature coefficient, quantisation. |
| `gnss_outage_zone_table` | `float64` | `(Z, 8)` | 3D zone centre, half-extents, mode code (denial or drift), drift rate. |
| `cadence_lane_table_ns` | `int64` | `(cadence_lane_counts, 3)` | Period in base ticks, phase offset, ordinal priority. The priority column guarantees the §0 lane order rather than registration order. |
| `state_scaling_factors` | `float64` | `(17,)` | The §4.6 non-dimensionalising vector. |
| `random_stream_identifiers` | `uint32` | `(random_stream_counts,)` | Keys the counter-based generator with `(global_seed, stream_identifier, frame_index, entity_id)`, so draws are invariant to iteration order and `prange` cannot change a result. |

### 4.9 Hardware profiles and parameter provenance (v3.0 §7)

Component parameters are loaded from `configs/hardware/<kind>/<part>.yaml` by `application.hardware_profile_loader` into frozen `domain.hardware_profiles.HardwareProfile` objects. Every parameter carries `value` (SI, unit in the key), `source_kind` (`datasheet`, `secondary_source`, `specification`, `derived`, `design_choice`, `unverified`) and `source_reference`. Source documents and extraction notes live in `docs/datasheets/raw|extracted/`.

`application.hardware_profile_checks.validate_hardware_profile` runs at assembly and raises `ERR_PARAMETER_SOURCE_UNVERIFIED` when a required parameter is missing, unverified, unreferenced, non-finite, or not one the profile kind defines. Every `profile_role: default` profile passes with no override; `comparison` profiles (the Tattu 6S LiPo, whose internal resistance is unpublished) need an operator-supplied value.

| Kind | Default profiles | Notable caveat |
| --- | --- | --- |
| Crystal oscillator | Epson TG2016SMN (±0.5 ppm), Abracon ASTX-H11 (±2.5 ppm) | ASTX-H11 is rated −30 to +75 °C only |
| Battery pack (6S1P) | Samsung INR21700-50S, Molicel P42A | Resistances are 1 kHz AC figures, so modelled sag is optimistic |
| Compute module | Raspberry Pi Zero 2 W, Radxa Zero 3W, Jetson Orin Nano | Latency, mass and power are v3.0 §7.1 benchmarks; Orin cadence is 62.5 Hz to stay on the 0.5 ms lattice |
| IMU | TDK ICM-42688-P | Gyro noise 0.0028 dps/√Hz = 4.887 × 10⁻⁵ rad/s/√Hz; bias instability is not published by TDK |
| Barometer | Bosch BMP388 | Relative accuracy ±8 Pa ≈ ±0.66 m, not ±8 cm |
| Magnetometer | iSentek IST8310 | No published noise density; quantisation noise is the floor |
| Optical flow | PixArt PMW3901MB | 42° FOV and 7.4 rad/s from distributor listings |
| Radio power | SX1280 + nRF21540 | Noise figure 2.7 dB (Nordic PS v1.2, not the 2.5 dB distributor figure); thermal model uses dissipated power `V·I − P_rf` |

### 4.10 Wind, tilt-to-thrust, battery and board thermal (Slice 3A.1)

| Kernel | Model | Closed-form check |
| --- | --- | --- |
| `wind_field.sample_curl_wind_velocities` | Mean flow plus `ψ = (A/k) sin kx sin ky`; divergence-free, vertical component zero | Numerical divergence ≈ 0, curl `2Ak sin kx sin ky` |
| `point_mass_integration.step_point_mass_integrator` | `v' = clamp((v_c − v)/τ, a_max) + c (w − v)`; drag is not rotor thrust, so it is outside the clamp | `v_ss = (v_c/τ + c w)/(1/τ + c)`, time constant `1/(1/τ + c)` |
| `thrust_attitude_coupling.resolve_thrust_attitude` | `f = a_control − g`, `z_body = −f/|f|`, `q = q_tilt ⊗ q_heading`; heading by exp-map from yaw rate | Hover gives the heading bit for bit; tilt `atan(a/g)` |
| `rf_link_budget.compute_dipole_pattern_db` | `sin θ = |d × z_body| / |d|` at each end | Level drone reproduces the world-vertical pattern bit for bit |
| `battery_model.integrate_battery_discharge` | `P = P_hover (|f|/g)^1.5 + compute + radio`; `I = (V_ocv − √(V_ocv² − 4RP)) / 2R`; DCIR = 1.8 × 1 kHz ACIR; OCV(SoC) 3.00–4.20 V/cell piecewise linear; depleted after 1.5 s below 3.00 V/cell | `P = (V − IR) I`; charge removed = ∫I dt; `P_hover ∝ m^1.5` |
| `board_thermal_model.advance_board_temperatures` | `C dT/dt = P_diss − (T − T_amb)/R`, exact exponential step; throttle at 85 °C, recover at 80 °C | Matches the RC solution to 1e-9 K |

The radio lane now runs the whole chain inside `execute_simulation_frame`: true clocks → sync machine → link ladder → link budget → noise floor → margins → arbitration → delivery → beacon bookkeeping. Transmission is gated on `can_transmit_packet_flags`, so a node whose projected clock error reaches 250 µs transmits nothing. Clocks are aligned on the ground before launch (`synchronize_clocks_before_launch`), because a swarm cannot bootstrap its timebase over the air. In the long-range layout a slot spans 80 frames and only its first frame opens a transmission.

---

## 5. Event Hierarchy, Semantic Error Codes, Clock Sync & Resilience State Machines

### 5.1 Event catalog, `domain.entity.event`

Topics are three levels, lower snake case, past tense, from a closed domain set: `physics`, `energy`, `rf`, `mac`, `clock`, `sensor`, `navigation`, `coordination`, `telemetry`, `assembly`. Every payload carries `simulation_time_ns` and `frame_index` implicitly.

| Topic | Payload (unit) | Firing condition |
| --- | --- | --- |
| `physics.drone.collided` | `drone_id`, `other_drone_id`, `contact_timestamp_ns` (ns), `relative_impact_speed_mps` | Pair separation crosses the combined radius; nanosecond refined by bisection |
| `physics.drone.terrain_impacted` | `drone_id`, `vertical_impact_speed_mps` | `height_above_ground_meters` crosses zero |
| `energy.drone.battery_depleted` | `drone_id`, `battery_terminal_volts` (V), `battery_delivered_energy_joules` (J) | Loaded voltage below cut-off past the debounce |
| `energy.drone.failsafe_level_raised` | `drone_id`, `previous_level_code`, `new_level_code`, `battery_terminal_volts` (V) | `energy_failsafe_level_codes` increases |
| `energy.drone.power_limit_exceeded` | `drone_id`, `electrical_power_demand_watts` (W), `battery_discriminant_values_volts_squared` (V²) | Power-quadratic discriminant negative |
| `rf.packet.transmission_started` | `transmitter_drone_id`, `slot_index`, `payload_size_bytes`, `time_on_air_ns` (ns) | Local clock reaches the slot boundary and `can_transmit_packet_flags` is set |
| `rf.packet.transmission_completed` | `transmitter_drone_id`, `slot_index`, `completion_timestamp_ns` (ns) | Scheduled at start plus time on air |
| `rf.packet.delivered` | `transmitter_drone_id`, `receiver_drone_id`, `signal_to_noise_margin_db` (dB), `sensitivity_margin_db` (dB) | Both §0 gates pass and the logistic draw succeeds |
| `rf.packet.dropped` | `transmitter_drone_id`, `receiver_drone_id`, `binding_margin_db` (dB), `aggregate_noise_floor_dbm` (dBm), `drop_cause_code` | Either gate fails, or the draw fails |
| `rf.link.spreading_factor_changed` | `drone_id`, `previous_spreading_factor_index`, `new_spreading_factor_index`, `new_bandwidth_hz` (Hz), `frame_layout_code` | The §5.4 link ladder moves a rung |
| `rf.interference.emitter_activated` | `emitter_id`, `position_meters` (m), `tx_power_dbm` (dBm), `bandwidth_hz` (Hz) | Command applied at a frame boundary, or the scenario schedule reaches its nanosecond |
| `rf.ranging.exchange_completed` | `initiator_drone_id`, `responder_drone_id`, `measured_range_meters` (m), `round_trip_duration_ns` (ns), `residual_skew_error_meters` (m) | Fourth hardware timestamp captured |
| `rf.ranging.exchange_timed_out` | `initiator_drone_id`, `responder_drone_id`, `timeout_ns` (ns), `retry_count` | No response within `timeout_ns` |
| `mac.tdma.slot_boundary_reached` | `slot_index`, `slot_owner_drone_id`, `nominal_boundary_timestamp_ns` (ns), `local_estimate_timestamp_ns` (ns), `misalignment_ns` (ns) | Every slot boundary |
| `mac.tdma.slot_collided` | `slot_index`, `contending_drone_identifiers`, `overlap_duration_ns` (ns), `guard_time_ns` (ns), `signal_to_interference_ratio_db` (dB) | Windows overlap beyond the guard |
| `clock.node.synchronized` | `drone_id`, `estimated_offset_ns` (ns), `estimated_skew_ppm` (ppm), `residual_offset_ns` (ns) | The §5.3 machine reaches `SYNCHRONIZED` |
| `clock.node.holdover_entered` | `drone_id`, `last_synchronization_timestamp_ns` (ns), `estimated_skew_ppm` (ppm) | Sync timeout elapses with no beacon |
| `clock.node.transmit_inhibited` | `drone_id`, `holdover_elapsed_ns` (ns), `projected_offset_error_ns` (ns) | `can_transmit_packet_flags` cleared by the clock machine |
| `sensor.measurement.delivered` | `drone_id`, `channel_code`, `sample_timestamp_ns` (ns), `delivery_timestamp_ns` (ns) | Scheduled at sample plus latency |
| `sensor.gnss.outage_entered` | `drone_id`, `zone_index`, `zone_mode_code` | 3D zone containment becomes true |
| `sensor.optical_flow.lock_lost` | `drone_id`, `optical_flow_quality_fractions` (—), `height_above_ground_meters` (m) | Quality below threshold |
| `sensor.visual.waypoint_verified` | `drone_id`, `waypoint_id`, `confidence_fraction` (—), `inference_latency_ns` (ns) | RK3566 detector confidence above threshold |
| `navigation.estimator.covariance_diverged` | `drone_id`, `covariance_trace`, `normalised_innovation_squared_value` (—) | Trace threshold or nis test fails |
| `navigation.cooperative.range_fused` | `drone_id`, `neighbour_drone_id`, `covariance_intersection_weight_fraction` (—), `ekf_position_std_meters` (m) | Covariance intersection completes |
| `navigation.mode.degraded` / `.recovered` | `drone_id`, `previous_mode_code`, `new_mode_code`, `trigger_code`, `dwell_duration_ns` (ns) | A §5.4 ladder condition holds for its dwell |
| `coordination.waypoint.assigned` / `.released` | `drone_id`, `waypoint_id`, `assignment_cost_value`, `cause_code` | `resolve_local_waypoint_assignment` changes an assignment |
| `coordination.assignment.conflict_detected` | `waypoint_id`, `conflicting_drone_identifiers`, `staleness_ns` (ns) | Two nodes claim one waypoint. Payload carries staleness because staleness is the only possible cause. |
| `coordination.mode.degraded` / `.recovered` | `drone_id`, `previous_mode_code`, `new_mode_code`, `trigger_code` | A §5.5 rung condition holds for its dwell |
| `telemetry.snapshot.frame_published` | `frame_index`, `payload_size_bytes`, `client_count_counts` | A WebSocket broadcast completes |
| `telemetry.snapshot.frame_skipped` | `frame_index`, `skipped_frame_count_counts` | Publication was due but a client's send buffer was full; snapshots are lossy by design |
| `telemetry.command.applied` / `.rejected` | `command_type_code`, `command_sequence_number`, `semantic_error_code` | Command consumed at a frame boundary |
| `assembly.scenario.validated` / `.rejected` | `scenario_identifier`, `semantic_error_codes` | `SimulationAssembler` completes |

### 5.2 `SemanticErrorCode` registry

Three severities, and nothing else. **ABORT** raises `SimulationError` above the seam; a kernel never raises. **DEGRADE** writes the code to a per-drone fault register, applies a named deterministic recovery, and continues. **COUNT** increments and appears in the validation report; a run with zero COUNT codes under interference is suspicious, not clean.

| Code | Severity | Condition | Deterministic recovery |
| --- | --- | --- | --- |
| `ERR_PACKET_EXCEEDS_SLOT_AIRTIME` | ABORT (assembly) | Datasheet time on air exceeds slot duration minus guard | Abort, naming the spreading factor, bandwidth, payload, computed airtime and budget. **The Finding 1 guard.** |
| `ERR_CADENCE_NOT_MULTIPLE_OF_BASE_TICK` | ABORT (assembly) | Any lane period is not an integer multiple of `BASE_TICK_PERIOD_NS` | Abort before any buffer is allocated |
| `ERR_GUARD_TIME_BELOW_CLOCK_BOUND` | ABORT (assembly) | `GUARD_TIME_NS` below the worst-case offset error from the oscillator bound over the sync timeout | Abort. Stops a scenario producing collisions that are an artefact of an impossible guard band |
| `ERR_STATE_PACKET_EXCEEDS_SIXTEEN_BYTES` | ABORT (assembly) | Serialised state packet over budget | Abort. One extra byte invalidates every Finding 1 number |
| `ERR_PARAMETER_OUT_OF_DATASHEET_RANGE` | ABORT (assembly) | A parameter falls outside its datasheet-admissible interval | Abort with the parameter path and the interval |
| `ERR_PARAMETER_SOURCE_UNVERIFIED` | ABORT (assembly) | A hardware-profile parameter is missing, unverified, unreferenced or non-finite | Abort naming the profile, part number, parameter and reason. A number nobody can trace is not a result |
| `ERR_SEED_SPECIFICATION_INCOMPLETE` | ABORT (assembly) | A random stream is uncovered by the seed specification | Abort. An uncovered stream is an unreproducible run |
| `ERR_TDMA_SLOT_COLLISION` | COUNT | Windows overlap beyond the guard | Capture rule: deliver the stronger signal if the signal-to-interference ratio clears the capture threshold, else lose both. Never aborts — this is a finding, not a defect |
| `ERR_EKF_COVARIANCE_DIVERGED` | DEGRADE | Trace threshold or nis test fails past its dwell | Reinitialise covariance to the tuning diagonal, zero the error state, drop `fallback_navigation_mode` to dead reckoning. The **nominal state is not reset**: an inflated estimate beats no estimate |
| `ERR_EKF_COVARIANCE_NOT_POSITIVE_DEFINITE` | DEGRADE | Frame-boundary cholesky fails | Symmetrise, add the minimum diagonal loading that restores definiteness, **record the loading**, then take the divergence path. Silent symmetrisation is forbidden |
| `ERR_BATTERY_POWER_LIMIT_EXCEEDED` | DEGRADE | Power-quadratic discriminant negative | Saturate current, scale thrust by the power ratio, raise the failsafe level. The drone loses climb authority, which is physically correct |
| `ERR_COMPUTE_THERMAL_THROTTLED` | DEGRADE | Board temperature reaches 85 °C | Drop the compute module to its minimum power until the board cools to 80 °C. A board that cannot sustain nominal power limit-cycles inside the band, which is a finding |
| `ERR_RANGING_EXCHANGE_TIMED_OUT` | COUNT | No response within `timeout_ns` | Discard the partial exchange, increment `retry_count`, let staleness grow so the avoidance radius inflates. Expected under interference |
| `ERR_CLOCK_HOLDOVER_LIMIT_EXCEEDED` | DEGRADE | Projected offset error reaches half the guard | Clear `can_transmit_packet_flags`, enter `RX_ONLY_PROTECTED`. Transmit inhibition *is* the recovery |
| `ERR_CLOCK_SKEW_ESTIMATE_UNOBSERVABLE` | COUNT | Ranging baseline too short to separate skew from offset | Hold the previous skew estimate and widen its covariance. A frozen estimate beats an unobservable one — and per Finding 2 this directly bounds ranging accuracy |
| `ERR_MEASUREMENT_QUEUE_OVERFLOW` | DEGRADE | No free delivery slot | Drop the **newest**, never the oldest, so scheduled deliveries keep their nanoseconds and replay stays exact |
| `ERR_EVENT_QUEUE_OVERFLOW` | ABORT | Event queue over capacity | Abort at the frame boundary. Dropping a scheduled event breaks determinism, so there is no recovery |
| `ERR_ASSIGNMENT_CONFLICT_PERSISTED` | COUNT | Two nodes hold one waypoint past the conflict window | **Nothing is corrected.** The duplicate stands and the counter increments; correcting it would erase the measurement |
| `ERR_ENERGY_CONSERVATION_VIOLATED` | ABORT | Invariant residual over tolerance | Abort. A conservation failure invalidates every number the run would produce |
| `ERR_PACKET_CONSERVATION_VIOLATED` | ABORT | Transmitted ≠ delivered + dropped + collided | Abort. Delivered-packet fraction is the independent variable of every sweep |
| `ERR_DETERMINISTIC_REPLAY_MISMATCH` | ABORT | Replay diverges from the journal | Abort at the first differing frame, naming the buffer and index |
| `ERR_WEBSOCKET_CLIENT_BACKPRESSURE` | COUNT | A client's send buffer is full at publish time | Drop that client's frame, increment the skip counter, set `has_error` in its view state. **The simulation never blocks on a browser** |
| `ERR_COMMAND_TARGET_STALE_HANDLE` | COUNT | Command names a slot whose generation no longer matches | Reject and emit `telemetry.command.rejected` |

### 5.3 `LocalClockModel` synchronization state machine

Evaluated once per frame boundary, never mid-slot, so no snapshot shows a half-applied transition. Projected offset error during holdover is `clock_holdover_elapsed_ns × clock_estimated_skews_ppm × 1e-6`, compared against fractions of `GUARD_TIME_NS`: **0.50 to degrade, 0.25 to recover.** That asymmetry is the hysteresis — a node that just recovered must show twice the margin of one that lost it.

With a ±2 ppm tcxo, drift over the 2.0 s fallback timeout is 4 µs and the 250 µs half-guard (the state machine degrades at 0.50 of the guard) is reached after **125 s** of holdover; at ±10 ppm, 20 µs and **25 s**. Both are far longer than `LINK_FALLBACK_TIMEOUT_NS`, so in the MVES the binding constraint on the 2.0 s timeout is link margin, not clock drift. The guard band must additionally absorb `transceiver_turnaround_delays_ns`, which is why 250 µs per edge rather than a tighter figure.

| State | Transmit? | Entry | Exit |
| --- | --- | --- | --- |
| `UNSYNCHRONIZED` | No | Run start | → `ACQUIRING` on the first delivered beacon |
| `ACQUIRING` | No | First beacon | → `SYNCHRONIZED` when `minimum_beacon_count_counts` beacons span `minimum_beacon_baseline_ns` **and** the offset residual is inside 0.25 × guard; → `UNSYNCHRONIZED` on timeout past the retry cap. Counts `ERR_CLOCK_SKEW_ESTIMATE_UNOBSERVABLE` while the baseline is too short |
| `SYNCHRONIZED` | **Yes** | From `ACQUIRING`, or recovery | → `HOLDOVER` when the sync timeout elapses |
| `HOLDOVER` | **Yes** | Sync timeout elapsed | → `SYNCHRONIZED` on a beacon inside 0.25 × guard; → `RX_ONLY_PROTECTED` when projected error reaches 0.50 × guard, raising `ERR_CLOCK_HOLDOVER_LIMIT_EXCEEDED` |
| `RX_ONLY_PROTECTED` | **No** | Holdover limit exceeded | → `ACQUIRING` on any beacon — **never straight to `SYNCHRONIZED`**, because re-entry must rebuild a baseline or one lucky beacon readmits a node whose skew estimate is stale; → `FREE_RUNNING` on further timeout |
| `FREE_RUNNING` | No | Protection timed out | → `ACQUIRING` on any beacon, retry count reset. Skew estimation abandoned; ranging is reported with explicitly inflated covariance so the cooperative filter discounts rather than trusts it |

Three guaranteed properties, each with a test: no node transmits while projected offset error exceeds half the guard, because permission is a property of the state and not a separate check; `RX_ONLY_PROTECTED` exits only through `ACQUIRING`, which removes the oscillation that would otherwise appear exactly at the interference threshold under study; and holdover drift is *projected* from `clock_estimated_skews_ppm`, not measured against truth, so a node that has mis-estimated its own skew will breach the guard unknowingly, cause collisions, and be caught by slot arbitration — the honest behaviour, and the reason `ERR_TDMA_SLOT_COLLISION` counts rather than aborts.

### 5.4 Degradation ladders

**Link ladder** (`spreading_factor_indices`, `channel_bandwidth_indices`, frame layout) — the Finding 1 resolution. Entry is on `LINK_FALLBACK_TIMEOUT_NS` since `last_valid_packet_timestamps_ns`; exit requires sustained delivery, with the dwell asymmetric by 1.5×.

| Rung | Configuration | Time on air | Sensitivity | Frame layout | Per-node update rate at N=32 |
| --- | --- | --- | --- | --- | --- |
| 0 | SF7 @ 1625 kHz | 3.958 ms | −103 dBm | 12.5 ms slots | 2.5 Hz |
| 1 | SF8 @ 1625 kHz | 7.129 ms | −106 dBm | 12.5 ms slots | 2.5 Hz |
| 2 | SF12 @ 203.125 kHz | 811.638 ms | **−132 dBm** | `long_range_frame_layout`, 1000 ms slots | **0.031 Hz** |

Rung 2 buys 29 dB of sensitivity for an 80× loss in update rate, and the layout switch is declared at assembly, not improvised at run time. SF9 and above at 12.5 ms are unreachable by construction, and a scenario that asks for them is rejected.

**`fallback_navigation_mode`** — five rungs. Degradation may skip downward; recovery is one rung at a time with the condition continuously clear for the dwell, measured from `navigation_mode_entry_timestamps_ns` so it replays exactly.

| Rung | Mode | Measurements | Entry (dwell) | Exit (dwell) |
| --- | --- | --- | --- | --- |
| 0 | `GNSS_AIDED_INERTIAL` | imu, gnss, optical flow | Default | — |
| 1 | `GNSS_DEGRADED_INERTIAL` | As rung 0, gnss down-weighted | Gating rejection rate > 0.30 for 500 ms | Rejection < 0.10 for 2 s |
| 2 | `VISION_AIDED_INERTIAL` | imu, optical flow. **gnss excluded entirely** | `is_gps_denied_flags` set, or rejection > 0.80, for 200 ms. Fast by design: a drifted or denied fix is worse than no fix | Not denied **and** three consecutive gnss updates pass gating, for 3 s. Slow and evidence-based, because re-admitting a drifted fix is the worst outcome available |
| 3 | `COOPERATIVE_RANGING_INERTIAL` | imu, twr through covariance intersection. Optical flow excluded | No optical-flow lock for 400 ms **while** ≥3 neighbours have exchanges fresher than `ranging_freshness_timeout_ns` | Lock valid and quality above 1.3× threshold for 2 s |
| 4 | `INERTIAL_DEAD_RECKONING` | imu only | Fewer than 3 fresh ranging neighbours **and** no optical-flow lock for 400 ms; also entered directly on `ERR_EKF_COVARIANCE_DIVERGED` | Any position-fixing measurement passes gating three times, for 1.5 s |

The coupling that matters: rung 3 exists only while ranging neighbours exist, so interference that removes the links also removes rung 3 and pushes a node from rung 2 straight to rung 4. This is where the rf study and the navigation study meet, and `should_SkipCooperativeRangingRung_When_InterferenceRemovesAllLinks` asserts it.

**`fallback_coordination_mode`** — four rungs, ending in RK3566 visual verification.

| Rung | Mode | Behaviour | Entry (dwell) | Exit (dwell) |
| --- | --- | --- | --- | --- |
| 0 | `NEIGHBOUR_INFORMED_ASSIGNMENT` | Deterministic assignment over a fresh neighbour table | `delivered_packet_fractions` ≥ 0.85 and staleness under one frame period | — |
| 1 | `STALE_INFORMED_ASSIGNMENT` | Same function, stale table; conflicts now possible and counted | `delivered_packet_fractions` < 0.65, or staleness over two frame periods, for 1 s | Fraction ≥ 0.85 **and** staleness under one frame period, for 3 s |
| 2 | `LAST_ASSIGNMENT_HELD` | Execute the current assignment unchanged. No new claims, no releases | Staleness beyond `assignment_staleness_timeout_ns` (5 s) | Any neighbour packet delivered **and** fraction ≥ 0.45, for 2 s |
| 3 | `AUTONOMOUS_CONTINGENCY_HOLD` | Advance on `is_waypoint_visually_verified_flags` from the RK3566 detector alone, at 16 Hz with 50–66.7 ms latency. Every advance sets a stale-evidence flag in its event | Rung 2 assignment serviced or unreachable while still isolated, **and** a waypoint verified above the confidence threshold | **No automatic exit.** Returning to rung 2 requires restored neighbour information **and** an explicit operator command |

`AUTONOMOUS_CONTINGENCY_HOLD`'s asymmetry is intentional, and it is the one place the architecture declines to decide on the operator's behalf. It is also the only rung whose authority is a 0.8 TOPS NPU running a vision model whose confusion matrix is a *modelled* parameter, not a measured one — so the validation report flags every advance made from this rung explicitly.

---

## 6. FastAPI WebSocket Telemetry & React / Three.js Client

### 6.0 Process split and the one rule that keeps it honest

Three processes: `SimulationWorkerProcess` (the Numba core, no networking), `TelemetryServerProcess` (FastAPI, no numerics), and the browser. The worker and the server share one `multiprocessing.shared_memory` snapshot slot plus a bounded command queue; the server and the browser share a WebSocket.

**The simulation never blocks on a browser.** If a client's send buffer is full at publish time, that client's frame is dropped, `ERR_WEBSOCKET_CLIENT_BACKPRESSURE` is counted, and the worker proceeds. Snapshots are lossy by design — a dropped frame costs one rendered image. Commands and the telemetry parquet export are the lossless paths.

### 6.1 `SnapshotFrameSchema` — binary WebSocket frame

Snapshots are sent as a single little-endian `ArrayBuffer`, not JSON. The reason is concrete: at N=32 the JSON encoding of this payload is roughly 90 KiB and costs a parse on the main thread at 25 Hz, while the binary form is 4.3 KiB and lands directly in a `Float32Array` that Three.js uploads as an `InstancedBufferAttribute` with no transformation at all. One `JSON` handshake message establishes capacities and the schema version; every frame thereafter is binary.

**Header, 64 bytes.**

| Offset | Field | Type | Unit |
| --- | --- | --- | --- |
| 0 | `magic_uint32` | `uint32` | — (`0x53_57_52_4D`) |
| 4 | `schema_version_counts` | `uint16` | counts |
| 6 | `active_drone_count_counts` | `uint16` | counts |
| 8 | `simulation_time_ns` | `int64` | ns (read as `BigInt64`) |
| 16 | `frame_index` | `uint32` | counts |
| 20 | `tdma_slot_index` | `uint16` | counts |
| 22 | `active_emitter_count_counts` | `uint8` | counts |
| 23 | `active_outage_zone_count_counts` | `uint8` | counts |
| 24 | `active_ranging_beam_count_counts` | `uint16` | counts |
| 26 | `assignment_conflict_counts` | `uint16` | counts |
| 28 | `real_time_factor_fractions` | `float32` | — |
| 32 | `delivered_packet_fraction_swarm_mean` | `float32` | — |
| 36 | `slot_phase_fractions` | `float32` | — (position within the current slot; drives glow envelope) |
| 40 | `dropped_snapshot_frame_count_counts` | `uint32` | counts |
| 44 | `guard_time_ns` | `uint32` | ns |
| 48 | `worst_slot_misalignment_ns` | `int32` | ns |
| 52 | `header_padding_bytes` | `uint8[12]` | bytes |

**Payload arrays**, offsets at `N = 32`, `J = 8`, `Z = 8`, `beam_capacity_counts = 32`:

| Offset | Field | Type | Shape | Bytes | Unit |
| --- | --- | --- | --- | --- | --- |
| 64 | `drone_positions_meters` | `float32` | `(N,3)` | 384 | m |
| 448 | `drone_velocities_mps` | `float32` | `(N,3)` | 384 | m·s⁻¹ |
| 832 | `estimated_positions_meters` | `float32` | `(N,3)` | 384 | m |
| 1216 | `ekf_position_std_meters` | `float32` | `(N,3)` | 384 | m |
| 1600 | `drone_orientation_quaternions` | `float32` | `(N,4)` | 512 | — |
| 2112 | `battery_terminal_volts` | `float32` | `(N,)` | 128 | V |
| 2240 | `battery_state_of_charge_fractions` | `float32` | `(N,)` | 128 | — |
| 2368 | `assigned_waypoint_identifiers` | `int16` | `(N,)` | 64 | — |
| 2432 | `is_alive_flags` | `uint8` | `(N,)` | 32 | — |
| 2464 | `is_transmitting_flags` | `uint8` | `(N,)` | 32 | — |
| 2496 | `is_gps_denied_flags` | `uint8` | `(N,)` | 32 | — |
| 2528 | `navigation_mode_codes` | `uint8` | `(N,)` | 32 | — |
| 2560 | `coordination_mode_codes` | `uint8` | `(N,)` | 32 | — |
| 2592 | `clock_synchronization_state_codes` | `uint8` | `(N,)` | 32 | — |
| 2624 | `spreading_factor_indices` | `uint8` | `(N,)` | 32 | — |
| 2656 | `link_quality_matrix_quantised_db` | `int8` | `(N,N)` | 1024 | dB (0.5 dB steps, −128 = no link) |
| 3680 | `ranging_beam_endpoint_identifiers` | `int16` | `(32,2)` | 128 | — |
| 3808 | `interference_emitter_positions_meters` | `float32` | `(J,3)` | 96 | m |
| 3904 | `interference_emitter_effective_radii_meters` | `float32` | `(J,)` | 32 | m |
| 3936 | `interference_emitter_bandwidths_hz` | `float32` | `(J,)` | 32 | Hz |
| 3968 | `gnss_outage_zone_centres_meters` | `float32` | `(Z,3)` | 96 | m |
| 4064 | `gnss_outage_zone_half_extents_meters` | `float32` | `(Z,3)` | 96 | m |
| 4160 | `gnss_outage_zone_mode_codes` | `uint8` | `(Z,)` | 8 | — |

Total **4168 bytes per frame**. At 25 Hz that is 104 KiB/s, about 0.85 Mbit/s per client — comfortable on localhost or a lan, and the quantisation of the `(N,N)` link matrix to `int8` is what keeps it there rather than at 0.9 Mbit/s of matrix alone.

Three fields exist for the client and have no other purpose, and all three are computed engine-side because only the engine holds both truth and estimate: `estimated_positions_meters` (the head of the drift vector, whose tail is `drone_positions_meters`), `ekf_position_std_meters` (the three semi-axes of the covariance ellipsoid), and `slot_phase_fractions` (so the transmission glow can pulse in step with the slot rather than flicker at the snapshot rate).

### 6.2 `SimulationCommandSchema` — JSON over the same socket

Commands are low-rate, human-originated and must be journalled, so legibility beats compactness. Every command is a JSON object with a fixed envelope: `command_type`, `command_sequence_number` (monotone, client-assigned), `issued_wall_clock_timestamp_ns`, `target_slot_index` and `target_entity_generation_count` where applicable, and a `payload` object whose keys carry unit suffixes.

| Command | Payload keys | Journalled | Applied |
| --- | --- | --- | --- |
| `SetTimeDilationCommand` | `real_time_factor_fractions` (0.05 … 40.0) | Yes | Next frame boundary. Journalled because it changes *when* later commands land relative to frames |
| `SetSwarmSizeCommand` | `drone_count_counts` | Yes | Next frame boundary; rejected above `drone_capacity_counts` with `ERR_SCENARIO_CAPACITY_EXCEEDED`. Also rewrites the tdma layout, so the per-node update rate of §4.0 changes visibly |
| `InjectInterferenceEmitterCommand` | `position_meters[3]`, `tx_power_dbm`, `bandwidth_hz`, `centre_frequency_hz` | Yes | Next frame boundary |
| `RemoveInterferenceEmitterCommand` | `emitter_id` | Yes | Next frame boundary |
| `SetGnssOutageZoneCommand` | `centre_meters[3]`, `half_extents_meters[3]`, `zone_mode_code`, `drift_rate_mps` | Yes | Next frame boundary |
| `SetWaypointBankCommand` | `waypoint_positions_meters[][3]`, `waypoint_priority_values_fractions[]` | Yes | Next frame boundary |
| `PauseSimulationCommand` / `ResumeSimulationCommand` | — | Yes | Next frame boundary |
| `StepSimulationFrameCommand` | `frame_count_counts` | Yes | Only while paused |
| `ResetSimulationCommand` | `global_seed` | Yes | Next frame boundary |
| `SelectDroneTelemetryCommand` | `target_slot_index` | No | Client-local |
| `ToggleDimensionViewAction` | — | No | Client-local; never reaches the socket |
| `ToggleLayerVisibilityCommand` | `layer_identifier` | No | Client-local |

Commands are drained **once per frame, after the frame kernel returns**. Nothing is applied mid-frame. That single rule is what makes replay possible: a command is fully described by `(command_sequence_number, frame_index, command_type, payload)`, and the journal records exactly that.

### 6.3 Three.js scene graph and visual layers

`SimulationCanvas` owns one `WebGLRenderer`, one `Scene`, two cameras and ten layers. Every layer preallocates its buffers at `drone_capacity_counts` and uses `setDrawRange` against `active_drone_count_counts`, mirroring the engine's zero-allocation rule on the client side: no layer allocates a typed array or constructs geometry after mount.

| Layer | Three.js construction | Snapshot fields | What it shows |
| --- | --- | --- | --- |
| `DroneInstancedMeshLayer` | One `InstancedMesh` of a low-poly airframe; per-instance matrix from position and quaternion, per-instance colour from `coordination_mode_codes` | `drone_positions_meters`, `drone_orientation_quaternions`, `coordination_mode_codes`, `is_alive_flags` | The swarm, in one draw call |
| `TransmissionGlowLayer` | `InstancedMesh` of an additive-blended billboard sprite; instance scale driven by `is_transmitting_flags × envelope(slot_phase_fractions)`, `depthWrite: false` | `is_transmitting_flags`, `slot_phase_fractions`, `spreading_factor_indices` | Which node holds the slot right now. Hue follows the spreading factor, so a link-ladder fallback is visible as a colour change |
| `EkfCovarianceSphereLayer` | `InstancedMesh` of a unit icosphere, non-uniform per-instance scale = `ekf_position_std_meters`, wireframe or `transparent` with `opacity 0.15` | `estimated_positions_meters`, `ekf_position_std_meters` | Filter uncertainty as a genuine ellipsoid, centred on the **estimate**, not on truth |
| `DriftVectorLayer` | One `LineSegments` with a preallocated `(2N, 3)` position attribute, updated in place | `drone_positions_meters`, `estimated_positions_meters` | True-versus-estimated drift. Read together with the sphere: a short line inside a large ellipsoid is a conservative filter, a long line outside a small one is an overconfident filter, and that distinction is the whole point of the estimation study |
| `RangingBeamLayer` | `LineSegments`, dashed material, draw range set from `active_ranging_beam_count_counts` | `ranging_beam_endpoint_identifiers`, `drone_positions_meters` | Active twr exchanges, one per slot |
| `LinkGraphLayer` | `LineSegments` with per-vertex colour from the quantised matrix; edges below the display threshold are culled on the client | `link_quality_matrix_quantised_db` | Connectivity and partition structure. The graph visibly splits before any partition event fires |
| `InterferenceBubbleLayer` | `Mesh` per emitter, `transparent`, `depthWrite: false`, `renderOrder` last, radius = `interference_emitter_effective_radii_meters` | emitter position, radius, bandwidth | rf interference extent. Radius is the engine's own computed effective radius, so picture and link budget cannot disagree |
| `GnssOutageZoneLayer` | `Mesh` box per zone, wireframe plus faint fill; hatch pattern distinguishes denial from drift | zone centre, half-extents, mode code | Explains why a node sits on navigation rung 2 without reading an event log |
| `WaypointMarkerLayer` | `InstancedMesh` of markers plus `LineSegments` leader lines to assigned nodes | `assigned_waypoint_identifiers` | Two leader lines converging on one marker *is* `assignment_conflict_counts`, visible as it happens |
| `TrajectoryTrailLayer` | `Line` per drone over a client-side ring buffer of bounded depth `trajectory_trail_length_counts` | `drone_positions_meters` | The only layer with client-side history, and it is bounded, because an unbounded trail is how a renderer runs out of memory in a long run |

**`ToggleDimensionViewAction` under one display frame.** `DimensionViewController` holds both an `OrthographicCamera` (2D top-down) and a `PerspectiveCamera` (3D), both constructed at mount and both kept in the scene. Toggling does three things: swap `renderer.render(scene, camera)`'s camera argument, map the shared view state across (the 2D pan centre and zoom become the 3D orbit target and radius, so the operator keeps their sense of place), and flip two layer uniforms — billboards face the camera plane in 2D and the world up-axis in 3D. No geometry is rebuilt, no material is recompiled, no buffer is reallocated, and no message crosses the socket. The cost is a camera swap and one frame of draw calls, which is why the switch cannot exceed one 16.7 ms display frame at 60 Hz.

Both views consume the same snapshot, so 2D and 3D are never a frame apart — which matters when the operator toggles specifically to check whether a cluster is vertically separated or merely overlapping in plan view.

### 6.4 React component and state catalog

| Component | Role | State flags |
| --- | --- | --- |
| `SimulationCanvas` | Hosts the renderer and all layers | `is_loading` until the first snapshot, `has_error` on schema mismatch |
| `TacticalMapView` / `SpatialSceneView` | Thin wrappers selecting the active camera | — |
| `SimulationControlPanel` | Time-dilation slider (logarithmic, 0.05× … 40×), swarm-size input, pause / step / reset | `is_disabled` while disconnected; step `is_disabled` unless `is_paused` |
| `TelemetryInspectorPanel` | Selected node: truth versus estimate, `ekf_position_std_meters`, covariance trace, normalised error, battery volts, clock state, navigation and coordination rung, assigned waypoint, spreading factor | `is_loading` before the first snapshot, `is_disabled` with no selection, `has_error` on a stale handle |
| `SwarmSummaryPanel` | Active count, `delivered_packet_fraction_swarm_mean`, `assignment_conflict_counts`, `real_time_factor_fractions`, rung histogram, `worst_slot_misalignment_ns` against `guard_time_ns` | `has_error` while `dropped_snapshot_frame_count_counts` is rising, because then the numbers are not current |
| `LinkMatrixPanel` | Heat map of the quantised matrix | `is_disabled` above the node count at which the matrix stops being readable |
| `EnergyBudgetPanel` | Per-node terminal volts and state of charge, swarm delivered energy | `has_error` on any recent power-limit event |
| `EventLogPanel` | Domain events, filterable by topic prefix so `rf.` or `coordination.mode.` is one click; iso 8601 timestamps | `has_error` once any telemetry record has been dropped, so an incomplete log is never read as complete |
| `SlotTimelineStrip` | The current tdma frame as a strip of `drone_count` slots, the active slot highlighted, guard bands shaded, misalignment drawn as an offset tick | `has_error` when misalignment exceeds the guard band |

Client state lives in one store, `visualizationViewState`, fed by a single `useSnapshotStream` hook that owns the socket and decodes into preallocated typed arrays.

| Field | Type | Meaning |
| --- | --- | --- |
| `is_three_dimensional_view_active` | boolean | Which camera is bound. Both always exist |
| `is_connected` | boolean | Socket open and handshake complete |
| `is_loading_first_snapshot` | boolean | Panels show skeletons rather than zeros, because a zero meaning "no data" is indistinguishable from a zero meaning zero |
| `is_paused` | boolean | Mirrored from the header |
| `has_schema_version_error` | boolean | Client refuses to decode rather than misinterpreting bytes |
| `has_backpressure_error` | boolean | This client is being dropped; the operator is told rather than left wondering |
| `selected_slot_index` | `number \| null` | Explicitly nullable: nothing selected is a real state, not index zero |
| `selected_entity_generation_count` | `number \| null` | Re-checked every frame; a mismatch clears the selection and sets `has_error` rather than silently showing a different node |
| `visible_layer_flags` | `Record<string, boolean>` | — |
| `dropped_snapshot_frame_count_counts` | number | Surfaced, not hidden |

### 6.5 `SlotTimelineStrip`, and why it is in the minimal subset

Most of the architecture's subtle behaviour is temporal, and nothing in a 3D scene shows it. The strip renders one tdma frame to scale — `drone_count` slots of 12.5 ms, each with its 250 µs guard bands shaded — and draws each node's actual transmission window at its measured offset. Clock drift appears as a window creeping toward a guard band; a collision appears as two windows touching. Together with the time-dilation slider at 0.05× it makes the guard-time mechanism directly observable, which is exactly what the Phase 1 skeleton is for.

---

## 7. Verification & Physics Validation Suite

### 7.0 Tier rules

| Tier | Touches | Never touches | Asserts |
| --- | --- | --- | --- |
| `tests/unit/` | One kernel or structure, on hand-built arrays | The assembler, sockets, other kernels | Algebra, boundaries, integer lattice arithmetic, error raising |
| `tests/integration/` | A full run over `FixtureSwarmConfiguration` with doubles at the port boundary | Wall-clock timing, real sockets | Cross-subsystem behaviour and event order |
| `tests/physics_validation/` | A full run against a closed-form or **datasheet** reference | Golden files recorded from this engine | Agreement with external truth |
| `tests/performance/` | A warmed jitted kernel | Correctness | Throughput and zero allocation |

The third tier's prohibition is the important one: a test comparing the engine against a recording of itself proves only that nothing changed. The sole exception is deterministic replay, whose subject *is* self-agreement.

**Doubles** — `tests/doubles/`: `MockRfChannel` (scripted per-pair outcomes, so a coordination test specifies the partition it needs instead of tuning an emitter until one appears), `StubImuSensor` (constant bias, zero noise, analytically known answer), `StubGnssReceiver` (programmable outage windows), `StubOpticalFlowSensor` (programmable quality), `FakeMasterClock` (advances by an exact caller-supplied nanosecond count), `FakeSnapshotPublisher`, `FakeCommandSource`, `SpyDomainEventBus` (records every topic in order), `FixtureSwarmConfiguration`, `FixtureTdmaFrameLayout`.

### 7.1 Test matrix

**`tests/unit/`**

| File | Cases |
| --- | --- |
| `test_nanosecond_master_clock.py` | `should_AdvanceByExactBaseTickPeriod_When_SteppedOnce`; `should_RemainIntegerExact_When_AdvancedOneMillionTimes`; `should_PlaceSlotBoundaryOnTwentyFifthBaseTick_When_FrameAdvances` |
| `test_base_tick_lattice.py` | `should_PlaceEveryCadenceOnIntegerTickBoundary_When_LatticeBuilt`; `should_RepeatAllLanePhases_When_SchedulingHyperperiodElapses`; `should_FireLanesInOrdinalPriorityOrder_When_SeveralShareATick`; `should_RaiseCadenceNotMultipleOfBaseTick_When_PeriodIsNotIntegerMultiple` |
| `test_counter_based_random_streams.py` | `should_ProduceIdenticalDraw_When_SameSeedStreamFrameAndEntity`; `should_ProduceIndependentDraws_When_StreamIdentifiersDiffer`; `should_BeInvariantToIterationOrder_When_DrawnFromParallelRange`; `should_RaiseSeedSpecificationIncomplete_When_StreamUncovered` |
| `test_point_mass_integration.py` | `should_MatchAnalyticConstantAccelerationSolution_When_CommandStepApplied`; `should_ApproachCommandedVelocityWithTimeConstant_When_LagApplied`; `should_ClampToMaximumSpeed_When_CommandExceedsLimit`; `should_AllocateNothing_When_SteppedTenThousandTimes` |
| `test_quaternion_propagation.py` | `should_PreserveUnitNormToMachinePrecision_When_PropagatedOneMillionSteps`; `should_MatchClosedFormRotation_When_AngularRateConstant` |
| `test_entity_handle_table.py` | `should_IncrementGenerationCount_When_SlotReleased`; `should_RejectStaleHandle_When_GenerationMismatched`; `should_PreserveOtherIndices_When_NodeRemoved` |
| `test_component_buffer_layout.py` | `should_AlignEveryBufferBaseTo64Bytes_When_LayoutComputed`; `should_PadCovarianceRowsToCacheLineMultiple_When_LayoutComputed`; `should_RaiseScenarioCapacityExceeded_When_RequestedNodesExceedCapacity` |
| `test_time_on_air.py` | `should_MatchDatasheetSymbolTime_When_SpreadingFactorAndBandwidthSwept`; `should_ComputeThreePointNineFiveMilliseconds_When_SF7At1625kHzWithSixteenBytes`; `should_ComputeEightHundredElevenMilliseconds_When_SF12At203kHzWithSixteenBytes`; `should_RaisePacketExceedsSlotAirtime_When_SF9At1625kHzInTwelvePointFiveMillisecondSlot` |
| `test_link_budget.py` | `should_MatchFreeSpacePathLossReference_When_RangeSwept`; `should_ComputeMinusFiftySixDbmAtOneHundredMeters_When_TwentyDbmTransmitted`; `should_LoseLinkEntirely_When_NeighbourOnDipoleAxisNull` |
| `test_noise_floor.py` | `should_ComputeMinusOneEighteenDbm_When_BandwidthIs203kHzWithTwoPointFiveDbNoiseFigure`; `should_ComputeMinusOneZeroNineDbm_When_BandwidthIs1625kHz`; `should_SumEmitterPowersInLinearDomain_When_SeveralActive`; `should_DeliverLessNoiseIntoNarrowChannel_When_EmitterIsWideband` |
| `test_packet_outcome.py` | `should_ReproduceDatasheetSensitivity_When_ChannelIsClean`; `should_ApplyMoreConservativeGate_When_SensitivityAndSnrGatesDisagree`; `should_DropDeterministically_When_MarginFarBelowFloor` |
| `test_state_packet_serialization.py` | `should_FitStatePacketInSixteenBytes_When_SerialisedAtMaximumSwarmSize`; `should_RoundTripPositionWithinOneDecimetre_When_QuantisedToInt16`; `should_RaiseStatePacketExceedsSixteenBytes_When_FieldAdded` |
| `test_tdma_arbitration.py` | `should_ProduceNoCollision_When_WindowsSeparatedByMoreThanGuardTime`; `should_RaiseTdmaSlotCollision_When_WindowsOverlapBeyondGuardTime`; `should_DeliverStrongerSignal_When_CaptureThresholdExceeded`; `should_LoseBothTransmissions_When_CaptureThresholdNotMet` |
| `test_local_clock_model.py` | `should_QuantiseAfterOffsetAndSkew_When_TimestampCaptured`; `should_DriftFourMicrosecondsOverTwoSeconds_When_SkewIsTwoPartsPerMillion`; `should_ReachHalfGuardBandAfterFiftySeconds_When_SkewIsTenPartsPerMillion`; `should_EnterRxOnlyProtected_When_ProjectedErrorReachesHalfGuardTime`; `should_RequireAcquiringBeforeSynchronized_When_RecoveringFromRxOnlyProtected` |
| `test_error_state_ekf.py` | `should_ReduceCovarianceTrace_When_MeasurementAccepted`; `should_RejectOutlier_When_NormalisedInnovationSquaredExceedsGate`; `should_RemainPositiveDefinite_When_UpdatedTenThousandTimes`; `should_PreserveConditioning_When_StateScalingFactorsApplied`; `should_ResetCovarianceButKeepNominalState_When_DivergenceRecovered` |
| `test_covariance_intersection.py` | `should_RemainConservative_When_EstimatesFullyCorrelated`; `should_MinimiseFusedTrace_When_WeightOptimised`; `should_NeverUnderstateUncertainty_When_ComparedAgainstNaiveFusion` |
| `test_local_waypoint_assignment.py` | `should_ProduceIdenticalAssignment_When_TwoNodesShareIdenticalNeighbourTables`; `should_BreakTiesDeterministically_When_CostsAreEqual`; `should_NeverDeadlock_When_EveryNodeIsIsolated`; `should_ProduceConflict_When_NeighbourTableIsStale` |
| `test_battery_discharge.py` | `should_SagTerminalVoltage_When_BurstCurrentApplied`; `should_SelectSmallerQuadraticRoot_When_PowerDemandSpecified`; `should_RaiseBatteryPowerLimitExceeded_When_DiscriminantNegative` |
| `test_imu_error_model.py` | `should_AccumulateBiasAsRandomWalk_When_SampledOverTime`; `should_MatchDatasheetAngleRandomWalk_When_AllanDeviationEstimated`; `should_MatchDatasheetVelocityRandomWalk_When_AllanDeviationEstimated` |
| `test_snapshot_frame_schema.py` | `should_EncodeFrameIn4168Bytes_When_CapacityIsThirtyTwo`; `should_RoundTripEveryField_When_EncodedAndDecoded`; `should_PlaceEveryArrayOnItsDocumentedOffset_When_LayoutComputed` |
| `test_semantic_error_code.py` | `should_MapEveryCodeToExactlyOneSeverity_When_RegistryLoaded`; `should_ClassifyAllAssemblyCodesAsAbort_When_RegistryLoaded` |

**`tests/integration/`**

| File | Cases |
| --- | --- |
| `test_tdma_schedule_across_swarm.py` | `should_ProduceNoCollisions_When_AllClocksSynchronized`; `should_ProduceCollisionsInProportionToClockSkew_When_SkewSwept`; `should_InhibitTransmit_When_NodeEntersRxOnlyProtected` |
| `test_link_ladder_fallback.py` | `should_FallBackAfterTwoSeconds_When_NoValidPacketReceived`; `should_SwitchFrameLayout_When_EnteringSF12Rung`; `should_ReduceUpdateRateByEightyTimes_When_LongRangeLayoutActive`; `should_RecoverOneRungAtATime_When_LinksRestored` |
| `test_ekf_convergence_under_packet_loss.py` | `should_RemainConsistent_When_DeliveredPacketFractionIsHalf`; `should_NotBecomeOverconfident_When_RangingUpdatesAreSparse` |
| `test_cooperative_localization_without_gnss.py` | `should_BoundRelativeErrorWhileAbsoluteErrorDrifts_When_GnssDeniedForEntireRun`; `should_DiscountRangingCovariance_When_ResponderIsFreeRunning` |
| `test_clock_synchronization_state_machine.py` | `should_NeverTransmitWhileProjectedErrorExceedsHalfGuardTime_When_HoldoverExtended`; `should_NotOscillateBetweenStates_When_BeaconsArriveMarginally` |
| `test_assignment_under_staleness.py` | `should_ProduceConflicts_When_StalenessExceedsTwoFramePeriods`; `should_CountConflictsRatherThanCorrectThem_When_Detected`; `should_HoldLastAssignment_When_IsolationPersists` |
| `test_navigation_ladder_paths.py` | `should_SkipCooperativeRangingRung_When_InterferenceRemovesAllLinks`; `should_EnterVisionAidedWithinTwoHundredMilliseconds_When_OutageZoneEntered`; `should_RequireThreeGoodFixesOverThreeSeconds_When_LeavingVisionAided` |
| `test_contingency_hold_entry.py` | `should_RequireOperatorCommandToExit_When_AutonomousContingencyHoldEntered`; `should_FlagStaleEvidence_When_AdvancingOnVisualVerificationAlone` |
| `test_avoidance_under_uncertainty.py` | `should_SpreadFormation_When_NeighbourInformationGoesStale`; `should_ContractFormation_When_RangingRestored`; `should_ProduceNoCollision_When_UncertaintyInflatesRadii` |
| `test_websocket_snapshot_roundtrip.py` | `should_RecoverEveryPublishedField_When_ClientDecodesBinaryFrame`; `should_DropClientFrame_When_SendBufferIsFull`; `should_NotStallSimulation_When_ClientIsSlow`; `should_RaiseSchemaVersionMismatch_When_VersionsDiffer` |
| `test_command_replay_equivalence.py` | `should_ProduceIdenticalBuffers_When_CommandsReplayedFromJournal`; `should_ApplyCommandsOnlyAtFrameBoundaries_When_InjectedMidFrame`; `should_NotJournalClientLocalActions_When_DimensionViewToggled` |

**`tests/physics_validation/`** — datasheet and closed-form references

| File | Cases |
| --- | --- |
| `test_datasheet_sensitivity_calibration.py` | `should_ReproduceMinusOneThirtyTwoDbm_When_SF12At203kHz`; `should_ReproduceMinusOneZeroThreeDbm_When_SF7At1625kHz`; `should_ApplyTwentyDbmTransmitPower_When_FrontEndModuleEnabled`; `should_ApplyTwoPointFiveDbNoiseFigure_When_NoiseFloorComputed` |
| `test_datasheet_airtime_calibration.py` | `should_MatchDatasheetTimeOnAirTable_When_EveryConfigurationSwept`; `should_ExceedSlotBudgetByFactorSixtyFive_When_SF12At203kHzInTwelvePointFiveMillisecondSlot` |
| `test_imu_drift_calibration.py` | `should_MatchIcm42688pAngleRandomWalk_When_UnaidedForSixtySeconds`; `should_MatchIcm42688pVelocityRandomWalk_When_UnaidedForSixtySeconds`; `should_DriftPositionQuadraticallyInTime_When_InertialDeadReckoning` |
| `test_ranging_error_scales_with_clock_skew.py` | `should_ProduceOnePointZeroFiveMetresPerPartPerMillion_When_RoundTripIsThreePointFiveMilliseconds`; `should_ScaleLinearlyInRoundTripDuration_When_ExchangeDurationSwept`; `should_FallBelowElevenCentimetres_When_ResidualSkewBelowZeroPointOnePartPerMillion` |
| `test_visual_detector_latency.py` | `should_DrawLatencyWithinDatasheetBand_When_InferenceScheduled`; `should_DeliverVerificationAfterInferenceLatency_When_WaypointInView` |
| `test_energy_conservation.py` | `should_BalanceDeliveredEnergyAgainstWorkAndLosses_When_RunCompletes`; `should_RaiseEnergyConservationViolated_When_ResidualExceedsTolerance` |
| `test_packet_conservation.py` | `should_BalanceTransmittedAgainstDeliveredDroppedAndCollided_When_RunCompletes` |
| `test_kinematic_bounds.py` | `should_RemainWithinSpeedAndAccelerationBounds_When_AggressiveCommandsApplied` |
| `test_deterministic_replay_bit_exactness.py` | `should_ProduceBitIdenticalBuffers_When_RunRepeatedWithSameSeed`; `should_ProduceBitIdenticalBuffers_When_ThreadCountChanged`; `should_RaiseDeterministicReplayMismatch_When_DivergenceInjected` |

### 7.2 Gherkin acceptance criteria

#### `packet_conservation.feature`

```gherkin
Feature: Packet ledger conservation across the SX1280 link and TDMA layers
  As a researcher sweeping coordination performance against link quality
  I need every transmitted packet accounted for as delivered, dropped or collided
  So that delivered_packet_fraction is measured rather than inferred

  Background:
    Given a FixtureSwarmConfiguration with 16 nodes in a 100 metre cluster
    And FixtureTdmaFrameLayout with 16 slots of 12500000 ns and a guard_time_ns of 500000
    And the SX1280 configured at SF7 with a bandwidth_hz of 1625000
    And an nRF21540 front end at 20 dbm transmit power and 2.5 db noise figure
    And the PacketConservationInvariant registered with the InvariantMonitor

  Scenario: A clean channel closes the ledger with no losses
    Given no interference emitter is active
    And every node is in the SYNCHRONIZED clock state
    When the simulation runs for 60 seconds of simulated time
    Then transmitted_packet_counts should equal delivered_packet_counts plus
      dropped_packet_counts plus collided_packet_counts for every node
    And collided_packet_counts should be zero for every node
    And delivered_packet_fractions should exceed 0.99 for every node

  Scenario: Received power at 100 metres matches the link budget
    Given two nodes separated by 100 metres
    When compute_rf_link_budget evaluates the pair
    Then pair_received_powers_dbm should be -56.2 dbm within 0.5 db
    And pair_sensitivity_margins_db should exceed 46 db against the SF7 floor

  Scenario: A 16-byte packet fits a 12.5 ms slot at SF7 but not at SF12
    When compute_time_on_air_ns evaluates a 16 byte payload
    Then the result at SF7 and 1625000 hz should be 3958000 ns within 1 percent
    And the result at SF12 and 203125 hz should be 811638000 ns within 1 percent
    And ERR_PACKET_EXCEEDS_SLOT_AIRTIME should be raised at assembly time for
      the SF12 configuration against a 12500000 ns slot
    And no simulation frame should be executed for that configuration

  Scenario: Slot collisions are counted separately from margin drops
    Given two nodes assigned clock skews of plus and minus 50 ppm
    And no synchronization beacon is delivered for 60 seconds
    When their transmit windows overlap beyond guard_time_ns
    Then ERR_TDMA_SLOT_COLLISION should be counted
    And mac.tdma.slot_collided should be published with both node identifiers
    And collided_packet_counts should increase while dropped_packet_counts
      remains unchanged for that slot
    And the ledger should remain closed
```

#### `energy_conservation.feature`

```gherkin
Feature: Energy conservation across the propulsion and electrical chain
  As a researcher reporting endurance envelopes
  I need electrical energy drawn from the pack to equal mechanical work plus losses
  So that a quoted flight time follows from the model and not from accumulated error

  Background:
    Given a FixtureSwarmConfiguration with 1 node
    And a FakeMasterClock advancing in exact BASE_TICK_PERIOD_NS increments
    And the EnergyConservationInvariant registered with the InvariantMonitor

  Scenario: Steady cruise holds the ledger closed
    Given the node cruises at its maximum range speed for 600 seconds
    Then battery_delivered_energy_joules minus battery_ohmic_loss_joules
      should equal the integrated propulsion and avionics work within 0.1 percent
    And no ERR_ENERGY_CONSERVATION_VIOLATED should be raised

  Scenario: Voltage sag under a burst neither creates nor destroys energy
    Given battery_state_of_charge_fractions is 0.50
    When a 3 second maximum acceleration command is applied
    Then battery_terminal_volts should sag below the open circuit value
    And battery_polarisation_volts should recover with the modelled rc time constant
    And the ledger should remain closed within 0.1 percent across the burst

  Scenario: The power limit saturates current rather than violating conservation
    Given battery_state_of_charge_fractions is 0.08
    When electrical_power_demand_watts exceeds the deliverable limit
    Then ERR_BATTERY_POWER_LIMIT_EXCEEDED should be counted once
    And energy.drone.power_limit_exceeded should be published
    And battery_pack_currents_amps should be saturated at the deliverable value
    And the commanded acceleration should be scaled by the resulting power ratio
    And the ledger should remain closed within 0.1 percent
```

#### `deterministic_replay.feature`

```gherkin
Feature: Bit exact deterministic replay
  As a researcher publishing a comparison between configurations
  I need any run reproducible from its seed, scenario and command journal
  So that a reviewer can re-derive every number in the report

  Background:
    Given a FixtureSwarmConfiguration with 16 nodes
    And a SimulationSeedSpecification covering every identifier in the stream catalog
    And the DeterministicReplayInvariant registered with the InvariantMonitor

  Scenario: The same seed produces identical state
    When the simulation is run twice with the same SimulationSeedSpecification
    Then every registry buffer should be bit identical at every frame boundary
    And no ERR_DETERMINISTIC_REPLAY_MISMATCH should be raised

  Scenario: Thread count does not change any result
    When the simulation is run with 1 thread and again with 8 threads
    Then every registry buffer should be bit identical at every frame boundary
    And the counter based random streams should produce identical draws
      regardless of iteration order

  Scenario: Operator commands replay from the journal
    Given a SetTimeDilationCommand of 0.05 is issued during a live run
    And an InjectInterferenceEmitterCommand is issued 5 seconds later
    When the run is replayed from the journal
    Then both commands should be applied at the same frame_index as in the live run
    And every registry buffer should be bit identical at every frame boundary

  Scenario: Client local actions do not enter the journal
    Given a ToggleDimensionViewAction is invoked during a live run
    When the journal is enumerated
    Then no record for ToggleDimensionViewAction should be present
    And the replay should remain bit identical to the live run

  Scenario: An injected divergence is caught at the first differing frame
    Given a replay in progress
    When a single bit is flipped in drone_positions_meters at frame 500
    Then ERR_DETERMINISTIC_REPLAY_MISMATCH should be raised at frame 500
    And the report should name drone_positions_meters and the differing index
```

#### `rf_interference_degradation.feature`

```gherkin
Feature: Graceful degradation under RF interference and GNSS outage
  As a researcher arguing that the swarm degrades rather than collapses
  I need the link, navigation and coordination ladders to descend on evidence,
  hold without oscillating, and recover only on restored evidence
  So that the degradation claim is measured behaviour and not narrative

  Background:
    Given a FixtureSwarmConfiguration with 32 nodes traversing a corridor
    And a wideband interference emitter at the corridor midpoint
    And a GNSS outage zone covering the second half of the corridor
    And a SpyDomainEventBus recording every published topic

  Scenario: A wideband emitter degrades a narrow channel less than a wide one
    Given one interference emitter of fixed position and transmit power
    When the scenario is run once at a bandwidth_hz of 203125 and once at 1625000
    Then receiver_aggregate_noise_floors_dbm should exceed
      receiver_thermal_noise_floors_dbm in both runs
    And delivered_packet_fractions at 203125 hz should exceed
      delivered_packet_fractions at 1625000 hz
    And the packet ledger should remain closed in both runs

  Scenario: The link ladder falls back after two seconds without a valid packet
    Given every node begins at SF7 and 1625000 hz
    When no valid packet is received for 2000000000 ns
    Then rf.link.spreading_factor_changed should be published for each node
    And spreading_factor_indices should advance one rung
    And entering the SF12 rung should also switch to long_range_frame_layout
    And the per node update rate should fall by a factor of 80

  Scenario: Interference removes the cooperative ranging rung entirely
    Given a node in VISION_AIDED_INERTIAL with 5 fresh ranging neighbours
    When the emitter removes every link so fresh neighbour count falls below 3
    And the node also loses optical flow lock over low texture ground
    Then navigation_mode_codes should become INERTIAL_DEAD_RECKONING
    And COOPERATIVE_RANGING_INERTIAL should never have been entered

  Scenario: Position uncertainty inflates the avoidance radius and spreads the swarm
    Given the swarm is in close formation with 8 metre spacing
    When no packet is delivered for 5 seconds
    Then combined_avoidance_radii_meters should grow monotonically with
      two_way_ranging_staleness_ns
    And mean inter node spacing should increase with no commanded formation change
    And no physics.drone.collided should be published for the whole run

  Scenario: Clock holdover inhibits transmission instead of corrupting slots
    Given synchronization beacons are blocked for 60 seconds
    When projected offset error reaches half of guard_time_ns
    Then clock.node.transmit_inhibited should be published
    And clock_synchronization_state_codes should become RX_ONLY_PROTECTED
    And can_transmit_packet_flags should be clear for those nodes
    And ERR_TDMA_SLOT_COLLISION should stop increasing for their slots

  Scenario: Hysteresis prevents ladder oscillation at the threshold
    Given delivered_packet_fractions oscillating between 0.60 and 0.70
    When the simulation runs for 60 seconds of simulated time
    Then each node should change coordination_mode_codes at most twice
    And assignment_change_counts should remain below its rate limit
    And no node should recover a rung before its exit dwell has elapsed

  Scenario: Recovery proceeds one rung at a time on restored evidence
    Given the swarm has left the interference region
    When delivered_packet_fractions exceeds 0.85 for longer than 3 seconds
    Then coordination.mode.recovered should be published once per rung ascended
    And no node should ascend more than one rung per dwell period
    And AUTONOMOUS_CONTINGENCY_HOLD should require an explicit operator command
      before any ascent
```

---

## 8. Phased Implementation Roadmap

The ordering principle is that each phase ends in something **runnable and observable in the browser**, not in a layer completed. Phase 1 deliberately ships the full vertical stack — clock, physics, socket, scene — with almost no physics in it, because a visible, time-dilatable tdma timeline is worth more at week one than a correct ekf nobody can see.

### Phase 1 — Deterministic core, point-mass physics, and the runnable skeleton

| Deliverable | Exit criterion |
| --- | --- |
| `NanosecondMasterClock`, `BaseTickLattice`, `CadenceLaneTable` | Every lane on an integer base tick; all phases repeat at the hyperperiod; slot boundary falls on base tick 25 |
| `counter_based_random_streams` | Identical draws for identical `(seed, stream, frame, entity)`; invariant to iteration order |
| `EntityComponentRegistry`, `ComponentBufferLayout`, `EntityHandleTable` | 64-byte alignment and named padding asserted; generation recycling rejects stale handles |
| `step_point_mass_integrator`, `propagate_orientation_quaternion` | Analytic constant-acceleration agreement; unit norm to machine precision; zero allocation over 10 000 steps |
| `advance_tdma_frame_state` (scheduling only, no radio) | Slot ownership rotates; `is_transmitting_flags` and `slot_phase_fractions` published |
| `TelemetryServerProcess`, `SnapshotFrameSchema` encoder | 4168-byte frame; every field round-trips |
| React client: `SimulationCanvas`, `DroneInstancedMeshLayer`, `TransmissionGlowLayer`, `SlotTimelineStrip`, `SimulationControlPanel`, `ToggleDimensionViewAction` | Nodes move, the active slot glows, the timeline strip shows guard bands, the dilation slider spans 0.05×–40×, and the 2D/3D toggle switches within one display frame |
| `pytest` determinism and kinematics suites | Green, and bit-exactness verified across two runs and two thread counts |

**Observable at the end of Phase 1:** a swarm flying point-mass trajectories, the tdma slot rotating with a visible glow, the timeline strip showing each node's window against its guard band, and time dilation from slow motion to 40×. No radio physics, no estimator — but the temporal architecture is on screen and falsifiable.

### Phase 2 — SX1280 / nRF21540 link physics, clock model, and interference

| Deliverable | Exit criterion |
| --- | --- |
| `compute_time_on_air_ns` and the assembly airtime check | Datasheet table reproduced; Finding 1 enforced by `ERR_PACKET_EXCEEDS_SLOT_AIRTIME` |
| `compute_rf_link_budget`, antenna pattern, fading | −56.2 dBm at 100 m; dipole null produces a real outage |
| `compute_aggregate_noise_floor_dbm`, interference emitters | −118.2 dBm at 203.125 kHz and −109.2 dBm at 1625 kHz; wideband emitter delivers measurably less into the narrow channel |
| `evaluate_packet_error_probability` with both §0 gates | Datasheet sensitivity reproduced on a clean channel |
| `LocalClockModel` and its state machine | 4 µs drift over 2 s at 2 ppm; half-guard reached at 25 s for 10 ppm; `RX_ONLY_PROTECTED` exits only via `ACQUIRING` |
| `resolve_tdma_slot_arbitration`, link ladder with layout switch | `packet_conservation.feature` green, including the SF12 layout change |
| Client: `InterferenceBubbleLayer`, `LinkGraphLayer`, spreading-factor glow hue | Bubbles and connectivity visible; a fallback is visible as a colour change |

**First citable result:** the quantitative narrow-versus-wideband argument, and collision rate as a function of clock skew.

### Phase 3 — Sensors, 17-state ekf, two-way ranging and cooperative fusion

| Deliverable | Exit criterion |
| --- | --- |
| ICM-42688-P model, optical flow, gnss outage zones, RK3566 detector | Datasheet arw and vrw reproduced by allan deviation; the optical-flow height-error product observable |
| `schedule_measurement_delivery`, delivery queue | Latency observable end to end, including the 50–66.7 ms inference band |
| `propagate_strapdown_state`, `update_error_state_ekf`, `state_scaling_factors` | Positive definite over 10 000 updates; normalised error near unity on one node |
| `fuse_two_way_ranging_measurement`, `estimate_clock_offset_and_skew` | Finding 2 slope reproduced: 1.05 m per ppm at 3.5 ms, below 11 cm at 0.1 ppm residual |
| `apply_covariance_intersection` | Conservative where naive fusion is overconfident |
| `fallback_navigation_mode` ladder | The skipped-rung-3 path asserted |
| Client: `EkfCovarianceSphereLayer`, `DriftVectorLayer`, `RangingBeamLayer`, `GnssOutageZoneLayer`, `TelemetryInspectorPanel` | Ellipsoids inflate on entering an outage zone and contract when ranging resumes; beams flash once per slot |

**Second citable result:** relative versus absolute drift under gnss outage, and the residual-skew bound on ranging accuracy.

### Phase 4 — Coordination, degradation, validation and sweeps

| Deliverable | Exit criterion |
| --- | --- |
| `resolve_local_waypoint_assignment`, conflict and churn counters | Identical assignment from identical tables; zero conflicts under full connectivity; conflicts only from staleness |
| `inflate_radius_for_position_uncertainty` and braking fallback | Formation spreads on staleness with no collisions |
| `fallback_coordination_mode` ladder through `AUTONOMOUS_CONTINGENCY_HOLD` | `rf_interference_degradation.feature` green, hysteresis and one-rung recovery included |
| `ReplayJournalWriter` / `Reader`, telemetry parquet export | `deterministic_replay.feature` green including thread-count invariance |
| `RunParameterSweepUseCase` | A link-quality sweep runs end to end with one varying parameter and a shared environment seed |
| `scripts/generate_validation_report.py` | Report produced from parquet alone, carrying every metric and every COUNT-severity tally |
| Client: `WaypointMarkerLayer`, `SwarmSummaryPanel`, `EventLogPanel`, `LinkMatrixPanel`, `EnergyBudgetPanel` | Converging leader lines make a conflict visible as it happens |

### Deferred beyond the minimal subset

Each is a selectable strategy behind an interface that already exists, so none changes a buffer layout or a schema when it arrives: consensus bundle allocation (CBBA) and flow-network assignment with typed payloads; full 6-DoF rigid-body dynamics with rotor aerodynamics, vortex-ring state and ground effect; linear-quadratic control; exact quadratic-program reciprocal avoidance beyond eight neighbours; carrier-sense medium access as a tdma comparison; frequency hopping; ray-traced or terrain-diffracted propagation; and rendered imagery for the vision model.

**The test for the subset:** if removing a module would change a number in the validation report, it belongs in the subset; if removing it would only delete a column from a comparison table, it is deferred. Everything listed above fails that test.

### Stated fidelity limits, carried in the validation report header

Link-level rf only, with no iq samples: packet outcomes come from a margin and an error curve, so frequency-hopping escape latency and receiver capture are parameterised rather than emergent. Point-mass kinematics, so attitude dynamics, rotor aerodynamics and structural vibration are out of scope and the ICM-42688-P vibration coupling is a parameter rather than a consequence. Statistical perception, with no rendered imagery, so no vision algorithm can be evaluated here and the YOLOv8 confusion matrix is an assumed input. Statistical fading with no ray tracing. And no measured values for flight-stack latency, oscillator behaviour under temperature swing, or RK3566 thermal throttling under sustained inference.

What the engine is therefore valid for: **relative** comparison of scheduling, cooperative-estimation and assignment behaviour under degraded communication, with reproducible seeds and statistical rigour. It is not valid for predicting absolute mission-success numbers, and every figure it produces should say so.
