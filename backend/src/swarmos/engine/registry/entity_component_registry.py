"""The structure-of-arrays registry and the entity handle table.

Allocated once at ``drone_capacity_counts`` and never resized. A removed node keeps
its index for the whole run, because indices are baked into the pair matrices, the
tdma slot table and the journalled commands: compacting the arrays would silently
redirect every one of them.

A raw ``drone_id`` is therefore never stored in anything that outlives a frame. A
handle is the pair ``(slot_index, entity_generation_count)``, and
``resolve_entity_handle`` rejects a stale handle instead of addressing a recycled
node.

The minimal subset allocates the kinematics, wind, orientation, energy, thermal,
tdma-scheduling, rf, interference, link-ladder and local-clock groups. The sensor, ekf and assignment
groups are declared in Section 4 of the architecture document and arrive in
Phases 3 and 4 without changing this layout.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from swarmos.domain.constants import (
    DRONE_CAPACITY_COUNTS,
    INTERFERENCE_EMITTER_CAPACITY_COUNTS,
    SLOT_CAPACITY_COUNTS,
)
from swarmos.domain.datasheets import (
    CRYSTAL_TICK_QUANTISATION_NS,
    TRANSCEIVER_TURNAROUND_DELAY_BOUNDS_NS,
)
from swarmos.domain.link_ladder import (
    ClockSynchronizationState,
    FrameLayout,
    LINK_LADDER_RUNGS,
    NOMINAL_LINK_LADDER_RUNG_INDEX,
    resolve_channel_bandwidth_index,
)
from swarmos.domain.errors import SEMANTIC_ERROR_CODE_COUNTS, SemanticErrorCode, SimulationError
from swarmos.domain.vehicle_configuration import DEFAULT_AMBIENT_TEMPERATURE_CELSIUS
from swarmos.engine.registry.component_buffer_layout import (
    allocate_cache_aligned_array,
    validate_capacity,
)

STALE_HANDLE_SLOT_INDEX: int = -1
UNASSIGNED_WAYPOINT_IDENTIFIER: int = -1
#: Written into ``slot_capture_winner_identifiers`` when two transmissions
#: overlapped and neither cleared the capture threshold, so both were lost.
NO_CAPTURE_WINNER_IDENTIFIER: int = -1
#: ``clock_last_synchronization_timestamps_ns`` before a node has ever
#: synchronized. Distinguishable from "synchronized at t = 0".
NEVER_SYNCHRONIZED_TIMESTAMP_NS: int = -1
#: ``battery_undervoltage_start_timestamps_ns`` while the pack is above cutoff.
UNDERVOLTAGE_NOT_ACTIVE_TIMESTAMP_NS: int = -1


@dataclass(frozen=True)
class EntityHandle:
    """A generation-checked reference to a node."""

    slot_index: int
    entity_generation_count: int


@dataclass
class EntityComponentRegistry:
    """Every mutable buffer the engine owns, in one flat allocation set."""

    drone_capacity_counts: int = DRONE_CAPACITY_COUNTS
    slot_capacity_counts: int = SLOT_CAPACITY_COUNTS
    interference_emitter_capacity_counts: int = INTERFERENCE_EMITTER_CAPACITY_COUNTS

    # --- entity lifecycle --------------------------------------------------
    entity_generation_counts: np.ndarray = field(init=False)
    is_slot_occupied_flags: np.ndarray = field(init=False)
    is_alive_flags: np.ndarray = field(init=False)
    free_slot_indices: np.ndarray = field(init=False)
    free_slot_count_counts: np.ndarray = field(init=False)
    active_drone_count_counts: np.ndarray = field(init=False)
    entity_spawn_timestamps_ns: np.ndarray = field(init=False)
    entity_termination_timestamps_ns: np.ndarray = field(init=False)

    # --- point-mass kinematics --------------------------------------------
    drone_positions_meters: np.ndarray = field(init=False)
    drone_velocities_mps: np.ndarray = field(init=False)
    drone_accelerations_mps2: np.ndarray = field(init=False)
    commanded_velocities_mps: np.ndarray = field(init=False)
    acceleration_time_constants_seconds: np.ndarray = field(init=False)
    maximum_speeds_mps: np.ndarray = field(init=False)
    maximum_accelerations_mps2: np.ndarray = field(init=False)
    drone_collision_radii_meters: np.ndarray = field(init=False)
    height_above_ground_meters: np.ndarray = field(init=False)
    control_accelerations_mps2: np.ndarray = field(init=False)
    wind_velocities_mps: np.ndarray = field(init=False)

    # --- orientation -------------------------------------------------------
    drone_orientation_quaternions: np.ndarray = field(init=False)
    drone_heading_quaternions: np.ndarray = field(init=False)
    drone_angular_rates_radps: np.ndarray = field(init=False)
    thrust_specific_force_magnitudes_mps2: np.ndarray = field(init=False)

    # --- energy ------------------------------------------------------------
    battery_state_of_charge_fractions: np.ndarray = field(init=False)
    battery_terminal_voltages_volts: np.ndarray = field(init=False)
    battery_currents_amperes: np.ndarray = field(init=False)
    electrical_power_demands_watts: np.ndarray = field(init=False)
    battery_delivered_energies_joules: np.ndarray = field(init=False)
    battery_undervoltage_start_timestamps_ns: np.ndarray = field(init=False)
    is_battery_depleted_flags: np.ndarray = field(init=False)
    battery_power_limit_exceeded_counts: np.ndarray = field(init=False)

    # --- board thermal -----------------------------------------------------
    board_temperatures_celsius: np.ndarray = field(init=False)
    board_dissipated_powers_watts: np.ndarray = field(init=False)
    is_compute_thermally_throttled_flags: np.ndarray = field(init=False)

    # --- tdma scheduling ---------------------------------------------------
    slot_owner_drone_identifiers: np.ndarray = field(init=False)
    slot_start_offsets_ns: np.ndarray = field(init=False)
    slot_transmission_start_timestamps_ns: np.ndarray = field(init=False)
    slot_time_on_air_ns: np.ndarray = field(init=False)
    is_slot_contended_flags: np.ndarray = field(init=False)
    slot_capture_winner_identifiers: np.ndarray = field(init=False)
    is_transmitting_flags: np.ndarray = field(init=False)
    can_transmit_packet_flags: np.ndarray = field(init=False)
    radio_transmission_end_timestamps_ns: np.ndarray = field(init=False)
    last_valid_packet_timestamps_ns: np.ndarray = field(init=False)
    transmitted_packet_counts: np.ndarray = field(init=False)
    delivered_packet_counts: np.ndarray = field(init=False)
    dropped_packet_counts: np.ndarray = field(init=False)
    collided_packet_counts: np.ndarray = field(init=False)

    # --- rf pair matrices, [transmitter_index, receiver_index] -------------
    # Dense rather than sparse: at N=32 a float64 (N, N) matrix is 8 KiB and sits
    # in L1, so a sparse structure would buy an indirection in the innermost loop
    # for no saving at all.
    pair_slant_ranges_meters: np.ndarray = field(init=False)
    pair_propagation_delays_ns: np.ndarray = field(init=False)
    pair_free_space_path_losses_db: np.ndarray = field(init=False)
    pair_antenna_gains_db: np.ndarray = field(init=False)
    pair_fading_attenuations_db: np.ndarray = field(init=False)
    pair_fading_filter_states_db: np.ndarray = field(init=False)
    pair_received_powers_dbm: np.ndarray = field(init=False)
    pair_signal_to_noise_ratios_db: np.ndarray = field(init=False)
    pair_signal_to_noise_margins_db: np.ndarray = field(init=False)
    pair_sensitivity_margins_db: np.ndarray = field(init=False)
    pair_packet_error_probabilities_fractions: np.ndarray = field(init=False)
    pair_packet_drop_cause_codes: np.ndarray = field(init=False)
    is_link_eligible_flags: np.ndarray = field(init=False)
    link_quality_matrix_db: np.ndarray = field(init=False)

    # --- rf receiver state and interference --------------------------------
    receiver_thermal_noise_floors_dbm: np.ndarray = field(init=False)
    receiver_aggregate_noise_floors_dbm: np.ndarray = field(init=False)
    receiver_interference_contributions_dbm: np.ndarray = field(init=False)
    interference_emitter_positions_meters: np.ndarray = field(init=False)
    interference_emitter_transmit_powers_dbm: np.ndarray = field(init=False)
    interference_emitter_bandwidths_hz: np.ndarray = field(init=False)
    interference_emitter_spectral_densities_dbm_per_hz: np.ndarray = field(init=False)
    is_interference_emitter_active_flags: np.ndarray = field(init=False)

    # --- link ladder -------------------------------------------------------
    spreading_factor_indices: np.ndarray = field(init=False)
    channel_bandwidth_indices: np.ndarray = field(init=False)
    link_ladder_rung_indices: np.ndarray = field(init=False)
    frame_layout_codes: np.ndarray = field(init=False)
    link_ladder_dwell_start_timestamps_ns: np.ndarray = field(init=False)

    # --- local clock, true state and estimate ------------------------------
    local_clock_offsets_ns: np.ndarray = field(init=False)
    local_clock_skews_ppm: np.ndarray = field(init=False)
    local_clock_skew_random_walk_states_ppm: np.ndarray = field(init=False)
    local_clock_tick_quantisation_ns: np.ndarray = field(init=False)
    transceiver_turnaround_delays_ns: np.ndarray = field(init=False)
    clock_synchronization_state_codes: np.ndarray = field(init=False)
    clock_last_synchronization_timestamps_ns: np.ndarray = field(init=False)
    clock_estimated_offsets_ns: np.ndarray = field(init=False)
    clock_estimated_skews_ppm: np.ndarray = field(init=False)
    clock_synchronization_retry_counts: np.ndarray = field(init=False)
    clock_holdover_entry_timestamps_ns: np.ndarray = field(init=False)
    clock_acquisition_beacon_counts: np.ndarray = field(init=False)
    clock_acquisition_baseline_start_timestamps_ns: np.ndarray = field(init=False)

    # --- assignment --------------------------------------------------------
    assigned_waypoint_identifiers: np.ndarray = field(init=False)

    # --- run-wide semantic error tallies, indexed by SEMANTIC_ERROR_CODE_ORDINALS -
    semantic_error_counts: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        capacity = self.drone_capacity_counts
        if capacity <= 0:
            raise ValueError("drone_capacity_counts must be positive")

        self.entity_generation_counts = allocate_cache_aligned_array(capacity, np.uint32)
        self.is_slot_occupied_flags = allocate_cache_aligned_array(capacity, np.uint8)
        self.is_alive_flags = allocate_cache_aligned_array(capacity, np.uint8)
        self.free_slot_indices = allocate_cache_aligned_array(capacity, np.int32)
        self.free_slot_count_counts = allocate_cache_aligned_array(1, np.int32)
        self.active_drone_count_counts = allocate_cache_aligned_array(1, np.int32)
        self.entity_spawn_timestamps_ns = allocate_cache_aligned_array(capacity, np.int64)
        self.entity_termination_timestamps_ns = allocate_cache_aligned_array(capacity, np.int64)

        self.drone_positions_meters = allocate_cache_aligned_array((capacity, 3), np.float64)
        self.drone_velocities_mps = allocate_cache_aligned_array((capacity, 3), np.float64)
        self.drone_accelerations_mps2 = allocate_cache_aligned_array((capacity, 3), np.float64)
        self.commanded_velocities_mps = allocate_cache_aligned_array((capacity, 3), np.float64)
        self.acceleration_time_constants_seconds = allocate_cache_aligned_array(
            capacity, np.float64
        )
        self.maximum_speeds_mps = allocate_cache_aligned_array(capacity, np.float64)
        self.maximum_accelerations_mps2 = allocate_cache_aligned_array(capacity, np.float64)
        self.drone_collision_radii_meters = allocate_cache_aligned_array(capacity, np.float64)
        self.height_above_ground_meters = allocate_cache_aligned_array(capacity, np.float64)
        self.control_accelerations_mps2 = allocate_cache_aligned_array((capacity, 3), np.float64)
        self.wind_velocities_mps = allocate_cache_aligned_array((capacity, 3), np.float64)

        self.drone_orientation_quaternions = allocate_cache_aligned_array(
            (capacity, 4), np.float64
        )
        self.drone_heading_quaternions = allocate_cache_aligned_array((capacity, 4), np.float64)
        self.drone_angular_rates_radps = allocate_cache_aligned_array((capacity, 3), np.float64)
        self.thrust_specific_force_magnitudes_mps2 = allocate_cache_aligned_array(
            capacity, np.float64
        )

        self.battery_state_of_charge_fractions = allocate_cache_aligned_array(capacity, np.float64)
        self.battery_terminal_voltages_volts = allocate_cache_aligned_array(capacity, np.float64)
        self.battery_currents_amperes = allocate_cache_aligned_array(capacity, np.float64)
        self.electrical_power_demands_watts = allocate_cache_aligned_array(capacity, np.float64)
        self.battery_delivered_energies_joules = allocate_cache_aligned_array(capacity, np.float64)
        self.battery_undervoltage_start_timestamps_ns = allocate_cache_aligned_array(
            capacity, np.int64
        )
        self.is_battery_depleted_flags = allocate_cache_aligned_array(capacity, np.uint8)
        self.battery_power_limit_exceeded_counts = allocate_cache_aligned_array(capacity, np.int64)

        self.board_temperatures_celsius = allocate_cache_aligned_array(capacity, np.float64)
        self.board_dissipated_powers_watts = allocate_cache_aligned_array(capacity, np.float64)
        self.is_compute_thermally_throttled_flags = allocate_cache_aligned_array(
            capacity, np.uint8
        )

        slot_capacity = self.slot_capacity_counts
        emitter_capacity = self.interference_emitter_capacity_counts

        self.slot_owner_drone_identifiers = allocate_cache_aligned_array(slot_capacity, np.int32)
        self.slot_start_offsets_ns = allocate_cache_aligned_array(slot_capacity, np.int64)
        self.slot_transmission_start_timestamps_ns = allocate_cache_aligned_array(
            slot_capacity, np.int64
        )
        self.slot_time_on_air_ns = allocate_cache_aligned_array(slot_capacity, np.int64)
        self.is_slot_contended_flags = allocate_cache_aligned_array(slot_capacity, np.uint8)
        self.slot_capture_winner_identifiers = allocate_cache_aligned_array(
            slot_capacity, np.int32
        )
        self.is_transmitting_flags = allocate_cache_aligned_array(capacity, np.uint8)
        self.can_transmit_packet_flags = allocate_cache_aligned_array(capacity, np.uint8)
        self.radio_transmission_end_timestamps_ns = allocate_cache_aligned_array(
            capacity, np.int64
        )
        self.last_valid_packet_timestamps_ns = allocate_cache_aligned_array(capacity, np.int64)
        self.transmitted_packet_counts = allocate_cache_aligned_array(capacity, np.int64)
        self.delivered_packet_counts = allocate_cache_aligned_array(capacity, np.int64)
        self.dropped_packet_counts = allocate_cache_aligned_array(capacity, np.int64)
        self.collided_packet_counts = allocate_cache_aligned_array(capacity, np.int64)

        pair_shape = (capacity, capacity)
        self.pair_slant_ranges_meters = allocate_cache_aligned_array(pair_shape, np.float64)
        self.pair_propagation_delays_ns = allocate_cache_aligned_array(pair_shape, np.int64)
        self.pair_free_space_path_losses_db = allocate_cache_aligned_array(pair_shape, np.float64)
        self.pair_antenna_gains_db = allocate_cache_aligned_array(pair_shape, np.float64)
        self.pair_fading_attenuations_db = allocate_cache_aligned_array(pair_shape, np.float64)
        self.pair_fading_filter_states_db = allocate_cache_aligned_array(pair_shape, np.float64)
        self.pair_received_powers_dbm = allocate_cache_aligned_array(pair_shape, np.float64)
        self.pair_signal_to_noise_ratios_db = allocate_cache_aligned_array(pair_shape, np.float64)
        self.pair_signal_to_noise_margins_db = allocate_cache_aligned_array(
            pair_shape, np.float64
        )
        self.pair_sensitivity_margins_db = allocate_cache_aligned_array(pair_shape, np.float64)
        self.pair_packet_error_probabilities_fractions = allocate_cache_aligned_array(
            pair_shape, np.float64
        )
        self.pair_packet_drop_cause_codes = allocate_cache_aligned_array(pair_shape, np.uint8)
        self.is_link_eligible_flags = allocate_cache_aligned_array(pair_shape, np.uint8)
        self.link_quality_matrix_db = allocate_cache_aligned_array(pair_shape, np.float32)

        self.receiver_thermal_noise_floors_dbm = allocate_cache_aligned_array(
            capacity, np.float64
        )
        self.receiver_aggregate_noise_floors_dbm = allocate_cache_aligned_array(
            capacity, np.float64
        )
        self.receiver_interference_contributions_dbm = allocate_cache_aligned_array(
            (capacity, emitter_capacity), np.float64
        )
        self.interference_emitter_positions_meters = allocate_cache_aligned_array(
            (emitter_capacity, 3), np.float64
        )
        self.interference_emitter_transmit_powers_dbm = allocate_cache_aligned_array(
            emitter_capacity, np.float64
        )
        self.interference_emitter_bandwidths_hz = allocate_cache_aligned_array(
            emitter_capacity, np.float64
        )
        self.interference_emitter_spectral_densities_dbm_per_hz = allocate_cache_aligned_array(
            emitter_capacity, np.float64
        )
        self.is_interference_emitter_active_flags = allocate_cache_aligned_array(
            emitter_capacity, np.uint8
        )

        self.spreading_factor_indices = allocate_cache_aligned_array(capacity, np.uint8)
        self.channel_bandwidth_indices = allocate_cache_aligned_array(capacity, np.uint8)
        self.link_ladder_rung_indices = allocate_cache_aligned_array(capacity, np.uint8)
        self.frame_layout_codes = allocate_cache_aligned_array(capacity, np.uint8)
        self.link_ladder_dwell_start_timestamps_ns = allocate_cache_aligned_array(
            capacity, np.int64
        )

        self.local_clock_offsets_ns = allocate_cache_aligned_array(capacity, np.int64)
        self.local_clock_skews_ppm = allocate_cache_aligned_array(capacity, np.float64)
        self.local_clock_skew_random_walk_states_ppm = allocate_cache_aligned_array(
            capacity, np.float64
        )
        self.local_clock_tick_quantisation_ns = allocate_cache_aligned_array(capacity, np.int64)
        self.transceiver_turnaround_delays_ns = allocate_cache_aligned_array(capacity, np.int64)
        self.clock_synchronization_state_codes = allocate_cache_aligned_array(capacity, np.uint8)
        self.clock_last_synchronization_timestamps_ns = allocate_cache_aligned_array(
            capacity, np.int64
        )
        self.clock_estimated_offsets_ns = allocate_cache_aligned_array(capacity, np.int64)
        self.clock_estimated_skews_ppm = allocate_cache_aligned_array(capacity, np.float64)
        self.clock_synchronization_retry_counts = allocate_cache_aligned_array(capacity, np.int32)
        self.clock_holdover_entry_timestamps_ns = allocate_cache_aligned_array(capacity, np.int64)
        self.clock_acquisition_beacon_counts = allocate_cache_aligned_array(capacity, np.int32)
        self.clock_acquisition_baseline_start_timestamps_ns = allocate_cache_aligned_array(
            capacity, np.int64
        )

        self.assigned_waypoint_identifiers = allocate_cache_aligned_array(capacity, np.int32)
        self.semantic_error_counts = allocate_cache_aligned_array(
            SEMANTIC_ERROR_CODE_COUNTS, np.int64
        )

        self.reset()

    # --- lifecycle ---------------------------------------------------------
    def reset(self) -> None:
        """Return every buffer to its run-start state. Allocates nothing."""
        for buffer in self.iter_component_buffers():
            buffer.fill(0)
        # Identity attitude, not zero: a zero quaternion is not a rotation.
        self.drone_orientation_quaternions[:, 0] = 1.0
        self.drone_heading_quaternions[:, 0] = 1.0
        self.battery_undervoltage_start_timestamps_ns.fill(UNDERVOLTAGE_NOT_ACTIVE_TIMESTAMP_NS)
        self.entity_termination_timestamps_ns.fill(-1)
        self.assigned_waypoint_identifiers.fill(UNASSIGNED_WAYPOINT_IDENTIFIER)
        self.slot_owner_drone_identifiers.fill(-1)
        # -1, not 0: slot 0 is a valid winner, so zero would read as "node 0 won
        # every uncontended slot".
        self.slot_capture_winner_identifiers.fill(NO_CAPTURE_WINNER_IDENTIFIER)
        self.clock_last_synchronization_timestamps_ns.fill(NEVER_SYNCHRONIZED_TIMESTAMP_NS)
        self.clock_holdover_entry_timestamps_ns.fill(NEVER_SYNCHRONIZED_TIMESTAMP_NS)
        self.clock_acquisition_baseline_start_timestamps_ns.fill(
            NEVER_SYNCHRONIZED_TIMESTAMP_NS
        )
        # Every node starts on rung 0, which is the nominal 12.5 ms layout.
        nominal_rung = LINK_LADDER_RUNGS[NOMINAL_LINK_LADDER_RUNG_INDEX]
        self.spreading_factor_indices.fill(nominal_rung.spreading_factor)
        self.channel_bandwidth_indices.fill(
            resolve_channel_bandwidth_index(nominal_rung.channel_bandwidth_hz)
        )
        self.link_ladder_rung_indices.fill(NOMINAL_LINK_LADDER_RUNG_INDEX)
        self.frame_layout_codes.fill(int(FrameLayout.NOMINAL_FRAME_LAYOUT))
        self.local_clock_tick_quantisation_ns.fill(CRYSTAL_TICK_QUANTISATION_NS)
        self.transceiver_turnaround_delays_ns.fill(TRANSCEIVER_TURNAROUND_DELAY_BOUNDS_NS[0])
        # Free list is a lifo, so fill it in reverse to hand out slot 0 first.
        capacity = self.drone_capacity_counts
        for position in range(capacity):
            self.free_slot_indices[position] = capacity - 1 - position
        self.free_slot_count_counts[0] = capacity
        self.active_drone_count_counts[0] = 0

    def spawn_drone(
        self,
        spawn_timestamp_ns: int,
        position_meters: tuple[float, float, float] = (0.0, 0.0, 0.0),
        acceleration_time_constant_seconds: float = 0.30,
        maximum_speed_mps: float = 20.0,
        maximum_acceleration_mps2: float = 8.0,
        collision_radius_meters: float = 0.35,
        local_clock_offset_ns: int = 0,
        local_clock_skew_ppm: float = 0.0,
        board_temperature_celsius: float = DEFAULT_AMBIENT_TEMPERATURE_CELSIUS,
    ) -> EntityHandle:
        """Claim a free slot and return its generation-checked handle."""
        if self.free_slot_count_counts[0] <= 0:
            raise SimulationError(
                SemanticErrorCode.ERR_SCENARIO_CAPACITY_EXCEEDED,
                "no free entity slot remains",
                {"drone_capacity_counts": self.drone_capacity_counts},
            )
        self.free_slot_count_counts[0] -= 1
        slot_index = int(self.free_slot_indices[self.free_slot_count_counts[0]])

        self.is_slot_occupied_flags[slot_index] = 1
        self.is_alive_flags[slot_index] = 1
        self.entity_spawn_timestamps_ns[slot_index] = spawn_timestamp_ns
        self.entity_termination_timestamps_ns[slot_index] = -1
        self.drone_positions_meters[slot_index, :] = position_meters
        self.drone_velocities_mps[slot_index, :] = 0.0
        self.drone_accelerations_mps2[slot_index, :] = 0.0
        self.commanded_velocities_mps[slot_index, :] = 0.0
        self.drone_orientation_quaternions[slot_index, :] = (1.0, 0.0, 0.0, 0.0)
        self.drone_heading_quaternions[slot_index, :] = (1.0, 0.0, 0.0, 0.0)
        self.drone_angular_rates_radps[slot_index, :] = 0.0
        self.control_accelerations_mps2[slot_index, :] = 0.0
        self.wind_velocities_mps[slot_index, :] = 0.0
        self.thrust_specific_force_magnitudes_mps2[slot_index] = 0.0

        # A fresh node takes off on a full pack with its board at ambient.
        self.battery_state_of_charge_fractions[slot_index] = 1.0
        self.battery_terminal_voltages_volts[slot_index] = 0.0
        self.battery_currents_amperes[slot_index] = 0.0
        self.electrical_power_demands_watts[slot_index] = 0.0
        self.battery_delivered_energies_joules[slot_index] = 0.0
        self.battery_undervoltage_start_timestamps_ns[slot_index] = (
            UNDERVOLTAGE_NOT_ACTIVE_TIMESTAMP_NS
        )
        self.is_battery_depleted_flags[slot_index] = 0
        self.battery_power_limit_exceeded_counts[slot_index] = 0
        self.board_temperatures_celsius[slot_index] = board_temperature_celsius
        self.board_dissipated_powers_watts[slot_index] = 0.0
        self.is_compute_thermally_throttled_flags[slot_index] = 0
        self.acceleration_time_constants_seconds[slot_index] = acceleration_time_constant_seconds
        self.maximum_speeds_mps[slot_index] = maximum_speed_mps
        self.maximum_accelerations_mps2[slot_index] = maximum_acceleration_mps2
        self.drone_collision_radii_meters[slot_index] = collision_radius_meters

        # A recycled slot must not inherit the previous occupant's radio or clock
        # state, so these are restored to their run-start values explicitly rather
        # than left to whatever the released node last wrote.
        nominal_rung = LINK_LADDER_RUNGS[NOMINAL_LINK_LADDER_RUNG_INDEX]
        self.spreading_factor_indices[slot_index] = nominal_rung.spreading_factor
        self.channel_bandwidth_indices[slot_index] = resolve_channel_bandwidth_index(
            nominal_rung.channel_bandwidth_hz
        )
        self.link_ladder_rung_indices[slot_index] = NOMINAL_LINK_LADDER_RUNG_INDEX
        self.frame_layout_codes[slot_index] = int(FrameLayout.NOMINAL_FRAME_LAYOUT)
        self.link_ladder_dwell_start_timestamps_ns[slot_index] = spawn_timestamp_ns
        self.is_transmitting_flags[slot_index] = 0
        self.can_transmit_packet_flags[slot_index] = 0
        self.radio_transmission_end_timestamps_ns[slot_index] = spawn_timestamp_ns
        self.last_valid_packet_timestamps_ns[slot_index] = spawn_timestamp_ns
        self.local_clock_offsets_ns[slot_index] = local_clock_offset_ns
        self.local_clock_skews_ppm[slot_index] = local_clock_skew_ppm
        self.local_clock_skew_random_walk_states_ppm[slot_index] = 0.0
        self.local_clock_tick_quantisation_ns[slot_index] = CRYSTAL_TICK_QUANTISATION_NS
        self.transceiver_turnaround_delays_ns[slot_index] = TRANSCEIVER_TURNAROUND_DELAY_BOUNDS_NS[
            0
        ]
        self.clock_synchronization_state_codes[slot_index] = int(
            ClockSynchronizationState.UNSYNCHRONIZED
        )
        self.clock_last_synchronization_timestamps_ns[slot_index] = (
            NEVER_SYNCHRONIZED_TIMESTAMP_NS
        )
        self.clock_holdover_entry_timestamps_ns[slot_index] = NEVER_SYNCHRONIZED_TIMESTAMP_NS
        self.clock_acquisition_baseline_start_timestamps_ns[slot_index] = (
            NEVER_SYNCHRONIZED_TIMESTAMP_NS
        )
        self.clock_acquisition_beacon_counts[slot_index] = 0
        self.clock_synchronization_retry_counts[slot_index] = 0
        self.clock_estimated_offsets_ns[slot_index] = 0
        self.clock_estimated_skews_ppm[slot_index] = 0.0

        if slot_index + 1 > self.active_drone_count_counts[0]:
            self.active_drone_count_counts[0] = slot_index + 1
        return EntityHandle(slot_index, int(self.entity_generation_counts[slot_index]))

    def release_drone(self, handle: EntityHandle, termination_timestamp_ns: int) -> None:
        """Mark a node removed and recycle its slot, bumping the generation count."""
        slot_index = self.resolve_entity_handle(handle)
        self.is_alive_flags[slot_index] = 0
        self.is_slot_occupied_flags[slot_index] = 0
        self.entity_termination_timestamps_ns[slot_index] = termination_timestamp_ns
        self.entity_generation_counts[slot_index] += 1
        self.free_slot_indices[self.free_slot_count_counts[0]] = slot_index
        self.free_slot_count_counts[0] += 1

    def resolve_entity_handle(self, handle: EntityHandle) -> int:
        """Translate a handle to a slot index, or raise if the generation has moved on."""
        if not 0 <= handle.slot_index < self.drone_capacity_counts:
            raise SimulationError(
                SemanticErrorCode.ERR_ENTITY_HANDLE_STALE,
                "handle slot index is outside capacity",
                {"slot_index": handle.slot_index},
            )
        actual_generation = int(self.entity_generation_counts[handle.slot_index])
        if actual_generation != handle.entity_generation_count:
            raise SimulationError(
                SemanticErrorCode.ERR_ENTITY_HANDLE_STALE,
                "handle generation does not match the live slot, so the node was recycled",
                {
                    "slot_index": handle.slot_index,
                    "handle_generation": handle.entity_generation_count,
                    "actual_generation": actual_generation,
                },
            )
        return handle.slot_index

    # --- introspection -----------------------------------------------------
    def iter_component_buffers(self):
        """Every owned buffer, in a stable declaration order.

        The order is stable because the determinism tests hash the concatenation of
        these buffers, and a reordering would change the digest without changing
        any result.
        """
        for buffer_name in self.component_buffer_names():
            yield getattr(self, buffer_name)

    @staticmethod
    def component_buffer_names() -> tuple[str, ...]:
        """The declaration-ordered names of every owned buffer."""
        return (
            "entity_generation_counts",
            "is_slot_occupied_flags",
            "is_alive_flags",
            "free_slot_indices",
            "free_slot_count_counts",
            "active_drone_count_counts",
            "entity_spawn_timestamps_ns",
            "entity_termination_timestamps_ns",
            "drone_positions_meters",
            "drone_velocities_mps",
            "drone_accelerations_mps2",
            "commanded_velocities_mps",
            "acceleration_time_constants_seconds",
            "maximum_speeds_mps",
            "maximum_accelerations_mps2",
            "drone_collision_radii_meters",
            "height_above_ground_meters",
            "control_accelerations_mps2",
            "wind_velocities_mps",
            "drone_orientation_quaternions",
            "drone_heading_quaternions",
            "drone_angular_rates_radps",
            "thrust_specific_force_magnitudes_mps2",
            "battery_state_of_charge_fractions",
            "battery_terminal_voltages_volts",
            "battery_currents_amperes",
            "electrical_power_demands_watts",
            "battery_delivered_energies_joules",
            "battery_undervoltage_start_timestamps_ns",
            "is_battery_depleted_flags",
            "battery_power_limit_exceeded_counts",
            "board_temperatures_celsius",
            "board_dissipated_powers_watts",
            "is_compute_thermally_throttled_flags",
            "slot_owner_drone_identifiers",
            "slot_start_offsets_ns",
            "slot_transmission_start_timestamps_ns",
            "slot_time_on_air_ns",
            "is_slot_contended_flags",
            "slot_capture_winner_identifiers",
            "is_transmitting_flags",
            "can_transmit_packet_flags",
            "radio_transmission_end_timestamps_ns",
            "last_valid_packet_timestamps_ns",
            "transmitted_packet_counts",
            "delivered_packet_counts",
            "dropped_packet_counts",
            "collided_packet_counts",
            "pair_slant_ranges_meters",
            "pair_propagation_delays_ns",
            "pair_free_space_path_losses_db",
            "pair_antenna_gains_db",
            "pair_fading_attenuations_db",
            "pair_fading_filter_states_db",
            "pair_received_powers_dbm",
            "pair_signal_to_noise_ratios_db",
            "pair_signal_to_noise_margins_db",
            "pair_sensitivity_margins_db",
            "pair_packet_error_probabilities_fractions",
            "pair_packet_drop_cause_codes",
            "is_link_eligible_flags",
            "link_quality_matrix_db",
            "receiver_thermal_noise_floors_dbm",
            "receiver_aggregate_noise_floors_dbm",
            "receiver_interference_contributions_dbm",
            "interference_emitter_positions_meters",
            "interference_emitter_transmit_powers_dbm",
            "interference_emitter_bandwidths_hz",
            "interference_emitter_spectral_densities_dbm_per_hz",
            "is_interference_emitter_active_flags",
            "spreading_factor_indices",
            "channel_bandwidth_indices",
            "link_ladder_rung_indices",
            "frame_layout_codes",
            "link_ladder_dwell_start_timestamps_ns",
            "local_clock_offsets_ns",
            "local_clock_skews_ppm",
            "local_clock_skew_random_walk_states_ppm",
            "local_clock_tick_quantisation_ns",
            "transceiver_turnaround_delays_ns",
            "clock_synchronization_state_codes",
            "clock_last_synchronization_timestamps_ns",
            "clock_estimated_offsets_ns",
            "clock_estimated_skews_ppm",
            "clock_synchronization_retry_counts",
            "clock_holdover_entry_timestamps_ns",
            "clock_acquisition_beacon_counts",
            "clock_acquisition_baseline_start_timestamps_ns",
            "assigned_waypoint_identifiers",
            "semantic_error_counts",
        )

    def compute_state_digest_bytes(self) -> bytes:
        """A byte image of the whole registry, for bit-exactness comparison."""
        return b"".join(
            np.ascontiguousarray(buffer).tobytes() for buffer in self.iter_component_buffers()
        )


def build_registry_with_formation(
    drone_count_counts: int,
    spawn_timestamp_ns: int = 0,
    formation_spacing_meters: float = 10.0,
    drone_capacity_counts: int = DRONE_CAPACITY_COUNTS,
) -> EntityComponentRegistry:
    """A registry populated with a deterministic line formation.

    Placement is arithmetic, not random, so a test that changes the swarm size does
    not also change every initial condition.
    """
    validate_capacity(drone_count_counts, drone_capacity_counts, "drone_capacity_counts")
    registry = EntityComponentRegistry(drone_capacity_counts=drone_capacity_counts)
    for drone_index in range(drone_count_counts):
        registry.spawn_drone(
            spawn_timestamp_ns=spawn_timestamp_ns,
            position_meters=(drone_index * formation_spacing_meters, 0.0, -50.0),
        )
    for slot_index in range(drone_count_counts):
        registry.slot_owner_drone_identifiers[slot_index] = slot_index
    return registry
