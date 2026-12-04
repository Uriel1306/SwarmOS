"""``execute_simulation_frame`` - the only boundary Python crosses.

One frame is 25 base ticks, which is one 12.5 ms tdma slot. Within a base tick the
lanes fire in ordinal-priority order taken from ``BaseTickLattice``, never in
registration order, so the schedule is a property of the lattice table rather than
of this file's control flow: ``_LANE_HANDLERS`` maps a lane name to its work and
nothing else.

The kinematics, attitude, battery, board-thermal and radio lanes are live. The radio
lane runs the whole rf chain once per frame boundary:

    true clocks -> sync machine -> link ladder -> link budget -> noise floor
    -> packet margins -> slot arbitration -> delivery -> beacon bookkeeping

Transmission is gated on ``can_transmit_packet_flags``, which the sync machine
derives from its state, so a node whose *projected* clock error has reached half
the guard band cannot transmit at all. The sensor and assignment lanes are named
no-ops until Slices 3A.2 and 3B.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from swarmos.domain.constants import (
    BASE_TICK_PERIOD_NS,
    BASE_TICKS_PER_FRAME,
    FRAME_PERIOD_NS,
    LONG_RANGE_SLOT_PERIOD_NS,
    TDMA_SLOT_PERIOD_NS,
    CadenceLane,
)
from swarmos.domain.environment_parameters import CALM_WIND_FIELD, WindFieldParameters
from swarmos.domain.errors import SEMANTIC_ERROR_CODE_ORDINALS, SemanticErrorCode
from swarmos.domain.link_ladder import FrameLayout
from swarmos.domain.parameter_tables import DEFAULT_PARAMETER_TABLE_SET, ParameterTableSet
from swarmos.domain.vehicle_configuration import (
    BATTERY_UNDERVOLTAGE_DEBOUNCE_NS,
    BOARD_THROTTLE_RECOVERY_TEMPERATURE_CELSIUS,
    BOARD_THROTTLE_TEMPERATURE_CELSIUS,
    STANDARD_GRAVITY_MPS2,
    VehicleConfiguration,
)
from swarmos.engine.kernels.battery_model import integrate_battery_discharge
from swarmos.engine.kernels.board_thermal_model import advance_board_temperatures
from swarmos.engine.kernels.link_ladder_transition import (
    advance_link_ladder,
    apply_rung_airtime_to_slots,
    resolve_active_frame_layout_code,
)
from swarmos.engine.kernels.local_clock_model import (
    advance_true_local_clocks,
    evaluate_clock_synchronization_state,
    record_beacon_reception,
)
from swarmos.engine.kernels.point_mass_integration import (
    propagate_orientation_quaternion,
    step_point_mass_integrator,
)
from swarmos.engine.kernels.rf_interference import compute_noise_environment
from swarmos.engine.kernels.rf_link_budget import (
    ANTENNA_PEAK_GAIN_DBI,
    FREE_SPACE_PATH_LOSS_CONSTANT_DB,
    compute_link_budget,
)
from swarmos.engine.kernels.rf_packet_outcome import (
    compute_packet_outcomes,
    record_collision_losses,
    resolve_packet_delivery,
)
from swarmos.engine.kernels.tdma_slot_arbitration import arbitrate_frame_slots
from swarmos.engine.kernels.thrust_attitude_coupling import resolve_thrust_attitude
from swarmos.engine.kernels.wind_field import sample_curl_wind_velocities
from swarmos.engine.random.counter_based_random_streams import (
    RandomStreamIdentifier,
    SimulationSeedSpecification,
    sample_standard_normal,
)
from swarmos.engine.registry.entity_component_registry import EntityComponentRegistry
from swarmos.engine.time.base_tick_lattice import DEFAULT_BASE_TICK_LATTICE, BaseTickLattice
from swarmos.engine.time.nanosecond_master_clock import NanosecondMasterClock

#: Amplitude of the command perturbation, in metres per second. This stands in for
#: the command path that arrives in Slice 3B. Its purpose is to make the determinism
#: test meaningful: without a per-entity random input, bit exactness would prove
#: only that arithmetic is arithmetic.
COMMAND_JITTER_AMPLITUDE_MPS: float = 0.5

#: Frames per tdma slot in each layout. The long-range slot spans 80 frames, and only
#: the frame that opens it may start a transmission.
FRAMES_PER_SLOT_BY_LAYOUT: dict[int, int] = {
    int(FrameLayout.NOMINAL_FRAME_LAYOUT): TDMA_SLOT_PERIOD_NS // FRAME_PERIOD_NS,
    int(FrameLayout.LONG_RANGE_FRAME_LAYOUT): LONG_RANGE_SLOT_PERIOD_NS // FRAME_PERIOD_NS,
}

_FRAME_DURATION_SECONDS: float = FRAME_PERIOD_NS * 1.0e-9


@dataclass(frozen=True, eq=False)
class FrameExecutionContext:
    """Everything a frame reads that is not registry state. Immutable for the run."""

    vehicle: VehicleConfiguration
    wind_field: WindFieldParameters = CALM_WIND_FIELD
    parameter_tables: ParameterTableSet = DEFAULT_PARAMETER_TABLE_SET


@dataclass(frozen=True)
class FrameCursor:
    """Which frame is executing, for the handlers that draw from the rng."""

    global_seed: int
    frame_index: int
    drone_count_counts: int


LaneHandler = Callable[
    [EntityComponentRegistry, FrameExecutionContext, FrameCursor, int, float], None
]


def record_semantic_error_counts(
    registry: EntityComponentRegistry, code: SemanticErrorCode, counts: int
) -> None:
    """Add to the run-wide tally buffer. COUNT and DEGRADE codes never raise."""
    registry.semantic_error_counts[SEMANTIC_ERROR_CODE_ORDINALS[code]] += counts


# --- scheduling --------------------------------------------------------------
def resolve_tdma_slot_owner(slot_index: int, drone_count_counts: int) -> int:
    """Which node owns a slot. Round robin, one slot per node per cycle."""
    if drone_count_counts <= 0:
        return -1
    return slot_index % drone_count_counts


def resolve_scheduled_slot_owner(
    registry: EntityComponentRegistry, frame_index: int, drone_count_counts: int
) -> int:
    """The owner of the slot this frame opens, or -1 if the frame opens none."""
    layout_code = resolve_active_frame_layout_code(registry, drone_count_counts)
    frames_per_slot = FRAMES_PER_SLOT_BY_LAYOUT[layout_code]
    if frame_index % frames_per_slot != 0:
        return -1
    return resolve_tdma_slot_owner(frame_index // frames_per_slot, drone_count_counts)


def apply_deterministic_command_jitter(
    registry: EntityComponentRegistry,
    seed_specification: SimulationSeedSpecification,
    frame_index: int,
    drone_count_counts: int,
    jitter_workspace: np.ndarray,
) -> None:
    """Perturb each node's commanded velocity from its own counter-based stream.

    The draw is keyed on ``(global_seed, stream, frame_index, entity_id)``, so it
    does not depend on the order in which nodes are visited.
    """
    for drone_index in range(drone_count_counts):
        if registry.is_alive_flags[drone_index] == 0:
            continue
        for component_index in range(3):
            jitter_workspace[component_index] = sample_standard_normal(
                seed_specification.global_seed,
                int(RandomStreamIdentifier.COMMAND_JITTER),
                frame_index,
                drone_index,
                component_index,
            )
        registry.commanded_velocities_mps[drone_index, 0] = (
            COMMAND_JITTER_AMPLITUDE_MPS * jitter_workspace[0]
        )
        registry.commanded_velocities_mps[drone_index, 1] = (
            COMMAND_JITTER_AMPLITUDE_MPS * jitter_workspace[1]
        )
        # Vertical command stays zero, so altitude changes only by design.
        registry.commanded_velocities_mps[drone_index, 2] = 0.0


# --- radio -------------------------------------------------------------------
def _record_beacon_receptions(
    registry: EntityComponentRegistry, transmitter_index: int, reception_timestamp_ns: int,
    drone_count_counts: int,
) -> None:
    """Every receiver that got this packet just heard a timing beacon."""
    for receiver_index in range(drone_count_counts):
        if receiver_index == transmitter_index or registry.is_alive_flags[receiver_index] == 0:
            continue
        if int(registry.last_valid_packet_timestamps_ns[receiver_index]) == reception_timestamp_ns:
            record_beacon_reception(registry, receiver_index, reception_timestamp_ns)


def broadcast_scheduled_slot(
    registry: EntityComponentRegistry, cursor: FrameCursor, timestamp_ns: int
) -> int:
    """Open this frame's slot if its owner may transmit. Returns the transmitter or -1."""
    drone_count_counts = cursor.drone_count_counts
    registry.is_transmitting_flags.fill(0)
    owner_index = resolve_scheduled_slot_owner(registry, cursor.frame_index, drone_count_counts)
    if owner_index < 0 or registry.is_alive_flags[owner_index] == 0:
        return -1
    if registry.can_transmit_packet_flags[owner_index] == 0:
        return -1  # the clock machine has inhibited this node: no transmission at all

    registry.slot_owner_drone_identifiers.fill(-1)
    registry.slot_owner_drone_identifiers[0] = owner_index
    registry.slot_start_offsets_ns[0] = timestamp_ns
    apply_rung_airtime_to_slots(registry, 1, drone_count_counts)
    collision_counts = arbitrate_frame_slots(registry, 1)
    record_semantic_error_counts(registry, SemanticErrorCode.ERR_TDMA_SLOT_COLLISION, collision_counts)

    reception_timestamp_ns = timestamp_ns + int(registry.slot_time_on_air_ns[0])
    registry.is_transmitting_flags[owner_index] = 1
    registry.transmitted_packet_counts[owner_index] += 1
    registry.radio_transmission_end_timestamps_ns[owner_index] = reception_timestamp_ns

    is_slot_lost = registry.is_slot_contended_flags[0] == 1 and (
        int(registry.slot_capture_winner_identifiers[0]) != owner_index
    )
    if is_slot_lost:
        record_collision_losses(registry, owner_index)
        return owner_index
    resolve_packet_delivery(
        registry, owner_index, cursor.global_seed, cursor.frame_index, reception_timestamp_ns
    )
    _record_beacon_receptions(registry, owner_index, reception_timestamp_ns, drone_count_counts)
    return owner_index


def execute_radio_frame(
    registry: EntityComponentRegistry,
    context: FrameExecutionContext,
    cursor: FrameCursor,
    timestamp_ns: int,
    _step_duration_seconds: float,
) -> None:
    """The whole rf chain, once per frame boundary, in dependency order."""
    drone_count_counts = cursor.drone_count_counts
    advance_true_local_clocks(
        registry.local_clock_offsets_ns,
        registry.local_clock_skews_ppm,
        registry.local_clock_skew_random_walk_states_ppm,
        registry.is_alive_flags,
        drone_count_counts,
        cursor.global_seed,
        cursor.frame_index,
        _FRAME_DURATION_SECONDS,
    )
    for code, counts in evaluate_clock_synchronization_state(
        registry, timestamp_ns, drone_count_counts
    ).items():
        record_semantic_error_counts(registry, code, counts)
    advance_link_ladder(registry, timestamp_ns, drone_count_counts)
    compute_link_budget(
        registry, cursor.global_seed, cursor.frame_index, context.vehicle.transmit_power_dbm
    )
    compute_noise_environment(
        registry,
        context.parameter_tables.channel_bandwidths_hz,
        FREE_SPACE_PATH_LOSS_CONSTANT_DB,
        ANTENNA_PEAK_GAIN_DBI,
    )
    compute_packet_outcomes(registry, context.parameter_tables)
    broadcast_scheduled_slot(registry, cursor, timestamp_ns)


# --- kinematics, energy, thermal ---------------------------------------------
def execute_kinematics_step(
    registry: EntityComponentRegistry,
    context: FrameExecutionContext,
    cursor: FrameCursor,
    _timestamp_ns: int,
    step_duration_seconds: float,
) -> None:
    """Sample the wind where each drone is, then integrate one RK4 step."""
    wind = context.wind_field
    sample_curl_wind_velocities(
        registry.drone_positions_meters,
        registry.wind_velocities_mps,
        registry.is_alive_flags,
        cursor.drone_count_counts,
        wind.mean_north_velocity_mps,
        wind.mean_east_velocity_mps,
        wind.vortex_amplitude_mps,
        wind.vortex_wavenumber_radians_per_meter,
    )
    step_point_mass_integrator(
        registry.drone_positions_meters,
        registry.drone_velocities_mps,
        registry.drone_accelerations_mps2,
        registry.commanded_velocities_mps,
        registry.acceleration_time_constants_seconds,
        registry.maximum_speeds_mps,
        registry.maximum_accelerations_mps2,
        registry.is_alive_flags,
        cursor.drone_count_counts,
        step_duration_seconds,
        registry.wind_velocities_mps,
        registry.control_accelerations_mps2,
        context.vehicle.aerodynamic_drag_rate_per_second,
    )


def execute_attitude_step(
    registry: EntityComponentRegistry,
    _context: FrameExecutionContext,
    cursor: FrameCursor,
    _timestamp_ns: int,
    step_duration_seconds: float,
) -> None:
    """Heading by the exponential map, then tilt from the thrust it must produce."""
    propagate_orientation_quaternion(
        registry.drone_heading_quaternions,
        registry.drone_angular_rates_radps,
        registry.is_alive_flags,
        cursor.drone_count_counts,
        step_duration_seconds,
    )
    resolve_thrust_attitude(
        registry.control_accelerations_mps2,
        registry.drone_heading_quaternions,
        registry.drone_orientation_quaternions,
        registry.thrust_specific_force_magnitudes_mps2,
        registry.is_alive_flags,
        cursor.drone_count_counts,
        STANDARD_GRAVITY_MPS2,
    )


def execute_battery_step(
    registry: EntityComponentRegistry,
    context: FrameExecutionContext,
    cursor: FrameCursor,
    timestamp_ns: int,
    step_duration_seconds: float,
) -> None:
    vehicle = context.vehicle
    power_limited_counts = integrate_battery_discharge(
        registry.thrust_specific_force_magnitudes_mps2,
        registry.radio_transmission_end_timestamps_ns,
        registry.is_compute_thermally_throttled_flags,
        registry.battery_state_of_charge_fractions,
        registry.battery_terminal_voltages_volts,
        registry.battery_currents_amperes,
        registry.electrical_power_demands_watts,
        registry.battery_delivered_energies_joules,
        registry.battery_undervoltage_start_timestamps_ns,
        registry.is_battery_depleted_flags,
        registry.battery_power_limit_exceeded_counts,
        registry.is_alive_flags,
        cursor.drone_count_counts,
        timestamp_ns,
        step_duration_seconds,
        BATTERY_UNDERVOLTAGE_DEBOUNCE_NS,
        vehicle.pack_open_circuit_voltage_curve_volts,
        vehicle.pack_resistance_ohms,
        vehicle.pack_capacity_coulombs,
        vehicle.pack_cutoff_voltage_volts,
        vehicle.hover_power_watts,
        STANDARD_GRAVITY_MPS2,
        vehicle.compute_nominal_power_watts,
        vehicle.compute_throttled_power_watts,
        vehicle.radio_transmit_power_draw_watts,
        vehicle.radio_receive_power_draw_watts,
    )
    record_semantic_error_counts(
        registry, SemanticErrorCode.ERR_BATTERY_POWER_LIMIT_EXCEEDED, power_limited_counts
    )


def execute_thermal_step(
    registry: EntityComponentRegistry,
    context: FrameExecutionContext,
    cursor: FrameCursor,
    timestamp_ns: int,
    step_duration_seconds: float,
) -> None:
    vehicle = context.vehicle
    newly_throttled_counts = advance_board_temperatures(
        registry.board_temperatures_celsius,
        registry.board_dissipated_powers_watts,
        registry.is_compute_thermally_throttled_flags,
        registry.radio_transmission_end_timestamps_ns,
        registry.is_alive_flags,
        cursor.drone_count_counts,
        timestamp_ns,
        step_duration_seconds,
        vehicle.board_thermal_resistance_kelvin_per_watt,
        vehicle.board_thermal_capacitance_joules_per_kelvin,
        vehicle.ambient_temperature_celsius,
        vehicle.compute_nominal_power_watts,
        vehicle.compute_throttled_power_watts,
        vehicle.radio_transmit_dissipation_watts,
        vehicle.radio_receive_dissipation_watts,
        BOARD_THROTTLE_TEMPERATURE_CELSIUS,
        BOARD_THROTTLE_RECOVERY_TEMPERATURE_CELSIUS,
    )
    record_semantic_error_counts(
        registry, SemanticErrorCode.ERR_COMPUTE_THERMAL_THROTTLED, newly_throttled_counts
    )


#: Lane name -> handler. Lanes absent here are scheduled but have no kernel yet.
_LANE_HANDLERS: dict[str, LaneHandler] = {
    "step_point_mass_integrator": execute_kinematics_step,
    "propagate_orientation_quaternion": execute_attitude_step,
    "integrate_battery_discharge": execute_battery_step,
    "advance_board_thermal_state": execute_thermal_step,
    "advance_tdma_frame_state": execute_radio_frame,
}


def compute_lane_step_duration_seconds(lane: CadenceLane) -> float:
    """A lane's step is its own period. Exact, because periods are whole base ticks."""
    return lane.period_base_ticks * BASE_TICK_PERIOD_NS * 1.0e-9


# --- the frame ---------------------------------------------------------------
def execute_simulation_frame(
    registry: EntityComponentRegistry,
    clock: NanosecondMasterClock,
    seed_specification: SimulationSeedSpecification,
    jitter_workspace: np.ndarray,
    context: FrameExecutionContext,
    lattice: BaseTickLattice = DEFAULT_BASE_TICK_LATTICE,
) -> int:
    """Execute one 12.5 ms frame. Returns the owner of the slot it opened, or -1."""
    cursor = FrameCursor(
        global_seed=seed_specification.global_seed,
        frame_index=clock.current_frame_index,
        drone_count_counts=int(registry.active_drone_count_counts[0]),
    )
    # Commands change only on a frame boundary, never mid-frame.
    apply_deterministic_command_jitter(
        registry, seed_specification, cursor.frame_index, cursor.drone_count_counts,
        jitter_workspace,
    )
    for _ in range(BASE_TICKS_PER_FRAME):
        for lane in lattice.resolve_due_lanes(clock.current_base_tick_index):
            handler = _LANE_HANDLERS.get(lane.lane_name)
            if handler is not None:
                handler(
                    registry, context, cursor, clock.current_timestamp_ns,
                    compute_lane_step_duration_seconds(lane),
                )
        clock.advance_base_tick(1)
    return resolve_scheduled_slot_owner(registry, cursor.frame_index, cursor.drone_count_counts)


def run_simulation_frames(
    registry: EntityComponentRegistry,
    seed_specification: SimulationSeedSpecification,
    frame_counts: int,
    context: FrameExecutionContext,
    clock: NanosecondMasterClock | None = None,
    lattice: BaseTickLattice = DEFAULT_BASE_TICK_LATTICE,
) -> NanosecondMasterClock:
    """Drive a run of whole frames. The stand-in for the use-case layer."""
    seed_specification.validate_covers_catalog()
    resolved_clock = clock if clock is not None else NanosecondMasterClock()
    jitter_workspace = np.zeros(3, dtype=np.float64)
    for _ in range(frame_counts):
        execute_simulation_frame(
            registry, resolved_clock, seed_specification, jitter_workspace, context, lattice
        )
    return resolved_clock


def compute_expected_frame_duration_ns() -> int:
    """One frame is one slot. Stated as code so a constant drift cannot hide."""
    assert BASE_TICKS_PER_FRAME * BASE_TICK_PERIOD_NS == TDMA_SLOT_PERIOD_NS
    return TDMA_SLOT_PERIOD_NS
