"""``execute_simulation_frame`` - the only boundary Python crosses.

One frame is 25 base ticks, which is one 12.5 ms tdma slot. Within a base tick the
lanes fire in ordinal-priority order taken from ``BaseTickLattice``, never in
registration order, so the schedule is a property of the lattice table rather than
of this file's control flow.

Milestone 1 implements the kinematics and scheduling lanes. The sensor, rf,
estimator and assignment lanes are present as named no-ops so the lane order is
established and tested before the physics arrives behind it.
"""

from __future__ import annotations

import numpy as np

from swarmos.domain.constants import (
    BASE_TICK_PERIOD_NS,
    BASE_TICKS_PER_FRAME,
    TDMA_SLOT_PERIOD_NS,
)
from swarmos.engine.kernels.point_mass_integration import (
    propagate_orientation_quaternion,
    step_point_mass_integrator,
)
from swarmos.engine.random.counter_based_random_streams import (
    RandomStreamIdentifier,
    SimulationSeedSpecification,
    sample_standard_normal,
)
from swarmos.engine.registry.entity_component_registry import EntityComponentRegistry
from swarmos.engine.time.base_tick_lattice import DEFAULT_BASE_TICK_LATTICE, BaseTickLattice
from swarmos.engine.time.nanosecond_master_clock import NanosecondMasterClock

#: Integrator step. Exact, because the lane period is in whole base ticks.
_INTEGRATOR_PERIOD_BASE_TICKS: int = 2
_INTEGRATOR_STEP_DURATION_SECONDS: float = (
    _INTEGRATOR_PERIOD_BASE_TICKS * BASE_TICK_PERIOD_NS
) * 1.0e-9

#: Amplitude of the Milestone 1 command perturbation, in metres per second.
#: This stands in for the command path that arrives in Phase 4. Its purpose is to
#: make the determinism test meaningful: without a per-entity random input, bit
#: exactness would prove only that arithmetic is arithmetic.
COMMAND_JITTER_AMPLITUDE_MPS: float = 0.5


def resolve_tdma_slot_owner(frame_index: int, drone_count_counts: int) -> int:
    """Which node owns the slot this frame. Round robin, one slot per node per frame."""
    if drone_count_counts <= 0:
        return -1
    return frame_index % drone_count_counts


def advance_tdma_frame_state(
    registry: EntityComponentRegistry,
    frame_index: int,
    drone_count_counts: int,
) -> int:
    """Rotate slot ownership and publish ``is_transmitting_flags``.

    Milestone 1 has no radio physics: this establishes the schedule, the glow
    field the client renders, and the transmit counter the packet ledger will
    close in Phase 2.
    """
    registry.is_transmitting_flags.fill(0)
    slot_owner_drone_id = resolve_tdma_slot_owner(frame_index, drone_count_counts)
    if slot_owner_drone_id >= 0 and registry.is_alive_flags[slot_owner_drone_id]:
        registry.is_transmitting_flags[slot_owner_drone_id] = 1
        registry.can_transmit_packet_flags[slot_owner_drone_id] = 1
        registry.transmitted_packet_counts[slot_owner_drone_id] += 1
    return slot_owner_drone_id


def apply_deterministic_command_jitter(
    registry: EntityComponentRegistry,
    seed_specification: SimulationSeedSpecification,
    frame_index: int,
    drone_count_counts: int,
    jitter_workspace: np.ndarray,
) -> None:
    """Perturb each node's commanded velocity from its own counter-based stream.

    The draw is keyed on ``(global_seed, stream, frame_index, entity_id)``, so it
    does not depend on the order in which nodes are visited. Reversing the loop
    below must produce an identical registry, and
    ``test_deterministic_frame_execution.py`` asserts exactly that.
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
        # Vertical command is left at zero: a point mass with a random vertical
        # command wanders through the ground plane and the trajectories stop being
        # readable on screen.
        registry.commanded_velocities_mps[drone_index, 2] = 0.0


def execute_simulation_frame(
    registry: EntityComponentRegistry,
    clock: NanosecondMasterClock,
    seed_specification: SimulationSeedSpecification,
    jitter_workspace: np.ndarray,
    lattice: BaseTickLattice = DEFAULT_BASE_TICK_LATTICE,
) -> int:
    """Execute one 12.5 ms frame and return the slot owner for it.

    Allocates nothing: ``jitter_workspace`` is supplied by the caller for exactly
    that reason.
    """
    frame_index = clock.current_frame_index
    drone_count_counts = int(registry.active_drone_count_counts[0])

    # Commands and slot state change only on a frame boundary, never mid-frame.
    apply_deterministic_command_jitter(
        registry, seed_specification, frame_index, drone_count_counts, jitter_workspace
    )
    slot_owner_drone_id = advance_tdma_frame_state(registry, frame_index, drone_count_counts)

    for _ in range(BASE_TICKS_PER_FRAME):
        base_tick_index = clock.current_base_tick_index
        for lane in lattice.resolve_due_lanes(base_tick_index):
            if lane.lane_name == "step_point_mass_integrator":
                step_point_mass_integrator(
                    registry.drone_positions_meters,
                    registry.drone_velocities_mps,
                    registry.drone_accelerations_mps2,
                    registry.commanded_velocities_mps,
                    registry.acceleration_time_constants_seconds,
                    registry.maximum_speeds_mps,
                    registry.maximum_accelerations_mps2,
                    registry.is_alive_flags,
                    drone_count_counts,
                    _INTEGRATOR_STEP_DURATION_SECONDS,
                )
            elif lane.lane_name == "propagate_orientation_quaternion":
                propagate_orientation_quaternion(
                    registry.drone_orientation_quaternions,
                    registry.drone_angular_rates_radps,
                    registry.is_alive_flags,
                    drone_count_counts,
                    _INTEGRATOR_STEP_DURATION_SECONDS,
                )
            # Remaining lanes are named here so the order is fixed and tested now;
            # their kernels arrive in Phases 2 to 4.
        clock.advance_base_tick(1)

    return slot_owner_drone_id


def run_simulation_frames(
    registry: EntityComponentRegistry,
    seed_specification: SimulationSeedSpecification,
    frame_counts: int,
    clock: NanosecondMasterClock | None = None,
    lattice: BaseTickLattice = DEFAULT_BASE_TICK_LATTICE,
) -> NanosecondMasterClock:
    """Drive a run of whole frames. The Milestone 1 stand-in for the use case layer."""
    seed_specification.validate_covers_catalog()
    resolved_clock = clock if clock is not None else NanosecondMasterClock()
    jitter_workspace = np.zeros(3, dtype=np.float64)
    for _ in range(frame_counts):
        execute_simulation_frame(
            registry, resolved_clock, seed_specification, jitter_workspace, lattice
        )
    return resolved_clock


def compute_expected_frame_duration_ns() -> int:
    """One frame is one slot. Stated as code so a constant drift cannot hide."""
    assert BASE_TICKS_PER_FRAME * BASE_TICK_PERIOD_NS == TDMA_SLOT_PERIOD_NS
    return TDMA_SLOT_PERIOD_NS
