"""Bit-exact determinism of a whole run, and the slot schedule that drives it.

The run includes a per-node random command perturbation, so bit exactness here is
a statement about the counter-based streams and not merely about arithmetic being
arithmetic.
"""

from __future__ import annotations

import numpy as np
import pytest

from swarmos.domain.constants import TDMA_SLOT_PERIOD_NS, compute_per_node_broadcast_rate_hz
from swarmos.engine.kernels.frame_execution import (
    COMMAND_JITTER_AMPLITUDE_MPS,
    apply_deterministic_command_jitter,
    compute_expected_frame_duration_ns,
    execute_simulation_frame,
    resolve_tdma_slot_owner,
    run_simulation_frames,
)
from swarmos.engine.random.counter_based_random_streams import (
    RandomStreamIdentifier,
    SimulationSeedSpecification,
    sample_standard_normal,
)
from swarmos.engine.registry.entity_component_registry import build_registry_with_formation
from swarmos.engine.time.nanosecond_master_clock import NanosecondMasterClock
from tests.conftest import build_default_frame_context, build_launched_formation

_DRONE_COUNT_COUNTS = 16
_FRAME_COUNTS = 200  # 2.5 s of simulated time


def _run(global_seed: int, frame_counts: int = _FRAME_COUNTS):
    registry = build_launched_formation(_DRONE_COUNT_COUNTS)
    clock = run_simulation_frames(
        registry,
        SimulationSeedSpecification(global_seed=global_seed),
        frame_counts=frame_counts,
        context=build_default_frame_context(),
    )
    return registry, clock


def should_ProduceBitIdenticalBuffers_When_RunRepeatedWithSameSeed() -> None:
    first_registry, _ = _run(20_261_203)
    second_registry, _ = _run(20_261_203)
    assert (
        first_registry.compute_state_digest_bytes()
        == second_registry.compute_state_digest_bytes()
    )


def should_ProduceDifferentBuffers_When_SeedChanged() -> None:
    """A determinism test passes trivially if the run ignores its seed."""
    first_registry, _ = _run(20_261_203)
    second_registry, _ = _run(20_261_204)
    assert (
        first_registry.compute_state_digest_bytes()
        != second_registry.compute_state_digest_bytes()
    )


def should_ProduceBitIdenticalBuffers_When_EntityIterationOrderReversed() -> None:
    """Order invariance of the draws, which is what makes a parallel loop safe.

    Phase 2 adds `prange` to the per-pair rf loops and re-asserts this with
    NUMBA_NUM_THREADS varied; until there is a parallel loop to vary, reversing the
    iteration order is the equivalent and complete check.
    """
    seed_specification = SimulationSeedSpecification(global_seed=20_261_203)
    forward_registry = build_registry_with_formation(drone_count_counts=_DRONE_COUNT_COUNTS)
    reversed_registry = build_registry_with_formation(drone_count_counts=_DRONE_COUNT_COUNTS)

    apply_deterministic_command_jitter(
        forward_registry,
        seed_specification,
        frame_index=7,
        drone_count_counts=_DRONE_COUNT_COUNTS,
        jitter_workspace=np.zeros(3, dtype=np.float64),
    )
    for drone_index in reversed(range(_DRONE_COUNT_COUNTS)):
        for component_index in (0, 1):
            reversed_registry.commanded_velocities_mps[drone_index, component_index] = (
                COMMAND_JITTER_AMPLITUDE_MPS
                * sample_standard_normal(
                    seed_specification.global_seed,
                    int(RandomStreamIdentifier.COMMAND_JITTER),
                    7,
                    drone_index,
                    component_index,
                )
            )

    assert np.array_equal(
        forward_registry.commanded_velocities_mps, reversed_registry.commanded_velocities_mps
    )


def should_AdvanceClockByOneSlotPerFrame_When_FramesExecuted() -> None:
    _, clock = _run(20_261_203)
    assert compute_expected_frame_duration_ns() == TDMA_SLOT_PERIOD_NS
    assert clock.current_timestamp_ns == _FRAME_COUNTS * TDMA_SLOT_PERIOD_NS
    assert clock.current_frame_index == _FRAME_COUNTS
    assert clock.is_on_frame_boundary


def should_RotateSlotOwnershipRoundRobin_When_FramesAdvance() -> None:
    for frame_index in range(40):
        assert resolve_tdma_slot_owner(frame_index, _DRONE_COUNT_COUNTS) == (
            frame_index % _DRONE_COUNT_COUNTS
        )


def should_MarkExactlyOneTransmitter_When_FrameExecuted() -> None:
    registry = build_launched_formation(_DRONE_COUNT_COUNTS)
    clock = NanosecondMasterClock()
    workspace = np.zeros(3, dtype=np.float64)
    seed_specification = SimulationSeedSpecification(global_seed=20_261_203)
    for expected_owner in range(_DRONE_COUNT_COUNTS):
        slot_owner = execute_simulation_frame(
            registry, clock, seed_specification, workspace, build_default_frame_context()
        )
        assert slot_owner == expected_owner
        assert int(registry.is_transmitting_flags.sum()) == 1
        assert registry.is_transmitting_flags[expected_owner] == 1


def should_GiveEveryNodeOneSlotPerFrameCycle_When_CycleCompletes() -> None:
    """Per-node broadcast rate is set by swarm size, which section 4.0 makes the point of."""
    registry, _ = _run(20_261_203, frame_counts=_DRONE_COUNT_COUNTS * 3)
    transmitted = registry.transmitted_packet_counts[:_DRONE_COUNT_COUNTS]
    assert np.all(transmitted == 3)
    assert compute_per_node_broadcast_rate_hz(_DRONE_COUNT_COUNTS) == pytest.approx(5.0)
    assert compute_per_node_broadcast_rate_hz(32) == pytest.approx(2.5)


def should_MoveEveryNode_When_JitterApplied() -> None:
    """If the perturbation never reached the integrator, determinism would be vacuous."""
    registry, _ = _run(20_261_203)
    displacement = registry.drone_positions_meters[:_DRONE_COUNT_COUNTS] - np.array(
        [[index * 10.0, 0.0, -50.0] for index in range(_DRONE_COUNT_COUNTS)]
    )
    horizontal_displacement = np.linalg.norm(displacement[:, :2], axis=1)
    assert np.all(horizontal_displacement > 0.0)
    # Vertical command is held at zero, so altitude must not have changed at all.
    assert np.all(displacement[:, 2] == 0.0)


def should_RemainWithinKinematicBounds_When_RunCompletes() -> None:
    registry, _ = _run(20_261_203)
    speeds = np.linalg.norm(registry.drone_velocities_mps[:_DRONE_COUNT_COUNTS], axis=1)
    # The rotor-limited quantity is the control acceleration; drag is not thrust.
    accelerations = np.linalg.norm(
        registry.control_accelerations_mps2[:_DRONE_COUNT_COUNTS], axis=1
    )
    assert np.all(speeds <= registry.maximum_speeds_mps[:_DRONE_COUNT_COUNTS] + 1e-9)
    assert np.all(
        accelerations <= registry.maximum_accelerations_mps2[:_DRONE_COUNT_COUNTS] + 1e-9
    )
    assert np.all(np.isfinite(registry.drone_positions_meters))


def should_PreserveQuaternionNorm_When_RunCompletes() -> None:
    registry, _ = _run(20_261_203)
    norms = np.linalg.norm(
        registry.drone_orientation_quaternions[:_DRONE_COUNT_COUNTS], axis=1
    )
    assert np.allclose(norms, 1.0, atol=1e-12)
