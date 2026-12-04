"""Point-mass kinematics against the closed-form solution, not against a recording.

`compute_analytic_first_order_lag_state` is an independent derivation of the same
model, so these cases compare two derivations rather than one implementation with
itself. Every case here keeps the limiter inactive unless it is the subject.
"""

from __future__ import annotations

import math
import tracemalloc

import numpy as np
import pytest

from swarmos.engine.compiled import IS_JIT_ACTIVE
from swarmos.engine.kernels.point_mass_integration import (
    compute_analytic_first_order_lag_state,
    propagate_orientation_quaternion,
    step_point_mass_integrator,
)
from tests.conftest import build_single_node_registry

_STEP_DURATION_SECONDS = 1.0e-3  # the integrator lane: 2 base ticks at 2 kHz
_TIME_CONSTANT_SECONDS = 0.30


def _step_registry(registry, step_counts: int, step_duration_seconds=_STEP_DURATION_SECONDS):
    for _ in range(step_counts):
        step_point_mass_integrator(
            registry.drone_positions_meters,
            registry.drone_velocities_mps,
            registry.drone_accelerations_mps2,
            registry.commanded_velocities_mps,
            registry.acceleration_time_constants_seconds,
            registry.maximum_speeds_mps,
            registry.maximum_accelerations_mps2,
            registry.is_alive_flags,
            int(registry.active_drone_count_counts[0]),
            step_duration_seconds,
            registry.wind_velocities_mps,
            registry.control_accelerations_mps2,
            0.0,
        )


def should_MatchAnalyticFirstOrderLagSolution_When_StepVelocityCommandApplied() -> None:
    registry = build_single_node_registry(
        acceleration_time_constant_seconds=_TIME_CONSTANT_SECONDS
    )
    commanded_velocity_mps = 5.0
    registry.commanded_velocities_mps[0, 0] = commanded_velocity_mps

    step_counts = 1000  # 1.0 s
    _step_registry(registry, step_counts)

    expected_position, expected_velocity = compute_analytic_first_order_lag_state(
        initial_position_meters=0.0,
        initial_velocity_mps=0.0,
        commanded_velocity_mps=commanded_velocity_mps,
        acceleration_time_constant_seconds=_TIME_CONSTANT_SECONDS,
        elapsed_seconds=step_counts * _STEP_DURATION_SECONDS,
    )
    assert registry.drone_velocities_mps[0, 0] == pytest.approx(expected_velocity, rel=1e-9)
    assert registry.drone_positions_meters[0, 0] == pytest.approx(expected_position, rel=1e-9)
    # The unforced axes must stay exactly zero, not merely small.
    assert registry.drone_velocities_mps[0, 1] == 0.0
    assert registry.drone_positions_meters[0, 2] == 0.0


def should_ReachSixtyThreePercentOfCommand_When_OneTimeConstantElapses() -> None:
    registry = build_single_node_registry(
        acceleration_time_constant_seconds=_TIME_CONSTANT_SECONDS
    )
    registry.commanded_velocities_mps[0, 0] = 5.0
    _step_registry(registry, int(round(_TIME_CONSTANT_SECONDS / _STEP_DURATION_SECONDS)))
    assert registry.drone_velocities_mps[0, 0] == pytest.approx(
        5.0 * (1.0 - 1.0 / math.e), rel=1e-9
    )


def should_ConvergeAtFourthOrder_When_StepHalved() -> None:
    """RK4 must show its order; a first-order slip here would be invisible otherwise."""
    commanded_velocity_mps = 5.0
    total_duration_seconds = 0.5
    errors = []
    for step_duration_seconds in (4.0e-3, 2.0e-3):
        registry = build_single_node_registry(
            acceleration_time_constant_seconds=_TIME_CONSTANT_SECONDS
        )
        registry.commanded_velocities_mps[0, 0] = commanded_velocity_mps
        _step_registry(
            registry,
            int(round(total_duration_seconds / step_duration_seconds)),
            step_duration_seconds,
        )
        expected_position, _ = compute_analytic_first_order_lag_state(
            0.0, 0.0, commanded_velocity_mps, _TIME_CONSTANT_SECONDS, total_duration_seconds
        )
        errors.append(abs(registry.drone_positions_meters[0, 0] - expected_position))
    # Halving the step must cut the error by roughly 2**4. Allow a wide band because
    # both errors are already near the floor of double precision.
    assert errors[0] > 0.0
    assert errors[0] / errors[1] > 8.0


def should_ClampToMaximumSpeed_When_CommandExceedsLimit() -> None:
    registry = build_single_node_registry(maximum_speed_mps=2.0)
    registry.commanded_velocities_mps[0, 0] = 50.0
    _step_registry(registry, 5000)
    assert registry.drone_velocities_mps[0, 0] == pytest.approx(2.0, rel=1e-6)
    assert np.linalg.norm(registry.drone_velocities_mps[0]) <= 2.0 + 1e-9


def should_ClampAccelerationToMaximum_When_CommandStepIsLarge() -> None:
    registry = build_single_node_registry(
        acceleration_time_constant_seconds=0.1, maximum_acceleration_mps2=1.0
    )
    registry.commanded_velocities_mps[0, 0] = 50.0  # unclamped demand would be 500 m/s^2
    _step_registry(registry, 1)
    assert np.linalg.norm(registry.drone_accelerations_mps2[0]) == pytest.approx(1.0, rel=1e-12)


def should_PreserveCommandDirection_When_MagnitudeClamped() -> None:
    """Clamping components independently would silently change the heading."""
    registry = build_single_node_registry(maximum_speed_mps=2.0)
    registry.commanded_velocities_mps[0, 0] = 30.0
    registry.commanded_velocities_mps[0, 1] = 30.0
    _step_registry(registry, 5000)
    velocity = registry.drone_velocities_mps[0]
    assert velocity[0] == pytest.approx(velocity[1], rel=1e-9)
    assert np.linalg.norm(velocity) == pytest.approx(2.0, rel=1e-6)


def should_HoldStateExactly_When_CommandEqualsCurrentVelocity() -> None:
    registry = build_single_node_registry()
    registry.drone_velocities_mps[0, 0] = 3.0
    registry.commanded_velocities_mps[0, 0] = 3.0
    _step_registry(registry, 100)
    assert registry.drone_velocities_mps[0, 0] == 3.0
    assert registry.drone_accelerations_mps2[0, 0] == 0.0
    assert registry.drone_positions_meters[0, 0] == pytest.approx(0.3, rel=1e-12)


def should_LeaveRemovedNodesUntouched_When_Stepped() -> None:
    registry = build_single_node_registry()
    registry.commanded_velocities_mps[0, 0] = 5.0
    registry.is_alive_flags[0] = 0
    _step_registry(registry, 100)
    assert registry.drone_positions_meters[0, 0] == 0.0
    assert registry.drone_velocities_mps[0, 0] == 0.0


@pytest.mark.skipif(not IS_JIT_ACTIVE, reason="numba not active, so there is nothing to compare")
def should_ProduceBitIdenticalResults_When_JittedAndInterpreted() -> None:
    """The jit boundary must not move a single bit.

    Only the integrator is asserted bit-exact. It uses nothing but arithmetic and
    `sqrt`, both exactly specified by IEEE 754. The quaternion kernel calls `sin`
    and `cos`, whose last bit is not specified and may differ between libm and the
    compiler's intrinsics, so it is checked to a tolerance instead.
    """
    interpreted_registry = build_single_node_registry()
    jitted_registry = build_single_node_registry()
    for registry in (interpreted_registry, jitted_registry):
        registry.commanded_velocities_mps[0, 0] = 5.0
        registry.commanded_velocities_mps[0, 1] = -2.5

    interpreted_kernel = step_point_mass_integrator.py_func
    for _ in range(500):
        interpreted_kernel(
            interpreted_registry.drone_positions_meters,
            interpreted_registry.drone_velocities_mps,
            interpreted_registry.drone_accelerations_mps2,
            interpreted_registry.commanded_velocities_mps,
            interpreted_registry.acceleration_time_constants_seconds,
            interpreted_registry.maximum_speeds_mps,
            interpreted_registry.maximum_accelerations_mps2,
            interpreted_registry.is_alive_flags,
            1,
            _STEP_DURATION_SECONDS,
            interpreted_registry.wind_velocities_mps,
            interpreted_registry.control_accelerations_mps2,
            0.0,
        )
    _step_registry(jitted_registry, 500)

    assert (
        interpreted_registry.drone_positions_meters.tobytes()
        == jitted_registry.drone_positions_meters.tobytes()
    )
    assert (
        interpreted_registry.drone_velocities_mps.tobytes()
        == jitted_registry.drone_velocities_mps.tobytes()
    )


@pytest.mark.performance
def should_NotGrowHeapWithStepCount_When_SteppedTenThousandTimes() -> None:
    """No per-step buffer is created.

    The assertion is on growth rather than on an absolute zero, because the Python
    call into the kernel has a fixed cost of its own. What must not happen is heap
    use that scales with the step count.
    """
    registry = build_single_node_registry()
    registry.commanded_velocities_mps[0, 0] = 5.0
    _step_registry(registry, 50)  # warm the dispatcher before measuring

    tracemalloc.start()
    baseline_bytes, _ = tracemalloc.get_traced_memory()
    _step_registry(registry, 10_000)
    current_bytes, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert current_bytes - baseline_bytes < 64 * 1024


def should_PreserveUnitNormToMachinePrecision_When_PropagatedManySteps() -> None:
    registry = build_single_node_registry()
    registry.drone_angular_rates_radps[0, 2] = 0.1
    for _ in range(200_000):
        propagate_orientation_quaternion(
            registry.drone_orientation_quaternions,
            registry.drone_angular_rates_radps,
            registry.is_alive_flags,
            1,
            _STEP_DURATION_SECONDS,
        )
    norm = float(np.linalg.norm(registry.drone_orientation_quaternions[0]))
    assert abs(norm - 1.0) < 1e-12


def should_MatchClosedFormRotation_When_AngularRateConstant() -> None:
    registry = build_single_node_registry()
    angular_rate_radps = 0.1
    registry.drone_angular_rates_radps[0, 2] = angular_rate_radps
    step_counts = 200_000
    for _ in range(step_counts):
        propagate_orientation_quaternion(
            registry.drone_orientation_quaternions,
            registry.drone_angular_rates_radps,
            registry.is_alive_flags,
            1,
            _STEP_DURATION_SECONDS,
        )
    total_angle_rad = angular_rate_radps * step_counts * _STEP_DURATION_SECONDS
    quaternion = registry.drone_orientation_quaternions[0]
    assert quaternion[0] == pytest.approx(math.cos(total_angle_rad / 2.0), abs=1e-9)
    assert quaternion[3] == pytest.approx(math.sin(total_angle_rad / 2.0), abs=1e-9)
    assert quaternion[1] == pytest.approx(0.0, abs=1e-12)
    assert quaternion[2] == pytest.approx(0.0, abs=1e-12)


def should_LeaveAttitudeUnchanged_When_AngularRateIsZero() -> None:
    registry = build_single_node_registry()
    before = registry.drone_orientation_quaternions.copy()
    propagate_orientation_quaternion(
        registry.drone_orientation_quaternions,
        registry.drone_angular_rates_radps,
        registry.is_alive_flags,
        1,
        _STEP_DURATION_SECONDS,
    )
    assert np.array_equal(registry.drone_orientation_quaternions, before)
