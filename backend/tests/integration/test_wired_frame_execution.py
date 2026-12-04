"""The rf, clock, ladder, energy and thermal chain running inside `execute_simulation_frame`.

`test_packet_conservation` composes the rf chain by hand; this suite proves the frame
loop composes it the same way, and that the clock machine's transmit permission is
actually obeyed: a node whose projected clock error has reached half the guard band
transmits nothing.
"""

from __future__ import annotations

import numpy as np
import pytest

from swarmos.application.vehicle_assembly import (
    assemble_frame_execution_context,
    validate_wind_field,
)
from swarmos.domain.environment_parameters import WindFieldParameters
from swarmos.domain.errors import SEMANTIC_ERROR_CODE_ORDINALS, SemanticErrorCode, SimulationError
from swarmos.domain.link_ladder import ClockSynchronizationState, FrameLayout
from swarmos.engine.kernels.frame_execution import (
    FRAMES_PER_SLOT_BY_LAYOUT,
    execute_simulation_frame,
    run_simulation_frames,
)
from swarmos.engine.kernels.link_ladder_transition import (
    RUNG_CHANNEL_BANDWIDTH_INDICES,
    RUNG_FRAME_LAYOUT_CODES,
    RUNG_SPREADING_FACTORS,
)
from swarmos.engine.kernels.local_clock_model import CLOCK_DEGRADE_THRESHOLD_NS
from swarmos.engine.random.counter_based_random_streams import SimulationSeedSpecification
from swarmos.engine.time.nanosecond_master_clock import NanosecondMasterClock
from tests.conftest import (
    FIXTURE_GLOBAL_SEED,
    build_default_frame_context,
    build_launched_formation,
)

_DRONE_COUNT_COUNTS = 8
_SEED = SimulationSeedSpecification(global_seed=FIXTURE_GLOBAL_SEED)


def _run(frame_counts: int, registry=None, context=None):
    registry = registry if registry is not None else build_launched_formation(_DRONE_COUNT_COUNTS)
    clock = run_simulation_frames(
        registry, _SEED, frame_counts, context or build_default_frame_context()
    )
    return registry, clock


def _count(registry, code: SemanticErrorCode) -> int:
    return int(registry.semantic_error_counts[SEMANTIC_ERROR_CODE_ORDINALS[code]])


# --- rf chain ------------------------------------------------------------------
def should_DeliverEveryBroadcast_When_FormationIsCloseAndClean() -> None:
    registry, _ = _run(_DRONE_COUNT_COUNTS * 5)
    transmitted = registry.transmitted_packet_counts[:_DRONE_COUNT_COUNTS]
    assert np.all(transmitted == 5)
    assert int(registry.delivered_packet_counts.sum()) == 5 * _DRONE_COUNT_COUNTS * (
        _DRONE_COUNT_COUNTS - 1
    )


def should_ConserveReceptionOpportunities_When_RunThroughFrameLoop() -> None:
    registry, _ = _run(_DRONE_COUNT_COUNTS * 6)
    opportunities = int(registry.transmitted_packet_counts.sum()) * (_DRONE_COUNT_COUNTS - 1)
    accounted = int(registry.delivered_packet_counts.sum() + registry.dropped_packet_counts.sum())
    assert accounted == opportunities


def should_StaySynchronizedOnBeacons_When_SwarmFliesForSeconds() -> None:
    """Four seconds is four sync timeouts: only received beacons can keep nodes in sync."""
    registry, _ = _run(320)
    states = registry.clock_synchronization_state_codes[:_DRONE_COUNT_COUNTS]
    assert np.all(states == int(ClockSynchronizationState.SYNCHRONIZED))
    assert np.all(registry.can_transmit_packet_flags[:_DRONE_COUNT_COUNTS] == 1)


def should_EnterHoldover_When_ALoneNodeHearsNoBeacons() -> None:
    registry, _ = _run(120, registry=build_launched_formation(1))
    assert registry.clock_synchronization_state_codes[0] == int(ClockSynchronizationState.HOLDOVER)
    assert registry.transmitted_packet_counts[0] == 120  # holdover still permits transmit


# --- the projected-error transmit invariant ----------------------------------
def should_TransmitNothing_When_ProjectedClockErrorExceedsHalfGuard() -> None:
    """The v3.0 invariant, enforced by gating rather than asserted after the fact."""
    registry = build_launched_formation(_DRONE_COUNT_COUNTS)
    inhibited_index = 3
    # In holdover since t = -200 s with a 2 ppm estimate: 400 us projected, over 250 us.
    registry.clock_synchronization_state_codes[inhibited_index] = int(
        ClockSynchronizationState.HOLDOVER
    )
    registry.clock_holdover_entry_timestamps_ns[inhibited_index] = -200_000_000_000
    registry.clock_estimated_skews_ppm[inhibited_index] = 2.0
    assert 200.0 * 2.0 * 1e3 > CLOCK_DEGRADE_THRESHOLD_NS

    clock = NanosecondMasterClock()
    workspace = np.zeros(3)
    for _ in range(_DRONE_COUNT_COUNTS * 4):
        execute_simulation_frame(registry, clock, _SEED, workspace, build_default_frame_context())
        assert registry.is_transmitting_flags[inhibited_index] == 0

    assert registry.transmitted_packet_counts[inhibited_index] == 0
    assert registry.clock_synchronization_state_codes[inhibited_index] != int(
        ClockSynchronizationState.SYNCHRONIZED
    )
    assert _count(registry, SemanticErrorCode.ERR_CLOCK_HOLDOVER_LIMIT_EXCEEDED) == 1
    # Everyone else kept their slots.
    others = np.delete(registry.transmitted_packet_counts[:_DRONE_COUNT_COUNTS], inhibited_index)
    assert np.all(others == 4)


# --- link ladder layout --------------------------------------------------------
def should_OpenSlotsOnlyEveryEightyFrames_When_LongRangeLayoutActive() -> None:
    registry = build_launched_formation(4, formation_spacing_meters=10.0)
    long_range_rung = 2
    assert RUNG_FRAME_LAYOUT_CODES[long_range_rung] == int(FrameLayout.LONG_RANGE_FRAME_LAYOUT)
    registry.link_ladder_rung_indices[:4] = long_range_rung
    registry.spreading_factor_indices[:4] = RUNG_SPREADING_FACTORS[long_range_rung]
    registry.channel_bandwidth_indices[:4] = RUNG_CHANNEL_BANDWIDTH_INDICES[long_range_rung]
    registry.frame_layout_codes[:4] = RUNG_FRAME_LAYOUT_CODES[long_range_rung]
    assert FRAMES_PER_SLOT_BY_LAYOUT[int(FrameLayout.LONG_RANGE_FRAME_LAYOUT)] == 80

    clock = NanosecondMasterClock()
    workspace = np.zeros(3)
    owners = [
        execute_simulation_frame(registry, clock, _SEED, workspace, build_default_frame_context())
        for _ in range(160)
    ]
    assert [index for index, owner in enumerate(owners) if owner >= 0] == [0, 80]
    assert int(registry.transmitted_packet_counts.sum()) == 2


# --- energy and thermal through the loop ---------------------------------------
def should_DrainEveryPackMonotonically_When_Flying() -> None:
    registry, _ = _run(200)
    alive = slice(0, _DRONE_COUNT_COUNTS)
    assert np.all(registry.battery_state_of_charge_fractions[alive] < 1.0)
    assert np.all(registry.battery_delivered_energies_joules[alive] > 0.0)
    assert np.all(registry.battery_terminal_voltages_volts[alive] < 25.2)
    vehicle = build_default_frame_context().vehicle
    assert np.all(registry.electrical_power_demands_watts[alive] > vehicle.compute_nominal_power_watts)


def should_WarmEveryBoard_When_Flying() -> None:
    registry, _ = _run(200)
    assert np.all(registry.board_temperatures_celsius[:_DRONE_COUNT_COUNTS] > 25.0)
    assert _count(registry, SemanticErrorCode.ERR_COMPUTE_THERMAL_THROTTLED) == 0


def should_ThrottleTheOrinProfile_When_FlownLongEnough() -> None:
    """15 W into 10 K/W cannot be sustained: the Orin profile throttles in ~77 s."""
    context = assemble_frame_execution_context(compute_profile_identifier="nvidia_jetson_orin_nano")
    registry, _ = _run(80 * 80, registry=build_launched_formation(2), context=context)
    assert _count(registry, SemanticErrorCode.ERR_COMPUTE_THERMAL_THROTTLED) >= 2  # both nodes
    assert np.all(registry.board_temperatures_celsius[:2] > 75.0)


def should_TiltEveryDrone_When_CommandsAccelerateIt() -> None:
    registry, _ = _run(40)
    tilts = np.abs(registry.drone_orientation_quaternions[:_DRONE_COUNT_COUNTS, 1:3]).sum(axis=1)
    assert np.all(tilts > 0.0)
    norms = np.linalg.norm(registry.drone_orientation_quaternions[:_DRONE_COUNT_COUNTS], axis=1)
    assert np.allclose(norms, 1.0, atol=1e-12)


# --- wind and determinism --------------------------------------------------------
def should_PushTheSwarmDownwind_When_MeanWindBlows() -> None:
    windy = assemble_frame_execution_context(
        wind_field=WindFieldParameters(mean_east_velocity_mps=6.0)
    )
    calm_registry, _ = _run(160)
    windy_registry, _ = _run(160, context=windy)
    drift = (
        windy_registry.drone_positions_meters[:_DRONE_COUNT_COUNTS, 1]
        - calm_registry.drone_positions_meters[:_DRONE_COUNT_COUNTS, 1]
    )
    assert np.all(drift > 0.0)


def should_ProduceBitIdenticalRegistries_When_WindyRunRepeated() -> None:
    windy = assemble_frame_execution_context(
        wind_field=WindFieldParameters(1.0, -2.0, 3.0, 150.0)
    )
    first, _ = _run(120, context=windy)
    second, _ = _run(120, context=windy)
    assert first.compute_state_digest_bytes() == second.compute_state_digest_bytes()


# --- assembly guards -------------------------------------------------------------
def should_RefuseComparisonPack_When_AssembledWithoutOverride() -> None:
    with pytest.raises(SimulationError) as caught:
        assemble_frame_execution_context(battery_profile_identifier="tattu_r_line_v3_1300mah_6s")
    assert caught.value.semantic_error_code == SemanticErrorCode.ERR_PARAMETER_SOURCE_UNVERIFIED


@pytest.mark.parametrize(
    "wind_field",
    [
        WindFieldParameters(vortex_wavelength_meters=0.0),
        WindFieldParameters(vortex_amplitude_mps=-1.0),
        WindFieldParameters(mean_north_velocity_mps=float("nan")),
    ],
)
def should_RaiseOutOfRange_When_WindFieldIsUnphysical(wind_field) -> None:
    with pytest.raises(SimulationError) as caught:
        validate_wind_field(wind_field)
    assert caught.value.semantic_error_code == (
        SemanticErrorCode.ERR_PARAMETER_OUT_OF_DATASHEET_RANGE
    )


def should_AssembleEveryDefaultBatteryAndComputePair_When_Requested() -> None:
    for battery in ("samsung_inr21700_50s_6s1p", "molicel_inr21700_p42a_6s1p"):
        for compute in ("raspberry_pi_zero_2w", "radxa_zero_3w", "nvidia_jetson_orin_nano"):
            vehicle = assemble_frame_execution_context(
                battery_profile_identifier=battery, compute_profile_identifier=compute
            ).vehicle
            assert vehicle.hover_power_watts > 0.0
