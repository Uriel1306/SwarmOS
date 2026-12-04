"""The section 5.3 clock machine: hysteresis, transmit permission, and holdover.

Three properties the architecture guarantees, each asserted here directly:

1. no node transmits while projected offset error exceeds half the guard, because
   permission is a property of the state rather than a separate check;
2. ``RX_ONLY_PROTECTED`` leaves only through ``ACQUIRING``; and
3. holdover drift is *projected* from the node's own skew estimate, not measured
   against truth, so a node that has mis-estimated its skew breaches the guard
   unknowingly.
"""

from __future__ import annotations

import numpy as np

from swarmos.domain.constants import GUARD_TIME_NS, LINK_FALLBACK_TIMEOUT_NS
from swarmos.domain.errors import SemanticErrorCode
from swarmos.domain.link_ladder import (
    ClockSynchronizationState,
    TRANSMIT_PERMITTED_CLOCK_STATES,
)
from swarmos.engine.kernels.local_clock_model import (
    CLOCK_DEGRADE_THRESHOLD_NS,
    CLOCK_PROTECTION_TIMEOUT_NS,
    CLOCK_RECOVER_THRESHOLD_NS,
    CLOCK_SYNCHRONIZATION_TIMEOUT_NS,
    MINIMUM_BEACON_BASELINE_NS,
    MINIMUM_BEACON_COUNT_COUNTS,
    advance_true_local_clocks,
    compute_projected_offset_error_ns,
    evaluate_clock_synchronization_state,
    record_beacon_reception,
)
from swarmos.engine.registry.entity_component_registry import (
    NEVER_SYNCHRONIZED_TIMESTAMP_NS,
    build_registry_with_formation,
)
from tests.conftest import FIXTURE_GLOBAL_SEED

_FRAME_DURATION_SECONDS = 12.5e-3


def _single_node_registry(
    state: ClockSynchronizationState = ClockSynchronizationState.SYNCHRONIZED,
    estimated_skew_ppm: float = 2.0,
):
    registry = build_registry_with_formation(drone_count_counts=1)
    registry.clock_synchronization_state_codes[0] = int(state)
    registry.clock_estimated_skews_ppm[0] = estimated_skew_ppm
    return registry


def _advance(registry, current_timestamp_ns: int):
    return evaluate_clock_synchronization_state(registry, current_timestamp_ns, 1)


def _state(registry) -> ClockSynchronizationState:
    return ClockSynchronizationState(int(registry.clock_synchronization_state_codes[0]))


# --- the projected-error arithmetic ---------------------------------------
def should_ReachHalfGuardAfterOneHundredTwentyFiveSeconds_When_SkewIsTwoPartsPerMillion() -> None:
    """125 s at 2 ppm and 25 s at 10 ppm, against the 250 us degrade threshold."""
    assert CLOCK_DEGRADE_THRESHOLD_NS == 250_000.0
    assert CLOCK_RECOVER_THRESHOLD_NS == 125_000.0
    assert compute_projected_offset_error_ns(125_000_000_000, 2.0) == CLOCK_DEGRADE_THRESHOLD_NS
    assert compute_projected_offset_error_ns(25_000_000_000, 10.0) == CLOCK_DEGRADE_THRESHOLD_NS


def should_DriftFourMicrosecondsOverTwoSeconds_When_SkewIsTwoPartsPerMillion() -> None:
    """Far inside the guard, which is why link margin binds the 2.0 s timeout."""
    drift_ns = compute_projected_offset_error_ns(LINK_FALLBACK_TIMEOUT_NS, 2.0)
    assert drift_ns == 4_000.0
    assert drift_ns < CLOCK_DEGRADE_THRESHOLD_NS


def should_ReturnAbsoluteError_When_SkewIsNegative() -> None:
    """A clock running slow breaches the guard exactly as one running fast does."""
    assert compute_projected_offset_error_ns(
        10_000_000_000, -5.0
    ) == compute_projected_offset_error_ns(10_000_000_000, 5.0)


# --- transmit permission --------------------------------------------------
def should_PermitTransmitOnlyInSynchronizedAndHoldover_When_StatesEnumerated() -> None:
    assert TRANSMIT_PERMITTED_CLOCK_STATES == frozenset(
        {ClockSynchronizationState.SYNCHRONIZED, ClockSynchronizationState.HOLDOVER}
    )


def should_DeriveTransmitPermissionFromState_When_EveryStateEvaluated() -> None:
    """Permission is read off the state, so the two cannot disagree."""
    for state in ClockSynchronizationState:
        registry = _single_node_registry(state)
        registry.clock_last_synchronization_timestamps_ns[0] = 0
        registry.clock_holdover_entry_timestamps_ns[0] = 0
        _advance(registry, 0)
        expected = 1 if _state(registry) in TRANSMIT_PERMITTED_CLOCK_STATES else 0
        assert registry.can_transmit_packet_flags[0] == expected


def should_InhibitTransmit_When_ProjectedErrorExceedsHalfGuard() -> None:
    """The first guaranteed property, asserted directly."""
    registry = _single_node_registry(ClockSynchronizationState.HOLDOVER, estimated_skew_ppm=10.0)
    registry.clock_holdover_entry_timestamps_ns[0] = 0
    tallies = _advance(registry, 26_000_000_000)  # past 25 s at 10 ppm
    assert _state(registry) == ClockSynchronizationState.RX_ONLY_PROTECTED
    assert registry.can_transmit_packet_flags[0] == 0
    assert tallies[SemanticErrorCode.ERR_CLOCK_HOLDOVER_LIMIT_EXCEEDED] == 1


def should_InhibitTransmit_When_NodeIsNotAlive() -> None:
    registry = _single_node_registry(ClockSynchronizationState.SYNCHRONIZED)
    registry.is_alive_flags[0] = 0
    _advance(registry, 0)
    assert registry.can_transmit_packet_flags[0] == 0


# --- transitions ----------------------------------------------------------
def should_EnterAcquiring_When_FirstBeaconArrives() -> None:
    registry = _single_node_registry(ClockSynchronizationState.UNSYNCHRONIZED)
    assert registry.clock_last_synchronization_timestamps_ns[0] == (
        NEVER_SYNCHRONIZED_TIMESTAMP_NS
    )
    record_beacon_reception(registry, 0, 1_000_000)
    _advance(registry, 1_000_000)
    assert _state(registry) == ClockSynchronizationState.ACQUIRING


def should_RemainUnsynchronized_When_NoBeaconEverArrives() -> None:
    registry = _single_node_registry(ClockSynchronizationState.UNSYNCHRONIZED)
    _advance(registry, 10_000_000_000)
    assert _state(registry) == ClockSynchronizationState.UNSYNCHRONIZED
    assert registry.can_transmit_packet_flags[0] == 0


def should_CountSkewUnobservable_When_BaselineIsTooShort() -> None:
    """A frozen estimate beats an unobservable one, and the condition is recorded."""
    registry = _single_node_registry(ClockSynchronizationState.ACQUIRING)
    registry.clock_acquisition_baseline_start_timestamps_ns[0] = 0
    registry.clock_acquisition_beacon_counts[0] = MINIMUM_BEACON_COUNT_COUNTS
    registry.clock_last_synchronization_timestamps_ns[0] = 0
    tallies = _advance(registry, MINIMUM_BEACON_BASELINE_NS // 2)
    assert tallies[SemanticErrorCode.ERR_CLOCK_SKEW_ESTIMATE_UNOBSERVABLE] == 1
    assert _state(registry) == ClockSynchronizationState.ACQUIRING


def should_SynchronizeOnlyAfterBaselineAndBeaconCount_When_Acquiring() -> None:
    registry = _single_node_registry(ClockSynchronizationState.ACQUIRING)
    registry.clock_acquisition_baseline_start_timestamps_ns[0] = 0
    registry.clock_acquisition_beacon_counts[0] = MINIMUM_BEACON_COUNT_COUNTS
    registry.clock_last_synchronization_timestamps_ns[0] = MINIMUM_BEACON_BASELINE_NS
    _advance(registry, MINIMUM_BEACON_BASELINE_NS)
    assert _state(registry) == ClockSynchronizationState.SYNCHRONIZED
    assert registry.can_transmit_packet_flags[0] == 1


def should_RefuseToSynchronize_When_OffsetResidualExceedsQuarterGuard() -> None:
    """Acquisition demands the tighter 0.25 threshold, not the 0.50 one."""
    registry = _single_node_registry(ClockSynchronizationState.ACQUIRING)
    registry.clock_acquisition_baseline_start_timestamps_ns[0] = 0
    registry.clock_acquisition_beacon_counts[0] = MINIMUM_BEACON_COUNT_COUNTS
    registry.clock_last_synchronization_timestamps_ns[0] = MINIMUM_BEACON_BASELINE_NS
    registry.clock_estimated_offsets_ns[0] = int(CLOCK_RECOVER_THRESHOLD_NS) + 1
    _advance(registry, MINIMUM_BEACON_BASELINE_NS)
    assert _state(registry) == ClockSynchronizationState.ACQUIRING


def should_EnterHoldover_When_SynchronizationTimeoutElapses() -> None:
    registry = _single_node_registry(ClockSynchronizationState.SYNCHRONIZED)
    registry.clock_last_synchronization_timestamps_ns[0] = 0
    _advance(registry, CLOCK_SYNCHRONIZATION_TIMEOUT_NS + 1)
    assert _state(registry) == ClockSynchronizationState.HOLDOVER
    # Holdover still transmits: the node has no reason yet to believe it is adrift.
    assert registry.can_transmit_packet_flags[0] == 1


def should_RecoverFromHoldover_When_BeaconArrivesInsideQuarterGuard() -> None:
    registry = _single_node_registry(ClockSynchronizationState.HOLDOVER, estimated_skew_ppm=2.0)
    registry.clock_holdover_entry_timestamps_ns[0] = 0
    registry.clock_last_synchronization_timestamps_ns[0] = 1_000_000
    _advance(registry, 2_000_000)
    assert _state(registry) == ClockSynchronizationState.SYNCHRONIZED


def should_ExitProtectionOnlyThroughAcquiring_When_BeaconArrives() -> None:
    """The second guaranteed property. One lucky beacon must not readmit a node."""
    registry = _single_node_registry(ClockSynchronizationState.RX_ONLY_PROTECTED)
    registry.clock_holdover_entry_timestamps_ns[0] = 0
    record_beacon_reception(registry, 0, 1_000_000)
    _advance(registry, 1_000_000)
    assert _state(registry) == ClockSynchronizationState.ACQUIRING
    assert _state(registry) != ClockSynchronizationState.SYNCHRONIZED
    assert registry.can_transmit_packet_flags[0] == 0


def should_RebuildBaselineFromScratch_When_ReenteringAcquiring() -> None:
    """Re-entry resets the baseline, which is what makes the previous test meaningful."""
    registry = _single_node_registry(ClockSynchronizationState.RX_ONLY_PROTECTED)
    registry.clock_holdover_entry_timestamps_ns[0] = 0
    registry.clock_acquisition_baseline_start_timestamps_ns[0] = 0
    record_beacon_reception(registry, 0, 9_000_000_000)
    _advance(registry, 9_000_000_000)
    assert registry.clock_acquisition_baseline_start_timestamps_ns[0] == 9_000_000_000
    assert registry.clock_acquisition_beacon_counts[0] == 1


def should_EnterFreeRunning_When_ProtectionTimesOut() -> None:
    registry = _single_node_registry(ClockSynchronizationState.RX_ONLY_PROTECTED)
    registry.clock_holdover_entry_timestamps_ns[0] = 0
    _advance(registry, CLOCK_PROTECTION_TIMEOUT_NS + 1)
    assert _state(registry) == ClockSynchronizationState.FREE_RUNNING
    assert registry.can_transmit_packet_flags[0] == 0


def should_ReturnToAcquiringFromFreeRunning_When_BeaconArrives() -> None:
    registry = _single_node_registry(ClockSynchronizationState.FREE_RUNNING)
    record_beacon_reception(registry, 0, 1_000_000)
    _advance(registry, 1_000_000)
    assert _state(registry) == ClockSynchronizationState.ACQUIRING
    assert registry.clock_synchronization_retry_counts[0] == 0


def should_NeverReachSynchronizedDirectlyFromProtection_When_SweptOverTime() -> None:
    """Swept rather than spot-checked, because this is the oscillation guard."""
    registry = _single_node_registry(ClockSynchronizationState.RX_ONLY_PROTECTED)
    registry.clock_holdover_entry_timestamps_ns[0] = 0
    for timestamp_ns in range(0, 3_000_000_000, 250_000_000):
        record_beacon_reception(registry, 0, timestamp_ns)
        previous_state = _state(registry)
        _advance(registry, timestamp_ns)
        if previous_state == ClockSynchronizationState.RX_ONLY_PROTECTED:
            assert _state(registry) != ClockSynchronizationState.SYNCHRONIZED


def should_BreachGuardUnknowingly_When_SkewEstimateIsWrong() -> None:
    """The third guaranteed property: drift is projected, never measured against truth.

    This node truly drifts at 50 ppm but believes it drifts at 0.1 ppm. It therefore
    keeps transmit permission long past the point where its true error has exceeded
    the guard, and only slot arbitration can catch it. That is the honest behaviour
    and the reason ERR_TDMA_SLOT_COLLISION counts rather than aborts.
    """
    registry = _single_node_registry(
        ClockSynchronizationState.HOLDOVER, estimated_skew_ppm=0.1
    )
    registry.local_clock_skews_ppm[0] = 50.0
    registry.clock_holdover_entry_timestamps_ns[0] = 0
    elapsed_ns = 60_000_000_000  # 60 s

    true_error_ns = compute_projected_offset_error_ns(elapsed_ns, 50.0)
    believed_error_ns = compute_projected_offset_error_ns(elapsed_ns, 0.1)
    assert true_error_ns > GUARD_TIME_NS
    assert believed_error_ns < CLOCK_DEGRADE_THRESHOLD_NS

    _advance(registry, elapsed_ns)
    assert _state(registry) == ClockSynchronizationState.HOLDOVER
    assert registry.can_transmit_packet_flags[0] == 1


# --- the true oscillator --------------------------------------------------
def _integrate_true_clock(registry, frame_counts: int, drone_count_counts: int = 1) -> None:
    for frame_index in range(frame_counts):
        advance_true_local_clocks(
            registry.local_clock_offsets_ns,
            registry.local_clock_skews_ppm,
            registry.local_clock_skew_random_walk_states_ppm,
            registry.is_alive_flags,
            drone_count_counts,
            FIXTURE_GLOBAL_SEED,
            frame_index,
            _FRAME_DURATION_SECONDS,
        )


def should_AccumulateOffsetAtSkewRate_When_RandomWalkIsDisabled() -> None:
    """2 ppm over 2.0 s is 4 us, matching the closed-form figure."""
    registry = _single_node_registry()
    registry.local_clock_skews_ppm[0] = 2.0
    frame_counts = int(round(2.0 / _FRAME_DURATION_SECONDS))
    for frame_index in range(frame_counts):
        advance_true_local_clocks(
            registry.local_clock_offsets_ns,
            registry.local_clock_skews_ppm,
            registry.local_clock_skew_random_walk_states_ppm,
            registry.is_alive_flags,
            1,
            FIXTURE_GLOBAL_SEED,
            frame_index,
            _FRAME_DURATION_SECONDS,
            random_walk_intensity_ppm_per_sqrt_second=0.0,
        )
    assert registry.local_clock_offsets_ns[0] == 4_000
    assert registry.local_clock_offsets_ns.dtype == np.int64


def should_WanderSkewAsRandomWalk_When_Advanced() -> None:
    """Persistent state, not a per-frame draw: a memoryless skew flatters holdover."""
    registry = _single_node_registry()
    _integrate_true_clock(registry, 400)
    assert registry.local_clock_skew_random_walk_states_ppm[0] != 0.0


def should_ProduceIdenticalClockHistories_When_SeedRepeated() -> None:
    first = _single_node_registry()
    second = _single_node_registry()
    _integrate_true_clock(first, 200)
    _integrate_true_clock(second, 200)
    assert first.local_clock_offsets_ns[0] == second.local_clock_offsets_ns[0]
    assert (
        first.local_clock_skew_random_walk_states_ppm[0]
        == second.local_clock_skew_random_walk_states_ppm[0]
    )


def should_LeaveRemovedNodesUntouched_When_ClockAdvanced() -> None:
    registry = _single_node_registry()
    registry.local_clock_skews_ppm[0] = 10.0
    registry.is_alive_flags[0] = 0
    _integrate_true_clock(registry, 100)
    assert registry.local_clock_offsets_ns[0] == 0
