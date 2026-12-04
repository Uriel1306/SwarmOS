"""Slot window misalignment, overlap detection, and the capture rule.

The mechanism under test turns clock error into a scheduling outcome: a slot
boundary is defined on the global timebase, but each transmitter opens its window
at its own *local estimate* of that boundary, and two sufficiently misaligned
windows collide.
"""

from __future__ import annotations

from swarmos.domain.constants import GUARD_TIME_NS, TDMA_SLOT_PERIOD_NS
from swarmos.domain.datasheets import CRYSTAL_TICK_QUANTISATION_NS
from swarmos.domain.link_ladder import CAPTURE_THRESHOLD_DB
from swarmos.engine.kernels.tdma_slot_arbitration import (
    arbitrate_frame_slots,
    compute_local_estimate_timestamp_ns,
)
from swarmos.engine.registry.entity_component_registry import (
    NO_CAPTURE_WINNER_IDENTIFIER,
    build_registry_with_formation,
)

_AIRTIME_NS = 3_958_154  # SF7 at 1625 kHz
_SLOT_COUNT_COUNTS = 2


def _two_slot_registry(
    first_offset_ns: int = 0,
    second_offset_ns: int = 0,
    first_received_power_dbm: float = -60.0,
    second_received_power_dbm: float = -60.0,
    turnaround_delay_ns: int = 0,
):
    """Two nodes owning two slots that nominally start at the same nanosecond.

    Starting them together isolates the variable under test: any overlap is caused
    by the clock offsets supplied, not by the schedule.
    """
    registry = build_registry_with_formation(drone_count_counts=2)
    registry.can_transmit_packet_flags[:2] = 1
    registry.local_clock_tick_quantisation_ns[:2] = 1  # quantisation tested separately
    registry.transceiver_turnaround_delays_ns[:2] = turnaround_delay_ns
    for slot_index in range(_SLOT_COUNT_COUNTS):
        registry.slot_owner_drone_identifiers[slot_index] = slot_index
        registry.slot_start_offsets_ns[slot_index] = 0
        registry.slot_time_on_air_ns[slot_index] = _AIRTIME_NS
    registry.local_clock_offsets_ns[0] = first_offset_ns
    registry.local_clock_offsets_ns[1] = second_offset_ns
    registry.pair_received_powers_dbm[0, 1] = first_received_power_dbm
    registry.pair_received_powers_dbm[1, 0] = second_received_power_dbm
    return registry


# --- the local estimate ---------------------------------------------------
def should_ReturnNominalTimestamp_When_ClockIsPerfect() -> None:
    assert compute_local_estimate_timestamp_ns(TDMA_SLOT_PERIOD_NS, 0, 0.0, 1) == (
        TDMA_SLOT_PERIOD_NS
    )


def should_ApplyOffsetThenSkew_When_BothArePresent() -> None:
    """Order is part of the schema contract: offset, then skew, then quantisation."""
    nominal_ns = 1_000_000_000
    estimate_ns = compute_local_estimate_timestamp_ns(nominal_ns, 5_000, 2.0, 1)
    assert estimate_ns == nominal_ns + 2_000 + 5_000


def should_QuantiseAfterOffsetAndSkew_When_GranularityIsSixteenNanoseconds() -> None:
    """Quantising first would round away the sub-microsecond error under study."""
    estimate_ns = compute_local_estimate_timestamp_ns(
        1_000_000_000, 7, 0.0, CRYSTAL_TICK_QUANTISATION_NS
    )
    assert estimate_ns % CRYSTAL_TICK_QUANTISATION_NS == 0
    assert estimate_ns == 1_000_000_000


def should_ScaleSkewWithElapsedTime_When_TimestampGrows() -> None:
    near_error_ns = compute_local_estimate_timestamp_ns(1_000_000_000, 0, 10.0, 1) - 1_000_000_000
    far_error_ns = compute_local_estimate_timestamp_ns(2_000_000_000, 0, 10.0, 1) - 2_000_000_000
    assert far_error_ns == 2 * near_error_ns


# --- window placement -----------------------------------------------------
def should_PlaceWindowAtLocalEstimate_When_ClockIsOffset() -> None:
    registry = _two_slot_registry(first_offset_ns=1_000_000)
    arbitrate_frame_slots(registry, _SLOT_COUNT_COUNTS)
    assert registry.slot_transmission_start_timestamps_ns[0] == 1_000_000


def should_MarkSlotUnused_When_OwnerCannotTransmit() -> None:
    """A clock-inhibited owner leaves no window, so arbitration skips it."""
    registry = _two_slot_registry()
    registry.can_transmit_packet_flags[0] = 0
    arbitrate_frame_slots(registry, _SLOT_COUNT_COUNTS)
    assert registry.slot_transmission_start_timestamps_ns[0] == -1
    assert registry.is_slot_contended_flags[0] == 0


def should_MarkSlotUnused_When_SlotHasNoOwner() -> None:
    registry = _two_slot_registry()
    registry.slot_owner_drone_identifiers[0] = -1
    arbitrate_frame_slots(registry, _SLOT_COUNT_COUNTS)
    assert registry.slot_transmission_start_timestamps_ns[0] == -1


# --- overlap and the guard band -------------------------------------------
def should_ReportNoCollision_When_MisalignmentIsInsideGuard() -> None:
    """Separated by more than the airtime, so the windows do not overlap at all."""
    registry = _two_slot_registry(second_offset_ns=_AIRTIME_NS + 1)
    assert arbitrate_frame_slots(registry, _SLOT_COUNT_COUNTS) == 0
    assert registry.is_slot_contended_flags[0] == 0
    assert registry.is_slot_contended_flags[1] == 0


def should_TolerateOverlapUpToGuard_When_OverlapEqualsGuardTime() -> None:
    """The guard exists to absorb exactly this much overlap, so it is not a collision."""
    registry = _two_slot_registry(second_offset_ns=_AIRTIME_NS - GUARD_TIME_NS)
    assert arbitrate_frame_slots(registry, _SLOT_COUNT_COUNTS) == 0


def should_ReportCollision_When_OverlapExceedsGuard() -> None:
    registry = _two_slot_registry(second_offset_ns=_AIRTIME_NS - GUARD_TIME_NS - 1)
    assert arbitrate_frame_slots(registry, _SLOT_COUNT_COUNTS) == 1
    assert registry.is_slot_contended_flags[0] == 1
    assert registry.is_slot_contended_flags[1] == 1


def should_ReportCollision_When_WindowsAreFullyAligned() -> None:
    """Perfectly simultaneous transmissions are the worst case, not an edge case."""
    registry = _two_slot_registry()
    assert arbitrate_frame_slots(registry, _SLOT_COUNT_COUNTS) == 1


def should_ChargeTurnaroundAgainstGuard_When_TransceiverDelayIsSet() -> None:
    """The guard must absorb rx/tx turnaround before it can absorb misalignment.

    Leaving the turnaround out would make the guard look larger than it is and
    under-report collisions, which is the error this test exists to prevent.
    """
    overlap_ns = GUARD_TIME_NS - 1  # inside the nominal guard
    without_turnaround = _two_slot_registry(
        second_offset_ns=_AIRTIME_NS - overlap_ns, turnaround_delay_ns=0
    )
    assert arbitrate_frame_slots(without_turnaround, _SLOT_COUNT_COUNTS) == 0

    with_turnaround = _two_slot_registry(
        second_offset_ns=_AIRTIME_NS - overlap_ns, turnaround_delay_ns=GUARD_TIME_NS // 2
    )
    assert arbitrate_frame_slots(with_turnaround, _SLOT_COUNT_COUNTS) == 1


def should_NeverLetGuardGoNegative_When_TurnaroundExceedsGuard() -> None:
    registry = _two_slot_registry(
        second_offset_ns=_AIRTIME_NS - 1, turnaround_delay_ns=GUARD_TIME_NS * 10
    )
    assert arbitrate_frame_slots(registry, _SLOT_COUNT_COUNTS) == 1


# --- the capture rule -----------------------------------------------------
def should_CaptureStrongerSignal_When_RatioClearsThreshold() -> None:
    registry = _two_slot_registry(
        first_received_power_dbm=-50.0,
        second_received_power_dbm=-50.0 - CAPTURE_THRESHOLD_DB - 1.0,
    )
    arbitrate_frame_slots(registry, _SLOT_COUNT_COUNTS)
    assert registry.slot_capture_winner_identifiers[0] == 0
    assert registry.slot_capture_winner_identifiers[1] == 0
    # Only the loser's packet is counted as collided.
    assert registry.collided_packet_counts[0] == 0
    assert registry.collided_packet_counts[1] == 1


def should_CaptureEitherNode_When_SecondIsStronger() -> None:
    registry = _two_slot_registry(
        first_received_power_dbm=-70.0, second_received_power_dbm=-50.0
    )
    arbitrate_frame_slots(registry, _SLOT_COUNT_COUNTS)
    assert registry.slot_capture_winner_identifiers[0] == 1
    assert registry.collided_packet_counts[0] == 1
    assert registry.collided_packet_counts[1] == 0


def should_LoseBothTransmissions_When_RatioIsBelowThreshold() -> None:
    """-1 records "nobody won", which is distinct from "node -1 won"."""
    registry = _two_slot_registry(
        first_received_power_dbm=-50.0,
        second_received_power_dbm=-50.0 - CAPTURE_THRESHOLD_DB + 1.0,
    )
    arbitrate_frame_slots(registry, _SLOT_COUNT_COUNTS)
    assert registry.slot_capture_winner_identifiers[0] == NO_CAPTURE_WINNER_IDENTIFIER
    assert registry.collided_packet_counts[0] == 1
    assert registry.collided_packet_counts[1] == 1


def should_CaptureAtExactlyTheThreshold_When_RatioEqualsIt() -> None:
    registry = _two_slot_registry(
        first_received_power_dbm=-50.0,
        second_received_power_dbm=-50.0 - CAPTURE_THRESHOLD_DB,
    )
    arbitrate_frame_slots(registry, _SLOT_COUNT_COUNTS)
    assert registry.slot_capture_winner_identifiers[0] == 0


def should_ClearPreviousArbitration_When_ReRun() -> None:
    """State from a previous frame must not leak into this one."""
    registry = _two_slot_registry()
    arbitrate_frame_slots(registry, _SLOT_COUNT_COUNTS)
    assert registry.is_slot_contended_flags[0] == 1
    registry.local_clock_offsets_ns[1] = _AIRTIME_NS + 1  # separate them
    arbitrate_frame_slots(registry, _SLOT_COUNT_COUNTS)
    assert registry.is_slot_contended_flags[0] == 0
    assert registry.slot_capture_winner_identifiers[0] == NO_CAPTURE_WINNER_IDENTIFIER


def _sweep_offset_error(offset_error_ns: int, drone_count_counts: int = 4) -> int:
    """Collisions when neighbouring nodes have drifted this far in opposite directions."""
    registry = build_registry_with_formation(drone_count_counts=drone_count_counts)
    registry.can_transmit_packet_flags[:drone_count_counts] = 1
    registry.local_clock_tick_quantisation_ns[:drone_count_counts] = 1
    registry.transceiver_turnaround_delays_ns[:drone_count_counts] = 0
    for slot_index in range(drone_count_counts):
        registry.slot_owner_drone_identifiers[slot_index] = slot_index
        # Nominally non-overlapping: one airtime plus one guard band apart.
        registry.slot_start_offsets_ns[slot_index] = slot_index * (_AIRTIME_NS + GUARD_TIME_NS)
        registry.slot_time_on_air_ns[slot_index] = _AIRTIME_NS
        registry.local_clock_offsets_ns[slot_index] = offset_error_ns * (
            1 if slot_index % 2 else -1
        )
    return arbitrate_frame_slots(registry, drone_count_counts)


def should_GrowCollisionsWithAccumulatedOffsetError_When_DriftIsSwept() -> None:
    """Collision rate as a function of clock error is a Phase 2 citable result.

    The driving quantity is **accumulated offset error**, not instantaneous skew.
    Within one frame the slot offsets are only milliseconds, so a skew of even
    10 000 ppm displaces a window by tens of microseconds, well inside the guard.
    What breaches the guard is drift accumulated over seconds of holdover, which is
    precisely the quantity the section 5.3 threshold is written against, and the
    reason transmit inhibition is the recovery for a holdover breach.

    Nodes drift in opposite directions here, so the relative displacement is twice
    the per-node error and the first collision appears once it exceeds one guard
    band in total.
    """
    assert _sweep_offset_error(0) == 0
    # Relative displacement 2 x 200 us = 400 us, still inside the 500 us guard.
    assert _sweep_offset_error(200_000) == 0
    # Relative displacement 2 x 600 us = 1200 us, past guard plus separation.
    assert _sweep_offset_error(600_000) > 0
    # Monotone in the error, which is what makes it a usable sweep variable.
    assert _sweep_offset_error(2_000_000) >= _sweep_offset_error(600_000)


def should_StayInsideGuard_When_SkewActsOverOnlyOneFrame() -> None:
    """The companion finding: intra-frame skew alone cannot cause a collision.

    Recorded as a test because it is the reason the previous test sweeps offset
    rather than skew, and because a future change that made skew dominate here
    would be a modelling error worth catching.
    """
    registry = build_registry_with_formation(drone_count_counts=4)
    registry.can_transmit_packet_flags[:4] = 1
    registry.local_clock_tick_quantisation_ns[:4] = 1
    registry.transceiver_turnaround_delays_ns[:4] = 0
    for slot_index in range(4):
        registry.slot_owner_drone_identifiers[slot_index] = slot_index
        registry.slot_start_offsets_ns[slot_index] = slot_index * (_AIRTIME_NS + GUARD_TIME_NS)
        registry.slot_time_on_air_ns[slot_index] = _AIRTIME_NS
        registry.local_clock_skews_ppm[slot_index] = 10_000.0 * (1 if slot_index % 2 else -1)
    assert arbitrate_frame_slots(registry, 4) == 0
