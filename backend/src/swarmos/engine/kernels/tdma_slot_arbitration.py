"""TDMA slot arbitration: window misalignment, overlap, and the capture rule.

The mechanism this module exists to model is the one that makes clock
synchronization a scheduling problem rather than a bookkeeping one. A slot boundary
is defined on a global timebase, but **each transmitter opens its window at its own
local estimate of that boundary**. The difference is the misalignment, and when two
misalignments are large enough and opposite enough, two windows overlap past the
guard band and the transmissions collide.

That is why ``ERR_TDMA_SLOT_COLLISION`` counts rather than aborts: a collision here
is a measurement of the clock-synchronization design, not a defect in it. A node
that has mis-estimated its own skew will breach the guard unknowingly and be caught
by arbitration, which is the honest behaviour.
"""

from __future__ import annotations

import numpy as np

from swarmos.domain.constants import GUARD_TIME_NS
from swarmos.domain.link_ladder import CAPTURE_THRESHOLD_DB
from swarmos.engine.compiled import kernel
from swarmos.engine.registry.entity_component_registry import NO_CAPTURE_WINNER_IDENTIFIER


@kernel()
def compute_local_estimate_timestamp_ns(
    nominal_timestamp_ns: int,
    local_clock_offset_ns: int,
    local_clock_skew_ppm: float,
    tick_quantisation_ns: int,
) -> int:
    """A node's own estimate of a global nanosecond, as its hardware would report it.

    Offset, then skew, then quantisation, in that order. The order is part of the
    schema contract in section 4.5: quantising before applying skew would round
    away the very sub-microsecond error the study is measuring.
    """
    skewed_timestamp_ns = nominal_timestamp_ns + int(
        round(nominal_timestamp_ns * local_clock_skew_ppm * 1.0e-6)
    )
    estimated_timestamp_ns = skewed_timestamp_ns + local_clock_offset_ns
    if tick_quantisation_ns > 1:
        # Floor division toward negative infinity, so quantisation does not change
        # sign behaviour either side of the epoch.
        return (estimated_timestamp_ns // tick_quantisation_ns) * tick_quantisation_ns
    return estimated_timestamp_ns


@kernel()
def compute_slot_windows_ns(
    slot_owner_drone_identifiers: np.ndarray,
    slot_start_offsets_ns: np.ndarray,
    slot_time_on_air_ns: np.ndarray,
    local_clock_offsets_ns: np.ndarray,
    local_clock_skews_ppm: np.ndarray,
    local_clock_tick_quantisation_ns: np.ndarray,
    can_transmit_packet_flags: np.ndarray,
    slot_transmission_start_timestamps_ns: np.ndarray,
    slot_count_counts: int,
) -> None:
    """Where each owner actually opens its window, on the global timebase.

    A slot with no owner, or an owner the clock machine has inhibited, is left with
    a start timestamp of -1 so arbitration can skip it without a second flag.
    """
    for slot_index in range(slot_count_counts):
        owner_index = slot_owner_drone_identifiers[slot_index]
        if owner_index < 0 or can_transmit_packet_flags[owner_index] == 0:
            slot_transmission_start_timestamps_ns[slot_index] = -1
            continue
        slot_transmission_start_timestamps_ns[slot_index] = compute_local_estimate_timestamp_ns(
            slot_start_offsets_ns[slot_index],
            local_clock_offsets_ns[owner_index],
            local_clock_skews_ppm[owner_index],
            local_clock_tick_quantisation_ns[owner_index],
        )


@kernel()
def resolve_tdma_slot_arbitration(
    slot_owner_drone_identifiers: np.ndarray,
    slot_transmission_start_timestamps_ns: np.ndarray,
    slot_time_on_air_ns: np.ndarray,
    transceiver_turnaround_delays_ns: np.ndarray,
    pair_received_powers_dbm: np.ndarray,
    is_slot_contended_flags: np.ndarray,
    slot_capture_winner_identifiers: np.ndarray,
    collided_packet_counts: np.ndarray,
    slot_count_counts: int,
    guard_time_ns: int,
    capture_threshold_db: float,
) -> int:
    """Detect overlapping windows and apply the capture rule. Returns collision count.

    Two windows collide when they overlap by more than the guard band. The guard
    must also absorb the transceiver's rx/tx turnaround, so the turnaround delay is
    charged against the guard rather than ignored: leaving it out would make the
    guard look larger than it is and under-report collisions.

    Capture rule: if the stronger transmission exceeds the weaker by
    ``capture_threshold_db`` at the stronger node's own receiver, it is demodulated
    and the weaker is lost. Otherwise both are lost. ``-1`` records the second case,
    which is distinct from "node -1 won".
    """
    collision_counts = 0
    for slot_index in range(slot_count_counts):
        is_slot_contended_flags[slot_index] = 0
        slot_capture_winner_identifiers[slot_index] = NO_CAPTURE_WINNER_IDENTIFIER

    for slot_index in range(slot_count_counts):
        owner_index = slot_owner_drone_identifiers[slot_index]
        start_timestamp_ns = slot_transmission_start_timestamps_ns[slot_index]
        if owner_index < 0 or start_timestamp_ns < 0:
            continue
        end_timestamp_ns = start_timestamp_ns + slot_time_on_air_ns[slot_index]

        for other_slot_index in range(slot_index + 1, slot_count_counts):
            other_owner_index = slot_owner_drone_identifiers[other_slot_index]
            other_start_timestamp_ns = slot_transmission_start_timestamps_ns[other_slot_index]
            if other_owner_index < 0 or other_start_timestamp_ns < 0:
                continue
            other_end_timestamp_ns = (
                other_start_timestamp_ns + slot_time_on_air_ns[other_slot_index]
            )

            overlap_start_ns = max(start_timestamp_ns, other_start_timestamp_ns)
            overlap_end_ns = min(end_timestamp_ns, other_end_timestamp_ns)
            overlap_duration_ns = overlap_end_ns - overlap_start_ns
            if overlap_duration_ns <= 0:
                continue

            # The guard band is consumed by the turnaround of both transceivers
            # before any of it is available to absorb misalignment.
            available_guard_ns = (
                guard_time_ns
                - transceiver_turnaround_delays_ns[owner_index]
                - transceiver_turnaround_delays_ns[other_owner_index]
            )
            if available_guard_ns < 0:
                available_guard_ns = 0
            if overlap_duration_ns <= available_guard_ns:
                continue

            is_slot_contended_flags[slot_index] = 1
            is_slot_contended_flags[other_slot_index] = 1
            collision_counts += 1

            # Compare the two signals as each is seen by the other's receiver, which
            # is where capture actually happens.
            first_power_dbm = pair_received_powers_dbm[owner_index, other_owner_index]
            second_power_dbm = pair_received_powers_dbm[other_owner_index, owner_index]
            if first_power_dbm - second_power_dbm >= capture_threshold_db:
                slot_capture_winner_identifiers[slot_index] = owner_index
                slot_capture_winner_identifiers[other_slot_index] = owner_index
                collided_packet_counts[other_owner_index] += 1
            elif second_power_dbm - first_power_dbm >= capture_threshold_db:
                slot_capture_winner_identifiers[slot_index] = other_owner_index
                slot_capture_winner_identifiers[other_slot_index] = other_owner_index
                collided_packet_counts[owner_index] += 1
            else:
                collided_packet_counts[owner_index] += 1
                collided_packet_counts[other_owner_index] += 1
    return collision_counts


def arbitrate_frame_slots(
    registry,
    slot_count_counts: int,
    guard_time_ns: int = GUARD_TIME_NS,
    capture_threshold_db: float = CAPTURE_THRESHOLD_DB,
) -> int:
    """Window placement then arbitration. Returns the collision count."""
    compute_slot_windows_ns(
        registry.slot_owner_drone_identifiers,
        registry.slot_start_offsets_ns,
        registry.slot_time_on_air_ns,
        registry.local_clock_offsets_ns,
        registry.local_clock_skews_ppm,
        registry.local_clock_tick_quantisation_ns,
        registry.can_transmit_packet_flags,
        registry.slot_transmission_start_timestamps_ns,
        slot_count_counts,
    )
    return resolve_tdma_slot_arbitration(
        registry.slot_owner_drone_identifiers,
        registry.slot_transmission_start_timestamps_ns,
        registry.slot_time_on_air_ns,
        registry.transceiver_turnaround_delays_ns,
        registry.pair_received_powers_dbm,
        registry.is_slot_contended_flags,
        registry.slot_capture_winner_identifiers,
        registry.collided_packet_counts,
        slot_count_counts,
        guard_time_ns,
        capture_threshold_db,
    )
