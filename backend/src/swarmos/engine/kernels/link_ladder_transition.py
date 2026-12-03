"""The three-rung link ladder, including the SF12 frame-layout switch.

Entry is on ``LINK_FALLBACK_TIMEOUT_NS`` elapsed since
``last_valid_packet_timestamps_ns`` — measured from a timestamp, never from a
decrementing counter, so a run replays exactly. Exit requires sustained delivery
for 1.5x the degradation dwell, because a node that just recovered must show more
evidence than one that just lost the link or it oscillates at exactly the
interference threshold under study.

Rung 2 is the Finding 1 resolution: SF12 at 203.125 kHz needs 811.638 ms of
airtime, so it cannot share a 12.5 ms slot layout. Moving to it switches
``frame_layout_codes`` to ``LONG_RANGE_FRAME_LAYOUT``, whose slot period is 1000 ms.
Both layouts are declared at assembly; this kernel selects between them and never
rewrites the lattice.
"""

from __future__ import annotations

import numpy as np

from swarmos.domain.constants import LINK_FALLBACK_TIMEOUT_NS
from swarmos.domain.link_ladder import (
    LINK_LADDER_RECOVERY_DWELL_RATIO_FRACTIONS,
    LINK_LADDER_RUNGS,
    LONG_RANGE_LINK_LADDER_RUNG_INDEX,
    NOMINAL_LINK_LADDER_RUNG_INDEX,
    resolve_channel_bandwidth_index,
    resolve_rung,
)

#: Degradation dwell: how long the fallback condition must hold. Recovery is this
#: times ``LINK_LADDER_RECOVERY_DWELL_RATIO_FRACTIONS``.
LINK_LADDER_DEGRADE_DWELL_NS: int = LINK_FALLBACK_TIMEOUT_NS
LINK_LADDER_RECOVER_DWELL_NS: int = int(
    LINK_FALLBACK_TIMEOUT_NS * LINK_LADDER_RECOVERY_DWELL_RATIO_FRACTIONS
)

#: Precomputed per-rung columns, so the kernel indexes arrays instead of touching
#: the NamedTuple table in a loop.
RUNG_SPREADING_FACTORS: np.ndarray = np.array(
    [rung.spreading_factor for rung in LINK_LADDER_RUNGS], dtype=np.uint8
)
RUNG_CHANNEL_BANDWIDTH_INDICES: np.ndarray = np.array(
    [resolve_channel_bandwidth_index(rung.channel_bandwidth_hz) for rung in LINK_LADDER_RUNGS],
    dtype=np.uint8,
)
RUNG_FRAME_LAYOUT_CODES: np.ndarray = np.array(
    [int(rung.frame_layout) for rung in LINK_LADDER_RUNGS], dtype=np.uint8
)
RUNG_TIME_ON_AIR_NS: np.ndarray = np.array(
    [rung.time_on_air_ns for rung in LINK_LADDER_RUNGS], dtype=np.int64
)


def advance_link_ladder(
    registry,
    current_timestamp_ns: int,
    drone_count_counts: int,
    fallback_timeout_ns: int = LINK_FALLBACK_TIMEOUT_NS,
) -> int:
    """Move each node at most one rung, and apply the rung's configuration.

    Returns the number of nodes whose rung changed, which the caller turns into
    ``rf.link.spreading_factor_changed`` events.

    Degradation may move only one rung at a time here, unlike the navigation
    ladder: each rung is a different physical-layer configuration, and skipping
    rung 1 would hide whether SF8 was sufficient.
    """
    changed_counts = 0
    for drone_index in range(drone_count_counts):
        if registry.is_alive_flags[drone_index] == 0:
            continue

        current_rung_index = int(registry.link_ladder_rung_indices[drone_index])
        last_valid_ns = int(registry.last_valid_packet_timestamps_ns[drone_index])
        silence_duration_ns = current_timestamp_ns - last_valid_ns
        dwell_start_ns = int(registry.link_ladder_dwell_start_timestamps_ns[drone_index])
        dwell_elapsed_ns = current_timestamp_ns - dwell_start_ns

        next_rung_index = current_rung_index
        if silence_duration_ns >= fallback_timeout_ns:
            if (
                current_rung_index < LONG_RANGE_LINK_LADDER_RUNG_INDEX
                and dwell_elapsed_ns >= LINK_LADDER_DEGRADE_DWELL_NS
            ):
                next_rung_index = current_rung_index + 1
        elif (
            current_rung_index > NOMINAL_LINK_LADDER_RUNG_INDEX
            and dwell_elapsed_ns >= LINK_LADDER_RECOVER_DWELL_NS
        ):
            next_rung_index = current_rung_index - 1

        if next_rung_index == current_rung_index:
            continue

        rung = resolve_rung(next_rung_index)
        registry.link_ladder_rung_indices[drone_index] = next_rung_index
        registry.spreading_factor_indices[drone_index] = rung.spreading_factor
        registry.channel_bandwidth_indices[drone_index] = resolve_channel_bandwidth_index(
            rung.channel_bandwidth_hz
        )
        registry.frame_layout_codes[drone_index] = int(rung.frame_layout)
        registry.link_ladder_dwell_start_timestamps_ns[drone_index] = current_timestamp_ns
        changed_counts += 1
    return changed_counts


def resolve_active_frame_layout_code(registry, drone_count_counts: int) -> int:
    """The layout the schedule must use for the whole swarm.

    A tdma schedule is a shared resource, so the layout cannot be per-node: if any
    node has fallen to the long-range rung, the frame layout it needs is the one
    that governs. Returning the maximum is therefore not a convenience, it is the
    scheduling rule, and it is the reason the switch is declared at assembly rather
    than negotiated at run time.
    """
    active_layout_code = 0
    for drone_index in range(drone_count_counts):
        if registry.is_alive_flags[drone_index] == 0:
            continue
        layout_code = int(registry.frame_layout_codes[drone_index])
        if layout_code > active_layout_code:
            active_layout_code = layout_code
    return active_layout_code


def apply_rung_airtime_to_slots(
    registry, slot_count_counts: int, drone_count_counts: int
) -> None:
    """Write each slot owner's current airtime into ``slot_time_on_air_ns``.

    Arbitration needs the airtime of the configuration each owner is actually using,
    not a single swarm-wide figure, because a node mid-ladder differs from its
    neighbours.
    """
    for slot_index in range(slot_count_counts):
        owner_index = int(registry.slot_owner_drone_identifiers[slot_index])
        if owner_index < 0 or owner_index >= drone_count_counts:
            registry.slot_time_on_air_ns[slot_index] = 0
            continue
        rung_index = int(registry.link_ladder_rung_indices[owner_index])
        registry.slot_time_on_air_ns[slot_index] = int(RUNG_TIME_ON_AIR_NS[rung_index])
