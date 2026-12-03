"""The three-rung link ladder, the frame layouts it selects, and the enums the
rf and clock state machines publish.

This module is the Finding 1 resolution made concrete. Time on air for the 16-byte
state packet at SF12 / 203.125 kHz is 811.638 ms, which is 65 times a 12.5 ms slot,
so the long-range rung cannot be a spreading-factor switch: it is a different frame
layout. Both layouts are declared here, at assembly time, and the ladder selects
between them. No kernel rewrites the lattice mid-run.

Codes are small integers because they are published in a binary snapshot frame and
stored in ``uint8`` buffers. The enums exist so that nothing in the engine compares
against a bare literal.
"""

from __future__ import annotations

from enum import IntEnum
from typing import NamedTuple

from swarmos.domain.constants import (
    LONG_RANGE_SLOT_PERIOD_NS,
    TDMA_SLOT_PERIOD_NS,
)
from swarmos.domain.datasheets import (
    CHANNEL_BANDWIDTHS_HZ,
    RECEIVER_SENSITIVITY_FLOORS_DBM,
    compute_time_on_air_ns,
)


class FrameLayout(IntEnum):
    """Which slot geometry the medium-access schedule is using."""

    #: 12.5 ms slots, one compiled frame per slot. Rungs 0 and 1.
    NOMINAL_FRAME_LAYOUT = 0
    #: 1000 ms slots, for an 811.638 ms transmission. Rung 2 only.
    LONG_RANGE_FRAME_LAYOUT = 1


class ClockSynchronizationState(IntEnum):
    """The section 5.3 machine. Transmit permission is a property of the state.

    ``RX_ONLY_PROTECTED`` is reachable only from ``HOLDOVER`` and leaves only
    through ``ACQUIRING``: a single lucky beacon must not readmit a node whose skew
    estimate is stale, because that produces exactly the oscillation at the
    interference threshold that the study is trying to measure.
    """

    UNSYNCHRONIZED = 0
    ACQUIRING = 1
    SYNCHRONIZED = 2
    HOLDOVER = 3
    RX_ONLY_PROTECTED = 4
    FREE_RUNNING = 5


#: The states in which a node is permitted to transmit. Derived from the state, never
#: stored as a separate flag, so permission and state cannot disagree.
TRANSMIT_PERMITTED_CLOCK_STATES: frozenset[ClockSynchronizationState] = frozenset(
    {ClockSynchronizationState.SYNCHRONIZED, ClockSynchronizationState.HOLDOVER}
)


class PacketDropCause(IntEnum):
    """Why a packet did not arrive. Distinct causes are distinct findings.

    ``LOST_TO_COLLISION`` is kept apart from the margin causes because "the channel
    was too noisy" and "two nodes transmitted into the same window" lead to
    different conclusions about a scheduling design.
    """

    NOT_DROPPED = 0
    BELOW_SENSITIVITY_FLOOR = 1
    BELOW_REQUIRED_SIGNAL_TO_NOISE_RATIO = 2
    LOST_TO_PACKET_ERROR_DRAW = 3
    LOST_TO_COLLISION = 4
    LINK_NOT_ELIGIBLE = 5


class LinkLadderRung(NamedTuple):
    """One rung of the link ladder, with its datasheet consequences precomputed."""

    rung_index: int
    spreading_factor: int
    channel_bandwidth_hz: float
    frame_layout: FrameLayout
    slot_period_ns: int
    time_on_air_ns: int
    receiver_sensitivity_dbm: float


def _build_rung(
    rung_index: int,
    spreading_factor: int,
    channel_bandwidth_hz: float,
    frame_layout: FrameLayout,
    slot_period_ns: int,
) -> LinkLadderRung:
    """Derive a rung's airtime and sensitivity from the datasheets, never by hand."""
    return LinkLadderRung(
        rung_index=rung_index,
        spreading_factor=spreading_factor,
        channel_bandwidth_hz=channel_bandwidth_hz,
        frame_layout=frame_layout,
        slot_period_ns=slot_period_ns,
        time_on_air_ns=compute_time_on_air_ns(spreading_factor, channel_bandwidth_hz),
        receiver_sensitivity_dbm=RECEIVER_SENSITIVITY_FLOORS_DBM[spreading_factor][
            channel_bandwidth_hz
        ],
    )


#: Rung 0 and 1 keep the nominal layout. Rung 2 buys 29 dB of sensitivity for an
#: 80x loss in per-node update rate, and that trade is the subject of the study
#: rather than a free win.
LINK_LADDER_RUNGS: tuple[LinkLadderRung, ...] = (
    _build_rung(0, 7, 1_625_000.0, FrameLayout.NOMINAL_FRAME_LAYOUT, TDMA_SLOT_PERIOD_NS),
    _build_rung(1, 8, 1_625_000.0, FrameLayout.NOMINAL_FRAME_LAYOUT, TDMA_SLOT_PERIOD_NS),
    _build_rung(
        2, 12, 203_125.0, FrameLayout.LONG_RANGE_FRAME_LAYOUT, LONG_RANGE_SLOT_PERIOD_NS
    ),
)

NOMINAL_LINK_LADDER_RUNG_INDEX: int = 0
LONG_RANGE_LINK_LADDER_RUNG_INDEX: int = len(LINK_LADDER_RUNGS) - 1

#: Recovery dwell is 1.5x the degradation dwell. A node that just recovered must
#: show more evidence than one that just lost the link, or it oscillates.
LINK_LADDER_RECOVERY_DWELL_RATIO_FRACTIONS: float = 1.5

#: Signal-to-interference ratio above which the stronger of two overlapping
#: transmissions is still demodulated. Below it, both are lost.
CAPTURE_THRESHOLD_DB: float = 6.0

#: Fractions of ``GUARD_TIME_NS`` at which the clock machine degrades and recovers.
#: The asymmetry is the hysteresis.
CLOCK_DEGRADE_GUARD_FRACTIONS: float = 0.50
CLOCK_RECOVER_GUARD_FRACTIONS: float = 0.25


def resolve_rung(rung_index: int) -> LinkLadderRung:
    """The rung at this index, clamped into the ladder.

    Clamping rather than raising: the ladder is advanced inside the frame loop,
    where a kernel must never raise, and a rung index outside the ladder is a
    programming error that the assembly checks catch before the run starts.
    """
    clamped_index = min(max(rung_index, 0), LONG_RANGE_LINK_LADDER_RUNG_INDEX)
    return LINK_LADDER_RUNGS[clamped_index]


def resolve_channel_bandwidth_index(channel_bandwidth_hz: float) -> int:
    """The index of a bandwidth in ``CHANNEL_BANDWIDTHS_HZ``."""
    return CHANNEL_BANDWIDTHS_HZ.index(channel_bandwidth_hz)
