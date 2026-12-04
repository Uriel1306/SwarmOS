"""``LocalClockModel``: true oscillator state, and the section 5.3 sync machine.

Two things are kept strictly apart here, and the separation is the point of the
module:

* the **true** clock state (``local_clock_offsets_ns``, ``local_clock_skews_ppm``),
  which is physics, and
* the node's own **estimate** of it (``clock_estimated_*``), which is what the node
  acts on.

Holdover drift is projected from the *estimate*, never measured against truth. A
node that has mis-estimated its own skew will therefore breach the guard band
without knowing it, cause collisions, and be caught by slot arbitration. That is
the honest behaviour, and it is the reason ``ERR_TDMA_SLOT_COLLISION`` counts
rather than aborts.

Transmit permission is a **property of the state**, derived from it on every
evaluation, never a separate flag that could drift out of agreement with it.

The machine is evaluated once per frame boundary and never mid-slot, so no snapshot
can show a half-applied transition.
"""

from __future__ import annotations

import math

import numpy as np

from swarmos.domain.constants import GUARD_TIME_NS
from swarmos.domain.datasheets import (
    CRYSTAL_SKEW_RANDOM_WALK_INTENSITY_PPM_PER_SQRT_SECOND,
)
from swarmos.domain.errors import SemanticErrorCode
from swarmos.domain.link_ladder import (
    CLOCK_DEGRADE_GUARD_FRACTIONS,
    CLOCK_RECOVER_GUARD_FRACTIONS,
    ClockSynchronizationState,
    TRANSMIT_PERMITTED_CLOCK_STATES,
)
from swarmos.engine.random.counter_based_random_streams import (
    RandomStreamIdentifier,
    sample_standard_normal,
)
from swarmos.engine.registry.entity_component_registry import NEVER_SYNCHRONIZED_TIMESTAMP_NS

#: How long without a beacon before a synchronized node enters holdover.
CLOCK_SYNCHRONIZATION_TIMEOUT_NS: int = 1_000_000_000

#: How long in rx-only protection before the node gives up on skew estimation.
CLOCK_PROTECTION_TIMEOUT_NS: int = 5_000_000_000

#: Acquisition needs this many beacons spanning this baseline before the offset and
#: skew estimates are separable. A shorter baseline cannot distinguish a constant
#: offset from a linear skew, which is what ``ERR_CLOCK_SKEW_ESTIMATE_UNOBSERVABLE``
#: records.
MINIMUM_BEACON_COUNT_COUNTS: int = 3
MINIMUM_BEACON_BASELINE_NS: int = 500_000_000

#: Retry cap in acquisition before falling back to unsynchronized.
MAXIMUM_SYNCHRONIZATION_RETRY_COUNTS: int = 5

#: Precomputed from ``GUARD_TIME_NS``. Degrade at 0.50 and recover at 0.25: a node
#: that just recovered must show twice the margin of one that just lost it, and
#: that asymmetry *is* the hysteresis.
CLOCK_DEGRADE_THRESHOLD_NS: float = GUARD_TIME_NS * CLOCK_DEGRADE_GUARD_FRACTIONS
CLOCK_RECOVER_THRESHOLD_NS: float = GUARD_TIME_NS * CLOCK_RECOVER_GUARD_FRACTIONS


def compute_projected_offset_error_ns(holdover_elapsed_ns: int, estimated_skew_ppm: float) -> float:
    """``elapsed x skew x 1e-6``, the quantity the machine compares against the guard.

    At 2 ppm this reaches the 250 us half-guard after 125 s, and at 10 ppm after
    25 s. Both are far longer than the 2.0 s link fallback timeout, so in the
    minimal subset link margin binds the timeout and clock drift does not.
    """
    return abs(holdover_elapsed_ns * estimated_skew_ppm * 1.0e-6)


def advance_true_local_clocks(
    local_clock_offsets_ns: np.ndarray,
    local_clock_skews_ppm: np.ndarray,
    local_clock_skew_random_walk_states_ppm: np.ndarray,
    is_alive_flags: np.ndarray,
    drone_count_counts: int,
    global_seed: int,
    frame_index: int,
    frame_duration_seconds: float,
    random_walk_intensity_ppm_per_sqrt_second: float = (
        CRYSTAL_SKEW_RANDOM_WALK_INTENSITY_PPM_PER_SQRT_SECOND
    ),
) -> None:
    """Integrate the true oscillator: skew random walk, then offset accumulation.

    The random walk is a persistent state rather than a per-frame draw, because an
    oscillator's skew wanders slowly and a memoryless skew would make long holdover
    look better than it is.

    Not jitted: the rng is exact Python integer arithmetic.
    """
    walk_increment_scale = random_walk_intensity_ppm_per_sqrt_second * math.sqrt(
        frame_duration_seconds
    )
    for drone_index in range(drone_count_counts):
        if is_alive_flags[drone_index] == 0:
            continue
        innovation = sample_standard_normal(
            global_seed,
            int(RandomStreamIdentifier.CRYSTAL_CLOCK_RANDOM_WALK),
            frame_index,
            drone_index,
            0,
        )
        local_clock_skew_random_walk_states_ppm[drone_index] += walk_increment_scale * innovation
        effective_skew_ppm = (
            local_clock_skews_ppm[drone_index]
            + local_clock_skew_random_walk_states_ppm[drone_index]
        )
        # Offset accumulates at the effective rate. Integer nanoseconds, because the
        # nanosecond value is the physics and not a display convenience.
        local_clock_offsets_ns[drone_index] += int(
            round(effective_skew_ppm * 1.0e-6 * frame_duration_seconds * 1.0e9)
        )


def evaluate_clock_synchronization_state(
    registry,
    current_timestamp_ns: int,
    drone_count_counts: int,
    synchronization_timeout_ns: int = CLOCK_SYNCHRONIZATION_TIMEOUT_NS,
    protection_timeout_ns: int = CLOCK_PROTECTION_TIMEOUT_NS,
) -> dict[SemanticErrorCode, int]:
    """Advance the section 5.3 machine for every node. Returns COUNT-code tallies.

    Never raises: this runs inside the frame loop, so a condition that would be an
    error elsewhere is recorded as a semantic code and recovered deterministically.
    """
    tallies: dict[SemanticErrorCode, int] = {
        SemanticErrorCode.ERR_CLOCK_HOLDOVER_LIMIT_EXCEEDED: 0,
        SemanticErrorCode.ERR_CLOCK_SKEW_ESTIMATE_UNOBSERVABLE: 0,
    }

    for drone_index in range(drone_count_counts):
        if registry.is_alive_flags[drone_index] == 0:
            registry.can_transmit_packet_flags[drone_index] = 0
            continue

        state = ClockSynchronizationState(
            int(registry.clock_synchronization_state_codes[drone_index])
        )
        last_synchronization_ns = int(
            registry.clock_last_synchronization_timestamps_ns[drone_index]
        )
        has_fresh_beacon = (
            last_synchronization_ns != NEVER_SYNCHRONIZED_TIMESTAMP_NS
            and current_timestamp_ns - last_synchronization_ns < synchronization_timeout_ns
        )

        next_state = _advance_one_clock_state(
            registry, drone_index, state, current_timestamp_ns, has_fresh_beacon,
            synchronization_timeout_ns, protection_timeout_ns, tallies,
        )
        registry.clock_synchronization_state_codes[drone_index] = int(next_state)
        # Permission is read off the state, so the two can never disagree.
        registry.can_transmit_packet_flags[drone_index] = (
            1 if next_state in TRANSMIT_PERMITTED_CLOCK_STATES else 0
        )
    return tallies


def _advance_one_clock_state(
    registry,
    drone_index: int,
    state: ClockSynchronizationState,
    current_timestamp_ns: int,
    has_fresh_beacon: bool,
    synchronization_timeout_ns: int,
    protection_timeout_ns: int,
    tallies: dict[SemanticErrorCode, int],
) -> ClockSynchronizationState:
    """One node's transition. Split out so the machine reads as a machine."""
    estimated_skew_ppm = float(registry.clock_estimated_skews_ppm[drone_index])

    if state == ClockSynchronizationState.UNSYNCHRONIZED:
        if has_fresh_beacon:
            return _enter_acquiring(registry, drone_index, current_timestamp_ns)
        return state

    if state == ClockSynchronizationState.ACQUIRING:
        beacon_counts = int(registry.clock_acquisition_beacon_counts[drone_index])
        baseline_start_ns = int(
            registry.clock_acquisition_baseline_start_timestamps_ns[drone_index]
        )
        baseline_ns = current_timestamp_ns - baseline_start_ns
        if baseline_ns < MINIMUM_BEACON_BASELINE_NS:
            # Offset and skew are not separable yet. Hold the previous skew estimate
            # and widen nothing silently: record that it is unobservable.
            tallies[SemanticErrorCode.ERR_CLOCK_SKEW_ESTIMATE_UNOBSERVABLE] += 1
        is_baseline_sufficient = (
            beacon_counts >= MINIMUM_BEACON_COUNT_COUNTS
            and baseline_ns >= MINIMUM_BEACON_BASELINE_NS
        )
        is_residual_inside_quarter_guard = (
            abs(float(registry.clock_estimated_offsets_ns[drone_index]))
            <= CLOCK_RECOVER_THRESHOLD_NS
        )
        if is_baseline_sufficient and is_residual_inside_quarter_guard:
            registry.clock_synchronization_retry_counts[drone_index] = 0
            return ClockSynchronizationState.SYNCHRONIZED
        if not has_fresh_beacon:
            registry.clock_synchronization_retry_counts[drone_index] += 1
            if (
                int(registry.clock_synchronization_retry_counts[drone_index])
                > MAXIMUM_SYNCHRONIZATION_RETRY_COUNTS
            ):
                return ClockSynchronizationState.UNSYNCHRONIZED
        return state

    if state == ClockSynchronizationState.SYNCHRONIZED:
        if not has_fresh_beacon:
            registry.clock_holdover_entry_timestamps_ns[drone_index] = current_timestamp_ns
            return ClockSynchronizationState.HOLDOVER
        return state

    if state == ClockSynchronizationState.HOLDOVER:
        holdover_entry_ns = int(registry.clock_holdover_entry_timestamps_ns[drone_index])
        holdover_elapsed_ns = current_timestamp_ns - holdover_entry_ns
        projected_offset_error_ns = compute_projected_offset_error_ns(
            holdover_elapsed_ns, estimated_skew_ppm
        )
        if projected_offset_error_ns >= CLOCK_DEGRADE_THRESHOLD_NS:
            # Transmit inhibition *is* the recovery for this code.
            tallies[SemanticErrorCode.ERR_CLOCK_HOLDOVER_LIMIT_EXCEEDED] += 1
            registry.clock_holdover_entry_timestamps_ns[drone_index] = current_timestamp_ns
            return ClockSynchronizationState.RX_ONLY_PROTECTED
        if has_fresh_beacon and projected_offset_error_ns <= CLOCK_RECOVER_THRESHOLD_NS:
            return ClockSynchronizationState.SYNCHRONIZED
        return state

    if state == ClockSynchronizationState.RX_ONLY_PROTECTED:
        # Never straight to SYNCHRONIZED. One lucky beacon must not readmit a node
        # whose skew estimate is stale; it has to rebuild a baseline first.
        if has_fresh_beacon:
            return _enter_acquiring(registry, drone_index, current_timestamp_ns)
        protection_elapsed_ns = current_timestamp_ns - int(
            registry.clock_holdover_entry_timestamps_ns[drone_index]
        )
        if protection_elapsed_ns >= protection_timeout_ns:
            return ClockSynchronizationState.FREE_RUNNING
        return state

    if state == ClockSynchronizationState.FREE_RUNNING:
        if has_fresh_beacon:
            registry.clock_synchronization_retry_counts[drone_index] = 0
            return _enter_acquiring(registry, drone_index, current_timestamp_ns)
        return state

    return state


def _enter_acquiring(
    registry, drone_index: int, current_timestamp_ns: int
) -> ClockSynchronizationState:
    """Start a fresh acquisition baseline. The only way into ``ACQUIRING``."""
    registry.clock_acquisition_baseline_start_timestamps_ns[drone_index] = current_timestamp_ns
    registry.clock_acquisition_beacon_counts[drone_index] = 1
    return ClockSynchronizationState.ACQUIRING


def record_beacon_reception(
    registry, drone_index: int, reception_timestamp_ns: int
) -> None:
    """Note a delivered beacon against a node's clock bookkeeping.

    Separate from the state machine because reception happens during the frame and
    the machine runs at its boundary.
    """
    registry.clock_last_synchronization_timestamps_ns[drone_index] = reception_timestamp_ns
    if int(registry.clock_acquisition_baseline_start_timestamps_ns[drone_index]) == (
        NEVER_SYNCHRONIZED_TIMESTAMP_NS
    ):
        registry.clock_acquisition_baseline_start_timestamps_ns[drone_index] = (
            reception_timestamp_ns
        )
    registry.clock_acquisition_beacon_counts[drone_index] += 1


def synchronize_clocks_before_launch(registry, launch_timestamp_ns: int) -> None:
    """Put every live node in ``SYNCHRONIZED`` as of launch.

    A swarm cannot bootstrap its timebase over the air: a node may transmit only
    when synchronized, and it can only synchronize from received beacons. Nodes are
    therefore time-aligned on the ground (wired link or GNSS time) before takeoff,
    which this records. The true offsets and skews are left untouched; only the
    machine's bookkeeping says that the estimate was good at launch.
    """
    drone_count_counts = int(registry.active_drone_count_counts[0])
    for drone_index in range(drone_count_counts):
        if registry.is_alive_flags[drone_index] == 0:
            continue
        registry.clock_synchronization_state_codes[drone_index] = int(
            ClockSynchronizationState.SYNCHRONIZED
        )
        registry.clock_last_synchronization_timestamps_ns[drone_index] = launch_timestamp_ns
        registry.clock_holdover_entry_timestamps_ns[drone_index] = NEVER_SYNCHRONIZED_TIMESTAMP_NS
        registry.clock_synchronization_retry_counts[drone_index] = 0
        registry.can_transmit_packet_flags[drone_index] = 1
