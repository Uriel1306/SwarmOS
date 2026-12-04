"""`packet_conservation.feature`: every reception opportunity is accounted for.

    Feature: Packet conservation across the rf stack
      Scenario: A clean channel accounts for every reception opportunity
        Given a swarm broadcasting on a round-robin tdma schedule
        When the rf chain runs for a whole slot cycle
        Then delivered plus dropped equals the reception opportunities created
        And no opportunity is counted twice

      Scenario: Interference moves outcomes without losing any
        Given a wideband emitter raising every receiver's noise floor
        When the rf chain runs for a whole slot cycle
        Then deliveries fall and drops rise by the same amount
        And the total is unchanged

      Scenario: A contended slot still accounts for its opportunities
        Given two nodes whose windows overlap beyond the guard band
        When arbitration resolves the slot
        Then the lost transmission's opportunities are recorded as collision drops

The invariant is stated over **opportunities**, not packets: one broadcast creates
one opportunity per live neighbour. Counting transmissions on one side and
receptions on the other is the error that makes a conservation check vacuous.

The chain is composed here rather than called through `execute_simulation_frame`,
because wiring the rf stack into the frame loop is the step that follows this one.
Composing it in the test is what proves the modules fit together at all.
"""

from __future__ import annotations

import numpy as np
import pytest

from swarmos.domain.link_ladder import PacketDropCause
from swarmos.domain.parameter_tables import DEFAULT_PARAMETER_TABLE_SET
from swarmos.engine.kernels.frame_execution import resolve_tdma_slot_owner
from swarmos.engine.kernels.link_ladder_transition import apply_rung_airtime_to_slots
from swarmos.engine.kernels.local_clock_model import advance_true_local_clocks
from swarmos.engine.kernels.rf_interference import compute_noise_environment
from swarmos.engine.kernels.rf_link_budget import (
    ANTENNA_PEAK_GAIN_DBI,
    FREE_SPACE_PATH_LOSS_CONSTANT_DB,
    compute_link_budget,
)
from swarmos.engine.kernels.rf_packet_outcome import (
    compute_packet_outcomes,
    count_reception_opportunities,
    record_collision_losses,
    resolve_packet_delivery,
)
from swarmos.engine.kernels.tdma_slot_arbitration import arbitrate_frame_slots
from swarmos.engine.registry.entity_component_registry import build_registry_with_formation
from tests.conftest import FIXTURE_GLOBAL_SEED

_DRONE_COUNT_COUNTS = 8
_FRAME_DURATION_SECONDS = 12.5e-3
_SLOT_PERIOD_NS = 12_500_000
_CHANNEL_BANDWIDTHS = DEFAULT_PARAMETER_TABLE_SET.channel_bandwidths_hz


def _build_swarm(
    emitter_power_dbm: float | None = None,
    emitter_bandwidth_hz: float = 203_125.0,
    formation_spacing_meters: float = 10.0,
):
    registry = build_registry_with_formation(
        drone_count_counts=_DRONE_COUNT_COUNTS,
        formation_spacing_meters=formation_spacing_meters,
    )
    # Every node synchronized and permitted to transmit: the clock machine has its
    # own suite, and leaving it out of this one isolates the conservation claim.
    registry.can_transmit_packet_flags[:_DRONE_COUNT_COUNTS] = 1
    for slot_index in range(_DRONE_COUNT_COUNTS):
        registry.slot_owner_drone_identifiers[slot_index] = slot_index
    if emitter_power_dbm is not None:
        registry.interference_emitter_positions_meters[0, :] = (40.0, 60.0, -50.0)
        registry.interference_emitter_transmit_powers_dbm[0] = emitter_power_dbm
        registry.interference_emitter_bandwidths_hz[0] = emitter_bandwidth_hz
        registry.is_interference_emitter_active_flags[0] = 1
    return registry


def _run_rf_frames(registry, frame_counts: int) -> int:
    """Drive the whole rf chain for a number of frames. Returns opportunities created."""
    opportunity_counts = 0
    for frame_index in range(frame_counts):
        current_timestamp_ns = frame_index * _SLOT_PERIOD_NS

        advance_true_local_clocks(
            registry.local_clock_offsets_ns,
            registry.local_clock_skews_ppm,
            registry.local_clock_skew_random_walk_states_ppm,
            registry.is_alive_flags,
            _DRONE_COUNT_COUNTS,
            FIXTURE_GLOBAL_SEED,
            frame_index,
            _FRAME_DURATION_SECONDS,
        )
        compute_link_budget(registry, FIXTURE_GLOBAL_SEED, frame_index)
        compute_noise_environment(
            registry,
            _CHANNEL_BANDWIDTHS,
            FREE_SPACE_PATH_LOSS_CONSTANT_DB,
            ANTENNA_PEAK_GAIN_DBI,
        )
        compute_packet_outcomes(registry, DEFAULT_PARAMETER_TABLE_SET)

        slot_owner = resolve_tdma_slot_owner(frame_index, _DRONE_COUNT_COUNTS)
        # One slot is live per frame, so only the owner's window is placed.
        registry.slot_owner_drone_identifiers[:] = -1
        registry.slot_owner_drone_identifiers[0] = slot_owner
        registry.slot_start_offsets_ns[0] = current_timestamp_ns
        apply_rung_airtime_to_slots(registry, 1, _DRONE_COUNT_COUNTS)
        arbitrate_frame_slots(registry, 1)

        registry.is_transmitting_flags[:] = 0
        registry.is_transmitting_flags[slot_owner] = 1
        registry.transmitted_packet_counts[slot_owner] += 1
        opportunity_counts += count_reception_opportunities(registry, slot_owner)

        has_lost_slot = (
            registry.is_slot_contended_flags[0] == 1
            and int(registry.slot_capture_winner_identifiers[0]) != slot_owner
        )
        if has_lost_slot:
            registry.collided_packet_counts[slot_owner] += 1
            record_collision_losses(registry, slot_owner)
        else:
            resolve_packet_delivery(
                registry,
                slot_owner,
                FIXTURE_GLOBAL_SEED,
                frame_index,
                current_timestamp_ns + int(registry.slot_time_on_air_ns[0]),
            )
    return opportunity_counts


def _totals(registry) -> tuple[int, int, int, int]:
    return (
        int(registry.transmitted_packet_counts.sum()),
        int(registry.delivered_packet_counts.sum()),
        int(registry.dropped_packet_counts.sum()),
        int(registry.collided_packet_counts.sum()),
    )


# --- scenario 1: a clean channel ------------------------------------------
def should_AccountForEveryOpportunity_When_ChannelIsClean() -> None:
    registry = _build_swarm()
    opportunity_counts = _run_rf_frames(registry, _DRONE_COUNT_COUNTS * 3)
    _, delivered, dropped, _ = _totals(registry)
    assert delivered + dropped == opportunity_counts


def should_TransmitOncePerNodePerCycle_When_ScheduleIsRoundRobin() -> None:
    registry = _build_swarm()
    _run_rf_frames(registry, _DRONE_COUNT_COUNTS * 3)
    assert np.all(registry.transmitted_packet_counts[:_DRONE_COUNT_COUNTS] == 3)


def should_CreateOneOpportunityPerNeighbour_When_BroadcastSent() -> None:
    registry = _build_swarm()
    opportunity_counts = _run_rf_frames(registry, _DRONE_COUNT_COUNTS)
    assert opportunity_counts == _DRONE_COUNT_COUNTS * (_DRONE_COUNT_COUNTS - 1)


def should_DeliverEveryPacket_When_FormationIsTight() -> None:
    """A 10 m formation has tens of dB of margin, so a drop would indicate a defect."""
    registry = _build_swarm()
    opportunity_counts = _run_rf_frames(registry, _DRONE_COUNT_COUNTS)
    _, delivered, dropped, collided = _totals(registry)
    assert delivered == opportunity_counts
    assert dropped == 0
    assert collided == 0


def should_CountEachOpportunityExactlyOnce_When_CausesTallied() -> None:
    """No opportunity may be both delivered and dropped."""
    registry = _build_swarm(formation_spacing_meters=600.0)
    opportunity_counts = _run_rf_frames(registry, _DRONE_COUNT_COUNTS)
    _, delivered, dropped, _ = _totals(registry)
    assert delivered + dropped == opportunity_counts
    assert delivered >= 0 and dropped >= 0


# --- scenario 2: interference ---------------------------------------------
def should_PreserveTotal_When_InterferenceDegradesTheChannel() -> None:
    """Interference moves outcomes between buckets; it must not lose any."""
    clean = _build_swarm(formation_spacing_meters=700.0)
    clean_opportunities = _run_rf_frames(clean, _DRONE_COUNT_COUNTS * 2)
    _, clean_delivered, clean_dropped, _ = _totals(clean)

    interfered = _build_swarm(emitter_power_dbm=45.0, formation_spacing_meters=700.0)
    interfered_opportunities = _run_rf_frames(interfered, _DRONE_COUNT_COUNTS * 2)
    _, interfered_delivered, interfered_dropped, _ = _totals(interfered)

    assert clean_opportunities == interfered_opportunities
    assert clean_delivered + clean_dropped == clean_opportunities
    assert interfered_delivered + interfered_dropped == interfered_opportunities
    # Degradation is real, and it is a transfer rather than a loss.
    assert interfered_delivered < clean_delivered
    assert interfered_dropped > clean_dropped
    assert (interfered_dropped - clean_dropped) == (clean_delivered - interfered_delivered)


def should_DegradeLessUnderWidebandEmitter_When_PowerIsEqual() -> None:
    """The narrow-versus-wideband argument, carried through to delivered packets.

    This is the end-to-end form of the result: the same total emitter power spread
    over 20 MHz costs fewer packets than the same power inside the channel.
    """
    narrowband = _build_swarm(
        emitter_power_dbm=45.0, emitter_bandwidth_hz=203_125.0, formation_spacing_meters=700.0
    )
    _run_rf_frames(narrowband, _DRONE_COUNT_COUNTS * 2)

    wideband = _build_swarm(
        emitter_power_dbm=45.0, emitter_bandwidth_hz=20_000_000.0, formation_spacing_meters=700.0
    )
    _run_rf_frames(wideband, _DRONE_COUNT_COUNTS * 2)

    assert _totals(wideband)[1] > _totals(narrowband)[1]


def should_RecordDropCause_When_PacketIsLost() -> None:
    registry = _build_swarm(emitter_power_dbm=50.0, formation_spacing_meters=900.0)
    _run_rf_frames(registry, _DRONE_COUNT_COUNTS)
    causes = set(np.unique(registry.pair_packet_drop_cause_codes))
    assert causes - {int(PacketDropCause.NOT_DROPPED)}


# --- scenario 3: a contended slot -----------------------------------------
def should_RecordCollisionLossesAsDrops_When_SlotIsContended() -> None:
    """A lost transmission reaches nobody, but its opportunities still existed."""
    registry = _build_swarm()
    opportunity_counts = count_reception_opportunities(registry, 0)
    registry.transmitted_packet_counts[0] += 1
    registry.collided_packet_counts[0] += 1
    dropped_counts = record_collision_losses(registry, 0)

    assert dropped_counts == opportunity_counts
    assert int(registry.dropped_packet_counts[0]) == opportunity_counts
    for receiver_index in range(1, _DRONE_COUNT_COUNTS):
        assert registry.pair_packet_drop_cause_codes[0, receiver_index] == int(
            PacketDropCause.LOST_TO_COLLISION
        )


def should_KeepCollisionDistinctFromMarginLoss_When_CausesCompared() -> None:
    """Lost to a contended slot and lost to margin are different findings."""
    assert PacketDropCause.LOST_TO_COLLISION != PacketDropCause.BELOW_SENSITIVITY_FLOOR
    assert PacketDropCause.LOST_TO_COLLISION != (
        PacketDropCause.BELOW_REQUIRED_SIGNAL_TO_NOISE_RATIO
    )


def should_ExcludeRemovedNodesFromOpportunities_When_NodeIsReleased() -> None:
    registry = _build_swarm()
    registry.is_alive_flags[3] = 0
    assert count_reception_opportunities(registry, 0) == _DRONE_COUNT_COUNTS - 2


# --- determinism across the whole chain -----------------------------------
def should_ProduceIdenticalTotals_When_SeedRepeated() -> None:
    """Conservation that only holds on one seed is not conservation."""
    first = _build_swarm(emitter_power_dbm=45.0, formation_spacing_meters=700.0)
    second = _build_swarm(emitter_power_dbm=45.0, formation_spacing_meters=700.0)
    _run_rf_frames(first, _DRONE_COUNT_COUNTS * 2)
    _run_rf_frames(second, _DRONE_COUNT_COUNTS * 2)
    assert _totals(first) == _totals(second)
    assert first.compute_state_digest_bytes() == second.compute_state_digest_bytes()


@pytest.mark.parametrize("formation_spacing_meters", [10.0, 400.0, 800.0, 1200.0])
def should_HoldConservation_When_FormationSpacingVaries(formation_spacing_meters: float) -> None:
    """Swept, because an invariant that holds at one geometry proves little."""
    registry = _build_swarm(
        emitter_power_dbm=40.0, formation_spacing_meters=formation_spacing_meters
    )
    opportunity_counts = _run_rf_frames(registry, _DRONE_COUNT_COUNTS)
    _, delivered, dropped, _ = _totals(registry)
    assert delivered + dropped == opportunity_counts
