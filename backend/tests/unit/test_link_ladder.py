"""The three-rung link ladder and the SF12 frame-layout switch.

The ladder is the Finding 1 resolution, so the central assertion is that rung 2 is
a different *frame layout* and not merely a different spreading factor.
"""

from __future__ import annotations

from swarmos.domain.constants import LINK_FALLBACK_TIMEOUT_NS, TDMA_SLOT_PERIOD_NS
from swarmos.domain.link_ladder import (
    FrameLayout,
    LINK_LADDER_RUNGS,
    LONG_RANGE_LINK_LADDER_RUNG_INDEX,
    NOMINAL_LINK_LADDER_RUNG_INDEX,
    resolve_channel_bandwidth_index,
    resolve_rung,
)
from swarmos.engine.kernels.link_ladder_transition import (
    LINK_LADDER_DEGRADE_DWELL_NS,
    LINK_LADDER_RECOVER_DWELL_NS,
    advance_link_ladder,
    apply_rung_airtime_to_slots,
    resolve_active_frame_layout_code,
)
from swarmos.engine.registry.entity_component_registry import build_registry_with_formation


def _registry(drone_count_counts: int = 1):
    registry = build_registry_with_formation(drone_count_counts=drone_count_counts)
    registry.last_valid_packet_timestamps_ns[:drone_count_counts] = 0
    registry.link_ladder_dwell_start_timestamps_ns[:drone_count_counts] = 0
    return registry


def _rung_of(registry, drone_index: int = 0) -> int:
    return int(registry.link_ladder_rung_indices[drone_index])


# --- the ladder table -----------------------------------------------------
def should_DeclareThreeRungs_When_LadderBuilt() -> None:
    assert len(LINK_LADDER_RUNGS) == 3
    assert LONG_RANGE_LINK_LADDER_RUNG_INDEX == 2


def should_ReproduceDatasheetAirtimes_When_RungsBuilt() -> None:
    """3.958 ms, 7.129 ms, 811.638 ms, derived rather than typed in."""
    assert LINK_LADDER_RUNGS[0].time_on_air_ns == 3_958_154
    assert LINK_LADDER_RUNGS[1].time_on_air_ns == 7_128_616
    assert LINK_LADDER_RUNGS[2].time_on_air_ns == 811_638_154


def should_ReproduceDatasheetSensitivities_When_RungsBuilt() -> None:
    assert LINK_LADDER_RUNGS[0].receiver_sensitivity_dbm == -103.0
    assert LINK_LADDER_RUNGS[1].receiver_sensitivity_dbm == -106.0
    assert LINK_LADDER_RUNGS[2].receiver_sensitivity_dbm == -132.0


def should_BuyTwentyNineDecibels_When_FallingToLongRangeRung() -> None:
    """The trade the degradation study exists to quantify."""
    sensitivity_gain_db = (
        LINK_LADDER_RUNGS[0].receiver_sensitivity_dbm
        - LINK_LADDER_RUNGS[2].receiver_sensitivity_dbm
    )
    assert sensitivity_gain_db == 29.0


def should_CostEightyfoldUpdateRate_When_FallingToLongRangeRung() -> None:
    """29 dB is not free: the slot period grows by a factor of 80."""
    slot_period_ratio = (
        LINK_LADDER_RUNGS[2].slot_period_ns / LINK_LADDER_RUNGS[0].slot_period_ns
    )
    assert slot_period_ratio == 80.0


def should_KeepNominalLayout_When_RungsZeroAndOne() -> None:
    for rung_index in (0, 1):
        assert LINK_LADDER_RUNGS[rung_index].frame_layout == FrameLayout.NOMINAL_FRAME_LAYOUT
        assert LINK_LADDER_RUNGS[rung_index].slot_period_ns == TDMA_SLOT_PERIOD_NS


def should_SwitchFrameLayout_When_RungIsLongRange() -> None:
    """Finding 1: 811.638 ms cannot share a 12.5 ms layout, so the layout changes."""
    rung = LINK_LADDER_RUNGS[LONG_RANGE_LINK_LADDER_RUNG_INDEX]
    assert rung.frame_layout == FrameLayout.LONG_RANGE_FRAME_LAYOUT
    assert rung.slot_period_ns == 1_000_000_000
    assert rung.time_on_air_ns > TDMA_SLOT_PERIOD_NS
    assert rung.time_on_air_ns < rung.slot_period_ns


def should_ClampRungIndex_When_OutsideTheLadder() -> None:
    """Clamped and not raised, because the ladder advances inside the frame loop."""
    assert resolve_rung(-5).rung_index == NOMINAL_LINK_LADDER_RUNG_INDEX
    assert resolve_rung(99).rung_index == LONG_RANGE_LINK_LADDER_RUNG_INDEX


# --- dwell asymmetry ------------------------------------------------------
def should_RequireLongerDwellToRecover_When_DwellsCompared() -> None:
    """Recovery demands 1.5x the evidence, which is what stops oscillation."""
    assert LINK_LADDER_RECOVER_DWELL_NS == int(LINK_LADDER_DEGRADE_DWELL_NS * 1.5)
    assert LINK_LADDER_RECOVER_DWELL_NS > LINK_LADDER_DEGRADE_DWELL_NS


# --- transitions ----------------------------------------------------------
def should_StartOnNominalRung_When_RegistryBuilt() -> None:
    registry = _registry()
    assert _rung_of(registry) == NOMINAL_LINK_LADDER_RUNG_INDEX
    assert registry.spreading_factor_indices[0] == 7
    assert registry.channel_bandwidth_indices[0] == resolve_channel_bandwidth_index(1_625_000.0)
    assert registry.frame_layout_codes[0] == int(FrameLayout.NOMINAL_FRAME_LAYOUT)


def should_HoldRung_When_PacketsAreArriving() -> None:
    registry = _registry()
    registry.last_valid_packet_timestamps_ns[0] = 5_000_000_000
    assert advance_link_ladder(registry, 5_000_000_000, 1) == 0
    assert _rung_of(registry) == NOMINAL_LINK_LADDER_RUNG_INDEX


def should_HoldRung_When_SilenceIsShorterThanFallbackTimeout() -> None:
    registry = _registry()
    advance_link_ladder(registry, LINK_FALLBACK_TIMEOUT_NS - 1, 1)
    assert _rung_of(registry) == NOMINAL_LINK_LADDER_RUNG_INDEX


def should_FallOneRung_When_FallbackTimeoutAndDwellElapse() -> None:
    """Measured from a timestamp, never a decrementing counter, so it replays exactly."""
    registry = _registry()
    assert advance_link_ladder(registry, LINK_LADDER_DEGRADE_DWELL_NS, 1) == 1
    assert _rung_of(registry) == 1
    assert registry.spreading_factor_indices[0] == 8


def should_FallOnlyOneRungAtATime_When_SilenceIsProlonged() -> None:
    """Skipping rung 1 would hide whether SF8 was sufficient."""
    registry = _registry()
    advance_link_ladder(registry, 100_000_000_000, 1)
    assert _rung_of(registry) == 1


def should_ReachLongRangeRung_When_SilencePersistsAcrossTwoDwells() -> None:
    registry = _registry()
    current_timestamp_ns = LINK_LADDER_DEGRADE_DWELL_NS
    advance_link_ladder(registry, current_timestamp_ns, 1)
    current_timestamp_ns += LINK_LADDER_DEGRADE_DWELL_NS
    advance_link_ladder(registry, current_timestamp_ns, 1)
    assert _rung_of(registry) == LONG_RANGE_LINK_LADDER_RUNG_INDEX
    assert registry.spreading_factor_indices[0] == 12
    assert registry.channel_bandwidth_indices[0] == resolve_channel_bandwidth_index(203_125.0)
    assert registry.frame_layout_codes[0] == int(FrameLayout.LONG_RANGE_FRAME_LAYOUT)


def should_StopAtLongRangeRung_When_SilenceContinues() -> None:
    registry = _registry()
    current_timestamp_ns = 0
    for _ in range(6):
        current_timestamp_ns += LINK_LADDER_DEGRADE_DWELL_NS
        advance_link_ladder(registry, current_timestamp_ns, 1)
    assert _rung_of(registry) == LONG_RANGE_LINK_LADDER_RUNG_INDEX


def should_RecoverOneRung_When_DeliveryResumesForRecoveryDwell() -> None:
    registry = _registry()
    advance_link_ladder(registry, LINK_LADDER_DEGRADE_DWELL_NS, 1)
    assert _rung_of(registry) == 1

    recovery_timestamp_ns = LINK_LADDER_DEGRADE_DWELL_NS + LINK_LADDER_RECOVER_DWELL_NS
    registry.last_valid_packet_timestamps_ns[0] = recovery_timestamp_ns
    assert advance_link_ladder(registry, recovery_timestamp_ns, 1) == 1
    assert _rung_of(registry) == NOMINAL_LINK_LADDER_RUNG_INDEX


def should_RefuseToRecover_When_DegradeDwellWouldHaveBeenEnough() -> None:
    """The asymmetry made observable: the degrade dwell alone does not readmit a rung."""
    registry = _registry()
    advance_link_ladder(registry, LINK_LADDER_DEGRADE_DWELL_NS, 1)
    early_timestamp_ns = LINK_LADDER_DEGRADE_DWELL_NS * 2
    registry.last_valid_packet_timestamps_ns[0] = early_timestamp_ns
    advance_link_ladder(registry, early_timestamp_ns, 1)
    assert _rung_of(registry) == 1


def should_ResetDwellOnEveryTransition_When_RungChanges() -> None:
    registry = _registry()
    advance_link_ladder(registry, LINK_LADDER_DEGRADE_DWELL_NS, 1)
    assert registry.link_ladder_dwell_start_timestamps_ns[0] == LINK_LADDER_DEGRADE_DWELL_NS


def should_LeaveRemovedNodesOnTheirRung_When_LadderAdvanced() -> None:
    registry = _registry()
    registry.is_alive_flags[0] = 0
    assert advance_link_ladder(registry, 100_000_000_000, 1) == 0
    assert _rung_of(registry) == NOMINAL_LINK_LADDER_RUNG_INDEX


# --- the swarm-wide layout rule -------------------------------------------
def should_UseNominalLayout_When_EveryNodeIsOnNominalRung() -> None:
    registry = _registry(4)
    assert resolve_active_frame_layout_code(registry, 4) == int(
        FrameLayout.NOMINAL_FRAME_LAYOUT
    )


def should_UseLongRangeLayout_When_AnyNodeHasFallenToIt() -> None:
    """A tdma schedule is shared, so the layout cannot be per-node."""
    registry = _registry(4)
    registry.frame_layout_codes[2] = int(FrameLayout.LONG_RANGE_FRAME_LAYOUT)
    assert resolve_active_frame_layout_code(registry, 4) == int(
        FrameLayout.LONG_RANGE_FRAME_LAYOUT
    )


def should_IgnoreRemovedNodes_When_LayoutResolved() -> None:
    registry = _registry(4)
    registry.frame_layout_codes[2] = int(FrameLayout.LONG_RANGE_FRAME_LAYOUT)
    registry.is_alive_flags[2] = 0
    assert resolve_active_frame_layout_code(registry, 4) == int(
        FrameLayout.NOMINAL_FRAME_LAYOUT
    )


# --- per-owner airtime ----------------------------------------------------
def should_WriteOwnerAirtimeIntoSlots_When_NodesAreOnDifferentRungs() -> None:
    """A node mid-ladder differs from its neighbours, so airtime is per owner."""
    registry = _registry(2)
    registry.link_ladder_rung_indices[1] = LONG_RANGE_LINK_LADDER_RUNG_INDEX
    for slot_index in range(2):
        registry.slot_owner_drone_identifiers[slot_index] = slot_index
    apply_rung_airtime_to_slots(registry, 2, 2)
    assert registry.slot_time_on_air_ns[0] == LINK_LADDER_RUNGS[0].time_on_air_ns
    assert registry.slot_time_on_air_ns[1] == LINK_LADDER_RUNGS[2].time_on_air_ns


def should_WriteZeroAirtime_When_SlotHasNoOwner() -> None:
    registry = _registry(2)
    registry.slot_owner_drone_identifiers[0] = -1
    apply_rung_airtime_to_slots(registry, 2, 2)
    assert registry.slot_time_on_air_ns[0] == 0
