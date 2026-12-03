"""Integer-exact time. No float seconds anywhere in these assertions."""

from __future__ import annotations

import pytest

from swarmos.domain.constants import (
    BASE_TICK_PERIOD_NS,
    BASE_TICKS_PER_FRAME,
    BASE_TICKS_PER_HYPERPERIOD,
    FRAME_PERIOD_NS,
    SCHEDULING_HYPERPERIOD_NS,
    TDMA_SLOT_PERIOD_NS,
)
from swarmos.engine.time.nanosecond_master_clock import NanosecondMasterClock


def should_AdvanceByExactBaseTickPeriod_When_SteppedOnce() -> None:
    clock = NanosecondMasterClock()
    assert clock.current_timestamp_ns == 0
    assert clock.advance_base_tick() == BASE_TICK_PERIOD_NS
    assert clock.current_base_tick_index == 1


def should_RemainIntegerExact_When_AdvancedOneMillionTimes() -> None:
    clock = NanosecondMasterClock()
    for _ in range(1_000_000):
        clock.advance_base_tick()
    # A float64 accumulation of 1e6 steps of 5e-4 s would have drifted; integers do not.
    assert clock.current_timestamp_ns == 1_000_000 * BASE_TICK_PERIOD_NS
    assert isinstance(clock.current_timestamp_ns, int)


def should_PlaceSlotBoundaryOnTwentyFifthBaseTick_When_FrameAdvances() -> None:
    """One compiled frame is exactly one tdma slot. The whole lattice rests on this."""
    assert BASE_TICKS_PER_FRAME == 25
    assert FRAME_PERIOD_NS == TDMA_SLOT_PERIOD_NS
    clock = NanosecondMasterClock()
    assert clock.is_on_frame_boundary
    clock.advance_base_tick(BASE_TICKS_PER_FRAME)
    assert clock.is_on_frame_boundary
    assert clock.current_frame_index == 1
    assert clock.current_timestamp_ns == TDMA_SLOT_PERIOD_NS


def should_ReportFrameInteriorTicksAsOffBoundary_When_MidFrame() -> None:
    clock = NanosecondMasterClock()
    for tick_offset in range(1, BASE_TICKS_PER_FRAME):
        clock.advance_base_tick()
        assert not clock.is_on_frame_boundary
        assert clock.base_tick_index_within_frame == tick_offset
        assert clock.current_frame_index == 0


def should_RepeatHyperperiodPhase_When_HyperperiodElapses() -> None:
    clock = NanosecondMasterClock()
    clock.advance_base_tick(BASE_TICKS_PER_HYPERPERIOD)
    assert clock.current_timestamp_ns == SCHEDULING_HYPERPERIOD_NS
    assert clock.base_tick_index_within_hyperperiod == 0
    assert clock.current_frame_index == SCHEDULING_HYPERPERIOD_NS // FRAME_PERIOD_NS == 80


def should_ComputeExactSlotBoundaryTimestamp_When_SlotIndexGiven() -> None:
    assert NanosecondMasterClock.compute_slot_boundary_timestamp_ns(0) == 0
    assert NanosecondMasterClock.compute_slot_boundary_timestamp_ns(1) == 12_500_000
    assert NanosecondMasterClock.compute_slot_boundary_timestamp_ns(80) == 1_000_000_000


def should_ReportSlotPhaseFromIntegerState_When_MidFrame() -> None:
    clock = NanosecondMasterClock()
    assert clock.compute_slot_phase_fractions() == 0.0
    clock.advance_base_tick(5)
    assert clock.compute_slot_phase_fractions() == pytest.approx(0.2)


def should_RejectNegativeAdvance_When_Called() -> None:
    clock = NanosecondMasterClock()
    with pytest.raises(ValueError):
        clock.advance_base_tick(-1)
