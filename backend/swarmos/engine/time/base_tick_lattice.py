"""Which lanes fire on a given base tick, and in what order.

Firing order is by ``ordinal_priority``, never by registration order. That is the
difference between a schedule and an accident: reordering the lane tuple, or
reordering imports, cannot change a result.
"""

from __future__ import annotations

from swarmos.domain.constants import (
    BASE_TICKS_PER_HYPERPERIOD,
    CADENCE_LANES,
    CADENCE_LANES_BY_PRIORITY,
    CadenceLane,
    validate_cadence_lanes,
    validate_temporal_lattice,
)


class BaseTickLattice:
    """Precomputes the whole hyperperiod once, so scheduling is a table lookup."""

    __slots__ = ("_lanes", "_firing_table")

    def __init__(self, lanes: tuple[CadenceLane, ...] = CADENCE_LANES) -> None:
        validate_temporal_lattice()
        # The supplied lanes are what need checking, not the module default: a
        # lattice built with a custom lane set must reject an unschedulable one.
        validate_cadence_lanes(lanes)
        self._lanes = tuple(sorted(lanes, key=lambda lane: lane.ordinal_priority))
        self._firing_table: tuple[tuple[CadenceLane, ...], ...] = tuple(
            tuple(lane for lane in self._lanes if self._is_lane_due(lane, tick_index))
            for tick_index in range(BASE_TICKS_PER_HYPERPERIOD)
        )

    @staticmethod
    def _is_lane_due(lane: CadenceLane, base_tick_index: int) -> bool:
        return base_tick_index % lane.period_base_ticks == lane.phase_offset_base_ticks

    # --- queries -----------------------------------------------------------
    @property
    def lanes_by_priority(self) -> tuple[CadenceLane, ...]:
        """Every lane, in firing order."""
        return self._lanes

    def is_lane_due(self, lane_name: str, base_tick_index: int) -> bool:
        """Whether one named lane fires on this base tick."""
        for lane in self._lanes:
            if lane.lane_name == lane_name:
                return self._is_lane_due(lane, base_tick_index)
        raise KeyError(f"unknown cadence lane: {lane_name}")

    def resolve_due_lanes(self, base_tick_index: int) -> tuple[CadenceLane, ...]:
        """The lanes firing on this base tick, in ordinal-priority order."""
        return self._firing_table[base_tick_index % BASE_TICKS_PER_HYPERPERIOD]

    def count_lane_firings_per_hyperperiod(self, lane_name: str) -> int:
        """How many times a lane fires in one hyperperiod. Used by the lattice tests."""
        return sum(
            1
            for tick_index in range(BASE_TICKS_PER_HYPERPERIOD)
            if self.is_lane_due(lane_name, tick_index)
        )

    def __repr__(self) -> str:
        return f"BaseTickLattice(lane_count={len(self._lanes)}, ticks={BASE_TICKS_PER_HYPERPERIOD})"


DEFAULT_BASE_TICK_LATTICE = BaseTickLattice(CADENCE_LANES_BY_PRIORITY)
