"""Integer-nanosecond master clock.

There is no float seconds field anywhere in this class. A float64 second carries
roughly 200 ns of representation error at 10^4 s of mission time, which is larger
than the two-way-ranging effect the engine exists to measure.
"""

from __future__ import annotations

from swarmos.domain.constants import (
    BASE_TICK_PERIOD_NS,
    BASE_TICKS_PER_FRAME,
    BASE_TICKS_PER_HYPERPERIOD,
    FRAME_PERIOD_NS,
    TDMA_SLOT_PERIOD_NS,
)


class NanosecondMasterClock:
    """Advances in whole base ticks and reports derived indices exactly."""

    __slots__ = ("_base_tick_index",)

    def __init__(self, initial_base_tick_index: int = 0) -> None:
        if initial_base_tick_index < 0:
            raise ValueError("initial_base_tick_index must be non-negative")
        self._base_tick_index = int(initial_base_tick_index)

    # --- state -------------------------------------------------------------
    @property
    def current_base_tick_index(self) -> int:
        """Whole base ticks elapsed since run start."""
        return self._base_tick_index

    @property
    def current_timestamp_ns(self) -> int:
        """Exact integer nanoseconds since run start."""
        return self._base_tick_index * BASE_TICK_PERIOD_NS

    @property
    def current_frame_index(self) -> int:
        """Which compiled frame, equivalently which tdma slot, is in progress."""
        return self._base_tick_index // BASE_TICKS_PER_FRAME

    @property
    def base_tick_index_within_frame(self) -> int:
        """Position inside the current frame, 0 .. BASE_TICKS_PER_FRAME - 1."""
        return self._base_tick_index % BASE_TICKS_PER_FRAME

    @property
    def base_tick_index_within_hyperperiod(self) -> int:
        """Position inside the current hyperperiod; all lane phases repeat on this."""
        return self._base_tick_index % BASE_TICKS_PER_HYPERPERIOD

    @property
    def is_on_frame_boundary(self) -> bool:
        """True exactly when a new frame, and therefore a new slot, begins."""
        return self.base_tick_index_within_frame == 0

    # --- advance -----------------------------------------------------------
    def advance_base_tick(self, base_tick_counts: int = 1) -> int:
        """Advance by whole base ticks and return the new timestamp in nanoseconds."""
        if base_tick_counts < 0:
            raise ValueError("base_tick_counts must be non-negative")
        self._base_tick_index += int(base_tick_counts)
        return self.current_timestamp_ns

    def advance_frame(self, frame_counts: int = 1) -> int:
        """Advance by whole frames and return the new timestamp in nanoseconds."""
        return self.advance_base_tick(frame_counts * BASE_TICKS_PER_FRAME)

    # --- derived timestamps ------------------------------------------------
    @staticmethod
    def compute_frame_start_timestamp_ns(frame_index: int) -> int:
        """Exact start of a frame, from its index."""
        return frame_index * FRAME_PERIOD_NS

    @staticmethod
    def compute_base_tick_timestamp_ns(base_tick_index: int) -> int:
        """Exact timestamp of a base tick, from its index."""
        return base_tick_index * BASE_TICK_PERIOD_NS

    @staticmethod
    def compute_slot_boundary_timestamp_ns(slot_index: int) -> int:
        """Exact nominal slot boundary in the global timebase.

        Each transmitter opens its window at its own *local estimate* of this value,
        which is how clock error becomes window misalignment.
        """
        return slot_index * TDMA_SLOT_PERIOD_NS

    def compute_slot_phase_fractions(self) -> float:
        """Position within the current slot, 0.0 at the boundary.

        Published in the snapshot so the client's transmission glow pulses in step
        with the slot rather than flickering at the snapshot rate. Derived from
        integer state, so it is exact at every base tick.
        """
        return self.base_tick_index_within_frame / BASE_TICKS_PER_FRAME

    def __repr__(self) -> str:
        return (
            f"NanosecondMasterClock(base_tick_index={self._base_tick_index}, "
            f"timestamp_ns={self.current_timestamp_ns}, frame_index={self.current_frame_index})"
        )
