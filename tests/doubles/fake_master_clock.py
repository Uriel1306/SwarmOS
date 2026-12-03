"""`FakeMasterClock` - advances by an exact caller-supplied nanosecond count.

Exists so lattice and scheduling tests never depend on real elapsed time. It is a
fake rather than a mock: it has working behaviour, just not the real clock's
base-tick constraint, which lets a test place the clock at an arbitrary tick.
"""

from __future__ import annotations

from swarmos.domain.constants import BASE_TICK_PERIOD_NS, BASE_TICKS_PER_FRAME


class FakeMasterClock:
    """A clock a test can place anywhere on the lattice."""

    __slots__ = ("_base_tick_index",)

    def __init__(self, initial_base_tick_index: int = 0) -> None:
        self._base_tick_index = int(initial_base_tick_index)

    @property
    def current_base_tick_index(self) -> int:
        return self._base_tick_index

    @property
    def current_timestamp_ns(self) -> int:
        return self._base_tick_index * BASE_TICK_PERIOD_NS

    @property
    def current_frame_index(self) -> int:
        return self._base_tick_index // BASE_TICKS_PER_FRAME

    @property
    def base_tick_index_within_frame(self) -> int:
        return self._base_tick_index % BASE_TICKS_PER_FRAME

    @property
    def is_on_frame_boundary(self) -> bool:
        return self.base_tick_index_within_frame == 0

    def advance_base_tick(self, base_tick_counts: int = 1) -> int:
        self._base_tick_index += int(base_tick_counts)
        return self.current_timestamp_ns

    def place_at_base_tick(self, base_tick_index: int) -> None:
        """Jump straight to a tick. The whole reason this double exists."""
        self._base_tick_index = int(base_tick_index)
