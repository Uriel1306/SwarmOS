"""The temporal lattice, capacities, and the cadence lane table.

Time is integer nanoseconds everywhere. Every cadence period is an exact integer
multiple of ``BASE_TICK_PERIOD_NS``, which removes rounding from scheduling
entirely, and the module validates that at import time rather than trusting it.

The minimal subset makes one simplifying choice that pays for itself throughout:
**one compiled frame is exactly one tdma slot**, so the only boundary Python
crosses is also the only boundary at which radio state changes.
"""

from __future__ import annotations

from typing import NamedTuple

from swarmos.domain.datasheets import CRYSTAL_SKEW_BOUND_PPM
from swarmos.domain.errors import SemanticErrorCode, SimulationError

# ---------------------------------------------------------------------------
# Temporal lattice
# ---------------------------------------------------------------------------
BASE_TICK_PERIOD_NS: int = 500_000  # 2 kHz scheduling quantum
TDMA_SLOT_PERIOD_NS: int = 12_500_000  # 25 base ticks
FRAME_PERIOD_NS: int = 12_500_000  # one frame == one slot
SCHEDULING_HYPERPERIOD_NS: int = 1_000_000_000  # 2000 base ticks, 80 slots
GUARD_TIME_NS: int = 500_000  # 250 us at each slot edge
LINK_FALLBACK_TIMEOUT_NS: int = 2_000_000_000  # 2.0 s without a valid packet

BASE_TICKS_PER_FRAME: int = FRAME_PERIOD_NS // BASE_TICK_PERIOD_NS
BASE_TICKS_PER_HYPERPERIOD: int = SCHEDULING_HYPERPERIOD_NS // BASE_TICK_PERIOD_NS
FRAMES_PER_HYPERPERIOD: int = SCHEDULING_HYPERPERIOD_NS // FRAME_PERIOD_NS

LONG_RANGE_SLOT_PERIOD_NS: int = 1_000_000_000  # the long-range frame layout

# ---------------------------------------------------------------------------
# Capacities. Buffers are allocated here and never resized.
# ---------------------------------------------------------------------------
DRONE_CAPACITY_COUNTS: int = 32
NEIGHBOUR_CAPACITY_COUNTS: int = 8
INTERFERENCE_EMITTER_CAPACITY_COUNTS: int = 8
GNSS_OUTAGE_ZONE_CAPACITY_COUNTS: int = 8
WAYPOINT_CAPACITY_COUNTS: int = 64
SLOT_CAPACITY_COUNTS: int = 64
MEASUREMENT_QUEUE_CAPACITY_COUNTS: int = 4096
EVENT_QUEUE_CAPACITY_COUNTS: int = 65_536
ERROR_STATE_DIMENSION_COUNTS: int = 17

CACHE_LINE_BYTES: int = 64

# ---------------------------------------------------------------------------
# Real-time pacing bounds, exposed to the client's dilation slider
# ---------------------------------------------------------------------------
MINIMUM_REAL_TIME_FACTOR_FRACTIONS: float = 0.05
MAXIMUM_REAL_TIME_FACTOR_FRACTIONS: float = 40.0

SNAPSHOT_PUBLISH_RATE_HZ: float = 25.0


class CadenceLane(NamedTuple):
    """One scheduled lane. ``ordinal_priority`` fixes firing order within a tick.

    Order is by ordinal priority, never by registration order, so a refactor that
    reorders imports cannot change a result.
    """

    lane_name: str
    period_base_ticks: int
    phase_offset_base_ticks: int
    ordinal_priority: int


CADENCE_LANES: tuple[CadenceLane, ...] = (
    CadenceLane("step_point_mass_integrator", 2, 0, 10),
    CadenceLane("propagate_orientation_quaternion", 2, 0, 11),
    CadenceLane("sample_imu_measurement", 5, 0, 20),
    CadenceLane("sample_optical_flow_measurement", 10, 0, 21),
    CadenceLane("sample_visual_waypoint_detector", 125, 0, 22),
    CadenceLane("integrate_battery_discharge", 20, 0, 30),
    CadenceLane("advance_board_thermal_state", 20, 0, 31),
    CadenceLane("resolve_local_waypoint_assignment", 100, 0, 40),
    CadenceLane("advance_tdma_frame_state", 25, 0, 50),
    CadenceLane("publish_snapshot_frame", 80, 0, 60),
)

CADENCE_LANES_BY_PRIORITY: tuple[CadenceLane, ...] = tuple(
    sorted(CADENCE_LANES, key=lambda lane: lane.ordinal_priority)
)


def compute_lane_period_ns(lane: CadenceLane) -> int:
    """The lane's period in nanoseconds. Exact, because the period is in base ticks."""
    return lane.period_base_ticks * BASE_TICK_PERIOD_NS


def compute_lane_rate_hz(lane: CadenceLane) -> float:
    """The lane's nominal rate, for diagnostics only. Never used for scheduling."""
    return 1.0e9 / compute_lane_period_ns(lane)


def compute_per_node_broadcast_rate_hz(drone_count_counts: int) -> float:
    """One slot per node per frame, so the rate falls as the swarm grows.

    5.0 Hz at 16 nodes, 2.5 Hz at 32, 1.6 Hz at 50. This rate, not the link budget,
    governs how fast neighbour staleness grows, and therefore how fast the ekf
    covariance and the avoidance radius inflate.
    """
    if drone_count_counts <= 0:
        return 0.0
    return 1.0e9 / (drone_count_counts * TDMA_SLOT_PERIOD_NS)


def compute_clock_guard_breach_duration_seconds(skew_ppm: float = CRYSTAL_SKEW_BOUND_PPM) -> float:
    """How long a node may hold over before projected offset error reaches half the guard.

    ``GUARD_TIME_NS`` is the total guard per slot, 250 us at each edge, and the clock
    state machine degrades at 0.50 of it, so the threshold is 250 us.

    125 s at 2 ppm, 25 s at 10 ppm. Both are far longer than
    ``LINK_FALLBACK_TIMEOUT_NS``, so in the minimal subset the binding constraint
    on the 2.0 s timeout is link margin and not clock drift.
    """
    if skew_ppm <= 0.0:
        return float("inf")
    half_guard_seconds = (GUARD_TIME_NS / 2.0) * 1.0e-9
    return half_guard_seconds / (skew_ppm * 1.0e-6)


def validate_cadence_lanes(lanes: tuple[CadenceLane, ...] = CADENCE_LANES) -> None:
    """Raise if any supplied lane is unschedulable on the lattice.

    Takes the lanes as an argument rather than reading the module constant, because
    ``BaseTickLattice`` may be constructed with a different lane set and that set is
    exactly what needs checking.
    """
    seen_priorities: set[int] = set()
    for lane in lanes:
        if lane.period_base_ticks <= 0:
            raise SimulationError(
                SemanticErrorCode.ERR_CADENCE_NOT_MULTIPLE_OF_BASE_TICK,
                "lane period must be a positive number of base ticks",
                {"lane_name": lane.lane_name, "period_base_ticks": lane.period_base_ticks},
            )
        if BASE_TICKS_PER_HYPERPERIOD % lane.period_base_ticks != 0:
            raise SimulationError(
                SemanticErrorCode.ERR_CADENCE_NOT_MULTIPLE_OF_BASE_TICK,
                "lane period must divide the hyperperiod, or its phase never repeats",
                {
                    "lane_name": lane.lane_name,
                    "period_base_ticks": lane.period_base_ticks,
                    "base_ticks_per_hyperperiod": BASE_TICKS_PER_HYPERPERIOD,
                },
            )
        if not 0 <= lane.phase_offset_base_ticks < lane.period_base_ticks:
            raise SimulationError(
                SemanticErrorCode.ERR_CADENCE_NOT_MULTIPLE_OF_BASE_TICK,
                "lane phase offset must lie inside one period",
                {
                    "lane_name": lane.lane_name,
                    "phase_offset_base_ticks": lane.phase_offset_base_ticks,
                },
            )
        if lane.ordinal_priority in seen_priorities:
            raise SimulationError(
                SemanticErrorCode.ERR_CADENCE_NOT_MULTIPLE_OF_BASE_TICK,
                "two lanes share an ordinal priority, so their order would be undefined",
                {"lane_name": lane.lane_name, "ordinal_priority": lane.ordinal_priority},
            )
        seen_priorities.add(lane.ordinal_priority)


def validate_temporal_lattice() -> None:
    """Raise if the lattice is inconsistent. Called at import and by the assembler."""
    if FRAME_PERIOD_NS % BASE_TICK_PERIOD_NS != 0:
        raise SimulationError(
            SemanticErrorCode.ERR_FRAME_PERIOD_NOT_MULTIPLE_OF_BASE_TICK,
            "frame period must be an exact integer multiple of the base tick",
            {"frame_period_ns": FRAME_PERIOD_NS, "base_tick_period_ns": BASE_TICK_PERIOD_NS},
        )
    if SCHEDULING_HYPERPERIOD_NS % FRAME_PERIOD_NS != 0:
        raise SimulationError(
            SemanticErrorCode.ERR_HYPERPERIOD_NOT_MULTIPLE_OF_FRAME_PERIOD,
            "hyperperiod must be an exact integer multiple of the frame period",
            {
                "scheduling_hyperperiod_ns": SCHEDULING_HYPERPERIOD_NS,
                "frame_period_ns": FRAME_PERIOD_NS,
            },
        )
    validate_cadence_lanes(CADENCE_LANES)


validate_temporal_lattice()
