"""Lane scheduling: integer periods, repeating phases, and priority ordering."""

from __future__ import annotations

import pytest

from swarmos.domain.constants import (
    BASE_TICKS_PER_HYPERPERIOD,
    CADENCE_LANES,
    CadenceLane,
    compute_lane_rate_hz,
    validate_temporal_lattice,
)
from swarmos.domain.errors import SemanticErrorCode, SimulationError
from swarmos.engine.time.base_tick_lattice import BaseTickLattice


def should_PlaceEveryCadenceOnIntegerTickBoundary_When_LatticeBuilt() -> None:
    validate_temporal_lattice()
    for lane in CADENCE_LANES:
        assert BASE_TICKS_PER_HYPERPERIOD % lane.period_base_ticks == 0, lane.lane_name


def should_MatchDocumentedLaneRates_When_PeriodsConverted() -> None:
    """The rates quoted in section 0 of the architecture document, recomputed here."""
    expected_rates_hz = {
        "step_point_mass_integrator": 1000.0,
        "sample_imu_measurement": 400.0,
        "sample_optical_flow_measurement": 200.0,
        "sample_visual_waypoint_detector": 16.0,
        "integrate_battery_discharge": 100.0,
        "resolve_local_waypoint_assignment": 20.0,
        "advance_tdma_frame_state": 80.0,
        "publish_snapshot_frame": 25.0,
    }
    actual_rates_hz = {lane.lane_name: compute_lane_rate_hz(lane) for lane in CADENCE_LANES}
    for lane_name, expected_rate_hz in expected_rates_hz.items():
        assert actual_rates_hz[lane_name] == pytest.approx(expected_rate_hz), lane_name


def should_RepeatAllLanePhases_When_SchedulingHyperperiodElapses(
    fixture_base_tick_lattice: BaseTickLattice,
) -> None:
    for tick_index in range(BASE_TICKS_PER_HYPERPERIOD):
        due_now = fixture_base_tick_lattice.resolve_due_lanes(tick_index)
        due_next_hyperperiod = fixture_base_tick_lattice.resolve_due_lanes(
            tick_index + BASE_TICKS_PER_HYPERPERIOD
        )
        assert due_now == due_next_hyperperiod


def should_FireLanesInOrdinalPriorityOrder_When_SeveralShareATick(
    fixture_base_tick_lattice: BaseTickLattice,
) -> None:
    """Tick zero fires every lane, which is the strongest possible ordering check."""
    due_lanes = fixture_base_tick_lattice.resolve_due_lanes(0)
    assert len(due_lanes) == len(CADENCE_LANES)
    priorities = [lane.ordinal_priority for lane in due_lanes]
    assert priorities == sorted(priorities)
    assert due_lanes[0].lane_name == "step_point_mass_integrator"


def should_FireIntegratorTwiceAsOftenAsBattery_When_HyperperiodCounted(
    fixture_base_tick_lattice: BaseTickLattice,
) -> None:
    integrator_firings = fixture_base_tick_lattice.count_lane_firings_per_hyperperiod(
        "step_point_mass_integrator"
    )
    battery_firings = fixture_base_tick_lattice.count_lane_firings_per_hyperperiod(
        "integrate_battery_discharge"
    )
    assert integrator_firings == BASE_TICKS_PER_HYPERPERIOD // 2 == 1000
    assert battery_firings == BASE_TICKS_PER_HYPERPERIOD // 20 == 100
    assert integrator_firings == 10 * battery_firings


def should_FireDetectorSixteenTimesPerSecond_When_HyperperiodCounted(
    fixture_base_tick_lattice: BaseTickLattice,
) -> None:
    """The RK3566 lane must land on the lattice; 62.5 ms is 125 base ticks exactly."""
    assert (
        fixture_base_tick_lattice.count_lane_firings_per_hyperperiod(
            "sample_visual_waypoint_detector"
        )
        == 16
    )


def should_RaiseCadenceNotMultipleOfBaseTick_When_PeriodDoesNotDivideHyperperiod() -> None:
    offending_lanes = (CadenceLane("offending_lane", 3, 0, 99),)
    with pytest.raises(SimulationError) as raised:
        BaseTickLattice(offending_lanes)
    assert (
        raised.value.semantic_error_code
        is SemanticErrorCode.ERR_CADENCE_NOT_MULTIPLE_OF_BASE_TICK
    )


def should_RejectUnknownLane_When_Queried(fixture_base_tick_lattice: BaseTickLattice) -> None:
    with pytest.raises(KeyError):
        fixture_base_tick_lattice.is_lane_due("no_such_lane", 0)
