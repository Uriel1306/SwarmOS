"""Wind field, drag, tilt-to-thrust and the body-axis dipole, against closed forms."""

from __future__ import annotations

import math

import numpy as np
import pytest

from swarmos.domain.environment_parameters import WindFieldParameters
from swarmos.domain.vehicle_configuration import STANDARD_GRAVITY_MPS2
from swarmos.engine.kernels.point_mass_integration import (
    compute_analytic_first_order_lag_state,
    step_point_mass_integrator,
)
from swarmos.engine.kernels.rf_link_budget import (
    ANTENNA_NULL_DEPTH_FLOOR_DB,
    ANTENNA_PEAK_GAIN_DBI,
    compute_dipole_pattern_db,
    compute_link_budget,
)
from swarmos.engine.kernels.thrust_attitude_coupling import (
    compute_body_vertical_axis,
    resolve_thrust_attitude,
)
from swarmos.engine.kernels.wind_field import sample_curl_wind_velocities
from tests.conftest import FIXTURE_GLOBAL_SEED, build_pair_registry, build_single_node_registry

pytestmark = pytest.mark.physics_validation

_VORTEX = WindFieldParameters(
    mean_north_velocity_mps=1.5,
    mean_east_velocity_mps=-0.5,
    vortex_amplitude_mps=3.0,
    vortex_wavelength_meters=120.0,
)


def _sample_wind(positions_meters: np.ndarray, wind: WindFieldParameters) -> np.ndarray:
    count = positions_meters.shape[0]
    velocities = np.zeros((count, 3))
    sample_curl_wind_velocities(
        positions_meters, velocities, np.ones(count, dtype=np.uint8), count,
        wind.mean_north_velocity_mps, wind.mean_east_velocity_mps,
        wind.vortex_amplitude_mps, wind.vortex_wavenumber_radians_per_meter,
    )
    return velocities


# --- wind ---------------------------------------------------------------------
def should_ReturnZeroEverywhere_When_FieldIsCalm() -> None:
    positions = np.array([[0.0, 0.0, -50.0], [37.0, -12.0, -20.0]])
    assert np.all(_sample_wind(positions, WindFieldParameters()) == 0.0)


def should_MatchStreamFunctionDerivatives_When_SampledAtAPoint() -> None:
    wavenumber = _VORTEX.vortex_wavenumber_radians_per_meter
    north, east = 17.0, 41.0
    wind = _sample_wind(np.array([[north, east, -30.0]]), _VORTEX)[0]
    assert wind[0] == pytest.approx(1.5 + 3.0 * math.sin(wavenumber * north) * math.cos(wavenumber * east))
    assert wind[1] == pytest.approx(-0.5 - 3.0 * math.cos(wavenumber * north) * math.sin(wavenumber * east))
    assert wind[2] == 0.0


def should_HaveZeroDivergence_When_DifferencedNumerically() -> None:
    """The defining property of a stream-function field, checked at several points."""
    step_meters = 1.0e-3
    for north, east in ((3.0, 7.0), (29.0, -44.0), (91.0, 13.0)):
        probes = np.array([
            [north + step_meters, east, 0.0], [north - step_meters, east, 0.0],
            [north, east + step_meters, 0.0], [north, east - step_meters, 0.0],
        ])
        wind = _sample_wind(probes, _VORTEX)
        divergence = (wind[0, 0] - wind[1, 0] + wind[2, 1] - wind[3, 1]) / (2.0 * step_meters)
        assert abs(divergence) < 1.0e-6


def should_HaveNonZeroCurl_When_VortexAmplitudeIsSet() -> None:
    """Otherwise the field would be a uniform breeze and not a curl field at all."""
    step_meters = 1.0e-3
    north, east = 30.0, 30.0  # sin(k x) sin(k y) is large here for a 120 m wavelength
    probes = np.array([
        [north + step_meters, east, 0.0], [north - step_meters, east, 0.0],
        [north, east + step_meters, 0.0], [north, east - step_meters, 0.0],
    ])
    wind = _sample_wind(probes, _VORTEX)
    curl = (wind[0, 1] - wind[1, 1] - wind[2, 0] + wind[3, 0]) / (2.0 * step_meters)
    wavenumber = _VORTEX.vortex_wavenumber_radians_per_meter
    expected = 2.0 * 3.0 * wavenumber * math.sin(wavenumber * north) * math.sin(wavenumber * east)
    assert curl == pytest.approx(expected, rel=1e-5)
    assert abs(curl) > 0.1


# --- drag --------------------------------------------------------------------
def _step_with_drag(registry, step_counts: int, drag_rate: float) -> None:
    for _ in range(step_counts):
        step_point_mass_integrator(
            registry.drone_positions_meters, registry.drone_velocities_mps,
            registry.drone_accelerations_mps2, registry.commanded_velocities_mps,
            registry.acceleration_time_constants_seconds, registry.maximum_speeds_mps,
            registry.maximum_accelerations_mps2, registry.is_alive_flags, 1, 1.0e-3,
            registry.wind_velocities_mps, registry.control_accelerations_mps2, drag_rate,
        )


def should_MatchDraggedFirstOrderLag_When_WindAndCommandApplied() -> None:
    """With drag the model stays first order, with a shifted target and time constant."""
    registry = build_single_node_registry()
    time_constant, drag_rate, command, wind = 0.30, 0.3, 2.0, 4.0
    registry.commanded_velocities_mps[0, 0] = command
    registry.wind_velocities_mps[0, 0] = wind
    _step_with_drag(registry, 1500, drag_rate)

    rate = 1.0 / time_constant + drag_rate
    steady_velocity = (command / time_constant + drag_rate * wind) / rate
    expected_position, expected_velocity = compute_analytic_first_order_lag_state(
        0.0, 0.0, steady_velocity, 1.0 / rate, 1.5
    )
    assert registry.drone_velocities_mps[0, 0] == pytest.approx(expected_velocity, abs=1e-9)
    assert registry.drone_positions_meters[0, 0] == pytest.approx(expected_position, abs=1e-9)


def should_DriftDownwind_When_HoldingZeroCommandInWind() -> None:
    """A drone told to hover is pushed along: the steady error is c w / (1/tau + c)."""
    registry = build_single_node_registry()
    registry.wind_velocities_mps[0, 1] = 5.0
    _step_with_drag(registry, 5000, 0.3)
    expected = 0.3 * 5.0 / (1.0 / 0.30 + 0.3)
    assert registry.drone_velocities_mps[0, 1] == pytest.approx(expected, rel=1e-6)
    # The rotors lean into the wind to resist it, so control opposes the drift.
    assert registry.control_accelerations_mps2[0, 1] < 0.0


# --- tilt-to-thrust ----------------------------------------------------------
def _resolve_attitude(control_acceleration, heading=(1.0, 0.0, 0.0, 0.0)):
    control = np.array([control_acceleration], dtype=np.float64)
    headings = np.array([heading], dtype=np.float64)
    orientation = np.zeros((1, 4))
    thrust = np.zeros(1)
    resolve_thrust_attitude(
        control, headings, orientation, thrust, np.ones(1, dtype=np.uint8), 1,
        STANDARD_GRAVITY_MPS2,
    )
    return orientation[0], thrust[0]


def should_ReturnHeadingExactly_When_Hovering() -> None:
    heading = (math.cos(0.4), 0.0, 0.0, math.sin(0.4))
    orientation, thrust = _resolve_attitude((0.0, 0.0, 0.0), heading)
    assert tuple(orientation) == heading
    assert thrust == STANDARD_GRAVITY_MPS2


def should_TiltBodyAxisAgainstSpecificForce_When_Accelerating() -> None:
    acceleration = (3.0, -1.0, 0.5)
    orientation, thrust = _resolve_attitude(acceleration)
    force = np.array([3.0, -1.0, 0.5 - STANDARD_GRAVITY_MPS2])
    assert thrust == pytest.approx(np.linalg.norm(force))
    axis = np.array(compute_body_vertical_axis(*orientation))
    assert np.allclose(axis, -force / np.linalg.norm(force), atol=1e-12)
    assert np.linalg.norm(orientation) == pytest.approx(1.0, abs=1e-12)


def should_TiltByArctangentOfAccelerationOverGravity_When_AcceleratingNorth() -> None:
    orientation, _ = _resolve_attitude((4.0, 0.0, 0.0))
    axis = compute_body_vertical_axis(*orientation)
    tilt_radians = math.acos(axis[2])
    assert tilt_radians == pytest.approx(math.atan2(4.0, STANDARD_GRAVITY_MPS2), abs=1e-12)
    assert axis[0] < 0.0  # body z swings aft, so the thrust points forward


def should_KeepBodyAxisIndependentOfHeading_When_Yawed() -> None:
    """Heading turns the airframe about its own z; it cannot change where thrust points."""
    level, _ = _resolve_attitude((2.0, 1.0, 0.0))
    yawed, _ = _resolve_attitude((2.0, 1.0, 0.0), (math.cos(0.7), 0.0, 0.0, math.sin(0.7)))
    assert np.allclose(compute_body_vertical_axis(*level), compute_body_vertical_axis(*yawed), atol=1e-12)


def should_HoldLevel_When_InFreeFall() -> None:
    orientation, thrust = _resolve_attitude((0.0, 0.0, STANDARD_GRAVITY_MPS2))
    assert thrust == 0.0
    assert tuple(orientation) == (1.0, 0.0, 0.0, 0.0)


# --- the body-axis dipole ----------------------------------------------------
def should_ReproduceWorldVerticalPatternBitForBit_When_DroneIsLevel() -> None:
    """Every Milestone 2 link figure depends on this reduction being exact."""
    for delta in ((30.0, 40.0, -10.0), (5.0, -2.0, 60.0), (100.0, 0.0, 0.0)):
        slant = math.sqrt(sum(component * component for component in delta))
        expected = 20.0 * math.log10(math.sqrt(delta[0] ** 2 + delta[1] ** 2) / slant)
        actual = compute_dipole_pattern_db(*delta, slant, 0.0, 0.0, 1.0, ANTENNA_NULL_DEPTH_FLOOR_DB)
        assert actual == expected


def should_PointNullAtNeighbour_When_BankedNinetyDegreesTowardIt() -> None:
    """A transmitter rolled so its dipole axis points at the receiver loses the link."""
    registry = build_pair_registry(separation_meters=100.0)
    compute_link_budget(registry, FIXTURE_GLOBAL_SEED, 0, is_fading_enabled=False)
    level_gain_db = float(registry.pair_antenna_gains_db[0, 1])
    assert level_gain_db == pytest.approx(2.0 * ANTENNA_PEAK_GAIN_DBI)

    # Rotate the transmitter 90 degrees about east: body z now points north, at node 1.
    half = math.pi / 4.0
    registry.drone_orientation_quaternions[0, :] = (math.cos(half), 0.0, math.sin(half), 0.0)
    compute_link_budget(registry, FIXTURE_GLOBAL_SEED, 0, is_fading_enabled=False)
    banked_gain_db = float(registry.pair_antenna_gains_db[0, 1])
    assert banked_gain_db == pytest.approx(
        2.0 * ANTENNA_PEAK_GAIN_DBI + ANTENNA_NULL_DEPTH_FLOOR_DB, abs=1e-9
    )
