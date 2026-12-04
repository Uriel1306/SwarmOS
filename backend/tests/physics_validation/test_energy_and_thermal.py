"""Battery and board-thermal kernels, against closed forms and the ruled pack figures."""

from __future__ import annotations

import math

import numpy as np
import pytest

from swarmos.domain.vehicle_configuration import (
    BATTERY_UNDERVOLTAGE_DEBOUNCE_NS,
    BOARD_THROTTLE_RECOVERY_TEMPERATURE_CELSIUS,
    BOARD_THROTTLE_TEMPERATURE_CELSIUS,
    STANDARD_GRAVITY_MPS2,
    AirframeParameters,
    compute_hover_power_watts,
)
from swarmos.engine.kernels.battery_model import (
    integrate_battery_discharge,
    interpolate_open_circuit_voltage_volts,
    solve_pack_current_amperes,
)
from swarmos.engine.kernels.board_thermal_model import advance_board_temperatures
from tests.conftest import build_default_frame_context, build_single_node_registry

pytestmark = pytest.mark.physics_validation

_VEHICLE = build_default_frame_context().vehicle
_STEP_SECONDS = 0.01
_STEP_NS = 10_000_000


# --- the ruled pack figures (Samsung 50S, 6S1P) ------------------------------
def should_ScaleAcImpedanceByOnePointEight_When_PackResistanceBuilt() -> None:
    assert _VEHICLE.pack_resistance_ohms == pytest.approx(6 * 0.014 * 1.8)


def should_SpanEighteenToTwentyFivePointTwoVolts_When_PackCurveBuilt() -> None:
    curve = _VEHICLE.pack_open_circuit_voltage_curve_volts
    assert curve[0] == pytest.approx(18.0)
    assert curve[-1] == pytest.approx(25.2)
    assert _VEHICLE.pack_cutoff_voltage_volts == pytest.approx(18.0)
    assert np.all(np.diff(curve) > 0.0)
    assert not curve.flags.writeable


def should_CarryMinimumCapacityInCoulombs_When_PackBuilt() -> None:
    assert _VEHICLE.pack_capacity_coulombs == pytest.approx(4.8 * 3600.0)


def should_SubtractRadiatedPower_When_TransmitDissipationDerived() -> None:
    """20 dBm is 0.1 W that leaves as rf, not as heat."""
    assert _VEHICLE.radio_transmit_power_draw_watts == pytest.approx(3.3 * (0.024 + 0.110))
    assert _VEHICLE.radio_transmit_dissipation_watts == pytest.approx(
        _VEHICLE.radio_transmit_power_draw_watts - 0.1
    )


# --- hover power -------------------------------------------------------------
def should_ScaleAsMassToTheOnePointFive_When_HoverPowerComputed() -> None:
    airframe = AirframeParameters()
    light = compute_hover_power_watts(0.5, airframe.rotor_disk_area_square_meters, 0.6)
    heavy = compute_hover_power_watts(1.0, airframe.rotor_disk_area_square_meters, 0.6)
    assert heavy / light == pytest.approx(2.0**1.5)


def should_MatchMomentumTheory_When_DefaultVehicleHovers() -> None:
    airframe = AirframeParameters()
    thrust_newtons = _VEHICLE.total_mass_kilograms * STANDARD_GRAVITY_MPS2
    expected = thrust_newtons**1.5 / math.sqrt(2 * 1.225 * airframe.rotor_disk_area_square_meters) / 0.6
    assert _VEHICLE.hover_power_watts == pytest.approx(expected)
    assert _VEHICLE.total_mass_kilograms == pytest.approx(0.35 + 0.432 + 0.025)


# --- open-circuit voltage and current ----------------------------------------
@pytest.mark.parametrize(
    ("state_of_charge", "expected_cell_volts"),
    [(0.0, 3.00), (1.0, 4.20), (0.5, 3.66), (0.55, 3.69), (-0.2, 3.00), (1.3, 4.20)],
)
def should_InterpolateLinearlyAndClamp_When_OcvLookedUp(state_of_charge, expected_cell_volts) -> None:
    volts = interpolate_open_circuit_voltage_volts(
        _VEHICLE.pack_open_circuit_voltage_curve_volts, state_of_charge
    )
    assert volts == pytest.approx(6 * expected_cell_volts)


def should_DeliverRequestedPower_When_DemandIsFeasible() -> None:
    current, is_limited = solve_pack_current_amperes(24.0, 0.15, 300.0)
    assert not is_limited
    assert (24.0 - current * 0.15) * current == pytest.approx(300.0)


def should_SaturateAtMaximumPowerCurrent_When_DemandExceedsPackLimit() -> None:
    """V^2 / 4R = 960 W here; asking for more must saturate, not produce a NaN."""
    current, is_limited = solve_pack_current_amperes(24.0, 0.15, 2000.0)
    assert is_limited
    assert current == pytest.approx(24.0 / 0.3)


def should_DivideByVoltage_When_ResistanceIsZero() -> None:
    current, is_limited = solve_pack_current_amperes(24.0, 0.0, 120.0)
    assert current == 5.0 and not is_limited


# --- discharge integration ---------------------------------------------------
def _discharge(registry, step_counts: int, thrust_mps2: float, start_ns: int = 0,
               capacity_coulombs: float | None = None) -> int:
    registry.thrust_specific_force_magnitudes_mps2[0] = thrust_mps2
    limited = 0
    for step in range(step_counts):
        limited += integrate_battery_discharge(
            registry.thrust_specific_force_magnitudes_mps2,
            registry.radio_transmission_end_timestamps_ns,
            registry.is_compute_thermally_throttled_flags,
            registry.battery_state_of_charge_fractions,
            registry.battery_terminal_voltages_volts,
            registry.battery_currents_amperes,
            registry.electrical_power_demands_watts,
            registry.battery_delivered_energies_joules,
            registry.battery_undervoltage_start_timestamps_ns,
            registry.is_battery_depleted_flags,
            registry.battery_power_limit_exceeded_counts,
            registry.is_alive_flags, 1, start_ns + step * _STEP_NS, _STEP_SECONDS,
            BATTERY_UNDERVOLTAGE_DEBOUNCE_NS,
            _VEHICLE.pack_open_circuit_voltage_curve_volts,
            _VEHICLE.pack_resistance_ohms,
            capacity_coulombs or _VEHICLE.pack_capacity_coulombs,
            _VEHICLE.pack_cutoff_voltage_volts,
            _VEHICLE.hover_power_watts, STANDARD_GRAVITY_MPS2,
            _VEHICLE.compute_nominal_power_watts, _VEHICLE.compute_throttled_power_watts,
            _VEHICLE.radio_transmit_power_draw_watts, _VEHICLE.radio_receive_power_draw_watts,
        )
    return limited


def should_DrawHoverPlusAvionics_When_Hovering() -> None:
    registry = build_single_node_registry()
    _discharge(registry, 1, STANDARD_GRAVITY_MPS2)
    expected = (
        _VEHICLE.hover_power_watts + _VEHICLE.compute_nominal_power_watts
        + _VEHICLE.radio_receive_power_draw_watts
    )
    assert registry.electrical_power_demands_watts[0] == pytest.approx(expected)
    assert registry.battery_terminal_voltages_volts[0] < 25.2


def should_RemoveChargeEqualToIntegratedCurrent_When_Discharged() -> None:
    registry = build_single_node_registry()
    charge_coulombs = 0.0
    for _ in range(200):
        _discharge(registry, 1, STANDARD_GRAVITY_MPS2)
        charge_coulombs += registry.battery_currents_amperes[0] * _STEP_SECONDS
    assert 1.0 - registry.battery_state_of_charge_fractions[0] == pytest.approx(
        charge_coulombs / _VEHICLE.pack_capacity_coulombs, rel=1e-12
    )


def should_GrowEnergyMonotonically_When_Discharged() -> None:
    registry = build_single_node_registry()
    previous_joules = 0.0
    for _ in range(100):
        _discharge(registry, 1, 1.3 * STANDARD_GRAVITY_MPS2)
        assert registry.battery_delivered_energies_joules[0] > previous_joules
        previous_joules = registry.battery_delivered_energies_joules[0]


def should_SagMoreUnderClimb_When_ThrustIncreases() -> None:
    hover, climb = build_single_node_registry(), build_single_node_registry()
    _discharge(hover, 1, STANDARD_GRAVITY_MPS2)
    _discharge(climb, 1, 1.8 * STANDARD_GRAVITY_MPS2)
    assert climb.battery_terminal_voltages_volts[0] < hover.battery_terminal_voltages_volts[0]


def should_NotDeclareDepletion_When_SagIsShorterThanDebounce() -> None:
    """A sag that lasts 1.49 s is a transient, not an empty pack."""
    registry = build_single_node_registry()
    registry.battery_state_of_charge_fractions[0] = 0.0  # OCV at the 18.0 V cutoff
    _discharge(registry, 149, STANDARD_GRAVITY_MPS2)
    assert registry.battery_terminal_voltages_volts[0] < _VEHICLE.pack_cutoff_voltage_volts
    assert registry.is_battery_depleted_flags[0] == 0
    _discharge(registry, 2, STANDARD_GRAVITY_MPS2, start_ns=149 * _STEP_NS)
    assert registry.is_battery_depleted_flags[0] == 1


def should_ResetDebounce_When_VoltageRecoversAboveCutoff() -> None:
    registry = build_single_node_registry()
    registry.battery_state_of_charge_fractions[0] = 0.0
    _discharge(registry, 100, STANDARD_GRAVITY_MPS2)
    assert registry.battery_undervoltage_start_timestamps_ns[0] == 0
    registry.battery_state_of_charge_fractions[0] = 0.9
    _discharge(registry, 1, STANDARD_GRAVITY_MPS2, start_ns=100 * _STEP_NS)
    assert registry.battery_undervoltage_start_timestamps_ns[0] == -1


def should_CountPowerLimitedSteps_When_ThrustIsImpossible() -> None:
    registry = build_single_node_registry()
    limited = _discharge(registry, 3, 50.0 * STANDARD_GRAVITY_MPS2)
    assert limited == 3
    assert registry.battery_power_limit_exceeded_counts[0] == 3
    assert np.isfinite(registry.battery_terminal_voltages_volts[0])


# --- board thermal ------------------------------------------------------------
def _heat(registry, step_counts: int, nominal_watts: float, throttled_watts: float,
          step_seconds: float = 1.0) -> int:
    started = 0
    for _ in range(step_counts):
        started += advance_board_temperatures(
            registry.board_temperatures_celsius,
            registry.board_dissipated_powers_watts,
            registry.is_compute_thermally_throttled_flags,
            registry.radio_transmission_end_timestamps_ns,
            registry.is_alive_flags, 1, 10**12, step_seconds,
            10.0, 15.0, 25.0, nominal_watts, throttled_watts, 0.3, 0.0,
            BOARD_THROTTLE_TEMPERATURE_CELSIUS, BOARD_THROTTLE_RECOVERY_TEMPERATURE_CELSIUS,
        )
    return started


def should_MatchClosedFormRcResponse_When_PowerIsConstant() -> None:
    registry = build_single_node_registry()
    _heat(registry, 90, 3.0, 3.0)
    expected = 25.0 + 30.0 + (25.0 - 55.0) * math.exp(-90.0 / 150.0)
    assert registry.board_temperatures_celsius[0] == pytest.approx(expected, abs=1e-9)


def should_ApproachAmbientPlusPowerTimesResistance_When_Settled() -> None:
    registry = build_single_node_registry()
    _heat(registry, 3000, 3.0, 3.0)
    assert registry.board_temperatures_celsius[0] == pytest.approx(55.0, abs=1e-6)


def should_ThrottleAtEightyFiveAndRecoverAtEighty_When_BoardHeats() -> None:
    """15 W settles at 175 C, so throttling must engage; 3 W settles at 55 C."""
    registry = build_single_node_registry()
    temperatures, flags = [], []
    for _ in range(200):
        _heat(registry, 1, 15.0, 3.0)
        temperatures.append(float(registry.board_temperatures_celsius[0]))
        flags.append(int(registry.is_compute_thermally_throttled_flags[0]))
    first_on = flags.index(1)
    assert temperatures[first_on] >= BOARD_THROTTLE_TEMPERATURE_CELSIUS
    assert temperatures[first_on - 1] < BOARD_THROTTLE_TEMPERATURE_CELSIUS
    first_off = flags.index(0, first_on)
    assert temperatures[first_off] <= BOARD_THROTTLE_RECOVERY_TEMPERATURE_CELSIUS
    assert temperatures[first_off - 1] > BOARD_THROTTLE_RECOVERY_TEMPERATURE_CELSIUS


def should_LimitCycleBetweenThresholds_When_NominalPowerCannotBeSustained() -> None:
    """A finding, not a defect: such a board oscillates inside the hysteresis band."""
    registry = build_single_node_registry()
    _heat(registry, 200, 15.0, 3.0)
    onsets = _heat(registry, 400, 15.0, 3.0)
    assert onsets >= 2
    assert registry.board_temperatures_celsius[0] < BOARD_THROTTLE_TEMPERATURE_CELSIUS + 5.0


def should_NeverThrottle_When_SteadyStateIsBelowThreshold() -> None:
    registry = build_single_node_registry()
    assert _heat(registry, 3000, 3.5, 2.5) == 0
