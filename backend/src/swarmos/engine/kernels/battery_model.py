"""Pack discharge: power demand, Thevenin current, terminal sag, and the depletion debounce.

The pack is an open-circuit voltage source in series with its DC resistance. For a
power demand ``P`` the current solves ``P = (V_ocv - I R) I``, whose physical root is

    I = (V_ocv - sqrt(V_ocv^2 - 4 R P)) / (2 R)

A negative discriminant means no current delivers ``P``: the demand exceeds the
pack's maximum power ``V_ocv^2 / 4R``. That is ``ERR_BATTERY_POWER_LIMIT_EXCEEDED``
(DEGRADE), and the deterministic recovery is to saturate at the maximum-power
current ``V_ocv / 2R`` and count the step.

Propulsion power follows momentum theory, ``P_hover (|f| / g)^1.5``, where ``|f|`` is
the thrust specific force from the attitude kernel. Hover power itself scales as
``m^1.5``, which ``domain.vehicle_configuration`` derives.

A cell is declared depleted only after its terminal voltage has stayed below cutoff
for the whole debounce window (1.5 s, v3.0 section 8), so a climb transient sags
without triggering a failsafe.
"""

from __future__ import annotations

import math

import numpy as np

from swarmos.engine.compiled import kernel
from swarmos.engine.registry.entity_component_registry import (
    UNDERVOLTAGE_NOT_ACTIVE_TIMESTAMP_NS,
)


@kernel()
def interpolate_open_circuit_voltage_volts(
    open_circuit_voltage_curve_volts: np.ndarray, state_of_charge_fractions: float
) -> float:
    """Piecewise-linear lookup on uniform breakpoints. Index arithmetic, no search."""
    clamped_fractions = min(max(state_of_charge_fractions, 0.0), 1.0)
    interval_counts = open_circuit_voltage_curve_volts.shape[0] - 1
    position = clamped_fractions * interval_counts
    lower_index = min(int(position), interval_counts - 1)
    weight = position - lower_index
    lower_volts = open_circuit_voltage_curve_volts[lower_index]
    upper_volts = open_circuit_voltage_curve_volts[lower_index + 1]
    return lower_volts + weight * (upper_volts - lower_volts)


@kernel()
def solve_pack_current_amperes(
    open_circuit_voltage_volts: float, pack_resistance_ohms: float, power_demand_watts: float
) -> tuple:
    """``(current, is_power_limited)`` for one demand. Pure, so it is tested directly."""
    if pack_resistance_ohms <= 0.0:
        return power_demand_watts / open_circuit_voltage_volts, False
    discriminant = (
        open_circuit_voltage_volts * open_circuit_voltage_volts
        - 4.0 * pack_resistance_ohms * power_demand_watts
    )
    if discriminant < 0.0:
        return open_circuit_voltage_volts / (2.0 * pack_resistance_ohms), True
    return (open_circuit_voltage_volts - math.sqrt(discriminant)) / (
        2.0 * pack_resistance_ohms
    ), False


@kernel()
def compute_electrical_power_demand_watts(
    thrust_specific_force_magnitude_mps2: float,
    is_transmitting: bool,
    is_throttled: bool,
    hover_power_watts: float,
    gravity_mps2: float,
    compute_nominal_power_watts: float,
    compute_throttled_power_watts: float,
    radio_transmit_power_draw_watts: float,
    radio_receive_power_draw_watts: float,
) -> float:
    """Propulsion plus compute plus radio, for one drone at one instant."""
    propulsion_watts = hover_power_watts * (thrust_specific_force_magnitude_mps2 / gravity_mps2) ** 1.5
    compute_watts = compute_throttled_power_watts if is_throttled else compute_nominal_power_watts
    radio_watts = (
        radio_transmit_power_draw_watts if is_transmitting else radio_receive_power_draw_watts
    )
    return propulsion_watts + compute_watts + radio_watts


@kernel()
def integrate_battery_discharge(
    thrust_specific_force_magnitudes_mps2: np.ndarray,
    radio_transmission_end_timestamps_ns: np.ndarray,
    is_compute_thermally_throttled_flags: np.ndarray,
    battery_state_of_charge_fractions: np.ndarray,
    battery_terminal_voltages_volts: np.ndarray,
    battery_currents_amperes: np.ndarray,
    electrical_power_demands_watts: np.ndarray,
    battery_delivered_energies_joules: np.ndarray,
    battery_undervoltage_start_timestamps_ns: np.ndarray,
    is_battery_depleted_flags: np.ndarray,
    battery_power_limit_exceeded_counts: np.ndarray,
    is_alive_flags: np.ndarray,
    drone_count_counts: int,
    current_timestamp_ns: int,
    step_duration_seconds: float,
    undervoltage_debounce_ns: int,
    pack_open_circuit_voltage_curve_volts: np.ndarray,
    pack_resistance_ohms: float,
    pack_capacity_coulombs: float,
    pack_cutoff_voltage_volts: float,
    hover_power_watts: float,
    gravity_mps2: float,
    compute_nominal_power_watts: float,
    compute_throttled_power_watts: float,
    radio_transmit_power_draw_watts: float,
    radio_receive_power_draw_watts: float,
) -> int:
    """One discharge step for every live drone. Returns the power-limited step count."""
    power_limited_counts = 0
    for drone_index in range(drone_count_counts):
        if is_alive_flags[drone_index] == 0:
            continue
        power_demand_watts = compute_electrical_power_demand_watts(
            thrust_specific_force_magnitudes_mps2[drone_index],
            current_timestamp_ns < radio_transmission_end_timestamps_ns[drone_index],
            is_compute_thermally_throttled_flags[drone_index] != 0,
            hover_power_watts,
            gravity_mps2,
            compute_nominal_power_watts,
            compute_throttled_power_watts,
            radio_transmit_power_draw_watts,
            radio_receive_power_draw_watts,
        )
        open_circuit_voltage_volts = interpolate_open_circuit_voltage_volts(
            pack_open_circuit_voltage_curve_volts, battery_state_of_charge_fractions[drone_index]
        )
        current_amperes, is_power_limited = solve_pack_current_amperes(
            open_circuit_voltage_volts, pack_resistance_ohms, power_demand_watts
        )
        if is_power_limited:
            battery_power_limit_exceeded_counts[drone_index] += 1
            power_limited_counts += 1
        terminal_voltage_volts = open_circuit_voltage_volts - current_amperes * pack_resistance_ohms

        electrical_power_demands_watts[drone_index] = power_demand_watts
        battery_currents_amperes[drone_index] = current_amperes
        battery_terminal_voltages_volts[drone_index] = terminal_voltage_volts
        battery_delivered_energies_joules[drone_index] += (
            terminal_voltage_volts * current_amperes * step_duration_seconds
        )
        battery_state_of_charge_fractions[drone_index] = max(
            battery_state_of_charge_fractions[drone_index]
            - current_amperes * step_duration_seconds / pack_capacity_coulombs,
            0.0,
        )

        if terminal_voltage_volts >= pack_cutoff_voltage_volts:
            battery_undervoltage_start_timestamps_ns[drone_index] = (
                UNDERVOLTAGE_NOT_ACTIVE_TIMESTAMP_NS
            )
        elif battery_undervoltage_start_timestamps_ns[drone_index] == (
            UNDERVOLTAGE_NOT_ACTIVE_TIMESTAMP_NS
        ):
            battery_undervoltage_start_timestamps_ns[drone_index] = current_timestamp_ns
        elif (
            current_timestamp_ns - battery_undervoltage_start_timestamps_ns[drone_index]
            >= undervoltage_debounce_ns
        ):
            is_battery_depleted_flags[drone_index] = 1
    return power_limited_counts
