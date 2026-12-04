"""Companion-board temperature: a first-order thermal RC with throttling at 85 C.

    C dT/dt = P - (T - T_ambient) / R

For power held constant over a step the solution is exact,

    T(t + dt) = T_ss + (T(t) - T_ss) exp(-dt / (R C)),   T_ss = T_ambient + P R

so the kernel uses it directly: unconditionally stable, and testable against the
closed form to rounding.

``P`` is **dissipated** power: compute power plus the radio's electrical draw minus
the rf power it radiates, because radiated power leaves the board.

Throttling is ``ERR_COMPUTE_THERMAL_THROTTLED`` (DEGRADE): at 85 C the compute module
drops to its minimum power, and it recovers only at 80 C, so the flag cannot chatter.
"""

from __future__ import annotations

import math

import numpy as np

from swarmos.engine.compiled import kernel


@kernel()
def advance_board_temperatures(
    board_temperatures_celsius: np.ndarray,
    board_dissipated_powers_watts: np.ndarray,
    is_compute_thermally_throttled_flags: np.ndarray,
    radio_transmission_end_timestamps_ns: np.ndarray,
    is_alive_flags: np.ndarray,
    drone_count_counts: int,
    current_timestamp_ns: int,
    step_duration_seconds: float,
    thermal_resistance_kelvin_per_watt: float,
    thermal_capacitance_joules_per_kelvin: float,
    ambient_temperature_celsius: float,
    compute_nominal_power_watts: float,
    compute_throttled_power_watts: float,
    radio_transmit_dissipation_watts: float,
    radio_receive_dissipation_watts: float,
    throttle_temperature_celsius: float,
    recovery_temperature_celsius: float,
) -> int:
    """Advance every live board one step. Returns how many began throttling."""
    decay = math.exp(
        -step_duration_seconds
        / (thermal_resistance_kelvin_per_watt * thermal_capacitance_joules_per_kelvin)
    )
    newly_throttled_counts = 0
    for drone_index in range(drone_count_counts):
        if is_alive_flags[drone_index] == 0:
            continue
        is_throttled = is_compute_thermally_throttled_flags[drone_index] != 0
        compute_watts = compute_throttled_power_watts if is_throttled else compute_nominal_power_watts
        radio_watts = (
            radio_transmit_dissipation_watts
            if current_timestamp_ns < radio_transmission_end_timestamps_ns[drone_index]
            else radio_receive_dissipation_watts
        )
        dissipated_watts = compute_watts + radio_watts
        steady_state_celsius = (
            ambient_temperature_celsius + dissipated_watts * thermal_resistance_kelvin_per_watt
        )
        temperature_celsius = steady_state_celsius + (
            board_temperatures_celsius[drone_index] - steady_state_celsius
        ) * decay

        board_temperatures_celsius[drone_index] = temperature_celsius
        board_dissipated_powers_watts[drone_index] = dissipated_watts
        if not is_throttled and temperature_celsius >= throttle_temperature_celsius:
            is_compute_thermally_throttled_flags[drone_index] = 1
            newly_throttled_counts += 1
        elif is_throttled and temperature_celsius <= recovery_temperature_celsius:
            is_compute_thermally_throttled_flags[drone_index] = 0
    return newly_throttled_counts
