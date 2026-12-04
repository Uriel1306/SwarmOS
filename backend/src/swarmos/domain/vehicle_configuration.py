"""The vehicle a run flies: airframe constants plus the selected hardware profiles.

Every number the battery, thrust and thermal kernels read comes from here, so a
kernel never carries a magic number. Each constant states what it is:

* DATASHEET or SPECIFICATION values arrive through the hardware profiles;
* ``ISA`` values are the International Standard Atmosphere;
* ``MODELLED`` values are calibration choices of this engine, stated so they can be
  swept rather than hidden.

``build_vehicle_configuration`` is pure arithmetic over already-validated profiles;
loading and validating them is the application layer's job.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from swarmos.domain.hardware_profiles import HardwareProfile, HardwareProfileKind

#: ISA: standard gravity.
STANDARD_GRAVITY_MPS2: float = 9.80665
#: ISA: sea-level air density.
SEA_LEVEL_AIR_DENSITY_KILOGRAMS_PER_CUBIC_METER: float = 1.225
#: DESIGN CHOICE: ambient air temperature of the default scenario.
DEFAULT_AMBIENT_TEMPERATURE_CELSIUS: float = 25.0

#: SPECIFICATION (v3.0): board temperature at which the companion computer throttles.
BOARD_THROTTLE_TEMPERATURE_CELSIUS: float = 85.0
#: MODELLED: 5 K hysteresis, so a board at the threshold does not chatter.
BOARD_THROTTLE_RECOVERY_TEMPERATURE_CELSIUS: float = 80.0

#: SPECIFICATION (v3.0 section 8): sag must persist this long before a cell is
#: declared depleted, so a short climb transient does not trigger a failsafe.
BATTERY_UNDERVOLTAGE_DEBOUNCE_NS: int = 1_500_000_000


@dataclass(frozen=True)
class AirframeParameters:
    """Airframe constants no component datasheet supplies."""

    #: DESIGN CHOICE: 5-inch class frame, motors, ESCs, flight controller, radio and
    #: sensors, excluding the battery pack and companion computer.
    dry_mass_kilograms: float = 0.35
    #: DESIGN CHOICE: four 5-inch (127 mm) rotors.
    rotor_disk_area_square_meters: float = 4.0 * math.pi * 0.0635**2
    #: MODELLED: momentum-theory figure of merit of a small rotor.
    rotor_figure_of_merit_fractions: float = 0.6
    #: MODELLED: linear drag on air-relative velocity, per second.
    aerodynamic_drag_rate_per_second: float = 0.3
    #: MODELLED: board-to-air thermal resistance and heat capacity (tau = 150 s).
    board_thermal_resistance_kelvin_per_watt: float = 10.0
    board_thermal_capacitance_joules_per_kelvin: float = 15.0
    ambient_temperature_celsius: float = DEFAULT_AMBIENT_TEMPERATURE_CELSIUS


DEFAULT_AIRFRAME_PARAMETERS = AirframeParameters()


@dataclass(frozen=True, eq=False)
class VehicleConfiguration:
    """Swarm-wide scalars and tables the energy and thermal kernels read."""

    total_mass_kilograms: float
    hover_power_watts: float
    aerodynamic_drag_rate_per_second: float
    pack_capacity_coulombs: float
    pack_resistance_ohms: float
    pack_cutoff_voltage_volts: float
    pack_open_circuit_voltage_curve_volts: np.ndarray
    compute_nominal_power_watts: float
    compute_throttled_power_watts: float
    radio_transmit_power_draw_watts: float
    radio_receive_power_draw_watts: float
    radio_transmit_dissipation_watts: float
    radio_receive_dissipation_watts: float
    transmit_power_dbm: float
    board_thermal_resistance_kelvin_per_watt: float
    board_thermal_capacitance_joules_per_kelvin: float
    ambient_temperature_celsius: float


def compute_hover_power_watts(
    total_mass_kilograms: float,
    rotor_disk_area_square_meters: float,
    rotor_figure_of_merit_fractions: float,
    air_density_kilograms_per_cubic_meter: float = SEA_LEVEL_AIR_DENSITY_KILOGRAMS_PER_CUBIC_METER,
) -> float:
    """DERIVED, momentum theory: ``(m g)^1.5 / sqrt(2 rho A) / FM``. Scales as m^1.5."""
    thrust_newtons = total_mass_kilograms * STANDARD_GRAVITY_MPS2
    ideal_power_watts = thrust_newtons**1.5 / math.sqrt(
        2.0 * air_density_kilograms_per_cubic_meter * rotor_disk_area_square_meters
    )
    return ideal_power_watts / rotor_figure_of_merit_fractions


def convert_dbm_to_watts(power_dbm: float) -> float:
    return 10.0 ** ((power_dbm - 30.0) / 10.0)


def _require_kind(profile: HardwareProfile, kind: HardwareProfileKind) -> None:
    if profile.profile_kind is not kind:
        raise ValueError(f"{profile.profile_identifier} is not a {kind.value} profile")


def _build_radio_power(radio: HardwareProfile) -> dict[str, float]:
    """Electrical draw and dissipated heat. Heat is draw minus radiated rf power."""
    supply_voltage_volts = radio.lookup_value("supply_voltage_volts")
    transmit_draw_watts = supply_voltage_volts * (
        radio.lookup_value("transceiver_transmit_current_amperes")
        + radio.lookup_value("front_end_transmit_current_amperes")
    )
    receive_draw_watts = supply_voltage_volts * (
        radio.lookup_value("transceiver_receive_current_amperes")
        + radio.lookup_value("front_end_receive_current_amperes")
    )
    transmit_power_dbm = radio.lookup_value("front_end_transmit_power_dbm")
    return {
        "radio_transmit_power_draw_watts": transmit_draw_watts,
        "radio_receive_power_draw_watts": receive_draw_watts,
        "radio_transmit_dissipation_watts": transmit_draw_watts
        - convert_dbm_to_watts(transmit_power_dbm),
        "radio_receive_dissipation_watts": receive_draw_watts,
        "transmit_power_dbm": transmit_power_dbm,
    }


def _build_pack(battery: HardwareProfile) -> dict:
    """Series pack figures. DC resistance is the 1 kHz AC figure times the ratio."""
    series_cell_counts = battery.lookup_value("series_cell_counts")
    cell_curve_volts = np.array(
        battery.lookup_table("cell_open_circuit_voltage_curve_volts"), dtype=np.float64
    )
    pack_curve_volts = series_cell_counts * cell_curve_volts
    pack_curve_volts.flags.writeable = False
    return {
        "pack_capacity_coulombs": battery.lookup_value("cell_capacity_ampere_hours") * 3600.0,
        "pack_resistance_ohms": series_cell_counts
        * battery.lookup_value("cell_ac_impedance_ohms")
        * battery.lookup_value("cell_dc_to_ac_resistance_ratio_fractions"),
        # The curve's 0 % breakpoint is the operational cutoff (3.00 V per cell).
        "pack_cutoff_voltage_volts": float(pack_curve_volts[0]),
        "pack_open_circuit_voltage_curve_volts": pack_curve_volts,
    }


def build_vehicle_configuration(
    battery: HardwareProfile,
    compute: HardwareProfile,
    radio: HardwareProfile,
    airframe: AirframeParameters = DEFAULT_AIRFRAME_PARAMETERS,
) -> VehicleConfiguration:
    """Combine validated profiles and airframe constants. Orchestration only."""
    _require_kind(battery, HardwareProfileKind.BATTERY_PACK)
    _require_kind(compute, HardwareProfileKind.COMPUTE_MODULE)
    _require_kind(radio, HardwareProfileKind.RADIO_POWER)
    total_mass_kilograms = (
        airframe.dry_mass_kilograms
        + battery.lookup_value("pack_mass_kilograms")
        + compute.lookup_value("module_mass_kilograms")
    )
    return VehicleConfiguration(
        total_mass_kilograms=total_mass_kilograms,
        hover_power_watts=compute_hover_power_watts(
            total_mass_kilograms,
            airframe.rotor_disk_area_square_meters,
            airframe.rotor_figure_of_merit_fractions,
        ),
        aerodynamic_drag_rate_per_second=airframe.aerodynamic_drag_rate_per_second,
        compute_nominal_power_watts=compute.lookup_value("power_maximum_watts"),
        compute_throttled_power_watts=compute.lookup_value("power_minimum_watts"),
        board_thermal_resistance_kelvin_per_watt=airframe.board_thermal_resistance_kelvin_per_watt,
        board_thermal_capacitance_joules_per_kelvin=(
            airframe.board_thermal_capacitance_joules_per_kelvin
        ),
        ambient_temperature_celsius=airframe.ambient_temperature_celsius,
        **_build_pack(battery),
        **_build_radio_power(radio),
    )
