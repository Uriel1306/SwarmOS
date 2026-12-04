"""Hardware profiles: every component parameter carries its value *and* its provenance.

A profile is a named set of SI-valued parameters for one part (a crystal, a cell, a
companion computer, a sensor). Each parameter records where its number came from, so
a reviewer can tell a datasheet figure from a specification benchmark or a value
derived by arithmetic, and assembly can refuse a run built on a number nobody can
trace.

This module is pure data. Reading YAML lives in
``application.hardware_profile_loader`` and the refusal lives in
``application.assembly_checks.validate_hardware_profile``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Mapping


class ParameterSourceKind(str, Enum):
    """Where a parameter value was read from, strongest first."""

    #: Read from the manufacturer's datasheet, product specification or brief.
    DATASHEET = "datasheet"
    #: A distributor or third-party transcription of manufacturer data. Accepted, but
    #: reported, because the primary document could not be consulted.
    SECONDARY_SOURCE = "secondary_source"
    #: A benchmark figure from the SwarmOS v3.0 master specification, used where no
    #: manufacturer publishes one (inference latency on a given board, for example).
    SPECIFICATION = "specification"
    #: Computed from other cited figures; the note carries the arithmetic.
    DERIVED = "derived"
    #: A configuration decision of this engine, not a property of the part.
    DESIGN_CHOICE = "design_choice"
    #: No traceable source. Assembly refuses a profile containing one.
    UNVERIFIED = "unverified"


ACCEPTED_SOURCE_KINDS: frozenset[ParameterSourceKind] = frozenset(
    kind for kind in ParameterSourceKind if kind is not ParameterSourceKind.UNVERIFIED
)


class HardwareProfileKind(str, Enum):
    """The component category a profile describes."""

    CRYSTAL_OSCILLATOR = "crystal_oscillator"
    BATTERY_PACK = "battery_pack"
    COMPUTE_MODULE = "compute_module"
    INERTIAL_MEASUREMENT_UNIT = "inertial_measurement_unit"
    BAROMETER = "barometer"
    MAGNETOMETER = "magnetometer"
    OPTICAL_FLOW_SENSOR = "optical_flow_sensor"
    RADIO_POWER = "radio_power"


class HardwareProfileRole(str, Enum):
    """Whether a profile ships ready to run or only for comparison."""

    #: Must pass assembly with no override. A test enforces this for every one.
    DEFAULT = "default"
    #: Shipped for trade studies; may hold UNVERIFIED values the operator must supply.
    COMPARISON = "comparison"


#: The parameters each kind must carry, every name suffixed with its SI unit.
REQUIRED_PARAMETER_NAMES: Mapping[HardwareProfileKind, tuple[str, ...]] = MappingProxyType(
    {
        HardwareProfileKind.CRYSTAL_OSCILLATOR: (
            "nominal_frequency_hz",
            "frequency_temperature_stability_ppm",
            "operating_temperature_minimum_celsius",
            "operating_temperature_maximum_celsius",
            "first_year_aging_ppm",
        ),
        HardwareProfileKind.BATTERY_PACK: (
            "series_cell_counts",
            "cell_nominal_voltage_volts",
            "cell_charge_cutoff_voltage_volts",
            "cell_discharge_cutoff_voltage_volts",
            "cell_capacity_ampere_hours",
            "cell_ac_impedance_ohms",
            "cell_dc_to_ac_resistance_ratio_fractions",
            "cell_open_circuit_voltage_curve_volts",
            "cell_maximum_continuous_current_amperes",
            "pack_mass_kilograms",
        ),
        HardwareProfileKind.COMPUTE_MODULE: (
            "module_mass_kilograms",
            "power_minimum_watts",
            "power_maximum_watts",
            "inference_latency_minimum_ns",
            "inference_latency_maximum_ns",
            "inference_rate_hz",
        ),
        HardwareProfileKind.INERTIAL_MEASUREMENT_UNIT: (
            "gyroscope_noise_density_radps_per_sqrt_hz",
            "accelerometer_noise_density_mps2_per_sqrt_hz",
            "gyroscope_initial_zero_rate_offset_radps",
            "gyroscope_offset_temperature_coefficient_radps_per_kelvin",
            "accelerometer_offset_temperature_coefficient_mps2_per_kelvin",
            "gyroscope_full_scale_radps",
            "accelerometer_full_scale_mps2",
        ),
        HardwareProfileKind.BAROMETER: (
            "relative_pressure_accuracy_pascals",
            "pressure_noise_pascals",
        ),
        HardwareProfileKind.MAGNETOMETER: (
            "horizontal_axis_range_teslas",
            "vertical_axis_range_teslas",
            "resolution_teslas",
            "quantisation_noise_teslas",
        ),
        HardwareProfileKind.OPTICAL_FLOW_SENSOR: (
            "field_of_view_radians",
            "minimum_working_distance_meters",
            "maximum_angular_rate_radps",
            "measurement_rate_hz",
        ),
        HardwareProfileKind.RADIO_POWER: (
            "supply_voltage_volts",
            "transceiver_transmit_current_amperes",
            "transceiver_transmit_power_dbm",
            "transceiver_receive_current_amperes",
            "front_end_transmit_current_amperes",
            "front_end_transmit_power_dbm",
            "front_end_receive_noise_figure_db",
            "front_end_receive_current_amperes",
        ),
    }
)


#: State-of-charge breakpoints of every ``*_curve_volts`` table: 0 %, 10 %, ... 100 %.
#: Uniform, so a kernel's lookup is index arithmetic rather than a search.
CURVE_BREAKPOINT_COUNTS: int = 11


@dataclass(frozen=True)
class SourcedParameter:
    """One value, scalar or a uniform-breakpoint table, and its source."""

    value: float | tuple[float, ...]
    source_kind: ParameterSourceKind
    source_reference: str
    note: str = ""


@dataclass(frozen=True)
class HardwareProfile:
    """A named, immutable set of sourced parameters for one part."""

    profile_identifier: str
    profile_kind: HardwareProfileKind
    profile_role: HardwareProfileRole
    part_number: str
    parameters: Mapping[str, SourcedParameter] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # A frozen dataclass still exposes a mutable dict; freeze the mapping too.
        object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters)))

    def _lookup(self, parameter_name: str) -> float | tuple[float, ...]:
        try:
            return self.parameters[parameter_name].value
        except KeyError as missing:
            raise KeyError(
                f"{self.profile_identifier} has no parameter {parameter_name!r}"
            ) from missing

    def lookup_value(self, parameter_name: str) -> float:
        """The SI value of a scalar parameter. KeyError names the profile on a miss."""
        value = self._lookup(parameter_name)
        if isinstance(value, tuple):
            raise TypeError(f"{self.profile_identifier}.{parameter_name} is a table")
        return value

    def lookup_table(self, parameter_name: str) -> tuple[float, ...]:
        """The SI values of a table parameter, in breakpoint order."""
        value = self._lookup(parameter_name)
        if not isinstance(value, tuple):
            raise TypeError(f"{self.profile_identifier}.{parameter_name} is a scalar")
        return value
