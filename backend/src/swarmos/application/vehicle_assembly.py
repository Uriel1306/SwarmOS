"""Assembles the immutable context a run executes against.

Loads and validates the selected hardware profiles (the provenance guard runs
here, before anything is allocated), checks the wind field, and combines them into
the ``FrameExecutionContext`` the frame loop reads.
"""

from __future__ import annotations

import math
from typing import Mapping

from swarmos.application.hardware_profile_checks import validate_hardware_profiles
from swarmos.application.hardware_profile_loader import load_hardware_profiles
from swarmos.domain.environment_parameters import CALM_WIND_FIELD, WindFieldParameters
from swarmos.domain.errors import SemanticErrorCode, SimulationError
from swarmos.domain.hardware_profiles import HardwareProfile
from swarmos.domain.vehicle_configuration import (
    DEFAULT_AIRFRAME_PARAMETERS,
    AirframeParameters,
    build_vehicle_configuration,
)
from swarmos.engine.kernels.frame_execution import FrameExecutionContext

DEFAULT_BATTERY_PROFILE_IDENTIFIER: str = "samsung_inr21700_50s_6s1p"
DEFAULT_COMPUTE_PROFILE_IDENTIFIER: str = "radxa_zero_3w"
DEFAULT_RADIO_PROFILE_IDENTIFIER: str = "semtech_sx1280_nordic_nrf21540"


def validate_wind_field(wind_field: WindFieldParameters) -> None:
    """Raise unless every wind figure is finite, the amplitude non-negative, and the
    wavelength positive (a zero wavelength is an infinite wavenumber)."""
    values = (
        wind_field.mean_north_velocity_mps,
        wind_field.mean_east_velocity_mps,
        wind_field.vortex_amplitude_mps,
        wind_field.vortex_wavelength_meters,
    )
    if (
        not all(math.isfinite(value) for value in values)
        or wind_field.vortex_amplitude_mps < 0.0
        or wind_field.vortex_wavelength_meters <= 0.0
    ):
        raise SimulationError(
            SemanticErrorCode.ERR_PARAMETER_OUT_OF_DATASHEET_RANGE,
            "wind field needs finite values, amplitude >= 0 and wavelength > 0",
            {"wind_field": wind_field},
        )


def assemble_frame_execution_context(
    profiles: Mapping[str, HardwareProfile] | None = None,
    battery_profile_identifier: str = DEFAULT_BATTERY_PROFILE_IDENTIFIER,
    compute_profile_identifier: str = DEFAULT_COMPUTE_PROFILE_IDENTIFIER,
    radio_profile_identifier: str = DEFAULT_RADIO_PROFILE_IDENTIFIER,
    wind_field: WindFieldParameters = CALM_WIND_FIELD,
    airframe: AirframeParameters = DEFAULT_AIRFRAME_PARAMETERS,
) -> FrameExecutionContext:
    """Select, validate and combine. Reads ``configs/hardware`` when no profiles given."""
    available = profiles if profiles is not None else load_hardware_profiles()
    battery = available[battery_profile_identifier]
    compute = available[compute_profile_identifier]
    radio = available[radio_profile_identifier]
    validate_hardware_profiles((battery, compute, radio))
    validate_wind_field(wind_field)
    return FrameExecutionContext(
        vehicle=build_vehicle_configuration(battery, compute, radio, airframe),
        wind_field=wind_field,
    )
