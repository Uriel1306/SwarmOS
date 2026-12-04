"""Assembly-time provenance guard for hardware profiles.

A run built on a number nobody can trace is not a scientific result, so a profile is
refused before any buffer is allocated if a required parameter is missing, marked
UNVERIFIED, carries no source reference, is not a finite number (or a table is not
full and strictly increasing), or is not one the profile kind recognises (a
misspelt name would otherwise be silently ignored).
"""

from __future__ import annotations

import math
from typing import Iterable

from swarmos.domain.errors import SemanticErrorCode, SimulationError
from swarmos.domain.hardware_profiles import (
    ACCEPTED_SOURCE_KINDS,
    CURVE_BREAKPOINT_COUNTS,
    REQUIRED_PARAMETER_NAMES,
    HardwareProfile,
    SourcedParameter,
)

_TABLE_PARAMETER_SUFFIX: str = "_curve_volts"


def _raise_unverified(profile: HardwareProfile, parameter_name: str, reason: str) -> None:
    raise SimulationError(
        SemanticErrorCode.ERR_PARAMETER_SOURCE_UNVERIFIED,
        "hardware profile parameter has no traceable source",
        {
            "profile_identifier": profile.profile_identifier,
            "part_number": profile.part_number,
            "parameter_name": parameter_name,
            "reason": reason,
        },
    )


def _describe_value_defect(parameter_name: str, parameter: SourcedParameter) -> str | None:
    """Why a value is unusable, or None. Tables must be full and strictly increasing."""
    is_table_name = parameter_name.endswith(_TABLE_PARAMETER_SUFFIX)
    values = parameter.value if isinstance(parameter.value, tuple) else (parameter.value,)
    if is_table_name != isinstance(parameter.value, tuple):
        return "table and scalar shape do not match the parameter name"
    if not all(math.isfinite(value) for value in values):
        return "value is not a finite number"
    if is_table_name:
        if len(values) != CURVE_BREAKPOINT_COUNTS:
            return "table does not have one entry per breakpoint"
        if any(later <= earlier for earlier, later in zip(values, values[1:])):
            return "table is not strictly increasing"
    return None


def find_unverified_parameter(profile: HardwareProfile) -> tuple[str, str] | None:
    """The first ``(parameter_name, reason)`` that fails provenance, or None."""
    required_names = REQUIRED_PARAMETER_NAMES[profile.profile_kind]
    for parameter_name in required_names:
        if parameter_name not in profile.parameters:
            return parameter_name, "missing"
    for parameter_name, parameter in profile.parameters.items():
        if parameter_name not in required_names:
            return parameter_name, "not a parameter of this profile kind"
        if parameter.source_kind not in ACCEPTED_SOURCE_KINDS:
            return parameter_name, "source kind is unverified"
        if not parameter.source_reference.strip():
            return parameter_name, "source reference is empty"
        value_defect = _describe_value_defect(parameter_name, parameter)
        if value_defect is not None:
            return parameter_name, value_defect
    return None


def validate_hardware_profile(profile: HardwareProfile) -> None:
    """Raise ERR_PARAMETER_SOURCE_UNVERIFIED naming the first untraceable parameter."""
    failure = find_unverified_parameter(profile)
    if failure is not None:
        _raise_unverified(profile, *failure)


def validate_hardware_profiles(profiles: Iterable[HardwareProfile]) -> None:
    """Validate several profiles, stopping at the first failure."""
    for profile in profiles:
        validate_hardware_profile(profile)
