"""Assembly-time provenance guard for hardware profiles.

A run built on a number nobody can trace is not a scientific result, so a profile is
refused before any buffer is allocated if a required parameter is missing, marked
UNVERIFIED, carries no source reference, is not a finite number, or is not one the
profile kind recognises (a misspelt name would otherwise be silently ignored).
"""

from __future__ import annotations

import math
from typing import Iterable

from swarmos.domain.errors import SemanticErrorCode, SimulationError
from swarmos.domain.hardware_profiles import (
    ACCEPTED_SOURCE_KINDS,
    REQUIRED_PARAMETER_NAMES,
    HardwareProfile,
)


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
        if not math.isfinite(parameter.value):
            return parameter_name, "value is not a finite number"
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
