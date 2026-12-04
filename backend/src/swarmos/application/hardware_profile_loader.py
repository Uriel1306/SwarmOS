"""Reads hardware profiles from ``configs/hardware/``. File I/O stays out of the core.

Parsing is deliberately permissive: a parameter with no ``source_kind`` becomes
UNVERIFIED and a ``null`` value becomes NaN, so that the provenance guard in
``hardware_profile_checks`` is the single place that decides whether a profile is
usable and can name exactly what is wrong with it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml

from swarmos.domain.hardware_profiles import (
    HardwareProfile,
    HardwareProfileKind,
    HardwareProfileRole,
    ParameterSourceKind,
    SourcedParameter,
)

#: ``<repository>/configs/hardware``; this file sits at backend/src/swarmos/application.
DEFAULT_HARDWARE_CONFIGURATION_DIRECTORY: Path = (
    Path(__file__).resolve().parents[4] / "configs" / "hardware"
)


def parse_sourced_parameter(document: Mapping[str, Any]) -> SourcedParameter:
    """One ``{value, source_kind, source_reference, note}`` mapping; a list is a table."""
    raw_value = document.get("value")
    if raw_value is None:
        value: float | tuple[float, ...] = float("nan")
    elif isinstance(raw_value, (list, tuple)):
        value = tuple(float("nan") if entry is None else float(entry) for entry in raw_value)
    else:
        value = float(raw_value)
    return SourcedParameter(
        value=value,
        source_kind=ParameterSourceKind(
            document.get("source_kind", ParameterSourceKind.UNVERIFIED.value)
        ),
        source_reference=str(document.get("source_reference") or ""),
        note=str(document.get("note") or ""),
    )


def parse_hardware_profile(document: Mapping[str, Any]) -> HardwareProfile:
    """A profile from an already-decoded YAML document."""
    return HardwareProfile(
        profile_identifier=str(document["profile_identifier"]),
        profile_kind=HardwareProfileKind(document["profile_kind"]),
        profile_role=HardwareProfileRole(document["profile_role"]),
        part_number=str(document["part_number"]),
        parameters={
            name: parse_sourced_parameter(entry)
            for name, entry in (document.get("parameters") or {}).items()
        },
    )


def read_hardware_profile(path: Path) -> HardwareProfile:
    """Decode one YAML file. ``safe_load`` only: a profile is data, never code."""
    with Path(path).open(encoding="utf-8") as stream:
        return parse_hardware_profile(yaml.safe_load(stream))


def load_hardware_profiles(
    directory: Path = DEFAULT_HARDWARE_CONFIGURATION_DIRECTORY,
) -> dict[str, HardwareProfile]:
    """Every ``*.yaml`` under ``directory``, keyed by identifier, in sorted path order."""
    profiles: dict[str, HardwareProfile] = {}
    for path in sorted(Path(directory).rglob("*.yaml")):
        profile = read_hardware_profile(path)
        if profile.profile_identifier in profiles:
            raise ValueError(f"duplicate hardware profile identifier in {path}")
        profiles[profile.profile_identifier] = profile
    return profiles


def select_default_profiles(
    profiles: Mapping[str, HardwareProfile],
) -> dict[str, HardwareProfile]:
    """Only the profiles that must run with no operator override."""
    return {
        identifier: profile
        for identifier, profile in profiles.items()
        if profile.profile_role is HardwareProfileRole.DEFAULT
    }
