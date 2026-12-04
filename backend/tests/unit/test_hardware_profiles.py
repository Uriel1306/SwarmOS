"""Hardware-profile provenance: parsing, the assembly guard, and the shipped defaults.

The guard tests build profiles from in-memory documents, so file I/O is isolated to
the two tests that deliberately load ``configs/hardware/``: those are the check that
every default profile passes assembly out of the box.
"""

from __future__ import annotations

import math
from types import MappingProxyType

import pytest

from swarmos.application.hardware_profile_checks import (
    find_unverified_parameter,
    validate_hardware_profile,
    validate_hardware_profiles,
)
from swarmos.application.hardware_profile_loader import (
    load_hardware_profiles,
    parse_hardware_profile,
    parse_sourced_parameter,
    read_hardware_profile,
    select_default_profiles,
)
from swarmos.domain import datasheets
from swarmos.domain.errors import (
    ASSEMBLY_TIME_ERROR_CODES,
    SEMANTIC_ERROR_SEVERITIES,
    ErrorSeverity,
    SemanticErrorCode,
    SimulationError,
)
from swarmos.domain.hardware_profiles import (
    REQUIRED_PARAMETER_NAMES,
    HardwareProfileKind,
    HardwareProfileRole,
    ParameterSourceKind,
)

_BAROMETER_DOCUMENT = {
    "profile_identifier": "test_barometer",
    "profile_kind": "barometer",
    "profile_role": "default",
    "part_number": "TEST-1",
    "parameters": {
        "relative_pressure_accuracy_pascals": {
            "value": 8.0,
            "source_kind": "datasheet",
            "source_reference": "test datasheet, table 1",
        },
        "pressure_noise_pascals": {
            "value": 0.03,
            "source_kind": "datasheet",
            "source_reference": "test datasheet, table 1",
        },
    },
}


def _document_with(parameter_name: str, entry: dict | None) -> dict:
    """The barometer document with one parameter replaced, or removed if None."""
    parameters = dict(_BAROMETER_DOCUMENT["parameters"])
    if entry is None:
        parameters.pop(parameter_name)
    else:
        parameters[parameter_name] = entry
    return {**_BAROMETER_DOCUMENT, "parameters": parameters}


def _raised_context(document: dict) -> dict:
    with pytest.raises(SimulationError) as caught:
        validate_hardware_profile(parse_hardware_profile(document))
    assert caught.value.semantic_error_code == SemanticErrorCode.ERR_PARAMETER_SOURCE_UNVERIFIED
    return caught.value.context


# --- the gyroscope correction -----------------------------------------------
def should_EqualDatasheetRateNoiseInRadians_When_GyroscopeNoiseRead() -> None:
    """0.0028 dps/sqrt(Hz) is 4.887e-5 rad/s/sqrt(Hz), not the 2.7e-4 carried before."""
    assert abs(datasheets.IMU_GYROSCOPE_NOISE_DENSITY_RADPS_PER_SQRT_HZ - 4.8869e-5) < 1e-9
    assert datasheets.IMU_ANGLE_RANDOM_WALK_RAD_PER_SQRT_SECOND == (
        datasheets.IMU_GYROSCOPE_NOISE_DENSITY_RADPS_PER_SQRT_HZ
    )


def should_EqualDatasheetNoiseInSiUnits_When_AccelerometerNoiseRead() -> None:
    assert abs(datasheets.IMU_ACCELEROMETER_NOISE_DENSITY_MPS2_PER_SQRT_HZ - 6.8647e-4) < 1e-8


# --- parsing ----------------------------------------------------------------
def should_ParseEveryField_When_DocumentIsComplete() -> None:
    profile = parse_hardware_profile(_BAROMETER_DOCUMENT)
    assert profile.profile_kind is HardwareProfileKind.BAROMETER
    assert profile.profile_role is HardwareProfileRole.DEFAULT
    assert profile.lookup_value("relative_pressure_accuracy_pascals") == 8.0
    parameter = profile.parameters["pressure_noise_pascals"]
    assert parameter.source_kind is ParameterSourceKind.DATASHEET
    assert parameter.source_reference == "test datasheet, table 1"


def should_DefaultToUnverified_When_SourceKindIsAbsent() -> None:
    parameter = parse_sourced_parameter({"value": 1.0})
    assert parameter.source_kind is ParameterSourceKind.UNVERIFIED
    assert parameter.source_reference == ""


def should_ParseNullAsNotANumber_When_ValueIsMissing() -> None:
    assert math.isnan(parse_sourced_parameter({"value": None}).value)


def should_RefuseMutation_When_ProfileParametersModified() -> None:
    profile = parse_hardware_profile(_BAROMETER_DOCUMENT)
    assert isinstance(profile.parameters, MappingProxyType)
    with pytest.raises(TypeError):
        profile.parameters["pressure_noise_pascals"] = None  # type: ignore[index]


def should_NameTheProfile_When_LookupMisses() -> None:
    profile = parse_hardware_profile(_BAROMETER_DOCUMENT)
    with pytest.raises(KeyError, match="test_barometer"):
        profile.lookup_value("absent_parameter_pascals")


# --- the assembly guard -----------------------------------------------------
def should_Pass_When_EveryParameterIsSourced() -> None:
    validate_hardware_profile(parse_hardware_profile(_BAROMETER_DOCUMENT))


def should_RaiseSourceUnverified_When_RequiredParameterMissing() -> None:
    context = _raised_context(_document_with("pressure_noise_pascals", None))
    assert context["parameter_name"] == "pressure_noise_pascals"
    assert context["reason"] == "missing"
    assert context["profile_identifier"] == "test_barometer"
    assert context["part_number"] == "TEST-1"


def should_RaiseSourceUnverified_When_SourceKindIsUnverified() -> None:
    entry = {"value": 0.03, "source_kind": "unverified", "source_reference": "a guess"}
    context = _raised_context(_document_with("pressure_noise_pascals", entry))
    assert context["reason"] == "source kind is unverified"


def should_RaiseSourceUnverified_When_ReferenceIsBlank() -> None:
    entry = {"value": 0.03, "source_kind": "datasheet", "source_reference": "   "}
    context = _raised_context(_document_with("pressure_noise_pascals", entry))
    assert context["reason"] == "source reference is empty"


@pytest.mark.parametrize("bad_value", [None, float("inf"), float("-inf")])
def should_RaiseSourceUnverified_When_ValueIsNotFinite(bad_value) -> None:
    entry = {"value": bad_value, "source_kind": "datasheet", "source_reference": "table 1"}
    context = _raised_context(_document_with("pressure_noise_pascals", entry))
    assert context["reason"] == "value is not a finite number"


def should_RaiseSourceUnverified_When_ParameterNameIsMisspelt() -> None:
    """A typo would otherwise be ignored while the real parameter went missing."""
    entry = {"value": 1.0, "source_kind": "datasheet", "source_reference": "table 1"}
    context = _raised_context(_document_with("pressure_noise_pascal", entry))
    assert context["parameter_name"] == "pressure_noise_pascal"
    assert context["reason"] == "not a parameter of this profile kind"


def should_AcceptEveryNonUnverifiedKind_When_Validated() -> None:
    for source_kind in ParameterSourceKind:
        if source_kind is ParameterSourceKind.UNVERIFIED:
            continue
        entry = {"value": 0.03, "source_kind": source_kind.value, "source_reference": "ref"}
        validate_hardware_profile(
            parse_hardware_profile(_document_with("pressure_noise_pascals", entry))
        )


def should_ClassifySourceUnverifiedAsAssemblyAbort_When_SeverityInspected() -> None:
    code = SemanticErrorCode.ERR_PARAMETER_SOURCE_UNVERIFIED
    assert SEMANTIC_ERROR_SEVERITIES[code] == ErrorSeverity.ABORT
    assert code in ASSEMBLY_TIME_ERROR_CODES


def should_DefineRequiredParameters_When_EveryKindInspected() -> None:
    """Every kind has a non-empty, duplicate-free parameter list."""
    for kind in HardwareProfileKind:
        names = REQUIRED_PARAMETER_NAMES[kind]
        assert names and len(names) == len(set(names))


# --- the shipped profiles (reads configs/hardware) --------------------------
_SHIPPED_PROFILES = load_hardware_profiles()


def should_PassAssemblyWithoutOverride_When_EveryDefaultProfileLoaded() -> None:
    """The user requirement: all default profiles run out of the box."""
    defaults = select_default_profiles(_SHIPPED_PROFILES)
    validate_hardware_profiles(defaults.values())
    for profile in defaults.values():
        assert find_unverified_parameter(profile) is None, profile.profile_identifier


def should_ShipADefaultForEveryKind_When_ProfilesLoaded() -> None:
    default_kinds = {
        profile.profile_kind for profile in select_default_profiles(_SHIPPED_PROFILES).values()
    }
    assert default_kinds == set(HardwareProfileKind)


def should_ShipTheSectionSevenParts_When_ProfilesLoaded() -> None:
    assert {
        "epson_tg2016smn_52mhz",
        "abracon_astx_h11_52mhz",
        "samsung_inr21700_50s_6s1p",
        "molicel_inr21700_p42a_6s1p",
        "raspberry_pi_zero_2w",
        "radxa_zero_3w",
        "nvidia_jetson_orin_nano",
        "tdk_icm42688p",
        "semtech_sx1280_nordic_nrf21540",
    } <= set(_SHIPPED_PROFILES)


def should_CiteASourceForEveryParameter_When_DefaultsInspected() -> None:
    for profile in select_default_profiles(_SHIPPED_PROFILES).values():
        for name, parameter in profile.parameters.items():
            assert parameter.source_reference.strip(), f"{profile.profile_identifier}.{name}"


def should_RaiseSourceUnverified_When_ComparisonPackLacksResistance() -> None:
    """The Tattu pack is the guard working as intended, not a broken profile."""
    tattu = _SHIPPED_PROFILES["tattu_r_line_v3_1300mah_6s"]
    assert tattu.profile_role is HardwareProfileRole.COMPARISON
    with pytest.raises(SimulationError) as caught:
        validate_hardware_profile(tattu)
    assert caught.value.context["parameter_name"] == "cell_internal_resistance_ohms"


def should_AgreeWithDatasheetModule_When_ImuProfileRead() -> None:
    """Two places carry the gyro figure; they must not disagree."""
    imu = _SHIPPED_PROFILES["tdk_icm42688p"]
    assert imu.lookup_value("gyroscope_noise_density_radps_per_sqrt_hz") == pytest.approx(
        datasheets.IMU_GYROSCOPE_NOISE_DENSITY_RADPS_PER_SQRT_HZ, rel=1e-12
    )
    assert imu.lookup_value("accelerometer_noise_density_mps2_per_sqrt_hz") == pytest.approx(
        datasheets.IMU_ACCELEROMETER_NOISE_DENSITY_MPS2_PER_SQRT_HZ, rel=1e-12
    )


def should_AgreeWithDatasheetModule_When_RadioTransmitPowerRead() -> None:
    radio = _SHIPPED_PROFILES["semtech_sx1280_nordic_nrf21540"]
    assert radio.lookup_value("front_end_transmit_power_dbm") == (
        datasheets.FRONT_END_TRANSMIT_POWER_DBM
    )
    assert radio.lookup_value("front_end_receive_noise_figure_db") == (
        datasheets.FRONT_END_RECEIVER_NOISE_FIGURE_DB
    )


def should_OrderLatencyBounds_When_ComputeProfilesRead() -> None:
    for profile in _SHIPPED_PROFILES.values():
        if profile.profile_kind is not HardwareProfileKind.COMPUTE_MODULE:
            continue
        assert profile.lookup_value("inference_latency_minimum_ns") <= profile.lookup_value(
            "inference_latency_maximum_ns"
        )
        assert profile.lookup_value("power_minimum_watts") <= profile.lookup_value(
            "power_maximum_watts"
        )


def should_ProduceIdenticalProfiles_When_LoadedTwice() -> None:
    # Defaults only: the comparison pack holds NaN, which never compares equal.
    assert select_default_profiles(load_hardware_profiles()) == (
        select_default_profiles(_SHIPPED_PROFILES)
    )


def should_RoundTripOneFile_When_ReadDirectly(tmp_path) -> None:
    import yaml

    path = tmp_path / "barometer.yaml"
    path.write_text(yaml.safe_dump(_BAROMETER_DOCUMENT), encoding="utf-8")
    assert read_hardware_profile(path) == parse_hardware_profile(_BAROMETER_DOCUMENT)
