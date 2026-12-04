"""Datasheet reproduction through the precomputed parameter tables.

These are reference comparisons against published figures, never against a
recording of this engine. The existing `test_datasheet_derived_values` suite pins
the functions in `domain.datasheets`; this suite pins the **tables built from
them**, because a table is a second place a value can go wrong and the kernels read
the table rather than the function.
"""

from __future__ import annotations

import numpy as np
import pytest

from swarmos.domain.datasheets import (
    CHANNEL_BANDWIDTHS_HZ,
    RECEIVER_SENSITIVITY_FLOORS_DBM,
    STATE_PACKET_SIZE_BYTES,
    compute_symbol_time_seconds,
    compute_thermal_noise_floor_dbm,
    compute_time_on_air_ns,
)
from swarmos.domain.constants import TDMA_SLOT_PERIOD_NS
from swarmos.domain.parameter_tables import (
    DEFAULT_PARAMETER_TABLE_SET,
    MAXIMUM_TABULATED_PAYLOAD_SIZE_BYTES,
    TABLE_SPREADING_FACTORS,
    build_parameter_table_set,
    resolve_spreading_factor_index,
)

pytestmark = pytest.mark.physics_validation

_TABLES = DEFAULT_PARAMETER_TABLE_SET
_NARROW_BANDWIDTH_INDEX = 0  # 203.125 kHz
_WIDE_BANDWIDTH_INDEX = 3  # 1625 kHz


# --- airtime ---------------------------------------------------------------
def should_ReproduceThreePointNineFiveMilliseconds_When_SF7At1625kHz() -> None:
    assert _TABLES.lookup_time_on_air_ns(7, _WIDE_BANDWIDTH_INDEX) == 3_958_154


def should_ReproduceSevenPointOneThreeMilliseconds_When_SF8At1625kHz() -> None:
    assert _TABLES.lookup_time_on_air_ns(8, _WIDE_BANDWIDTH_INDEX) == 7_128_616


def should_ReproduceEightHundredElevenMilliseconds_When_SF12At203kHz() -> None:
    """Finding 1's headline figure, read from the table a kernel would read."""
    assert _TABLES.lookup_time_on_air_ns(12, _NARROW_BANDWIDTH_INDEX) == 811_638_154


def should_ExceedSlotBySixtyFiveTimes_When_SF12At203kHz() -> None:
    airtime_ns = _TABLES.lookup_time_on_air_ns(12, _NARROW_BANDWIDTH_INDEX)
    assert abs(airtime_ns / TDMA_SLOT_PERIOD_NS - 64.9) < 1.0
    # A single symbol already outlasts the whole slot.
    assert compute_symbol_time_seconds(12, 203_125.0) * 1e9 > TDMA_SLOT_PERIOD_NS


def should_AgreeWithTheDatasheetFunction_When_EveryCellCompared() -> None:
    """The table is a second place a value can be wrong, so every cell is checked."""
    for spreading_factor in TABLE_SPREADING_FACTORS:
        row = resolve_spreading_factor_index(spreading_factor)
        for bandwidth_index, bandwidth_hz in enumerate(CHANNEL_BANDWIDTHS_HZ):
            for payload_size_bytes in (1, 16, MAXIMUM_TABULATED_PAYLOAD_SIZE_BYTES):
                assert _TABLES.time_on_air_tables_ns[
                    row, bandwidth_index, payload_size_bytes - 1
                ] == compute_time_on_air_ns(spreading_factor, bandwidth_hz, payload_size_bytes)


def should_GrowMonotonicallyWithPayload_When_AirtimeTabulated() -> None:
    row = resolve_spreading_factor_index(7)
    airtimes = _TABLES.time_on_air_tables_ns[row, _WIDE_BANDWIDTH_INDEX, :]
    assert np.all(np.diff(airtimes) >= 0)


def should_DoubleWithEachSpreadingFactor_When_BandwidthIsFixed() -> None:
    """Symbol time is 2**SF / B, so consecutive spreading factors differ by 2x."""
    for spreading_factor in (7, 8, 9, 10, 11):
        shorter = compute_symbol_time_seconds(spreading_factor, 1_625_000.0)
        longer = compute_symbol_time_seconds(spreading_factor + 1, 1_625_000.0)
        assert abs(longer / shorter - 2.0) < 1e-12


def should_IndexPayloadAxisFromOne_When_TableBuilt() -> None:
    """Index p holds p + 1 bytes: an off-by-one here would shift every airtime."""
    row = resolve_spreading_factor_index(7)
    assert _TABLES.time_on_air_tables_ns[row, _WIDE_BANDWIDTH_INDEX, 0] == (
        compute_time_on_air_ns(7, 1_625_000.0, 1)
    )
    assert _TABLES.lookup_time_on_air_ns(7, _WIDE_BANDWIDTH_INDEX, 16) == (
        _TABLES.time_on_air_tables_ns[row, _WIDE_BANDWIDTH_INDEX, 15]
    )


# --- sensitivity and noise -------------------------------------------------
def should_ReproduceMinusOneThirtyTwoDbm_When_SF12At203kHz() -> None:
    row = resolve_spreading_factor_index(12)
    assert _TABLES.receiver_sensitivity_floors_dbm[row, _NARROW_BANDWIDTH_INDEX] == -132.0


def should_ReproduceMinusOneZeroThreeDbm_When_SF7At1625kHz() -> None:
    row = resolve_spreading_factor_index(7)
    assert _TABLES.receiver_sensitivity_floors_dbm[row, _WIDE_BANDWIDTH_INDEX] == -103.0


def should_MatchTheDatasheetTable_When_EverySensitivityCompared() -> None:
    for spreading_factor in TABLE_SPREADING_FACTORS:
        row = resolve_spreading_factor_index(spreading_factor)
        for bandwidth_index, bandwidth_hz in enumerate(CHANNEL_BANDWIDTHS_HZ):
            assert _TABLES.receiver_sensitivity_floors_dbm[row, bandwidth_index] == (
                RECEIVER_SENSITIVITY_FLOORS_DBM[spreading_factor][bandwidth_hz]
            )


def should_ReproduceThermalFloors_When_EveryBandwidthTabulated() -> None:
    expected = (-118.42, -115.41, -112.40, -109.39)
    for bandwidth_index, expected_floor_dbm in enumerate(expected):
        assert abs(_TABLES.thermal_noise_floors_dbm[bandwidth_index] - expected_floor_dbm) < 0.01


def should_AgreeWithTheNoiseFunction_When_EveryBandwidthCompared() -> None:
    for bandwidth_index, bandwidth_hz in enumerate(CHANNEL_BANDWIDTHS_HZ):
        assert _TABLES.thermal_noise_floors_dbm[bandwidth_index] == (
            compute_thermal_noise_floor_dbm(bandwidth_hz)
        )


def should_DeriveRequiredSnrAsSensitivityMinusFloor_When_Tabulated() -> None:
    """Stated explicitly, because it is why the two gates coincide on a clean channel."""
    for spreading_factor in TABLE_SPREADING_FACTORS:
        row = resolve_spreading_factor_index(spreading_factor)
        for bandwidth_index in range(len(CHANNEL_BANDWIDTHS_HZ)):
            assert abs(
                _TABLES.required_signal_to_noise_ratios_db[row, bandwidth_index]
                - (
                    _TABLES.receiver_sensitivity_floors_dbm[row, bandwidth_index]
                    - _TABLES.thermal_noise_floors_dbm[bandwidth_index]
                )
            ) < 1e-12


def should_DemodulateBelowNoiseFloor_When_SpreadingFactorIsTwelve() -> None:
    """Long-range configurations work below the noise floor; short ones do not."""
    narrow_row = resolve_spreading_factor_index(12)
    wide_row = resolve_spreading_factor_index(7)
    assert (
        _TABLES.required_signal_to_noise_ratios_db[narrow_row, _NARROW_BANDWIDTH_INDEX] < 0.0
    )
    assert _TABLES.required_signal_to_noise_ratios_db[wide_row, _WIDE_BANDWIDTH_INDEX] > 0.0
    assert abs(
        _TABLES.required_signal_to_noise_ratios_db[narrow_row, _NARROW_BANDWIDTH_INDEX] - (-13.58)
    ) < 0.05


# --- the remaining tables ---------------------------------------------------
def should_CarryTransceiverTurnaroundBounds_When_Tabulated() -> None:
    lower_ns, upper_ns = _TABLES.transceiver_turnaround_delay_bounds_ns
    assert 0 < lower_ns < upper_ns


def should_ProduceNonZeroRangingCalibration_When_Tabulated() -> None:
    """Omitting the calibration offset is a fixed range bias, not noise."""
    assert np.all(_TABLES.ranging_engine_calibration_offsets_ns > 0)


def should_ScaleRangingCalibrationWithSymbolTime_When_Compared() -> None:
    narrow_row = resolve_spreading_factor_index(12)
    wide_row = resolve_spreading_factor_index(7)
    assert (
        _TABLES.ranging_engine_calibration_offsets_ns[narrow_row, _NARROW_BANDWIDTH_INDEX]
        > _TABLES.ranging_engine_calibration_offsets_ns[wide_row, _WIDE_BANDWIDTH_INDEX]
    )


# --- immutability -----------------------------------------------------------
def should_RefuseWrites_When_TableIsModified() -> None:
    """A run that mutates a datasheet table is not reproducible, so it must raise."""
    with pytest.raises(ValueError):
        _TABLES.time_on_air_tables_ns[0, 0, 0] = 0
    with pytest.raises(ValueError):
        _TABLES.receiver_sensitivity_floors_dbm[0, 0] = 0.0
    with pytest.raises(ValueError):
        _TABLES.thermal_noise_floors_dbm[0] = 0.0


def should_ProduceIdenticalTables_When_RebuiltFromScratch() -> None:
    """The tables are a pure function of the datasheets, with no hidden state."""
    rebuilt = build_parameter_table_set()
    assert np.array_equal(rebuilt.time_on_air_tables_ns, _TABLES.time_on_air_tables_ns)
    assert np.array_equal(
        rebuilt.required_signal_to_noise_ratios_db, _TABLES.required_signal_to_noise_ratios_db
    )


def should_CoverTheStatePacketSize_When_TableDimensioned() -> None:
    assert MAXIMUM_TABULATED_PAYLOAD_SIZE_BYTES >= STATE_PACKET_SIZE_BYTES
    assert _TABLES.time_on_air_tables_ns.shape == (
        len(TABLE_SPREADING_FACTORS),
        len(CHANNEL_BANDWIDTHS_HZ),
        MAXIMUM_TABULATED_PAYLOAD_SIZE_BYTES,
    )


def should_RejectSpreadingFactorsOutsideTheTable_When_Resolved() -> None:
    """SF5 and SF6 are outside the datasheet sensitivity table for these bandwidths."""
    with pytest.raises(ValueError):
        resolve_spreading_factor_index(5)
