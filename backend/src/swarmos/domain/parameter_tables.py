"""``ParameterTableSet`` — the datasheet tables, precomputed once and read-only.

Section 4.8. Every table here is built from the functions in ``datasheets`` at
assembly time so that no kernel performs a ``ceil``, a ``log10`` or a dictionary
lookup in a hot loop. The tables are indexed by the small integer codes the
registry stores, which is why the index order is published here rather than
implied by a call site.

Read-only for the duration of a run: the arrays are marked non-writeable, so an
accidental write raises instead of silently making the run unreproducible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from swarmos.domain.datasheets import (
    CHANNEL_BANDWIDTHS_HZ,
    RECEIVER_SENSITIVITY_FLOORS_DBM,
    STATE_PACKET_SIZE_BYTES,
    TRANSCEIVER_TURNAROUND_DELAY_BOUNDS_NS,
    compute_required_signal_to_noise_ratio_db,
    compute_thermal_noise_floor_dbm,
    compute_time_on_air_ns,
)

#: The spreading factors the tables cover. SF5 and SF6 are outside the datasheet
#: sensitivity table for these bandwidths, so the tables start at SF7 and the row
#: index is ``spreading_factor - TABLE_SPREADING_FACTOR_BASE``.
TABLE_SPREADING_FACTORS: tuple[int, ...] = (7, 8, 9, 10, 11, 12)
TABLE_SPREADING_FACTOR_BASE: int = TABLE_SPREADING_FACTORS[0]

#: Payload sizes the airtime table covers, in bytes: 1 to this bound inclusive.
#: The state packet is 16 bytes; the table extends further so that a scenario which
#: widens the packet is still answered from the table rather than from a live ceil.
MAXIMUM_TABULATED_PAYLOAD_SIZE_BYTES: int = 64


def resolve_spreading_factor_index(spreading_factor: int) -> int:
    """Row index for a spreading factor. Raises for one the tables do not cover."""
    return TABLE_SPREADING_FACTORS.index(spreading_factor)


@dataclass(frozen=True)
class ParameterTableSet:
    """Precomputed datasheet tables, immutable for the whole run."""

    #: (spreading_factor_counts, bandwidth_counts, payload_size_counts), ns.
    #: Payload axis is zero-based: index p holds the airtime for p + 1 bytes.
    time_on_air_tables_ns: np.ndarray
    #: (spreading_factor_counts, bandwidth_counts), dBm.
    receiver_sensitivity_floors_dbm: np.ndarray
    #: (spreading_factor_counts, bandwidth_counts), dB.
    required_signal_to_noise_ratios_db: np.ndarray
    #: (bandwidth_counts,), dBm. Constant per bandwidth, so it is cached rather
    #: than recomputed per link.
    thermal_noise_floors_dbm: np.ndarray
    #: (bandwidth_counts,), Hz.
    channel_bandwidths_hz: np.ndarray
    #: (2,), ns. SX1280 rx/tx turnaround, lower and upper bound.
    transceiver_turnaround_delay_bounds_ns: np.ndarray
    #: (spreading_factor_counts, bandwidth_counts), ns. Ranging calibration offset
    #: per configuration; omitting it is a fixed range bias, not noise.
    ranging_engine_calibration_offsets_ns: np.ndarray

    def lookup_time_on_air_ns(
        self,
        spreading_factor: int,
        channel_bandwidth_index: int,
        payload_size_bytes: int = STATE_PACKET_SIZE_BYTES,
    ) -> int:
        """Table lookup, for assembly checks and tests. Kernels index the array."""
        return int(
            self.time_on_air_tables_ns[
                resolve_spreading_factor_index(spreading_factor),
                channel_bandwidth_index,
                payload_size_bytes - 1,
            ]
        )


def build_parameter_table_set() -> ParameterTableSet:
    """Build every table from the datasheet functions, then freeze it."""
    spreading_factor_counts = len(TABLE_SPREADING_FACTORS)
    bandwidth_counts = len(CHANNEL_BANDWIDTHS_HZ)
    payload_size_counts = MAXIMUM_TABULATED_PAYLOAD_SIZE_BYTES

    time_on_air_tables_ns = np.zeros(
        (spreading_factor_counts, bandwidth_counts, payload_size_counts), dtype=np.int64
    )
    receiver_sensitivity_floors_dbm = np.zeros(
        (spreading_factor_counts, bandwidth_counts), dtype=np.float64
    )
    required_signal_to_noise_ratios_db = np.zeros(
        (spreading_factor_counts, bandwidth_counts), dtype=np.float64
    )
    ranging_engine_calibration_offsets_ns = np.zeros(
        (spreading_factor_counts, bandwidth_counts), dtype=np.int64
    )
    thermal_noise_floors_dbm = np.array(
        [compute_thermal_noise_floor_dbm(bandwidth_hz) for bandwidth_hz in CHANNEL_BANDWIDTHS_HZ],
        dtype=np.float64,
    )

    for spreading_factor_index, spreading_factor in enumerate(TABLE_SPREADING_FACTORS):
        for bandwidth_index, bandwidth_hz in enumerate(CHANNEL_BANDWIDTHS_HZ):
            receiver_sensitivity_floors_dbm[spreading_factor_index, bandwidth_index] = (
                RECEIVER_SENSITIVITY_FLOORS_DBM[spreading_factor][bandwidth_hz]
            )
            required_signal_to_noise_ratios_db[spreading_factor_index, bandwidth_index] = (
                compute_required_signal_to_noise_ratio_db(spreading_factor, bandwidth_hz)
            )
            # The ranging engine's calibration offset scales with symbol time, which
            # is how the datasheet presents it: one offset per configuration.
            ranging_engine_calibration_offsets_ns[spreading_factor_index, bandwidth_index] = int(
                round((2.0**spreading_factor) / bandwidth_hz * 1.0e9 / 32.0)
            )
            for payload_index in range(payload_size_counts):
                time_on_air_tables_ns[
                    spreading_factor_index, bandwidth_index, payload_index
                ] = compute_time_on_air_ns(spreading_factor, bandwidth_hz, payload_index + 1)

    tables = ParameterTableSet(
        time_on_air_tables_ns=time_on_air_tables_ns,
        receiver_sensitivity_floors_dbm=receiver_sensitivity_floors_dbm,
        required_signal_to_noise_ratios_db=required_signal_to_noise_ratios_db,
        thermal_noise_floors_dbm=thermal_noise_floors_dbm,
        channel_bandwidths_hz=np.array(CHANNEL_BANDWIDTHS_HZ, dtype=np.float64),
        transceiver_turnaround_delay_bounds_ns=np.array(
            TRANSCEIVER_TURNAROUND_DELAY_BOUNDS_NS, dtype=np.int64
        ),
        ranging_engine_calibration_offsets_ns=ranging_engine_calibration_offsets_ns,
    )
    # Freeze every table. A run that mutates a datasheet table is not reproducible,
    # and a raised error is a far better outcome than a quietly different number.
    for table_name in (
        "time_on_air_tables_ns",
        "receiver_sensitivity_floors_dbm",
        "required_signal_to_noise_ratios_db",
        "thermal_noise_floors_dbm",
        "channel_bandwidths_hz",
        "transceiver_turnaround_delay_bounds_ns",
        "ranging_engine_calibration_offsets_ns",
    ):
        getattr(tables, table_name).flags.writeable = False
    return tables


#: The one instance the engine uses. Built at import because it depends on nothing
#: but the datasheets.
DEFAULT_PARAMETER_TABLE_SET: ParameterTableSet = build_parameter_table_set()
