"""Datasheet-calibrated constants. Every value here traces to a published document.

Sources
-------
SX1280 / SX1281, Semtech, Rev 3.2 (2020)      - 2.4 GHz LoRa/FLRC transceiver, ranging engine
nRF21540, Nordic Semiconductor, PS v1.2      - RF front-end module, PA and LNA
ICM-42688-P, TDK InvenSense                   - 6-axis MEMS IMU
Radxa Zero 3W / Rockchip RK3566, TRM          - companion computer, 0.8 TOPS NPU

Nothing in this module is a tuning knob. A value that is derived rather than read
is marked DERIVED and carries the arithmetic that produced it.
"""

from __future__ import annotations

import math

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
SPEED_OF_LIGHT_MPS: float = 299_792_458.0
BOLTZMANN_NOISE_DENSITY_DBM_PER_HZ: float = -174.0

# ---------------------------------------------------------------------------
# nRF21540 RF front-end module (product specification v1.2)
# ---------------------------------------------------------------------------
FRONT_END_TRANSMIT_POWER_DBM: float = 20.0
#: Nordic's product specification and brief give 2.7 dB; a distributor listing's
#: 2.5 dB is not used. The conservative manufacturer figure governs every floor.
FRONT_END_RECEIVER_NOISE_FIGURE_DB: float = 2.7

# ---------------------------------------------------------------------------
# SX1280 physical layer
# ---------------------------------------------------------------------------
CARRIER_FREQUENCY_HZ: float = 2.44e9

#: The four LoRa bandwidths the SX1280 offers, in hertz.
CHANNEL_BANDWIDTHS_HZ: tuple[float, ...] = (203_125.0, 406_250.0, 812_500.0, 1_625_000.0)

SPREADING_FACTORS: tuple[int, ...] = (5, 6, 7, 8, 9, 10, 11, 12)

#: Receiver sensitivity, dBm, indexed [spreading_factor][bandwidth_hz].
#: Read from the SX1280 datasheet sensitivity table.
RECEIVER_SENSITIVITY_FLOORS_DBM: dict[int, dict[float, float]] = {
    7: {203_125.0: -122.0, 406_250.0: -119.0, 812_500.0: -116.0, 1_625_000.0: -103.0},
    8: {203_125.0: -125.0, 406_250.0: -122.0, 812_500.0: -114.0, 1_625_000.0: -106.0},
    9: {203_125.0: -128.0, 406_250.0: -125.0, 812_500.0: -117.0, 1_625_000.0: -109.0},
    10: {203_125.0: -126.0, 406_250.0: -126.0, 812_500.0: -120.0, 1_625_000.0: -112.0},
    11: {203_125.0: -130.0, 406_250.0: -128.0, 812_500.0: -123.0, 1_625_000.0: -115.0},
    12: {203_125.0: -132.0, 406_250.0: -130.0, 812_500.0: -126.0, 1_625_000.0: -118.0},
}

#: Low-data-rate optimisation is mandated where the symbol time exceeds 16 ms.
#: It changes the payload-symbol divisor and therefore every airtime figure.
LOW_DATA_RATE_OPTIMISATION_SYMBOL_TIME_THRESHOLD_SECONDS: float = 16.0e-3

TRANSCEIVER_TURNAROUND_DELAY_BOUNDS_NS: tuple[int, int] = (20_000, 60_000)

#: Default on-air packet shape for the 16-byte swarm state packet.
STATE_PACKET_SIZE_BYTES: int = 16
CODING_RATE_DENOMINATOR_COUNTS: int = 5  # 4/5
PREAMBLE_SYMBOL_COUNTS: int = 8
IS_EXPLICIT_HEADER_ENABLED: bool = True

DEFAULT_SPREADING_FACTOR: int = 7
DEFAULT_CHANNEL_BANDWIDTH_HZ: float = 1_625_000.0
LONG_RANGE_SPREADING_FACTOR: int = 12
LONG_RANGE_CHANNEL_BANDWIDTH_HZ: float = 203_125.0

# ---------------------------------------------------------------------------
# Crystal oscillator (temperature-compensated, typical commercial part)
# ---------------------------------------------------------------------------
CRYSTAL_INITIAL_OFFSET_BOUND_NS: int = 50_000
CRYSTAL_SKEW_BOUND_PPM: float = 2.0
CRYSTAL_SKEW_RANDOM_WALK_INTENSITY_PPM_PER_SQRT_SECOND: float = 1.0e-3
CRYSTAL_TEMPERATURE_COEFFICIENT_PPM_PER_KELVIN: float = 0.05
CRYSTAL_TICK_QUANTISATION_NS: int = 16  # SX1280 ranging timestamp granularity

# ---------------------------------------------------------------------------
# ICM-42688-P inertial measurement unit
# ---------------------------------------------------------------------------
IMU_SAMPLE_RATE_HZ: float = 400.0
#: DERIVED: datasheet rate noise spectral density 0.0028 dps/sqrt(Hz) x pi/180.
#: An earlier revision carried 2.7e-4, which is 5.5x too large; every estimator
#: result downstream of the gyroscope depends on this conversion being right.
IMU_GYROSCOPE_NOISE_DENSITY_RADPS_PER_SQRT_HZ: float = 0.0028 * math.pi / 180.0
#: DERIVED: datasheet 70 ug/sqrt(Hz) x 9.80665 m/s^2 per g.
IMU_ACCELEROMETER_NOISE_DENSITY_MPS2_PER_SQRT_HZ: float = 70.0e-6 * 9.80665
#: White noise density integrates to a random walk with the same coefficient.
IMU_ANGLE_RANDOM_WALK_RAD_PER_SQRT_SECOND: float = IMU_GYROSCOPE_NOISE_DENSITY_RADPS_PER_SQRT_HZ
IMU_VELOCITY_RANDOM_WALK_MPS_PER_SQRT_SECOND: float = (
    IMU_ACCELEROMETER_NOISE_DENSITY_MPS2_PER_SQRT_HZ
)
IMU_GYROSCOPE_BIAS_INSTABILITY_RADPS: float = 1.1e-4
IMU_ACCELEROMETER_BIAS_INSTABILITY_MPS2: float = 9.8e-4
IMU_GYROSCOPE_SCALE_FACTOR_DRIFT_FRACTIONS: float = 0.001
IMU_ACCELEROMETER_SCALE_FACTOR_DRIFT_FRACTIONS: float = 0.005
IMU_GYROSCOPE_SATURATION_RADPS: float = 34.9  # 2000 dps
IMU_ACCELEROMETER_SATURATION_MPS2: float = 156.9  # 16 g

# ---------------------------------------------------------------------------
# Radxa Zero 3W / RK3566 companion computer
# ---------------------------------------------------------------------------
VISUAL_INFERENCE_RATE_BOUNDS_HZ: tuple[float, float] = (15.0, 20.0)
VISUAL_INFERENCE_LATENCY_BOUNDS_NS: tuple[int, int] = (50_000_000, 66_700_000)
VISUAL_DETECTOR_CADENCE_HZ: float = 16.0
NPU_THROUGHPUT_TERA_OPERATIONS_PER_SECOND: float = 0.8
AVIONICS_POWER_WATTS: float = 4.5

# ---------------------------------------------------------------------------
# DERIVED quantities
# ---------------------------------------------------------------------------


def compute_thermal_noise_floor_dbm(
    bandwidth_hz: float,
    noise_figure_db: float = FRONT_END_RECEIVER_NOISE_FIGURE_DB,
) -> float:
    """DERIVED: -174 + 10*log10(B) + NF.

    With the nRF21540's 2.7 dB noise figure this gives -118.22 dBm at 203.125 kHz
    and -109.19 dBm at 1625 kHz.
    """
    return BOLTZMANN_NOISE_DENSITY_DBM_PER_HZ + 10.0 * math.log10(bandwidth_hz) + noise_figure_db


def compute_free_space_path_loss_db(
    range_meters: float,
    carrier_frequency_hz: float = CARRIER_FREQUENCY_HZ,
) -> float:
    """DERIVED: 20*log10(4*pi*d*f/c). At 2.44 GHz this is 20*log10(d) + 40.2 dB."""
    if range_meters <= 0.0:
        return 0.0
    return 20.0 * math.log10(
        4.0 * math.pi * range_meters * carrier_frequency_hz / SPEED_OF_LIGHT_MPS
    )


def compute_required_signal_to_noise_ratio_db(spreading_factor: int, bandwidth_hz: float) -> float:
    """DERIVED: datasheet sensitivity minus the thermal floor.

    This folds implementation loss into the figure, so it is not a pure demodulation
    threshold. `evaluate_packet_error_probability` applies both this gate and the
    absolute sensitivity gate and takes whichever is more conservative.
    """
    sensitivity_dbm = RECEIVER_SENSITIVITY_FLOORS_DBM[spreading_factor][bandwidth_hz]
    return sensitivity_dbm - compute_thermal_noise_floor_dbm(bandwidth_hz)


def compute_symbol_time_seconds(spreading_factor: int, bandwidth_hz: float) -> float:
    """DERIVED: 2**SF / B."""
    return (2.0**spreading_factor) / bandwidth_hz


def compute_time_on_air_seconds(
    spreading_factor: int,
    bandwidth_hz: float,
    payload_size_bytes: int = STATE_PACKET_SIZE_BYTES,
    coding_rate_denominator_counts: int = CODING_RATE_DENOMINATOR_COUNTS,
    preamble_symbol_counts: int = PREAMBLE_SYMBOL_COUNTS,
    is_explicit_header_enabled: bool = IS_EXPLICIT_HEADER_ENABLED,
) -> float:
    """DERIVED: the SX1280 LoRa airtime equation.

    Reference results for the 16-byte state packet at CR 4/5 with an 8-symbol
    preamble: SF7 @ 1625 kHz is 3.958 ms and SF12 @ 203.125 kHz is 811.638 ms.
    The second figure is 65x a 12.5 ms slot, which is why the long-range rung
    requires a frame-layout change rather than a spreading-factor switch.
    """
    symbol_time_seconds = compute_symbol_time_seconds(spreading_factor, bandwidth_hz)
    is_low_data_rate_optimised = (
        symbol_time_seconds > LOW_DATA_RATE_OPTIMISATION_SYMBOL_TIME_THRESHOLD_SECONDS
    )
    low_data_rate_term = 1 if is_low_data_rate_optimised else 0
    header_term = 0 if is_explicit_header_enabled else 20

    numerator = (
        8 * payload_size_bytes - 4 * spreading_factor + 28 + 16 - header_term
    )
    denominator = 4 * (spreading_factor - 2 * low_data_rate_term)
    payload_symbol_counts = 8 + max(
        math.ceil(numerator / denominator) * coding_rate_denominator_counts, 0
    )
    total_symbol_counts = payload_symbol_counts + preamble_symbol_counts + 4.25
    return total_symbol_counts * symbol_time_seconds


def compute_time_on_air_ns(
    spreading_factor: int,
    bandwidth_hz: float,
    payload_size_bytes: int = STATE_PACKET_SIZE_BYTES,
) -> int:
    """DERIVED: `compute_time_on_air_seconds` rounded up to whole nanoseconds."""
    return int(
        math.ceil(
            compute_time_on_air_seconds(spreading_factor, bandwidth_hz, payload_size_bytes) * 1e9
        )
    )


def compute_two_way_ranging_error_meters(
    residual_skew_ppm: float, round_trip_duration_seconds: float
) -> float:
    """DERIVED: c * residual_skew * round_trip.

    1.05 m per ppm of residual skew over a 3.5 ms exchange. This is the bound that
    makes clock offset and skew worth carrying as ekf states 15 and 16.
    """
    return SPEED_OF_LIGHT_MPS * residual_skew_ppm * 1.0e-6 * round_trip_duration_seconds
