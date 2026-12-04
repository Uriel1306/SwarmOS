"""Datasheet calibration: the two findings in section 0, asserted against the sources.

These are reference comparisons, not regression comparisons. Nothing here is
checked against a recording of this engine.
"""

from __future__ import annotations

import pytest

from swarmos.domain import datasheets
from swarmos.domain.constants import (
    GUARD_TIME_NS,
    LINK_FALLBACK_TIMEOUT_NS,
    TDMA_SLOT_PERIOD_NS,
    compute_clock_guard_breach_duration_seconds,
)

pytestmark = pytest.mark.physics_validation


def should_ApplyTwentyDbmTransmitPower_When_FrontEndModuleEnabled() -> None:
    assert datasheets.FRONT_END_TRANSMIT_POWER_DBM == 20.0


def should_ApplyTwoPointSevenDbNoiseFigure_When_NoiseFloorComputed() -> None:
    """Nordic's own 2.7 dB, not the 2.5 dB a distributor listing carries."""
    assert datasheets.FRONT_END_RECEIVER_NOISE_FIGURE_DB == 2.7


def should_ComputeMinusOneEighteenDbm_When_BandwidthIs203kHz() -> None:
    assert datasheets.compute_thermal_noise_floor_dbm(203_125.0) == pytest.approx(
        -118.22, abs=0.01
    )


def should_ComputeMinusOneZeroNineDbm_When_BandwidthIs1625kHz() -> None:
    assert datasheets.compute_thermal_noise_floor_dbm(1_625_000.0) == pytest.approx(
        -109.19, abs=0.01
    )


def should_ReproduceMinusOneThirtyTwoDbm_When_SF12At203kHz() -> None:
    """The headline sensitivity figure, straight from the SX1280 table."""
    assert datasheets.RECEIVER_SENSITIVITY_FLOORS_DBM[12][203_125.0] == -132.0


def should_ReproduceMinusOneZeroThreeDbm_When_SF7At1625kHz() -> None:
    assert datasheets.RECEIVER_SENSITIVITY_FLOORS_DBM[7][1_625_000.0] == -103.0


def should_ProduceNegativeRequiredSnr_When_SpreadingFactorIsTwelve() -> None:
    """Long-range configurations demodulate below the noise floor; short ones do not."""
    assert datasheets.compute_required_signal_to_noise_ratio_db(12, 203_125.0) == pytest.approx(
        -13.78, abs=0.05
    )
    assert datasheets.compute_required_signal_to_noise_ratio_db(7, 1_625_000.0) == pytest.approx(
        6.19, abs=0.05
    )


def should_ComputeEightyPointTwoDbLoss_When_RangeIsOneHundredMeters() -> None:
    assert datasheets.compute_free_space_path_loss_db(100.0) == pytest.approx(80.20, abs=0.02)


def should_ComputeMinusFiftySixDbmReceivedPower_When_RangeIsOneHundredMeters() -> None:
    """24 dBm effective radiated power minus 80.2 dB of path loss."""
    antenna_gain_db = 2.0
    received_power_dbm = (
        datasheets.FRONT_END_TRANSMIT_POWER_DBM
        + 2.0 * antenna_gain_db
        - datasheets.compute_free_space_path_loss_db(100.0)
    )
    assert received_power_dbm == pytest.approx(-56.20, abs=0.05)
    # The minimal subset is interference-limited, not range-limited: even at a
    # kilometre there is more than 50 dB of margin over the SF12 floor.
    margin_at_one_kilometre_db = (
        datasheets.FRONT_END_TRANSMIT_POWER_DBM
        + 2.0 * antenna_gain_db
        - datasheets.compute_free_space_path_loss_db(1000.0)
        - datasheets.RECEIVER_SENSITIVITY_FLOORS_DBM[12][203_125.0]
    )
    assert margin_at_one_kilometre_db > 50.0


def should_ComputeThreePointNineFiveMilliseconds_When_SF7At1625kHzWithSixteenBytes() -> None:
    airtime_ns = datasheets.compute_time_on_air_ns(7, 1_625_000.0, 16)
    assert airtime_ns == pytest.approx(3_958_000, rel=1e-3)
    assert airtime_ns + GUARD_TIME_NS < TDMA_SLOT_PERIOD_NS


def should_FitWithinSlotBudget_When_SF8At1625kHzWithSixteenBytes() -> None:
    airtime_ns = datasheets.compute_time_on_air_ns(8, 1_625_000.0, 16)
    assert airtime_ns == pytest.approx(7_129_000, rel=1e-3)
    assert airtime_ns + GUARD_TIME_NS < TDMA_SLOT_PERIOD_NS


def should_ExceedSlotBudget_When_SF9At1625kHzWithSixteenBytes() -> None:
    """SF9 overruns a 12.5 ms slot by only 0.18 ms, which is exactly why it is checked."""
    airtime_ns = datasheets.compute_time_on_air_ns(9, 1_625_000.0, 16)
    assert airtime_ns == pytest.approx(12_682_000, rel=1e-3)
    assert airtime_ns > TDMA_SLOT_PERIOD_NS


def should_ExceedSlotBudgetByFactorSixtyFive_When_SF12At203kHz() -> None:
    """Finding 1: the long-range rung needs a frame-layout change, not just a new SF."""
    airtime_ns = datasheets.compute_time_on_air_ns(12, 203_125.0, 16)
    assert airtime_ns == pytest.approx(811_638_000, rel=1e-3)
    assert airtime_ns / TDMA_SLOT_PERIOD_NS == pytest.approx(64.9, rel=0.02)
    # A single SF12 symbol at 203.125 kHz already outlasts the whole slot.
    assert datasheets.compute_symbol_time_seconds(12, 203_125.0) * 1e9 > TDMA_SLOT_PERIOD_NS


def should_ProduceOnePointZeroFiveMetresPerPartPerMillion_When_RoundTripIsThreePointFiveMs() -> None:
    """Finding 2: two-way ranging is bounded by residual skew, not by the ranging engine."""
    assert datasheets.compute_two_way_ranging_error_meters(1.0, 3.5e-3) == pytest.approx(
        1.049, abs=0.01
    )
    assert datasheets.compute_two_way_ranging_error_meters(10.0, 3.5e-3) == pytest.approx(
        10.49, abs=0.05
    )


def should_FallBelowElevenCentimetres_When_ResidualSkewBelowZeroPointOnePartPerMillion() -> None:
    assert datasheets.compute_two_way_ranging_error_meters(0.1, 3.5e-3) < 0.11


def should_ScaleLinearlyInRoundTripDuration_When_ExchangeDurationSwept() -> None:
    single = datasheets.compute_two_way_ranging_error_meters(1.0, 3.5e-3)
    doubled = datasheets.compute_two_way_ranging_error_meters(1.0, 7.0e-3)
    assert doubled == pytest.approx(2.0 * single, rel=1e-12)


def should_ReachHalfGuardBandAfterOneHundredTwentyFiveSeconds_When_SkewIsTwoPartsPerMillion() -> None:
    """Clock drift is not the binding constraint on the 2.0 s link fallback timeout.

    The threshold is 0.50 of GUARD_TIME_NS, so 250 us of the 500 us total guard.
    """
    assert compute_clock_guard_breach_duration_seconds(2.0) == pytest.approx(125.0, rel=1e-9)
    assert compute_clock_guard_breach_duration_seconds(10.0) == pytest.approx(25.0, rel=1e-9)
    assert compute_clock_guard_breach_duration_seconds(2.0) > LINK_FALLBACK_TIMEOUT_NS * 1e-9


def should_DriftFourMicrosecondsOverTwoSeconds_When_SkewIsTwoPartsPerMillion() -> None:
    drift_ns = datasheets.CRYSTAL_SKEW_BOUND_PPM * 1e-6 * (LINK_FALLBACK_TIMEOUT_NS)
    assert drift_ns == pytest.approx(4_000.0, rel=1e-9)
    assert drift_ns < GUARD_TIME_NS / 2.0


def should_LandVisualDetectorCadenceOnDatasheetBand_When_LaneConfigured() -> None:
    """62.5 ms is an exact multiple of the base tick and inside the RK3566 band."""
    cadence_period_ns = 1e9 / datasheets.VISUAL_DETECTOR_CADENCE_HZ
    assert cadence_period_ns == pytest.approx(62_500_000.0)
    lower_ns, upper_ns = datasheets.VISUAL_INFERENCE_LATENCY_BOUNDS_NS
    assert lower_ns <= cadence_period_ns <= upper_ns
