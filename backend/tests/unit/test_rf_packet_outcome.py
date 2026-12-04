"""The two gates of section 0, and the delivery draw.

The central claim under test is that the engine applies **both** gates and takes
the more conservative, so that a clean channel reproduces the datasheet while an
interfered channel degrades. A model that applied only one gate would pass half of
these and fail the other half.
"""

from __future__ import annotations

import numpy as np

from swarmos.domain.link_ladder import PacketDropCause
from swarmos.domain.parameter_tables import DEFAULT_PARAMETER_TABLE_SET
from swarmos.engine.kernels.rf_interference import compute_noise_environment
from swarmos.engine.kernels.rf_link_budget import (
    ANTENNA_PEAK_GAIN_DBI,
    FREE_SPACE_PATH_LOSS_CONSTANT_DB,
    compute_link_budget,
)
from swarmos.engine.kernels.rf_packet_outcome import (
    PACKET_ERROR_LOGISTIC_SLOPE_PER_DB,
    compute_packet_outcomes,
    evaluate_packet_error_probability,
    resolve_packet_delivery,
)
from tests.conftest import FIXTURE_GLOBAL_SEED, build_pair_registry

_CHANNEL_BANDWIDTHS = DEFAULT_PARAMETER_TABLE_SET.channel_bandwidths_hz
_NARROW_BANDWIDTH_INDEX = 0  # 203.125 kHz
_WIDE_BANDWIDTH_INDEX = 3  # 1625 kHz


def _evaluate_link(
    separation_meters: float = 100.0,
    spreading_factor: int = 7,
    channel_bandwidth_index: int = _WIDE_BANDWIDTH_INDEX,
    emitter_power_dbm: float | None = None,
    is_vertical_separation: bool = False,
):
    registry = build_pair_registry(separation_meters, is_vertical_separation)
    registry.spreading_factor_indices[:] = spreading_factor
    registry.channel_bandwidth_indices[:] = channel_bandwidth_index
    if emitter_power_dbm is not None:
        registry.interference_emitter_positions_meters[0, :] = (0.0, 150.0, -50.0)
        registry.interference_emitter_transmit_powers_dbm[0] = emitter_power_dbm
        registry.interference_emitter_bandwidths_hz[0] = _CHANNEL_BANDWIDTHS[
            channel_bandwidth_index
        ]
        registry.is_interference_emitter_active_flags[0] = 1
    compute_link_budget(registry, FIXTURE_GLOBAL_SEED, frame_index=0, is_fading_enabled=False)
    compute_noise_environment(
        registry, _CHANNEL_BANDWIDTHS, FREE_SPACE_PATH_LOSS_CONSTANT_DB, ANTENNA_PEAK_GAIN_DBI
    )
    compute_packet_outcomes(registry, DEFAULT_PARAMETER_TABLE_SET)
    return registry


# --- the logistic ---------------------------------------------------------
def should_ReturnOneHalf_When_BindingMarginIsZero() -> None:
    """The curve is centred where the margin is zero, which is the datasheet point."""
    assert evaluate_packet_error_probability(
        0.0, 50.0, PACKET_ERROR_LOGISTIC_SLOPE_PER_DB
    ) == 0.5


def should_ReturnNearZero_When_MarginIsLarge() -> None:
    assert evaluate_packet_error_probability(50.0, 50.0, PACKET_ERROR_LOGISTIC_SLOPE_PER_DB) == 0.0


def should_ReturnNearOne_When_MarginIsDeeplyNegative() -> None:
    assert evaluate_packet_error_probability(
        -50.0, -50.0, PACKET_ERROR_LOGISTIC_SLOPE_PER_DB
    ) == 1.0


def should_TakeTheMoreConservativeGate_When_MarginsDisagree() -> None:
    """This is the whole design: the smaller margin binds, whichever gate it came from."""
    sensitivity_bound = evaluate_packet_error_probability(
        -3.0, 20.0, PACKET_ERROR_LOGISTIC_SLOPE_PER_DB
    )
    snr_bound = evaluate_packet_error_probability(
        20.0, -3.0, PACKET_ERROR_LOGISTIC_SLOPE_PER_DB
    )
    assert sensitivity_bound == snr_bound
    assert sensitivity_bound > 0.5


def should_DecreaseMonotonically_When_MarginImproves() -> None:
    probabilities = [
        evaluate_packet_error_probability(margin_db, margin_db, PACKET_ERROR_LOGISTIC_SLOPE_PER_DB)
        for margin_db in range(-10, 11)
    ]
    assert all(
        later <= earlier for earlier, later in zip(probabilities, probabilities[1:])
    )


def should_SpanWaterfallInAboutFiveDecibels_When_SlopeIsCalibrated() -> None:
    """A LoRa waterfall is roughly 5 dB from 10% to 90% packet error."""
    margins_db = np.linspace(-6.0, 6.0, 2401)
    probabilities = np.array(
        [
            evaluate_packet_error_probability(
                float(margin_db), float(margin_db), PACKET_ERROR_LOGISTIC_SLOPE_PER_DB
            )
            for margin_db in margins_db
        ]
    )
    ninety_percent_margin = margins_db[np.argmin(np.abs(probabilities - 0.9))]
    ten_percent_margin = margins_db[np.argmin(np.abs(probabilities - 0.1))]
    waterfall_width_db = float(ten_percent_margin - ninety_percent_margin)
    assert 4.0 < waterfall_width_db < 6.0


# --- the two gates on a real link -----------------------------------------
def should_ReproduceDatasheetSensitivity_When_ChannelIsClean() -> None:
    """On a clean channel the two gates coincide **exactly**, on the datasheet figure.

    This is a consequence of how `required_signal_to_noise_ratios_db` is derived:
    it is sensitivity minus the thermal floor, so the snr margin expands to
    `p_rx - aggregate_floor - sensitivity + thermal_floor`. When the channel is
    clean, `aggregate_floor == thermal_floor` and the expression collapses to
    `p_rx - sensitivity`, which is the sensitivity margin itself.

    The two gates are therefore not independent, and this test pins that rather
    than hiding it. The practical consequence is the one section 0 claims: on a
    clean channel the engine reproduces the published sensitivity exactly, because
    both gates are anchored on it.
    """
    registry = _evaluate_link(spreading_factor=12, channel_bandwidth_index=_NARROW_BANDWIDTH_INDEX)
    sensitivity_margin_db = float(registry.pair_sensitivity_margins_db[0, 1])
    signal_to_noise_margin_db = float(registry.pair_signal_to_noise_margins_db[0, 1])
    assert abs(sensitivity_margin_db - signal_to_noise_margin_db) < 1e-9

    # Anchored on the published figure, not on a nearby number.
    received_power_dbm = float(registry.pair_received_powers_dbm[0, 1])
    assert abs(sensitivity_margin_db - (received_power_dbm - (-132.0))) < 1e-9


def should_BindOnSignalToNoiseRatio_When_InterferenceIsPresent() -> None:
    """Under interference the second gate takes over and models the degradation."""
    clean = _evaluate_link()
    interfered = _evaluate_link(emitter_power_dbm=30.0)
    assert float(clean.pair_sensitivity_margins_db[0, 1]) == float(
        interfered.pair_sensitivity_margins_db[0, 1]
    )
    # Interference does not change received power, only the floor it is measured against.
    assert float(interfered.pair_signal_to_noise_margins_db[0, 1]) < float(
        clean.pair_signal_to_noise_margins_db[0, 1]
    )
    assert float(interfered.pair_signal_to_noise_margins_db[0, 1]) < float(
        interfered.pair_sensitivity_margins_db[0, 1]
    )


def should_RaiseErrorProbability_When_InterferenceRaisesNoiseFloor() -> None:
    clean = _evaluate_link(separation_meters=2000.0)
    interfered = _evaluate_link(separation_meters=2000.0, emitter_power_dbm=40.0)
    assert float(interfered.pair_packet_error_probabilities_fractions[0, 1]) > float(
        clean.pair_packet_error_probabilities_fractions[0, 1]
    )


def should_PublishBothMarginsNotJustOutcome_When_LinkEvaluated() -> None:
    """The client plots margin, so a near-failing link is visible before it fails."""
    registry = _evaluate_link()
    assert registry.pair_signal_to_noise_ratios_db[0, 1] != 0.0
    assert registry.pair_signal_to_noise_margins_db[0, 1] != 0.0
    assert registry.pair_sensitivity_margins_db[0, 1] != 0.0


def should_RecordBindingMarginInClientMatrix_When_LinkEvaluated() -> None:
    registry = _evaluate_link()
    expected = min(
        float(registry.pair_sensitivity_margins_db[0, 1]),
        float(registry.pair_signal_to_noise_margins_db[0, 1]),
    )
    assert registry.link_quality_matrix_db.dtype == np.float32
    assert abs(float(registry.link_quality_matrix_db[0, 1]) - expected) < 1e-3


def should_MarkIneligiblePairsAsCertainLoss_When_LinkEvaluated() -> None:
    registry = _evaluate_link()
    assert registry.pair_packet_error_probabilities_fractions[0, 0] == 1.0


# --- the delivery draw ----------------------------------------------------
def should_DeliverToEveryNeighbour_When_MarginIsAmple() -> None:
    registry = _evaluate_link(separation_meters=50.0)
    delivered, dropped = resolve_packet_delivery(
        registry, 0, FIXTURE_GLOBAL_SEED, frame_index=0, reception_timestamp_ns=12_500_000
    )
    assert (delivered, dropped) == (1, 0)
    assert registry.delivered_packet_counts[0] == 1
    assert registry.pair_packet_drop_cause_codes[0, 1] == int(PacketDropCause.NOT_DROPPED)


def should_StampLastValidPacketTimestamp_When_PacketDelivered() -> None:
    """The 2.0 s fallback is measured from this, never from a decrementing counter."""
    registry = _evaluate_link(separation_meters=50.0)
    resolve_packet_delivery(
        registry, 0, FIXTURE_GLOBAL_SEED, frame_index=0, reception_timestamp_ns=777_000_000
    )
    assert registry.last_valid_packet_timestamps_ns[1] == 777_000_000


def should_ClearSensitivityAtEveryEligibleRange_When_ChannelIsClean() -> None:
    """Range alone cannot break a clean SF7 link inside the eligibility limit.

    This is the "interference-limited, not range-limited" claim stated as a test:
    at +20 dBm with 2 dBi each end, even 4.5 km leaves margin over the SF7 floor.
    A sensitivity-bound drop therefore needs a mechanism other than distance, which
    is what the antenna-null case below supplies.
    """
    for separation_meters in (100.0, 1000.0, 4500.0):
        registry = _evaluate_link(separation_meters=separation_meters, spreading_factor=7)
        assert float(registry.pair_sensitivity_margins_db[0, 1]) > 0.0


def should_DropEveryPacket_When_AntennaNullRemovesTheLink() -> None:
    """The dipole null is the mechanism that actually takes a link below sensitivity."""
    registry = _evaluate_link(
        separation_meters=4500.0, spreading_factor=7, is_vertical_separation=True
    )
    assert float(registry.pair_sensitivity_margins_db[0, 1]) < 0.0
    delivered, dropped = resolve_packet_delivery(
        registry, 0, FIXTURE_GLOBAL_SEED, frame_index=0, reception_timestamp_ns=12_500_000
    )
    assert (delivered, dropped) == (0, 1)
    assert registry.dropped_packet_counts[0] == 1
    assert registry.pair_packet_drop_cause_codes[0, 1] == int(
        PacketDropCause.BELOW_SENSITIVITY_FLOOR
    )


def should_AttributeDropToTheBindingGate_When_InterferenceDominates() -> None:
    """A drop is attributable, which is what makes the interference study readable."""
    registry = _evaluate_link(separation_meters=3000.0, emitter_power_dbm=45.0)
    resolve_packet_delivery(
        registry, 0, FIXTURE_GLOBAL_SEED, frame_index=0, reception_timestamp_ns=12_500_000
    )
    assert registry.pair_packet_drop_cause_codes[0, 1] == int(
        PacketDropCause.BELOW_REQUIRED_SIGNAL_TO_NOISE_RATIO
    )


def should_ProduceIdenticalOutcomes_When_SeedAndFrameRepeated() -> None:
    first = _evaluate_link(separation_meters=2600.0)
    second = _evaluate_link(separation_meters=2600.0)
    assert resolve_packet_delivery(
        first, 0, FIXTURE_GLOBAL_SEED, frame_index=5, reception_timestamp_ns=0
    ) == resolve_packet_delivery(
        second, 0, FIXTURE_GLOBAL_SEED, frame_index=5, reception_timestamp_ns=0
    )


def should_SkipTheTransmitterItself_When_OutcomesResolved() -> None:
    registry = _evaluate_link(separation_meters=50.0)
    delivered, dropped = resolve_packet_delivery(
        registry, 0, FIXTURE_GLOBAL_SEED, frame_index=0, reception_timestamp_ns=0
    )
    assert delivered + dropped == 1  # one neighbour, not two
