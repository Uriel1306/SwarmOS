"""Link budget geometry, path loss, the antenna null, and fading correlation.

Fading is disabled wherever the subject is the deterministic part of the budget,
because a test that asserts a path loss while a random attenuation is being added
is asserting nothing.
"""

from __future__ import annotations

import math

import numpy as np

from swarmos.domain.datasheets import FRONT_END_TRANSMIT_POWER_DBM, SPEED_OF_LIGHT_MPS
from swarmos.engine.kernels.rf_link_budget import (
    ANTENNA_NULL_DEPTH_FLOOR_DB,
    ANTENNA_PEAK_GAIN_DBI,
    FADING_CORRELATION_COEFFICIENT_FRACTIONS,
    FREE_SPACE_PATH_LOSS_CONSTANT_DB,
    LINK_ELIGIBILITY_RANGE_LIMIT_METERS,
    advance_correlated_fading_db,
    compute_link_budget,
)
from tests.conftest import FIXTURE_GLOBAL_SEED, build_pair_registry

_PAIR_COUNT_COUNTS = 2


def _budget(separation_meters: float, is_vertical_separation: bool = False):
    registry = build_pair_registry(separation_meters, is_vertical_separation)
    compute_link_budget(registry, FIXTURE_GLOBAL_SEED, frame_index=0, is_fading_enabled=False)
    return registry


def should_ComputeFortyPointTwoDbConstant_When_CarrierIsTwoPointFourFourGigahertz() -> None:
    """The constant term the whole budget rests on."""
    assert FREE_SPACE_PATH_LOSS_CONSTANT_DB == 40.20 or abs(
        FREE_SPACE_PATH_LOSS_CONSTANT_DB - 40.20
    ) < 0.01


def should_ComputeEightyPointTwoDbPathLoss_When_SeparationIsOneHundredMeters() -> None:
    registry = _budget(100.0)
    assert registry.pair_free_space_path_losses_db[0, 1] == 80.20 or abs(
        registry.pair_free_space_path_losses_db[0, 1] - 80.20
    ) < 0.02


def should_ComputeMinusFiftySixDbmReceivedPower_When_SeparationIsOneHundredMeters() -> None:
    """The Phase 2 exit criterion, straight from the roadmap."""
    registry = _budget(100.0)
    assert abs(registry.pair_received_powers_dbm[0, 1] - (-56.20)) < 0.05


def should_LeaveFiftyDbMargin_When_SeparationIsOneKilometre() -> None:
    """The subset is interference-limited, not range-limited."""
    registry = _budget(1000.0)
    sf12_sensitivity_dbm = -132.0
    assert registry.pair_received_powers_dbm[0, 1] - sf12_sensitivity_dbm > 50.0


def should_ScaleByTwentyDbPerDecade_When_RangeIncreasesTenfold() -> None:
    near_registry = _budget(100.0)
    far_registry = _budget(1000.0)
    path_loss_increase_db = (
        far_registry.pair_free_space_path_losses_db[0, 1]
        - near_registry.pair_free_space_path_losses_db[0, 1]
    )
    assert abs(path_loss_increase_db - 20.0) < 1e-9


def should_ComputeIntegerPropagationDelay_When_SeparationIsThreeHundredMeters() -> None:
    """300 m is about 1000 ns, a figure float32 would lose and ranging depends on."""
    registry = _budget(300.0)
    expected_delay_ns = round(300.0 / SPEED_OF_LIGHT_MPS * 1e9)
    assert registry.pair_propagation_delays_ns[0, 1] == expected_delay_ns
    assert registry.pair_propagation_delays_ns.dtype == np.int64


def should_ProduceSymmetricGeometry_When_PairEvaluated() -> None:
    """Range and path loss are reciprocal; only the per-node configuration is not."""
    registry = _budget(250.0)
    assert registry.pair_slant_ranges_meters[0, 1] == registry.pair_slant_ranges_meters[1, 0]
    assert (
        registry.pair_free_space_path_losses_db[0, 1]
        == registry.pair_free_space_path_losses_db[1, 0]
    )


def should_LeaveDiagonalIneligible_When_GeometryComputed() -> None:
    """A node does not receive its own transmission."""
    registry = _budget(100.0)
    for drone_index in range(_PAIR_COUNT_COUNTS):
        assert registry.is_link_eligible_flags[drone_index, drone_index] == 0


def should_ApplyAntennaGainAtBothEnds_When_PairIsHorizontal() -> None:
    """A horizontal pair sits at the pattern peak, so gain is 2x the peak."""
    registry = _budget(100.0)
    assert abs(registry.pair_antenna_gains_db[0, 1] - 2.0 * ANTENNA_PEAK_GAIN_DBI) < 1e-9


def should_FallIntoDipoleNull_When_OneNodeIsDirectlyAboveAnother() -> None:
    """A node in the null loses the link for reasons no power budget fixes."""
    vertical_registry = _budget(100.0, is_vertical_separation=True)
    horizontal_registry = _budget(100.0)
    assert vertical_registry.pair_antenna_gains_db[0, 1] == 2.0 * (
        ANTENNA_PEAK_GAIN_DBI + ANTENNA_NULL_DEPTH_FLOOR_DB
    )
    # The null must actually remove the link, not merely dent it.
    received_power_loss_db = (
        horizontal_registry.pair_received_powers_dbm[0, 1]
        - vertical_registry.pair_received_powers_dbm[0, 1]
    )
    assert received_power_loss_db >= 2.0 * -ANTENNA_NULL_DEPTH_FLOOR_DB - 1e-9
    assert vertical_registry.pair_received_powers_dbm[0, 1] < -132.0


def should_RemainFiniteEverywhere_When_PairIsVertical() -> None:
    """The floor exists so the null cannot produce a non-finite power."""
    registry = _budget(100.0, is_vertical_separation=True)
    assert math.isfinite(float(registry.pair_received_powers_dbm[0, 1]))


def should_MarkLinkIneligible_When_SeparationExceedsRangeLimit() -> None:
    registry = _budget(LINK_ELIGIBILITY_RANGE_LIMIT_METERS + 1.0)
    assert registry.is_link_eligible_flags[0, 1] == 0
    assert registry.pair_received_powers_dbm[0, 1] == -math.inf


def should_UseFullTransmitPower_When_BudgetComputed() -> None:
    """At zero path loss and zero gain the budget must reduce to the PA figure."""
    registry = build_pair_registry(100.0)
    registry.pair_free_space_path_losses_db[0, 1] = 0.0
    registry.pair_antenna_gains_db[0, 1] = 0.0
    registry.pair_fading_attenuations_db[0, 1] = 0.0
    registry.is_link_eligible_flags[0, 1] = 1
    from swarmos.engine.kernels.rf_link_budget import compute_received_powers_dbm

    compute_received_powers_dbm(
        registry.pair_free_space_path_losses_db,
        registry.pair_antenna_gains_db,
        registry.pair_fading_attenuations_db,
        registry.pair_received_powers_dbm,
        registry.is_link_eligible_flags,
        _PAIR_COUNT_COUNTS,
        FRONT_END_TRANSMIT_POWER_DBM,
    )
    assert registry.pair_received_powers_dbm[0, 1] == FRONT_END_TRANSMIT_POWER_DBM


# --- fading ---------------------------------------------------------------
def _advance_fading(registry, frame_counts: int) -> list[float]:
    history = []
    for frame_index in range(frame_counts):
        advance_correlated_fading_db(
            registry.pair_fading_filter_states_db,
            registry.pair_fading_attenuations_db,
            registry.pair_antenna_gains_db,
            registry.is_link_eligible_flags,
            _PAIR_COUNT_COUNTS,
            FIXTURE_GLOBAL_SEED,
            frame_index,
        )
        history.append(float(registry.pair_fading_attenuations_db[0, 1]))
    return history


def should_CarryStateBetweenFrames_When_FadingAdvanced() -> None:
    """Fading is a filter, not a per-frame draw: that is why state is in the registry."""
    registry = _budget(100.0)
    history = _advance_fading(registry, 50)
    assert any(value != 0.0 for value in history)
    assert registry.pair_fading_filter_states_db[0, 1] == history[-1]


def should_ProduceTemporallyCorrelatedSamples_When_FadingAdvanced() -> None:
    """A memoryless channel cannot produce the burst errors under study."""
    registry = _budget(100.0)
    history = np.array(_advance_fading(registry, 400))
    lag_one_correlation = float(
        np.corrcoef(history[:-1], history[1:])[0, 1]
    )
    # Well above zero, and in the neighbourhood of the configured retention.
    assert lag_one_correlation > 0.5
    assert abs(lag_one_correlation - FADING_CORRELATION_COEFFICIENT_FRACTIONS) < 0.25


def should_ProduceIdenticalFading_When_SeedAndFrameRepeated() -> None:
    first_registry = _budget(100.0)
    second_registry = _budget(100.0)
    assert _advance_fading(first_registry, 30) == _advance_fading(second_registry, 30)


def should_WidenFadingSpread_When_PairApproachesAntennaNull() -> None:
    """A pair in the null has no dominant specular component left."""
    peak_registry = _budget(100.0)
    null_registry = _budget(100.0, is_vertical_separation=True)
    peak_spread = float(np.std(_advance_fading(peak_registry, 300)))
    null_spread = float(np.std(_advance_fading(null_registry, 300)))
    assert null_spread > peak_spread


def should_LeaveIneligiblePairsUnfaded_When_FadingAdvanced() -> None:
    registry = _budget(LINK_ELIGIBILITY_RANGE_LIMIT_METERS + 1.0)
    _advance_fading(registry, 20)
    assert registry.pair_fading_attenuations_db[0, 1] == 0.0
