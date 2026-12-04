"""Noise floors and the narrowband-versus-wideband argument.

The wideband comparison is the first citable result of the project, so it is
asserted as a quantitative relationship rather than as a direction of change.
"""

from __future__ import annotations

import math

import numpy as np

from swarmos.domain.datasheets import CHANNEL_BANDWIDTHS_HZ
from swarmos.engine.kernels.rf_interference import (
    NEGLIGIBLE_POWER_DBM,
    compute_noise_environment,
    compute_spectral_overlap_fraction,
)
from swarmos.engine.kernels.rf_link_budget import (
    ANTENNA_PEAK_GAIN_DBI,
    FREE_SPACE_PATH_LOSS_CONSTANT_DB,
)
from tests.conftest import build_pair_registry

_NARROW_BANDWIDTH_INDEX = 0  # 203.125 kHz
_WIDE_BANDWIDTH_INDEX = 3  # 1625 kHz
_CHANNEL_BANDWIDTHS = np.array(CHANNEL_BANDWIDTHS_HZ, dtype=np.float64)


def _registry_with_emitter(
    emitter_bandwidth_hz: float,
    emitter_transmit_power_dbm: float = 20.0,
    receiver_bandwidth_index: int = _NARROW_BANDWIDTH_INDEX,
    emitter_range_meters: float = 200.0,
    is_emitter_active: bool = True,
):
    registry = build_pair_registry(100.0)
    registry.channel_bandwidth_indices[:] = receiver_bandwidth_index
    registry.interference_emitter_positions_meters[0, :] = (0.0, emitter_range_meters, -50.0)
    registry.interference_emitter_transmit_powers_dbm[0] = emitter_transmit_power_dbm
    registry.interference_emitter_bandwidths_hz[0] = emitter_bandwidth_hz
    registry.is_interference_emitter_active_flags[0] = 1 if is_emitter_active else 0
    compute_noise_environment(
        registry,
        _CHANNEL_BANDWIDTHS,
        FREE_SPACE_PATH_LOSS_CONSTANT_DB,
        ANTENNA_PEAK_GAIN_DBI,
    )
    return registry


# --- thermal floor --------------------------------------------------------
def should_ComputeMinusOneEighteenDbm_When_BandwidthIs203kHz() -> None:
    registry = _registry_with_emitter(0.0, is_emitter_active=False)
    assert abs(registry.receiver_thermal_noise_floors_dbm[0] - (-118.22)) < 0.01


def should_ComputeMinusOneZeroNineDbm_When_BandwidthIs1625kHz() -> None:
    registry = _registry_with_emitter(
        0.0, receiver_bandwidth_index=_WIDE_BANDWIDTH_INDEX, is_emitter_active=False
    )
    assert abs(registry.receiver_thermal_noise_floors_dbm[0] - (-109.19)) < 0.01


def should_RiseByThreeDbPerBandwidthDoubling_When_BandwidthWidened() -> None:
    narrow = _registry_with_emitter(0.0, is_emitter_active=False)
    wide = _registry_with_emitter(
        0.0, receiver_bandwidth_index=1, is_emitter_active=False
    )
    increase_db = float(
        wide.receiver_thermal_noise_floors_dbm[0] - narrow.receiver_thermal_noise_floors_dbm[0]
    )
    assert abs(increase_db - 10.0 * math.log10(2.0)) < 1e-9


def should_EqualThermalFloor_When_ChannelIsClean() -> None:
    """Exactly equal, not approximately: this is what lets the datasheet be reproduced."""
    registry = _registry_with_emitter(0.0, is_emitter_active=False)
    assert (
        registry.receiver_aggregate_noise_floors_dbm[0]
        == registry.receiver_thermal_noise_floors_dbm[0]
    )


# --- spectral overlap -----------------------------------------------------
def should_DeliverAllPower_When_EmitterIsNarrowerThanChannel() -> None:
    assert compute_spectral_overlap_fraction(50_000.0, 203_125.0) == 1.0


def should_DeliverFractionOfPower_When_EmitterIsWiderThanChannel() -> None:
    """A 20 MHz emitter puts about 1% of its power into a 203 kHz channel."""
    overlap = compute_spectral_overlap_fraction(20_000_000.0, 203_125.0)
    assert abs(overlap - 203_125.0 / 20_000_000.0) < 1e-12
    assert overlap < 0.011


def should_DeliverNothing_When_EmitterBandwidthIsZero() -> None:
    assert compute_spectral_overlap_fraction(0.0, 203_125.0) == 0.0


# --- the narrowband versus wideband argument ------------------------------
def should_DeliverLessIntoNarrowChannel_When_EmitterIsWideband() -> None:
    """Same total power, wider spectrum, measurably less interference in-channel."""
    narrowband = _registry_with_emitter(203_125.0)
    wideband = _registry_with_emitter(20_000_000.0)
    narrowband_contribution_dbm = float(narrowband.receiver_interference_contributions_dbm[0, 0])
    wideband_contribution_dbm = float(wideband.receiver_interference_contributions_dbm[0, 0])
    assert narrowband_contribution_dbm > wideband_contribution_dbm

    # The gap is the spectral overlap ratio, which makes the argument quantitative
    # rather than merely directional.
    expected_gap_db = -10.0 * math.log10(203_125.0 / 20_000_000.0)
    assert abs((narrowband_contribution_dbm - wideband_contribution_dbm) - expected_gap_db) < 1e-6
    assert expected_gap_db > 19.0


def should_RaiseAggregateFloorAboveThermal_When_EmitterIsActive() -> None:
    registry = _registry_with_emitter(203_125.0)
    assert (
        registry.receiver_aggregate_noise_floors_dbm[0]
        > registry.receiver_thermal_noise_floors_dbm[0]
    )


def should_SumInLinearDomain_When_TwoEqualEmittersActive() -> None:
    """Two equal contributions add 3 dB. Adding decibels directly would double them."""
    registry = build_pair_registry(100.0)
    registry.channel_bandwidth_indices[:] = _NARROW_BANDWIDTH_INDEX
    for emitter_index in (0, 1):
        registry.interference_emitter_positions_meters[emitter_index, :] = (
            0.0,
            200.0,
            -50.0,
        )
        registry.interference_emitter_transmit_powers_dbm[emitter_index] = 20.0
        registry.interference_emitter_bandwidths_hz[emitter_index] = 203_125.0
        registry.is_interference_emitter_active_flags[emitter_index] = 1
    compute_noise_environment(
        registry, _CHANNEL_BANDWIDTHS, FREE_SPACE_PATH_LOSS_CONSTANT_DB, ANTENNA_PEAK_GAIN_DBI
    )
    two_emitter_floor_dbm = float(registry.receiver_aggregate_noise_floors_dbm[0])

    registry.is_interference_emitter_active_flags[1] = 0
    compute_noise_environment(
        registry, _CHANNEL_BANDWIDTHS, FREE_SPACE_PATH_LOSS_CONSTANT_DB, ANTENNA_PEAK_GAIN_DBI
    )
    one_emitter_floor_dbm = float(registry.receiver_aggregate_noise_floors_dbm[0])

    # Both emitters dominate thermal here, so the rise is the clean 3.01 dB.
    assert abs((two_emitter_floor_dbm - one_emitter_floor_dbm) - 10.0 * math.log10(2.0)) < 0.01


def should_AttributeContributionPerEmitter_When_SeveralActive() -> None:
    """Retained per emitter so the client can blame a specific bubble."""
    registry = build_pair_registry(100.0)
    registry.channel_bandwidth_indices[:] = _NARROW_BANDWIDTH_INDEX
    registry.interference_emitter_positions_meters[0, :] = (0.0, 100.0, -50.0)
    registry.interference_emitter_positions_meters[1, :] = (0.0, 1000.0, -50.0)
    for emitter_index in (0, 1):
        registry.interference_emitter_transmit_powers_dbm[emitter_index] = 20.0
        registry.interference_emitter_bandwidths_hz[emitter_index] = 203_125.0
        registry.is_interference_emitter_active_flags[emitter_index] = 1
    compute_noise_environment(
        registry, _CHANNEL_BANDWIDTHS, FREE_SPACE_PATH_LOSS_CONSTANT_DB, ANTENNA_PEAK_GAIN_DBI
    )
    near_contribution_dbm = float(registry.receiver_interference_contributions_dbm[0, 0])
    far_contribution_dbm = float(registry.receiver_interference_contributions_dbm[0, 1])
    assert near_contribution_dbm > far_contribution_dbm
    assert abs((near_contribution_dbm - far_contribution_dbm) - 20.0) < 1e-9


def should_RecordNegligiblePower_When_EmitterIsInactive() -> None:
    registry = _registry_with_emitter(203_125.0, is_emitter_active=False)
    assert registry.receiver_interference_contributions_dbm[0, 0] == NEGLIGIBLE_POWER_DBM


def should_IgnoreInactiveEmitters_When_AggregateComputed() -> None:
    active = _registry_with_emitter(203_125.0)
    inactive = _registry_with_emitter(203_125.0, is_emitter_active=False)
    assert (
        inactive.receiver_aggregate_noise_floors_dbm[0]
        < active.receiver_aggregate_noise_floors_dbm[0]
    )


def should_RemainFinite_When_EmitterIsCoLocatedWithReceiver() -> None:
    """The 1 m range floor exists so a co-located emitter cannot divide by zero."""
    registry = _registry_with_emitter(203_125.0, emitter_range_meters=0.0)
    assert math.isfinite(float(registry.receiver_aggregate_noise_floors_dbm[0]))
