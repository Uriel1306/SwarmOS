"""Noise floor and wideband interference aggregation.

This module carries the quantitative narrow-versus-wideband argument, which is the
first citable result of the project. The argument is this: an emitter's effect on a
receiver depends not on its total radiated power but on **how much of its spectral
density falls inside the receiver's filter**. A 20 MHz emitter and a 200 kHz emitter
at the same total power are therefore not equivalent threats to a 203.125 kHz LoRa
channel, and spreading the same power over a wider band measurably reduces what
lands in the channel.

Summation is in the linear domain and converted back once, because decibels do not
add. Doing it the other way is the single most common error in a link-budget model
and it silently understates aggregate interference.
"""

from __future__ import annotations

import math

import numpy as np

from swarmos.domain.datasheets import (
    BOLTZMANN_NOISE_DENSITY_DBM_PER_HZ,
    FRONT_END_RECEIVER_NOISE_FIGURE_DB,
)
from swarmos.engine.compiled import kernel

#: A noise contribution this far below the thermal floor changes nothing a
#: float64 can represent in the aggregate, so it is floored to keep the
#: conversion finite.
NEGLIGIBLE_POWER_DBM: float = -200.0


@kernel()
def compute_thermal_noise_floors_dbm(
    channel_bandwidth_indices: np.ndarray,
    channel_bandwidths_hz: np.ndarray,
    receiver_thermal_noise_floors_dbm: np.ndarray,
    is_alive_flags: np.ndarray,
    drone_count_counts: int,
    noise_figure_db: float,
) -> None:
    """`-174 + 10*log10(B) + NF` per receiver, from its current bandwidth.

    -118.42 dBm at 203.125 kHz and -109.39 dBm at 1625 kHz.
    """
    for drone_index in range(drone_count_counts):
        if is_alive_flags[drone_index] == 0:
            continue
        bandwidth_hz = channel_bandwidths_hz[channel_bandwidth_indices[drone_index]]
        receiver_thermal_noise_floors_dbm[drone_index] = (
            BOLTZMANN_NOISE_DENSITY_DBM_PER_HZ + 10.0 * math.log10(bandwidth_hz) + noise_figure_db
        )


@kernel()
def compute_spectral_overlap_fraction(
    emitter_bandwidth_hz: float, receiver_bandwidth_hz: float
) -> float:
    """The fraction of an emitter's power that lands inside the receiver's filter.

    Assumes a flat emitter spectrum centred on the channel, which is the honest
    model for a broadband jammer or an out-of-protocol transmitter and is stated as
    a fidelity limit. A narrowband emitter inside the channel contributes all of
    its power; a wideband one contributes only the overlapping slice.
    """
    if emitter_bandwidth_hz <= 0.0:
        return 0.0
    if emitter_bandwidth_hz <= receiver_bandwidth_hz:
        return 1.0
    return receiver_bandwidth_hz / emitter_bandwidth_hz


@kernel()
def compute_receiver_interference_contributions_dbm(
    drone_positions_meters: np.ndarray,
    channel_bandwidth_indices: np.ndarray,
    channel_bandwidths_hz: np.ndarray,
    interference_emitter_positions_meters: np.ndarray,
    interference_emitter_transmit_powers_dbm: np.ndarray,
    interference_emitter_bandwidths_hz: np.ndarray,
    is_interference_emitter_active_flags: np.ndarray,
    receiver_interference_contributions_dbm: np.ndarray,
    is_alive_flags: np.ndarray,
    drone_count_counts: int,
    emitter_count_counts: int,
    free_space_path_loss_constant_db: float,
    antenna_gain_db: float,
) -> None:
    """Power each emitter delivers into each receiver's channel.

    Retained per receiver per emitter rather than summed immediately, so the client
    can attribute a degradation to a specific interference bubble instead of
    showing an unexplained noise rise.
    """
    for drone_index in range(drone_count_counts):
        if is_alive_flags[drone_index] == 0:
            continue
        receiver_bandwidth_hz = channel_bandwidths_hz[channel_bandwidth_indices[drone_index]]
        for emitter_index in range(emitter_count_counts):
            if is_interference_emitter_active_flags[emitter_index] == 0:
                receiver_interference_contributions_dbm[drone_index, emitter_index] = (
                    NEGLIGIBLE_POWER_DBM
                )
                continue
            delta_x = (
                interference_emitter_positions_meters[emitter_index, 0]
                - drone_positions_meters[drone_index, 0]
            )
            delta_y = (
                interference_emitter_positions_meters[emitter_index, 1]
                - drone_positions_meters[drone_index, 1]
            )
            delta_z = (
                interference_emitter_positions_meters[emitter_index, 2]
                - drone_positions_meters[drone_index, 2]
            )
            range_meters = math.sqrt(delta_x * delta_x + delta_y * delta_y + delta_z * delta_z)
            if range_meters <= 1.0:
                range_meters = 1.0
            path_loss_db = 20.0 * math.log10(range_meters) + free_space_path_loss_constant_db
            overlap_fraction = compute_spectral_overlap_fraction(
                interference_emitter_bandwidths_hz[emitter_index], receiver_bandwidth_hz
            )
            if overlap_fraction <= 0.0:
                receiver_interference_contributions_dbm[drone_index, emitter_index] = (
                    NEGLIGIBLE_POWER_DBM
                )
                continue
            contribution_dbm = (
                interference_emitter_transmit_powers_dbm[emitter_index]
                + antenna_gain_db
                - path_loss_db
                + 10.0 * math.log10(overlap_fraction)
            )
            if contribution_dbm < NEGLIGIBLE_POWER_DBM:
                contribution_dbm = NEGLIGIBLE_POWER_DBM
            receiver_interference_contributions_dbm[drone_index, emitter_index] = contribution_dbm


@kernel()
def compute_aggregate_noise_floors_dbm(
    receiver_thermal_noise_floors_dbm: np.ndarray,
    receiver_interference_contributions_dbm: np.ndarray,
    receiver_aggregate_noise_floors_dbm: np.ndarray,
    is_alive_flags: np.ndarray,
    drone_count_counts: int,
    emitter_count_counts: int,
) -> None:
    """Thermal plus every active emitter, summed in milliwatts, converted back once.

    On a clean channel this equals the thermal floor exactly, which is what lets
    the datasheet sensitivity be reproduced rather than approached.
    """
    for drone_index in range(drone_count_counts):
        if is_alive_flags[drone_index] == 0:
            continue
        total_power_milliwatts = 10.0 ** (
            receiver_thermal_noise_floors_dbm[drone_index] / 10.0
        )
        for emitter_index in range(emitter_count_counts):
            contribution_dbm = receiver_interference_contributions_dbm[drone_index, emitter_index]
            if contribution_dbm <= NEGLIGIBLE_POWER_DBM:
                continue
            total_power_milliwatts += 10.0 ** (contribution_dbm / 10.0)
        receiver_aggregate_noise_floors_dbm[drone_index] = 10.0 * math.log10(
            total_power_milliwatts
        )


def compute_noise_environment(
    registry,
    channel_bandwidths_hz: np.ndarray,
    free_space_path_loss_constant_db: float,
    antenna_gain_db: float,
    noise_figure_db: float = FRONT_END_RECEIVER_NOISE_FIGURE_DB,
) -> None:
    """Thermal floor, per-emitter contributions, then the aggregate. Orchestration only."""
    drone_count_counts = int(registry.active_drone_count_counts[0])
    emitter_count_counts = registry.interference_emitter_capacity_counts
    compute_thermal_noise_floors_dbm(
        registry.channel_bandwidth_indices,
        channel_bandwidths_hz,
        registry.receiver_thermal_noise_floors_dbm,
        registry.is_alive_flags,
        drone_count_counts,
        noise_figure_db,
    )
    compute_receiver_interference_contributions_dbm(
        registry.drone_positions_meters,
        registry.channel_bandwidth_indices,
        channel_bandwidths_hz,
        registry.interference_emitter_positions_meters,
        registry.interference_emitter_transmit_powers_dbm,
        registry.interference_emitter_bandwidths_hz,
        registry.is_interference_emitter_active_flags,
        registry.receiver_interference_contributions_dbm,
        registry.is_alive_flags,
        drone_count_counts,
        emitter_count_counts,
        free_space_path_loss_constant_db,
        antenna_gain_db,
    )
    compute_aggregate_noise_floors_dbm(
        registry.receiver_thermal_noise_floors_dbm,
        registry.receiver_interference_contributions_dbm,
        registry.receiver_aggregate_noise_floors_dbm,
        registry.is_alive_flags,
        drone_count_counts,
        emitter_count_counts,
    )
