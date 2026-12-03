"""SX1280 / nRF21540 link budget: geometry, path loss, antenna pattern, fading.

The MVES is **interference-limited, not range-limited**: at +20 dBm with 2 dBi
antennas each end, a kilometre still leaves 55.8 dB of margin over the SF12 floor.
The fidelity budget is therefore spent on the antenna pattern and on temporal
fading correlation rather than on propagation, because those are what actually
remove a link in a flying swarm.

Everything is written `[transmitter_index, receiver_index]`.

Values marked MODELLED are not datasheet figures. They are parameters of the
statistical channel model, and the validation report carries them as inputs.
"""

from __future__ import annotations

import math

import numpy as np

from swarmos.domain.datasheets import (
    CARRIER_FREQUENCY_HZ,
    FRONT_END_TRANSMIT_POWER_DBM,
    SPEED_OF_LIGHT_MPS,
)
from swarmos.engine.compiled import kernel
from swarmos.engine.random.counter_based_random_streams import (
    RandomStreamIdentifier,
    sample_standard_normal,
)

#: DERIVED: the constant term of `20*log10(d) + K` at 2.44 GHz, so the hot loop
#: does one log10 per pair instead of three.
FREE_SPACE_PATH_LOSS_CONSTANT_DB: float = 20.0 * math.log10(
    4.0 * math.pi * CARRIER_FREQUENCY_HZ / SPEED_OF_LIGHT_MPS
)

#: MODELLED: peak gain of the whip antenna assumed at both ends, dBi.
ANTENNA_PEAK_GAIN_DBI: float = 2.0

#: MODELLED: the pattern floor. A short vertical dipole's `sin^2` pattern goes to
#: minus infinity on its axis, so the null is floored at a finite depth rather than
#: allowed to produce a non-finite received power. 40 dB is deep enough that the
#: link fails on its own, which is the behaviour being modelled: a node directly
#: above another sits in the null and loses the link for reasons no power budget
#: fixes.
ANTENNA_NULL_DEPTH_FLOOR_DB: float = -40.0

#: MODELLED: Rician K factor, dB, for a near-line-of-sight air-to-air link, and the
#: factor by which it falls when the pair geometry approaches the antenna null.
RICIAN_K_FACTOR_DB: float = 10.0

#: MODELLED: first-order temporal correlation of the fading process across one
#: frame. 0.0 would redraw fading every frame, which both understates burst errors
#: and makes the channel memoryless; a real channel is neither.
FADING_CORRELATION_COEFFICIENT_FRACTIONS: float = 0.85

#: MODELLED: beyond this separation a pair is treated as ineligible, which lets the
#: loop skip most pairs in a dispersed swarm. Set well past the 1 km link budget so
#: it is an optimisation and not a physical cut-off.
LINK_ELIGIBILITY_RANGE_LIMIT_METERS: float = 5000.0


@kernel()
def compute_pair_geometry(
    drone_positions_meters: np.ndarray,
    pair_slant_ranges_meters: np.ndarray,
    pair_propagation_delays_ns: np.ndarray,
    pair_free_space_path_losses_db: np.ndarray,
    pair_antenna_gains_db: np.ndarray,
    is_link_eligible_flags: np.ndarray,
    is_alive_flags: np.ndarray,
    drone_count_counts: int,
    antenna_peak_gain_dbi: float,
    antenna_null_depth_floor_db: float,
    range_limit_meters: float,
) -> None:
    """Slant range, propagation delay, path loss and antenna gain for every pair.

    Propagation delay is integer nanoseconds because 300 m is 1000 ns, a figure
    that would be lost in the rounding of a float32 and that two-way ranging
    depends on exactly.

    The diagonal is left at zero: a node does not receive its own transmission.
    """
    for transmitter_index in range(drone_count_counts):
        if is_alive_flags[transmitter_index] == 0:
            continue
        transmitter_x = drone_positions_meters[transmitter_index, 0]
        transmitter_y = drone_positions_meters[transmitter_index, 1]
        transmitter_z = drone_positions_meters[transmitter_index, 2]
        for receiver_index in range(drone_count_counts):
            if receiver_index == transmitter_index or is_alive_flags[receiver_index] == 0:
                is_link_eligible_flags[transmitter_index, receiver_index] = 0
                continue
            delta_x = drone_positions_meters[receiver_index, 0] - transmitter_x
            delta_y = drone_positions_meters[receiver_index, 1] - transmitter_y
            delta_z = drone_positions_meters[receiver_index, 2] - transmitter_z
            slant_range_meters = math.sqrt(
                delta_x * delta_x + delta_y * delta_y + delta_z * delta_z
            )
            pair_slant_ranges_meters[transmitter_index, receiver_index] = slant_range_meters

            if slant_range_meters <= 0.0 or slant_range_meters > range_limit_meters:
                is_link_eligible_flags[transmitter_index, receiver_index] = 0
                pair_propagation_delays_ns[transmitter_index, receiver_index] = 0
                pair_free_space_path_losses_db[transmitter_index, receiver_index] = 0.0
                pair_antenna_gains_db[transmitter_index, receiver_index] = 0.0
                continue

            is_link_eligible_flags[transmitter_index, receiver_index] = 1
            pair_propagation_delays_ns[transmitter_index, receiver_index] = int(
                round(slant_range_meters / SPEED_OF_LIGHT_MPS * 1.0e9)
            )
            pair_free_space_path_losses_db[transmitter_index, receiver_index] = (
                20.0 * math.log10(slant_range_meters) + FREE_SPACE_PATH_LOSS_CONSTANT_DB
            )

            # Short vertical dipole, sin^2(theta) in elevation, where theta is the
            # angle from the vertical axis. Both ends share the geometry, so the
            # pattern is applied twice.
            horizontal_range_meters = math.sqrt(delta_x * delta_x + delta_y * delta_y)
            sine_of_polar_angle = horizontal_range_meters / slant_range_meters
            if sine_of_polar_angle <= 0.0:
                pattern_db = antenna_null_depth_floor_db
            else:
                pattern_db = 20.0 * math.log10(sine_of_polar_angle)
                if pattern_db < antenna_null_depth_floor_db:
                    pattern_db = antenna_null_depth_floor_db
            pair_antenna_gains_db[transmitter_index, receiver_index] = 2.0 * (
                antenna_peak_gain_dbi + pattern_db
            )


def advance_correlated_fading_db(
    pair_fading_filter_states_db: np.ndarray,
    pair_fading_attenuations_db: np.ndarray,
    pair_antenna_gains_db: np.ndarray,
    is_link_eligible_flags: np.ndarray,
    drone_count_counts: int,
    global_seed: int,
    frame_index: int,
    correlation_coefficient_fractions: float = FADING_CORRELATION_COEFFICIENT_FRACTIONS,
    rician_k_factor_db: float = RICIAN_K_FACTOR_DB,
) -> None:
    """Advance the first-order correlated Rician fading state for every pair.

    Not a jitted kernel: the counter-based rng is exact Python integer arithmetic,
    and moving it under numba would change int64 wraparound behaviour and with it
    every draw. Interpreted and bit-exact beats compiled and nearly reproducible.

    The filter state is carried in the registry rather than redrawn, because a
    memoryless channel cannot produce the burst errors that make a tdma schedule
    interesting. The K factor falls as the pair approaches the antenna null, which
    is the geometry-dependence section 4.5 asks for: a pair in the null has no
    dominant specular component left.

    The draw index is the flattened pair index, so a draw belongs to a pair rather
    than to a position in a loop. Reversing the iteration order cannot change a
    result.
    """
    fading_standard_deviation_db = _compute_fading_standard_deviation_db(rician_k_factor_db)
    retention = correlation_coefficient_fractions
    innovation_scale = math.sqrt(max(1.0 - retention * retention, 0.0))

    for transmitter_index in range(drone_count_counts):
        for receiver_index in range(drone_count_counts):
            if is_link_eligible_flags[transmitter_index, receiver_index] == 0:
                pair_fading_attenuations_db[transmitter_index, receiver_index] = 0.0
                continue
            draw_index = transmitter_index * drone_count_counts + receiver_index
            innovation = sample_standard_normal(
                global_seed,
                int(RandomStreamIdentifier.RF_FADING),
                frame_index,
                transmitter_index,
                draw_index,
            )
            # A pair deep in the antenna null loses its specular component, so its
            # fading spread widens. Gain is already doubled for the two ends, hence
            # the halving before comparison with the peak.
            null_depth_db = (
                pair_antenna_gains_db[transmitter_index, receiver_index] / 2.0
                - ANTENNA_PEAK_GAIN_DBI
            )
            spread_db = fading_standard_deviation_db * (1.0 + min(-null_depth_db, 20.0) / 20.0)
            previous_state_db = pair_fading_filter_states_db[transmitter_index, receiver_index]
            next_state_db = (
                retention * previous_state_db + innovation_scale * spread_db * innovation
            )
            pair_fading_filter_states_db[transmitter_index, receiver_index] = next_state_db
            pair_fading_attenuations_db[transmitter_index, receiver_index] = next_state_db


def _compute_fading_standard_deviation_db(rician_k_factor_db: float) -> float:
    """MODELLED: log-domain spread implied by a Rician K factor.

    A high K factor is a near-deterministic channel and a low one approaches
    Rayleigh. The mapping is the standard approximation `sigma_db ~ 5.57 / sqrt(K)`
    for the amplitude spread of a Rician envelope expressed in decibels.
    """
    rician_k_factor_linear = 10.0 ** (rician_k_factor_db / 10.0)
    return 5.57 / math.sqrt(max(rician_k_factor_linear, 1.0e-9))


@kernel()
def compute_received_powers_dbm(
    pair_free_space_path_losses_db: np.ndarray,
    pair_antenna_gains_db: np.ndarray,
    pair_fading_attenuations_db: np.ndarray,
    pair_received_powers_dbm: np.ndarray,
    is_link_eligible_flags: np.ndarray,
    drone_count_counts: int,
    transmit_power_dbm: float,
) -> None:
    """`p_rx = p_tx + gains - path loss + fading`.

    At 100 m with 2 dBi each end this gives -56.2 dBm before fading, which is the
    Phase 2 exit criterion.
    """
    for transmitter_index in range(drone_count_counts):
        for receiver_index in range(drone_count_counts):
            if is_link_eligible_flags[transmitter_index, receiver_index] == 0:
                pair_received_powers_dbm[transmitter_index, receiver_index] = -math.inf
                continue
            pair_received_powers_dbm[transmitter_index, receiver_index] = (
                transmit_power_dbm
                + pair_antenna_gains_db[transmitter_index, receiver_index]
                - pair_free_space_path_losses_db[transmitter_index, receiver_index]
                + pair_fading_attenuations_db[transmitter_index, receiver_index]
            )


def compute_link_budget(
    registry,
    global_seed: int,
    frame_index: int,
    transmit_power_dbm: float = FRONT_END_TRANSMIT_POWER_DBM,
    is_fading_enabled: bool = True,
) -> None:
    """Geometry, fading and received power for the whole swarm, in that order.

    Orchestration only, and deliberately short: the order matters because fading
    depends on the antenna geometry and received power depends on both.
    """
    drone_count_counts = int(registry.active_drone_count_counts[0])
    compute_pair_geometry(
        registry.drone_positions_meters,
        registry.pair_slant_ranges_meters,
        registry.pair_propagation_delays_ns,
        registry.pair_free_space_path_losses_db,
        registry.pair_antenna_gains_db,
        registry.is_link_eligible_flags,
        registry.is_alive_flags,
        drone_count_counts,
        ANTENNA_PEAK_GAIN_DBI,
        ANTENNA_NULL_DEPTH_FLOOR_DB,
        LINK_ELIGIBILITY_RANGE_LIMIT_METERS,
    )
    if is_fading_enabled:
        advance_correlated_fading_db(
            registry.pair_fading_filter_states_db,
            registry.pair_fading_attenuations_db,
            registry.pair_antenna_gains_db,
            registry.is_link_eligible_flags,
            drone_count_counts,
            global_seed,
            frame_index,
        )
    compute_received_powers_dbm(
        registry.pair_free_space_path_losses_db,
        registry.pair_antenna_gains_db,
        registry.pair_fading_attenuations_db,
        registry.pair_received_powers_dbm,
        registry.is_link_eligible_flags,
        drone_count_counts,
        transmit_power_dbm,
    )
