"""Packet error probability under the two gates of section 0, and the delivery draw.

The engine applies **both** gates and takes the more conservative:

1. absolute received power against ``receiver_sensitivity_floors_dbm``, and
2. snr margin against ``receiver_aggregate_noise_floors_dbm``.

On a clean channel the first binds and the engine reproduces the datasheet exactly.
Under interference the second binds and the engine models the degradation. Applying
only one of them would either miss interference entirely or fail to reproduce the
datasheet, and the choice between them is not a detail: it is the reason a figure
from this engine can be compared with a figure from a datasheet.

``required_signal_to_noise_ratios_db`` is derived as sensitivity minus thermal
floor, so it folds in implementation loss and is not a pure demodulation threshold.
That is stated rather than hidden, because the two gates are then not independent
and a reader is entitled to know it.
"""

from __future__ import annotations

import math

import numpy as np

from swarmos.domain.link_ladder import PacketDropCause
from swarmos.domain.parameter_tables import TABLE_SPREADING_FACTOR_BASE
from swarmos.engine.compiled import kernel
from swarmos.engine.random.counter_based_random_streams import (
    RandomStreamIdentifier,
    sample_uniform_fractions,
)

#: MODELLED: logistic slope of the packet error curve in the binding margin, per dB.
#: A LoRa waterfall is roughly 5 dB wide from 10% to 90% packet error, which this
#: slope reproduces. It is a calibration parameter, not a datasheet figure.
PACKET_ERROR_LOGISTIC_SLOPE_PER_DB: float = 0.9

#: Margin beyond which the logistic is saturated and the draw is skipped. Saves the
#: rng call for the overwhelming majority of pairs in a close formation.
PACKET_ERROR_SATURATION_MARGIN_DB: float = 12.0


@kernel()
def evaluate_packet_error_probability(
    sensitivity_margin_db: float,
    signal_to_noise_margin_db: float,
    logistic_slope_per_db: float,
) -> float:
    """Calibrated logistic in the **binding** (smaller) of the two margins.

    Returns a probability in [0, 1]. A large positive margin gives ~0 and a large
    negative one gives ~1, with the transition centred where the binding margin is
    zero, which is where the datasheet figure sits.
    """
    binding_margin_db = min(sensitivity_margin_db, signal_to_noise_margin_db)
    if binding_margin_db > PACKET_ERROR_SATURATION_MARGIN_DB:
        return 0.0
    if binding_margin_db < -PACKET_ERROR_SATURATION_MARGIN_DB:
        return 1.0
    return 1.0 / (1.0 + math.exp(logistic_slope_per_db * binding_margin_db))


@kernel()
def compute_link_margins(
    pair_received_powers_dbm: np.ndarray,
    receiver_aggregate_noise_floors_dbm: np.ndarray,
    spreading_factor_indices: np.ndarray,
    channel_bandwidth_indices: np.ndarray,
    receiver_sensitivity_floors_dbm: np.ndarray,
    required_signal_to_noise_ratios_db: np.ndarray,
    pair_signal_to_noise_ratios_db: np.ndarray,
    pair_signal_to_noise_margins_db: np.ndarray,
    pair_sensitivity_margins_db: np.ndarray,
    pair_packet_error_probabilities_fractions: np.ndarray,
    link_quality_matrix_db: np.ndarray,
    is_link_eligible_flags: np.ndarray,
    drone_count_counts: int,
    logistic_slope_per_db: float,
    spreading_factor_table_base: int,
) -> None:
    """Both margins, the error probability, and the decimated client copy.

    The margins are retained and not just the outcome, so the client can plot how
    close a link is to failing rather than only whether it failed. A connectivity
    graph that flickers between two states hides the thing under study.
    """
    for transmitter_index in range(drone_count_counts):
        for receiver_index in range(drone_count_counts):
            if is_link_eligible_flags[transmitter_index, receiver_index] == 0:
                pair_signal_to_noise_ratios_db[transmitter_index, receiver_index] = 0.0
                pair_signal_to_noise_margins_db[transmitter_index, receiver_index] = 0.0
                pair_sensitivity_margins_db[transmitter_index, receiver_index] = 0.0
                pair_packet_error_probabilities_fractions[
                    transmitter_index, receiver_index
                ] = 1.0
                link_quality_matrix_db[transmitter_index, receiver_index] = np.float32(0.0)
                continue

            # The receiver's own configuration governs: it is the one demodulating.
            spreading_factor_row = (
                spreading_factor_indices[receiver_index] - spreading_factor_table_base
            )
            bandwidth_column = channel_bandwidth_indices[receiver_index]
            received_power_dbm = pair_received_powers_dbm[transmitter_index, receiver_index]

            signal_to_noise_ratio_db = (
                received_power_dbm - receiver_aggregate_noise_floors_dbm[receiver_index]
            )
            signal_to_noise_margin_db = (
                signal_to_noise_ratio_db
                - required_signal_to_noise_ratios_db[spreading_factor_row, bandwidth_column]
            )
            sensitivity_margin_db = (
                received_power_dbm
                - receiver_sensitivity_floors_dbm[spreading_factor_row, bandwidth_column]
            )

            pair_signal_to_noise_ratios_db[transmitter_index, receiver_index] = (
                signal_to_noise_ratio_db
            )
            pair_signal_to_noise_margins_db[transmitter_index, receiver_index] = (
                signal_to_noise_margin_db
            )
            pair_sensitivity_margins_db[transmitter_index, receiver_index] = (
                sensitivity_margin_db
            )
            pair_packet_error_probabilities_fractions[transmitter_index, receiver_index] = (
                evaluate_packet_error_probability(
                    sensitivity_margin_db, signal_to_noise_margin_db, logistic_slope_per_db
                )
            )
            # float32 is deliberate: this is the decimated copy the client reads,
            # and a dB figure does not need more than that on screen.
            link_quality_matrix_db[transmitter_index, receiver_index] = np.float32(
                min(sensitivity_margin_db, signal_to_noise_margin_db)
            )


def resolve_packet_delivery(
    registry,
    transmitter_index: int,
    global_seed: int,
    frame_index: int,
    reception_timestamp_ns: int,
) -> tuple[int, int]:
    """Draw the outcome of one broadcast at every receiver.

    Returns ``(delivered_counts, dropped_counts)``. Counters are incremented against
    the **transmitter**, so that ``transmitted == delivered + dropped + collided``
    closes per node, which is the packet-conservation invariant.

    Not a jitted kernel, for the same reason as the fading draw: the rng is exact
    Python integer arithmetic. The draw index is the receiver index, so an outcome
    belongs to a pair and not to a loop position.
    """
    drone_count_counts = int(registry.active_drone_count_counts[0])
    delivered_counts = 0
    dropped_counts = 0

    for receiver_index in range(drone_count_counts):
        if receiver_index == transmitter_index:
            continue
        if registry.is_alive_flags[receiver_index] == 0:
            continue
        if registry.is_link_eligible_flags[transmitter_index, receiver_index] == 0:
            registry.pair_packet_drop_cause_codes[transmitter_index, receiver_index] = int(
                PacketDropCause.LINK_NOT_ELIGIBLE
            )
            dropped_counts += 1
            continue

        sensitivity_margin_db = float(
            registry.pair_sensitivity_margins_db[transmitter_index, receiver_index]
        )
        signal_to_noise_margin_db = float(
            registry.pair_signal_to_noise_margins_db[transmitter_index, receiver_index]
        )
        error_probability = float(
            registry.pair_packet_error_probabilities_fractions[transmitter_index, receiver_index]
        )

        uniform_draw = sample_uniform_fractions(
            global_seed,
            int(RandomStreamIdentifier.RF_PACKET_OUTCOME),
            frame_index,
            transmitter_index,
            receiver_index,
        )
        if uniform_draw < error_probability:
            # Name the gate that bound, so a drop is attributable rather than just
            # counted. This is what makes the interference study readable.
            if sensitivity_margin_db <= signal_to_noise_margin_db:
                cause = PacketDropCause.BELOW_SENSITIVITY_FLOOR
            else:
                cause = PacketDropCause.BELOW_REQUIRED_SIGNAL_TO_NOISE_RATIO
            if min(sensitivity_margin_db, signal_to_noise_margin_db) > 0.0:
                cause = PacketDropCause.LOST_TO_PACKET_ERROR_DRAW
            registry.pair_packet_drop_cause_codes[transmitter_index, receiver_index] = int(cause)
            dropped_counts += 1
            continue

        registry.pair_packet_drop_cause_codes[transmitter_index, receiver_index] = int(
            PacketDropCause.NOT_DROPPED
        )
        # Measured from a timestamp, never from a decrementing counter, so the
        # 2.0 s fallback replays exactly.
        registry.last_valid_packet_timestamps_ns[receiver_index] = reception_timestamp_ns
        delivered_counts += 1

    registry.delivered_packet_counts[transmitter_index] += delivered_counts
    registry.dropped_packet_counts[transmitter_index] += dropped_counts
    return delivered_counts, dropped_counts


def count_reception_opportunities(registry, transmitter_index: int) -> int:
    """How many live neighbours a broadcast could have reached.

    One broadcast creates one reception opportunity per live neighbour, and the
    conservation invariant is stated over opportunities rather than over packets:
    ``delivered + dropped`` must equal the opportunities created. Counting
    transmissions on one side and receptions on the other is the mistake this
    function exists to prevent.
    """
    drone_count_counts = int(registry.active_drone_count_counts[0])
    opportunity_counts = 0
    for receiver_index in range(drone_count_counts):
        if receiver_index == transmitter_index:
            continue
        if registry.is_alive_flags[receiver_index] == 0:
            continue
        opportunity_counts += 1
    return opportunity_counts


def record_collision_losses(registry, transmitter_index: int) -> int:
    """Account every opportunity of a transmission lost to collision.

    A collided transmission reaches nobody, but its opportunities still existed and
    must be classified, or the invariant silently loses them. They are recorded as
    dropped with ``LOST_TO_COLLISION``, which keeps "lost to a contended slot" and
    "lost to margin" as the distinct findings they are.
    """
    drone_count_counts = int(registry.active_drone_count_counts[0])
    dropped_counts = 0
    for receiver_index in range(drone_count_counts):
        if receiver_index == transmitter_index or registry.is_alive_flags[receiver_index] == 0:
            continue
        registry.pair_packet_drop_cause_codes[transmitter_index, receiver_index] = int(
            PacketDropCause.LOST_TO_COLLISION
        )
        dropped_counts += 1
    registry.dropped_packet_counts[transmitter_index] += dropped_counts
    return dropped_counts


def compute_packet_outcomes(registry, parameter_tables) -> None:
    """Fill both margins and the error probability for every pair."""
    compute_link_margins(
        registry.pair_received_powers_dbm,
        registry.receiver_aggregate_noise_floors_dbm,
        registry.spreading_factor_indices,
        registry.channel_bandwidth_indices,
        parameter_tables.receiver_sensitivity_floors_dbm,
        parameter_tables.required_signal_to_noise_ratios_db,
        registry.pair_signal_to_noise_ratios_db,
        registry.pair_signal_to_noise_margins_db,
        registry.pair_sensitivity_margins_db,
        registry.pair_packet_error_probabilities_fractions,
        registry.link_quality_matrix_db,
        registry.is_link_eligible_flags,
        int(registry.active_drone_count_counts[0]),
        PACKET_ERROR_LOGISTIC_SLOPE_PER_DB,
        TABLE_SPREADING_FACTOR_BASE,
    )
