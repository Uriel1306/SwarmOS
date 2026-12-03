"""Assembly-time validation. The only place in the rf stack that raises.

Every check here runs **before a single buffer is allocated**, so a scenario that
cannot physically work is rejected rather than run. Kernels never raise; they
record a semantic code and recover. This module is the other half of that
contract.

The airtime check is the Finding 1 guard: it turns "SF12 does not fit a 12.5 ms
slot" from a silent truncation during a run into a configuration error caught
before it, naming the spreading factor, bandwidth, payload, computed airtime and
budget.
"""

from __future__ import annotations

from swarmos.domain.constants import (
    GUARD_TIME_NS,
    TDMA_SLOT_PERIOD_NS,
)
from swarmos.domain.datasheets import (
    CHANNEL_BANDWIDTHS_HZ,
    STATE_PACKET_SIZE_BYTES,
    compute_time_on_air_ns,
)
from swarmos.domain.errors import SemanticErrorCode, SimulationError
from swarmos.domain.link_ladder import LINK_LADDER_RUNGS
from swarmos.engine.kernels.local_clock_model import (
    CLOCK_SYNCHRONIZATION_TIMEOUT_NS,
    compute_projected_offset_error_ns,
)


def validate_slot_airtime_budget(
    spreading_factor: int,
    channel_bandwidth_hz: float,
    slot_period_ns: int,
    payload_size_bytes: int = STATE_PACKET_SIZE_BYTES,
    guard_time_ns: int = GUARD_TIME_NS,
) -> int:
    """Raise unless the datasheet airtime fits the slot minus its guard.

    Returns the computed airtime so a caller can store it rather than recompute it.
    """
    time_on_air_ns = compute_time_on_air_ns(
        spreading_factor, channel_bandwidth_hz, payload_size_bytes
    )
    airtime_budget_ns = slot_period_ns - guard_time_ns
    if time_on_air_ns > airtime_budget_ns:
        raise SimulationError(
            SemanticErrorCode.ERR_PACKET_EXCEEDS_SLOT_AIRTIME,
            "datasheet time on air exceeds the slot airtime budget, so this "
            "configuration needs a different frame layout rather than a different "
            "spreading factor",
            {
                "spreading_factor": spreading_factor,
                "channel_bandwidth_hz": channel_bandwidth_hz,
                "payload_size_bytes": payload_size_bytes,
                "time_on_air_ns": time_on_air_ns,
                "slot_period_ns": slot_period_ns,
                "guard_time_ns": guard_time_ns,
                "airtime_budget_ns": airtime_budget_ns,
            },
        )
    return time_on_air_ns


def validate_state_packet_size(
    payload_size_bytes: int, maximum_payload_size_bytes: int = STATE_PACKET_SIZE_BYTES
) -> None:
    """Raise if the serialised state packet is over budget.

    One extra byte invalidates every airtime figure in the architecture document,
    which is why this is an abort and not a warning.
    """
    if payload_size_bytes > maximum_payload_size_bytes:
        raise SimulationError(
            SemanticErrorCode.ERR_STATE_PACKET_EXCEEDS_SIXTEEN_BYTES,
            "serialised state packet exceeds its byte budget, which invalidates "
            "every computed time on air",
            {
                "payload_size_bytes": payload_size_bytes,
                "maximum_payload_size_bytes": maximum_payload_size_bytes,
            },
        )


def validate_guard_time_against_clock_bound(
    oscillator_skew_bound_ppm: float,
    guard_time_ns: int = GUARD_TIME_NS,
    synchronization_timeout_ns: int = CLOCK_SYNCHRONIZATION_TIMEOUT_NS,
) -> None:
    """Raise if the guard band cannot absorb worst-case drift over the sync timeout.

    Without this check a scenario can produce collisions that are an artefact of an
    impossible guard band rather than a finding about the schedule, and those are
    indistinguishable in the output.
    """
    worst_case_offset_error_ns = compute_projected_offset_error_ns(
        synchronization_timeout_ns, oscillator_skew_bound_ppm
    )
    if worst_case_offset_error_ns >= guard_time_ns:
        raise SimulationError(
            SemanticErrorCode.ERR_GUARD_TIME_BELOW_CLOCK_BOUND,
            "guard time cannot absorb worst-case clock drift over the "
            "synchronization timeout, so collisions would be an artefact of the "
            "guard band rather than a finding",
            {
                "oscillator_skew_bound_ppm": oscillator_skew_bound_ppm,
                "guard_time_ns": guard_time_ns,
                "synchronization_timeout_ns": synchronization_timeout_ns,
                "worst_case_offset_error_ns": worst_case_offset_error_ns,
            },
        )


def validate_channel_bandwidth(channel_bandwidth_hz: float) -> None:
    """Raise if a bandwidth is not one the SX1280 offers."""
    if channel_bandwidth_hz not in CHANNEL_BANDWIDTHS_HZ:
        raise SimulationError(
            SemanticErrorCode.ERR_PARAMETER_OUT_OF_DATASHEET_RANGE,
            "channel bandwidth is not one of the SX1280's four LoRa bandwidths",
            {
                "channel_bandwidth_hz": channel_bandwidth_hz,
                "admissible_channel_bandwidths_hz": CHANNEL_BANDWIDTHS_HZ,
            },
        )


def validate_link_ladder(payload_size_bytes: int = STATE_PACKET_SIZE_BYTES) -> None:
    """Every rung must fit the slot period its own frame layout declares.

    This is what makes the ladder self-consistent: rung 2's 811.638 ms airtime is
    legal only because its layout grants a 1000 ms slot, and this check is what
    holds that pairing together if either value is ever edited.
    """
    validate_state_packet_size(payload_size_bytes)
    for rung in LINK_LADDER_RUNGS:
        validate_channel_bandwidth(rung.channel_bandwidth_hz)
        validate_slot_airtime_budget(
            rung.spreading_factor,
            rung.channel_bandwidth_hz,
            rung.slot_period_ns,
            payload_size_bytes,
        )


def validate_rf_assembly(
    oscillator_skew_bound_ppm: float,
    payload_size_bytes: int = STATE_PACKET_SIZE_BYTES,
    nominal_slot_period_ns: int = TDMA_SLOT_PERIOD_NS,
) -> None:
    """Every rf assembly check, in one call. Orchestration only."""
    validate_state_packet_size(payload_size_bytes)
    validate_guard_time_against_clock_bound(oscillator_skew_bound_ppm)
    validate_link_ladder(payload_size_bytes)
