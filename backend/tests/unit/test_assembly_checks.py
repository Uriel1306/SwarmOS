"""Assembly-time ABORT guards.

These are the only places in the rf stack that raise. Each test asserts both that
the guard fires and that its context names what an operator needs to fix it: a code
alone is not a diagnosis.
"""

from __future__ import annotations

import pytest

from swarmos.domain.constants import GUARD_TIME_NS, TDMA_SLOT_PERIOD_NS
from swarmos.domain.errors import ASSEMBLY_TIME_ERROR_CODES, ErrorSeverity, SemanticErrorCode
from swarmos.domain.errors import SEMANTIC_ERROR_SEVERITIES, SimulationError
from swarmos.engine.kernels.local_clock_model import CLOCK_SYNCHRONIZATION_TIMEOUT_NS
from swarmos.application.assembly_checks import (
    validate_channel_bandwidth,
    validate_guard_time_against_clock_bound,
    validate_link_ladder,
    validate_rf_assembly,
    validate_slot_airtime_budget,
    validate_state_packet_size,
)

_LONG_RANGE_SLOT_PERIOD_NS = 1_000_000_000


# --- the Finding 1 guard --------------------------------------------------
def should_AcceptSF7_When_SlotIsTwelvePointFiveMilliseconds() -> None:
    airtime_ns = validate_slot_airtime_budget(7, 1_625_000.0, TDMA_SLOT_PERIOD_NS)
    assert airtime_ns == 3_958_154
    assert airtime_ns + GUARD_TIME_NS < TDMA_SLOT_PERIOD_NS


def should_AcceptSF8_When_SlotIsTwelvePointFiveMilliseconds() -> None:
    assert validate_slot_airtime_budget(8, 1_625_000.0, TDMA_SLOT_PERIOD_NS) == 7_128_616


def should_RaisePacketExceedsSlotAirtime_When_SF9InNominalSlot() -> None:
    """SF9 overruns by only 0.18 ms, which is exactly why it must be checked."""
    with pytest.raises(SimulationError) as caught:
        validate_slot_airtime_budget(9, 1_625_000.0, TDMA_SLOT_PERIOD_NS)
    assert caught.value.semantic_error_code == SemanticErrorCode.ERR_PACKET_EXCEEDS_SLOT_AIRTIME


def should_RaisePacketExceedsSlotAirtime_When_SF12InNominalSlot() -> None:
    """The Finding 1 guard: a configuration error caught before the run, not during it."""
    with pytest.raises(SimulationError) as caught:
        validate_slot_airtime_budget(12, 203_125.0, TDMA_SLOT_PERIOD_NS)
    assert caught.value.semantic_error_code == SemanticErrorCode.ERR_PACKET_EXCEEDS_SLOT_AIRTIME


def should_NameEveryFixableParameter_When_AirtimeGuardFires() -> None:
    """A semantic code alone is not a diagnosis; the context has to be actionable."""
    with pytest.raises(SimulationError) as caught:
        validate_slot_airtime_budget(12, 203_125.0, TDMA_SLOT_PERIOD_NS)
    context = caught.value.context
    assert context["spreading_factor"] == 12
    assert context["channel_bandwidth_hz"] == 203_125.0
    assert context["payload_size_bytes"] == 16
    assert context["time_on_air_ns"] == 811_638_154
    assert context["slot_period_ns"] == TDMA_SLOT_PERIOD_NS
    assert context["airtime_budget_ns"] == TDMA_SLOT_PERIOD_NS - GUARD_TIME_NS


def should_AcceptSF12_When_SlotIsLongRangeLayout() -> None:
    """The same configuration that was illegal above is legal in its own layout."""
    assert validate_slot_airtime_budget(12, 203_125.0, _LONG_RANGE_SLOT_PERIOD_NS) == 811_638_154


def should_RaisePacketExceedsSlotAirtime_When_AirtimeEqualsSlotMinusGuardPlusOne() -> None:
    """The boundary is slot minus guard, not slot."""
    airtime_ns = validate_slot_airtime_budget(7, 1_625_000.0, TDMA_SLOT_PERIOD_NS)
    validate_slot_airtime_budget(7, 1_625_000.0, airtime_ns + GUARD_TIME_NS)
    with pytest.raises(SimulationError):
        validate_slot_airtime_budget(7, 1_625_000.0, airtime_ns + GUARD_TIME_NS - 1)


def should_ScaleAirtimeWithPayload_When_PacketGrows() -> None:
    small = validate_slot_airtime_budget(7, 1_625_000.0, TDMA_SLOT_PERIOD_NS, 8)
    large = validate_slot_airtime_budget(7, 1_625_000.0, TDMA_SLOT_PERIOD_NS, 32)
    assert large > small


# --- packet size ----------------------------------------------------------
def should_AcceptSixteenBytePacket_When_Validated() -> None:
    validate_state_packet_size(16)


def should_RaiseStatePacketExceedsSixteenBytes_When_PacketIsSeventeenBytes() -> None:
    """One extra byte invalidates every airtime figure in the document."""
    with pytest.raises(SimulationError) as caught:
        validate_state_packet_size(17)
    assert caught.value.semantic_error_code == (
        SemanticErrorCode.ERR_STATE_PACKET_EXCEEDS_SIXTEEN_BYTES
    )
    assert caught.value.context["payload_size_bytes"] == 17


# --- the guard-band guard -------------------------------------------------
def should_AcceptTwoPartsPerMillion_When_GuardChecked() -> None:
    validate_guard_time_against_clock_bound(2.0)


def should_AcceptTenPartsPerMillion_When_GuardChecked() -> None:
    """10 ppm over a 1 s sync timeout is 10 us, far inside the 500 us guard."""
    validate_guard_time_against_clock_bound(10.0)


def should_RaiseGuardTimeBelowClockBound_When_OscillatorIsImpossiblyPoor() -> None:
    """Stops a scenario reporting collisions that are an artefact of the guard band."""
    with pytest.raises(SimulationError) as caught:
        validate_guard_time_against_clock_bound(1_000.0)
    assert caught.value.semantic_error_code == SemanticErrorCode.ERR_GUARD_TIME_BELOW_CLOCK_BOUND
    context = caught.value.context
    assert context["oscillator_skew_bound_ppm"] == 1_000.0
    assert context["guard_time_ns"] == GUARD_TIME_NS
    assert context["synchronization_timeout_ns"] == CLOCK_SYNCHRONIZATION_TIMEOUT_NS
    assert context["worst_case_offset_error_ns"] >= GUARD_TIME_NS


def should_RaiseAtTheExactBound_When_DriftEqualsGuard() -> None:
    breaking_skew_ppm = GUARD_TIME_NS / (CLOCK_SYNCHRONIZATION_TIMEOUT_NS * 1.0e-6)
    with pytest.raises(SimulationError):
        validate_guard_time_against_clock_bound(breaking_skew_ppm)
    validate_guard_time_against_clock_bound(breaking_skew_ppm * 0.99)


# --- bandwidth ------------------------------------------------------------
def should_AcceptEveryDatasheetBandwidth_When_Validated() -> None:
    for bandwidth_hz in (203_125.0, 406_250.0, 812_500.0, 1_625_000.0):
        validate_channel_bandwidth(bandwidth_hz)


def should_RaiseParameterOutOfDatasheetRange_When_BandwidthIsNotOffered() -> None:
    with pytest.raises(SimulationError) as caught:
        validate_channel_bandwidth(125_000.0)  # a sub-GHz LoRa bandwidth, not SX1280
    assert caught.value.semantic_error_code == (
        SemanticErrorCode.ERR_PARAMETER_OUT_OF_DATASHEET_RANGE
    )
    assert caught.value.context["channel_bandwidth_hz"] == 125_000.0


# --- the whole ladder and the orchestrator --------------------------------
def should_AcceptEveryRung_When_LadderValidated() -> None:
    """Each rung must fit the slot period its own layout declares."""
    validate_link_ladder()


def should_PassEveryCheck_When_AssemblyIsNominal() -> None:
    validate_rf_assembly(2.0)


def should_RaiseFromOrchestrator_When_PacketIsOverBudget() -> None:
    with pytest.raises(SimulationError):
        validate_rf_assembly(2.0, payload_size_bytes=64)


def should_RaiseFromOrchestrator_When_OscillatorIsOutOfBound() -> None:
    with pytest.raises(SimulationError):
        validate_rf_assembly(5_000.0)


# --- severity contract ----------------------------------------------------
def should_ClassifyEveryGuardAsAbort_When_SeveritiesInspected() -> None:
    """All four are ABORT, and all four are assembly-time. Kernels never raise."""
    for code in (
        SemanticErrorCode.ERR_PACKET_EXCEEDS_SLOT_AIRTIME,
        SemanticErrorCode.ERR_STATE_PACKET_EXCEEDS_SIXTEEN_BYTES,
        SemanticErrorCode.ERR_GUARD_TIME_BELOW_CLOCK_BOUND,
        SemanticErrorCode.ERR_PARAMETER_OUT_OF_DATASHEET_RANGE,
    ):
        assert SEMANTIC_ERROR_SEVERITIES[code] == ErrorSeverity.ABORT
        assert code in ASSEMBLY_TIME_ERROR_CODES


def should_ClassifySlotCollisionAsCount_When_SeveritiesInspected() -> None:
    """A collision is a finding, not a defect, so it counts rather than aborts."""
    assert SEMANTIC_ERROR_SEVERITIES[SemanticErrorCode.ERR_TDMA_SLOT_COLLISION] == (
        ErrorSeverity.COUNT
    )


def should_ClassifyHoldoverBreachAsDegrade_When_SeveritiesInspected() -> None:
    """Transmit inhibition is the recovery, so the run continues."""
    assert SEMANTIC_ERROR_SEVERITIES[
        SemanticErrorCode.ERR_CLOCK_HOLDOVER_LIMIT_EXCEEDED
    ] == ErrorSeverity.DEGRADE
