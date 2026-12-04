"""Semantic error codes and the single exception type raised above the assembly seam.

Severity is data, not control flow: `SEMANTIC_ERROR_SEVERITIES` maps every code to
exactly one severity, and `tests/unit/test_semantic_error_code.py` asserts that the
mapping is total. Kernels never raise; they record a code and apply a named
deterministic recovery. Only code above the seam raises `SimulationError`.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional


class ErrorSeverity(str, Enum):
    """What the engine does when a code is produced."""

    ABORT = "abort"
    DEGRADE = "degrade"
    COUNT = "count"


class SemanticErrorCode(str, Enum):
    """Every condition the engine can report, named for its meaning."""

    # --- assembly time, all ABORT -------------------------------------------
    ERR_CADENCE_NOT_MULTIPLE_OF_BASE_TICK = "ERR_CADENCE_NOT_MULTIPLE_OF_BASE_TICK"
    ERR_FRAME_PERIOD_NOT_MULTIPLE_OF_BASE_TICK = "ERR_FRAME_PERIOD_NOT_MULTIPLE_OF_BASE_TICK"
    ERR_HYPERPERIOD_NOT_MULTIPLE_OF_FRAME_PERIOD = "ERR_HYPERPERIOD_NOT_MULTIPLE_OF_FRAME_PERIOD"
    ERR_PACKET_EXCEEDS_SLOT_AIRTIME = "ERR_PACKET_EXCEEDS_SLOT_AIRTIME"
    ERR_GUARD_TIME_BELOW_CLOCK_BOUND = "ERR_GUARD_TIME_BELOW_CLOCK_BOUND"
    ERR_STATE_PACKET_EXCEEDS_SIXTEEN_BYTES = "ERR_STATE_PACKET_EXCEEDS_SIXTEEN_BYTES"
    ERR_PARAMETER_OUT_OF_DATASHEET_RANGE = "ERR_PARAMETER_OUT_OF_DATASHEET_RANGE"
    ERR_PARAMETER_SOURCE_UNVERIFIED = "ERR_PARAMETER_SOURCE_UNVERIFIED"
    ERR_SEED_SPECIFICATION_INCOMPLETE = "ERR_SEED_SPECIFICATION_INCOMPLETE"
    ERR_SCENARIO_CAPACITY_EXCEEDED = "ERR_SCENARIO_CAPACITY_EXCEEDED"
    ERR_BUFFER_NOT_CACHE_LINE_ALIGNED = "ERR_BUFFER_NOT_CACHE_LINE_ALIGNED"

    # --- run time ------------------------------------------------------------
    ERR_TDMA_SLOT_COLLISION = "ERR_TDMA_SLOT_COLLISION"
    ERR_EKF_COVARIANCE_DIVERGED = "ERR_EKF_COVARIANCE_DIVERGED"
    ERR_EKF_COVARIANCE_NOT_POSITIVE_DEFINITE = "ERR_EKF_COVARIANCE_NOT_POSITIVE_DEFINITE"
    ERR_BATTERY_POWER_LIMIT_EXCEEDED = "ERR_BATTERY_POWER_LIMIT_EXCEEDED"
    ERR_COMPUTE_THERMAL_THROTTLED = "ERR_COMPUTE_THERMAL_THROTTLED"
    ERR_RANGING_EXCHANGE_TIMED_OUT = "ERR_RANGING_EXCHANGE_TIMED_OUT"
    ERR_CLOCK_HOLDOVER_LIMIT_EXCEEDED = "ERR_CLOCK_HOLDOVER_LIMIT_EXCEEDED"
    ERR_CLOCK_SKEW_ESTIMATE_UNOBSERVABLE = "ERR_CLOCK_SKEW_ESTIMATE_UNOBSERVABLE"
    ERR_MEASUREMENT_QUEUE_OVERFLOW = "ERR_MEASUREMENT_QUEUE_OVERFLOW"
    ERR_EVENT_QUEUE_OVERFLOW = "ERR_EVENT_QUEUE_OVERFLOW"
    ERR_ASSIGNMENT_CONFLICT_PERSISTED = "ERR_ASSIGNMENT_CONFLICT_PERSISTED"
    ERR_ENERGY_CONSERVATION_VIOLATED = "ERR_ENERGY_CONSERVATION_VIOLATED"
    ERR_PACKET_CONSERVATION_VIOLATED = "ERR_PACKET_CONSERVATION_VIOLATED"
    ERR_KINEMATIC_BOUND_EXCEEDED = "ERR_KINEMATIC_BOUND_EXCEEDED"
    ERR_QUATERNION_NORMALISATION_DRIFT = "ERR_QUATERNION_NORMALISATION_DRIFT"
    ERR_DETERMINISTIC_REPLAY_MISMATCH = "ERR_DETERMINISTIC_REPLAY_MISMATCH"
    ERR_WEBSOCKET_CLIENT_BACKPRESSURE = "ERR_WEBSOCKET_CLIENT_BACKPRESSURE"
    ERR_COMMAND_TARGET_STALE_HANDLE = "ERR_COMMAND_TARGET_STALE_HANDLE"
    ERR_ENTITY_HANDLE_STALE = "ERR_ENTITY_HANDLE_STALE"


SEMANTIC_ERROR_SEVERITIES: dict[SemanticErrorCode, ErrorSeverity] = {
    SemanticErrorCode.ERR_CADENCE_NOT_MULTIPLE_OF_BASE_TICK: ErrorSeverity.ABORT,
    SemanticErrorCode.ERR_FRAME_PERIOD_NOT_MULTIPLE_OF_BASE_TICK: ErrorSeverity.ABORT,
    SemanticErrorCode.ERR_HYPERPERIOD_NOT_MULTIPLE_OF_FRAME_PERIOD: ErrorSeverity.ABORT,
    SemanticErrorCode.ERR_PACKET_EXCEEDS_SLOT_AIRTIME: ErrorSeverity.ABORT,
    SemanticErrorCode.ERR_GUARD_TIME_BELOW_CLOCK_BOUND: ErrorSeverity.ABORT,
    SemanticErrorCode.ERR_STATE_PACKET_EXCEEDS_SIXTEEN_BYTES: ErrorSeverity.ABORT,
    SemanticErrorCode.ERR_PARAMETER_OUT_OF_DATASHEET_RANGE: ErrorSeverity.ABORT,
    SemanticErrorCode.ERR_PARAMETER_SOURCE_UNVERIFIED: ErrorSeverity.ABORT,
    SemanticErrorCode.ERR_SEED_SPECIFICATION_INCOMPLETE: ErrorSeverity.ABORT,
    SemanticErrorCode.ERR_SCENARIO_CAPACITY_EXCEEDED: ErrorSeverity.ABORT,
    SemanticErrorCode.ERR_BUFFER_NOT_CACHE_LINE_ALIGNED: ErrorSeverity.ABORT,
    SemanticErrorCode.ERR_EVENT_QUEUE_OVERFLOW: ErrorSeverity.ABORT,
    SemanticErrorCode.ERR_ENERGY_CONSERVATION_VIOLATED: ErrorSeverity.ABORT,
    SemanticErrorCode.ERR_PACKET_CONSERVATION_VIOLATED: ErrorSeverity.ABORT,
    SemanticErrorCode.ERR_KINEMATIC_BOUND_EXCEEDED: ErrorSeverity.ABORT,
    SemanticErrorCode.ERR_QUATERNION_NORMALISATION_DRIFT: ErrorSeverity.ABORT,
    SemanticErrorCode.ERR_DETERMINISTIC_REPLAY_MISMATCH: ErrorSeverity.ABORT,
    SemanticErrorCode.ERR_ENTITY_HANDLE_STALE: ErrorSeverity.ABORT,
    SemanticErrorCode.ERR_EKF_COVARIANCE_DIVERGED: ErrorSeverity.DEGRADE,
    SemanticErrorCode.ERR_EKF_COVARIANCE_NOT_POSITIVE_DEFINITE: ErrorSeverity.DEGRADE,
    SemanticErrorCode.ERR_BATTERY_POWER_LIMIT_EXCEEDED: ErrorSeverity.DEGRADE,
    SemanticErrorCode.ERR_COMPUTE_THERMAL_THROTTLED: ErrorSeverity.DEGRADE,
    SemanticErrorCode.ERR_CLOCK_HOLDOVER_LIMIT_EXCEEDED: ErrorSeverity.DEGRADE,
    SemanticErrorCode.ERR_MEASUREMENT_QUEUE_OVERFLOW: ErrorSeverity.DEGRADE,
    SemanticErrorCode.ERR_TDMA_SLOT_COLLISION: ErrorSeverity.COUNT,
    SemanticErrorCode.ERR_RANGING_EXCHANGE_TIMED_OUT: ErrorSeverity.COUNT,
    SemanticErrorCode.ERR_CLOCK_SKEW_ESTIMATE_UNOBSERVABLE: ErrorSeverity.COUNT,
    SemanticErrorCode.ERR_ASSIGNMENT_CONFLICT_PERSISTED: ErrorSeverity.COUNT,
    SemanticErrorCode.ERR_WEBSOCKET_CLIENT_BACKPRESSURE: ErrorSeverity.COUNT,
    SemanticErrorCode.ERR_COMMAND_TARGET_STALE_HANDLE: ErrorSeverity.COUNT,
}

ASSEMBLY_TIME_ERROR_CODES: frozenset[SemanticErrorCode] = frozenset(
    {
        SemanticErrorCode.ERR_CADENCE_NOT_MULTIPLE_OF_BASE_TICK,
        SemanticErrorCode.ERR_FRAME_PERIOD_NOT_MULTIPLE_OF_BASE_TICK,
        SemanticErrorCode.ERR_HYPERPERIOD_NOT_MULTIPLE_OF_FRAME_PERIOD,
        SemanticErrorCode.ERR_PACKET_EXCEEDS_SLOT_AIRTIME,
        SemanticErrorCode.ERR_GUARD_TIME_BELOW_CLOCK_BOUND,
        SemanticErrorCode.ERR_STATE_PACKET_EXCEEDS_SIXTEEN_BYTES,
        SemanticErrorCode.ERR_PARAMETER_OUT_OF_DATASHEET_RANGE,
        SemanticErrorCode.ERR_PARAMETER_SOURCE_UNVERIFIED,
        SemanticErrorCode.ERR_SEED_SPECIFICATION_INCOMPLETE,
        SemanticErrorCode.ERR_SCENARIO_CAPACITY_EXCEEDED,
        SemanticErrorCode.ERR_BUFFER_NOT_CACHE_LINE_ALIGNED,
    }
)


#: A stable integer per code, in declaration order, so run-time tallies can live in
#: one preallocated int64 buffer rather than a dict the frame loop would rebuild.
SEMANTIC_ERROR_CODE_ORDINALS: dict[SemanticErrorCode, int] = {
    code: ordinal for ordinal, code in enumerate(SemanticErrorCode)
}
SEMANTIC_ERROR_CODE_COUNTS: int = len(SEMANTIC_ERROR_CODE_ORDINALS)


class SimulationError(RuntimeError):
    """The only exception the engine raises. Carries its semantic code and context."""

    def __init__(
        self,
        semantic_error_code: SemanticErrorCode,
        message: str,
        context: Optional[dict] = None,
    ) -> None:
        self.semantic_error_code = semantic_error_code
        self.severity = SEMANTIC_ERROR_SEVERITIES[semantic_error_code]
        self.context = dict(context or {})
        rendered_context = (
            " | " + ", ".join(f"{key}={value}" for key, value in sorted(self.context.items()))
            if self.context
            else ""
        )
        super().__init__(f"[{semantic_error_code.value}] {message}{rendered_context}")
