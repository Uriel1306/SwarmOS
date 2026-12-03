"""Alignment and named padding. The claims in section 4.0, made testable."""

from __future__ import annotations

import numpy as np
import pytest

from swarmos.domain.constants import (
    CACHE_LINE_BYTES,
    DRONE_CAPACITY_COUNTS,
    ERROR_STATE_DIMENSION_COUNTS,
)
from swarmos.domain.errors import SemanticErrorCode, SimulationError
from swarmos.engine.registry.component_buffer_layout import (
    allocate_cache_aligned_array,
    compute_padded_row_bytes,
    compute_row_padding_bytes,
    is_cache_line_aligned,
    validate_capacity,
)
from swarmos.engine.registry.entity_component_registry import EntityComponentRegistry


def should_AlignEveryBufferBaseTo64Bytes_When_LayoutComputed() -> None:
    for shape, dtype in (
        (DRONE_CAPACITY_COUNTS, np.uint8),
        (DRONE_CAPACITY_COUNTS, np.int64),
        ((DRONE_CAPACITY_COUNTS, 3), np.float64),
        ((DRONE_CAPACITY_COUNTS, 4), np.float64),
        ((DRONE_CAPACITY_COUNTS, 17, 17), np.float64),
    ):
        array = allocate_cache_aligned_array(shape, dtype)
        assert is_cache_line_aligned(array), (shape, dtype)
        assert array.flags["C_CONTIGUOUS"]


def should_AlignEveryRegistryBuffer_When_RegistryConstructed() -> None:
    registry = EntityComponentRegistry()
    for buffer_name in EntityComponentRegistry.component_buffer_names():
        buffer = getattr(registry, buffer_name)
        assert is_cache_line_aligned(buffer), buffer_name


def should_ZeroEveryBuffer_When_Allocated() -> None:
    array = allocate_cache_aligned_array((DRONE_CAPACITY_COUNTS, 3), np.float64)
    assert np.all(array == 0.0)


def should_KeepBackingAllocationAlive_When_ViewReturned() -> None:
    """The aligned window is a view; losing its base would be a use-after-free."""
    array = allocate_cache_aligned_array((8, 3), np.float64)
    assert array.base is not None
    array[:] = 1.0
    assert np.all(array == 1.0)


def should_PadCovarianceRowsToCacheLineMultiple_When_LayoutComputed() -> None:
    """A 17-element float64 row is 136 bytes and must stride to 192."""
    raw_bytes = ERROR_STATE_DIMENSION_COUNTS * 8
    assert raw_bytes == 136
    assert compute_padded_row_bytes(ERROR_STATE_DIMENSION_COUNTS, np.float64) == 192
    assert compute_row_padding_bytes(ERROR_STATE_DIMENSION_COUNTS, np.float64) == 56
    assert compute_padded_row_bytes(ERROR_STATE_DIMENSION_COUNTS, np.float64) % CACHE_LINE_BYTES == 0


def should_ReportZeroPadding_When_RowAlreadyAligned() -> None:
    assert compute_row_padding_bytes(8, np.float64) == 0
    assert compute_padded_row_bytes(8, np.float64) == 64


def should_RaiseScenarioCapacityExceeded_When_RequestedNodesExceedCapacity() -> None:
    with pytest.raises(SimulationError) as raised:
        validate_capacity(64, DRONE_CAPACITY_COUNTS, "drone_capacity_counts")
    assert raised.value.semantic_error_code is SemanticErrorCode.ERR_SCENARIO_CAPACITY_EXCEEDED


def should_AcceptRequestAtExactCapacity_When_Validated() -> None:
    validate_capacity(DRONE_CAPACITY_COUNTS, DRONE_CAPACITY_COUNTS, "drone_capacity_counts")
