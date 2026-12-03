"""Generation recycling. A recycled slot must never be addressed by a stale handle."""

from __future__ import annotations

import numpy as np
import pytest

from swarmos.domain.constants import DRONE_CAPACITY_COUNTS
from swarmos.domain.errors import SemanticErrorCode, SimulationError
from swarmos.engine.registry.entity_component_registry import (
    EntityComponentRegistry,
    EntityHandle,
    build_registry_with_formation,
)


def should_HandOutSlotZeroFirst_When_FirstNodeSpawned() -> None:
    registry = EntityComponentRegistry()
    handle = registry.spawn_drone(spawn_timestamp_ns=0)
    assert handle.slot_index == 0
    assert handle.entity_generation_count == 0
    assert registry.is_alive_flags[0] == 1


def should_IncrementGenerationCount_When_SlotReleased() -> None:
    registry = EntityComponentRegistry()
    handle = registry.spawn_drone(spawn_timestamp_ns=0)
    registry.release_drone(handle, termination_timestamp_ns=12_500_000)
    assert registry.entity_generation_counts[0] == 1
    assert registry.is_alive_flags[0] == 0
    assert registry.entity_termination_timestamps_ns[0] == 12_500_000


def should_RejectStaleHandle_When_GenerationMismatched() -> None:
    registry = EntityComponentRegistry()
    original_handle = registry.spawn_drone(spawn_timestamp_ns=0)
    registry.release_drone(original_handle, termination_timestamp_ns=0)
    recycled_handle = registry.spawn_drone(spawn_timestamp_ns=0)
    assert recycled_handle.slot_index == original_handle.slot_index
    assert recycled_handle.entity_generation_count == 1

    with pytest.raises(SimulationError) as raised:
        registry.resolve_entity_handle(original_handle)
    assert raised.value.semantic_error_code is SemanticErrorCode.ERR_ENTITY_HANDLE_STALE
    assert registry.resolve_entity_handle(recycled_handle) == 0


def should_RejectHandleOutsideCapacity_When_Resolved() -> None:
    registry = EntityComponentRegistry()
    with pytest.raises(SimulationError) as raised:
        registry.resolve_entity_handle(EntityHandle(DRONE_CAPACITY_COUNTS + 1, 0))
    assert raised.value.semantic_error_code is SemanticErrorCode.ERR_ENTITY_HANDLE_STALE


def should_PreserveOtherIndices_When_NodeRemoved() -> None:
    """Indices are baked into the slot table and the pair matrices; they cannot shift."""
    registry = build_registry_with_formation(drone_count_counts=8)
    positions_before = registry.drone_positions_meters.copy()
    middle_handle = EntityHandle(3, 0)
    registry.release_drone(middle_handle, termination_timestamp_ns=0)
    for slot_index in (0, 1, 2, 4, 5, 6, 7):
        assert np.array_equal(
            registry.drone_positions_meters[slot_index], positions_before[slot_index]
        )
        assert registry.is_alive_flags[slot_index] == 1


def should_RaiseScenarioCapacityExceeded_When_NoFreeSlotRemains() -> None:
    registry = EntityComponentRegistry(drone_capacity_counts=2)
    registry.spawn_drone(spawn_timestamp_ns=0)
    registry.spawn_drone(spawn_timestamp_ns=0)
    with pytest.raises(SimulationError) as raised:
        registry.spawn_drone(spawn_timestamp_ns=0)
    assert raised.value.semantic_error_code is SemanticErrorCode.ERR_SCENARIO_CAPACITY_EXCEEDED


def should_InitialiseIdentityAttitude_When_NodeSpawned() -> None:
    """A zero quaternion is not a rotation, so reset must write the identity."""
    registry = build_registry_with_formation(drone_count_counts=4)
    for slot_index in range(4):
        quaternion = registry.drone_orientation_quaternions[slot_index]
        assert quaternion[0] == 1.0
        assert np.allclose(quaternion[1:], 0.0)


def should_ProduceStableDigest_When_RegistryRebuiltIdentically() -> None:
    first = build_registry_with_formation(drone_count_counts=8)
    second = build_registry_with_formation(drone_count_counts=8)
    assert first.compute_state_digest_bytes() == second.compute_state_digest_bytes()
