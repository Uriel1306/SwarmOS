"""Shared fixtures. Test doubles live in `tests/doubles/` and are used by name."""

from __future__ import annotations

import numpy as np
import pytest

from swarmos.engine.random.counter_based_random_streams import SimulationSeedSpecification
from swarmos.engine.registry.entity_component_registry import (
    EntityComponentRegistry,
    build_registry_with_formation,
)
from swarmos.engine.time.base_tick_lattice import BaseTickLattice

FIXTURE_GLOBAL_SEED: int = 20_261_203
FIXTURE_DRONE_COUNT_COUNTS: int = 16


@pytest.fixture
def fixture_seed_specification() -> SimulationSeedSpecification:
    return SimulationSeedSpecification(global_seed=FIXTURE_GLOBAL_SEED)


@pytest.fixture
def fixture_swarm_configuration() -> EntityComponentRegistry:
    """A deterministic line formation of 16 nodes."""
    return build_registry_with_formation(drone_count_counts=FIXTURE_DRONE_COUNT_COUNTS)


@pytest.fixture
def fixture_base_tick_lattice() -> BaseTickLattice:
    return BaseTickLattice()


@pytest.fixture
def jitter_workspace() -> np.ndarray:
    return np.zeros(3, dtype=np.float64)


def build_single_node_registry(
    acceleration_time_constant_seconds: float = 0.30,
    maximum_speed_mps: float = 1.0e6,
    maximum_acceleration_mps2: float = 1.0e6,
) -> EntityComponentRegistry:
    """One node with limits set far away, so the model is in its unclamped regime.

    The analytic comparison is only valid where the clamp is inactive, so the limits
    are raised deliberately rather than left at their airframe values.
    """
    registry = EntityComponentRegistry()
    registry.spawn_drone(
        spawn_timestamp_ns=0,
        position_meters=(0.0, 0.0, 0.0),
        acceleration_time_constant_seconds=acceleration_time_constant_seconds,
        maximum_speed_mps=maximum_speed_mps,
        maximum_acceleration_mps2=maximum_acceleration_mps2,
    )
    return registry
