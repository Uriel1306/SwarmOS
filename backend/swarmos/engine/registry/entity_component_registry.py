"""The structure-of-arrays registry and the entity handle table.

Allocated once at ``drone_capacity_counts`` and never resized. A removed node keeps
its index for the whole run, because indices are baked into the pair matrices, the
tdma slot table and the journalled commands: compacting the arrays would silently
redirect every one of them.

A raw ``drone_id`` is therefore never stored in anything that outlives a frame. A
handle is the pair ``(slot_index, entity_generation_count)``, and
``resolve_entity_handle`` rejects a stale handle instead of addressing a recycled
node.

The minimal subset allocates the kinematics, orientation and tdma-scheduling
groups. The rf, sensor, ekf and assignment groups are declared in Section 4 of the
architecture document and arrive in Phases 2 to 4 without changing this layout.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from swarmos.domain.constants import (
    DRONE_CAPACITY_COUNTS,
    SLOT_CAPACITY_COUNTS,
)
from swarmos.domain.errors import SemanticErrorCode, SimulationError
from swarmos.engine.registry.component_buffer_layout import (
    allocate_cache_aligned_array,
    validate_capacity,
)

STALE_HANDLE_SLOT_INDEX: int = -1
UNASSIGNED_WAYPOINT_IDENTIFIER: int = -1


@dataclass(frozen=True)
class EntityHandle:
    """A generation-checked reference to a node."""

    slot_index: int
    entity_generation_count: int


@dataclass
class EntityComponentRegistry:
    """Every mutable buffer the engine owns, in one flat allocation set."""

    drone_capacity_counts: int = DRONE_CAPACITY_COUNTS
    slot_capacity_counts: int = SLOT_CAPACITY_COUNTS

    # --- entity lifecycle --------------------------------------------------
    entity_generation_counts: np.ndarray = field(init=False)
    is_slot_occupied_flags: np.ndarray = field(init=False)
    is_alive_flags: np.ndarray = field(init=False)
    free_slot_indices: np.ndarray = field(init=False)
    free_slot_count_counts: np.ndarray = field(init=False)
    active_drone_count_counts: np.ndarray = field(init=False)
    entity_spawn_timestamps_ns: np.ndarray = field(init=False)
    entity_termination_timestamps_ns: np.ndarray = field(init=False)

    # --- point-mass kinematics --------------------------------------------
    drone_positions_meters: np.ndarray = field(init=False)
    drone_velocities_mps: np.ndarray = field(init=False)
    drone_accelerations_mps2: np.ndarray = field(init=False)
    commanded_velocities_mps: np.ndarray = field(init=False)
    acceleration_time_constants_seconds: np.ndarray = field(init=False)
    maximum_speeds_mps: np.ndarray = field(init=False)
    maximum_accelerations_mps2: np.ndarray = field(init=False)
    drone_collision_radii_meters: np.ndarray = field(init=False)
    height_above_ground_meters: np.ndarray = field(init=False)

    # --- orientation -------------------------------------------------------
    drone_orientation_quaternions: np.ndarray = field(init=False)
    drone_angular_rates_radps: np.ndarray = field(init=False)

    # --- tdma scheduling (radio physics arrives in Phase 2) ----------------
    slot_owner_drone_identifiers: np.ndarray = field(init=False)
    is_transmitting_flags: np.ndarray = field(init=False)
    can_transmit_packet_flags: np.ndarray = field(init=False)
    last_valid_packet_timestamps_ns: np.ndarray = field(init=False)
    transmitted_packet_counts: np.ndarray = field(init=False)

    # --- assignment --------------------------------------------------------
    assigned_waypoint_identifiers: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        capacity = self.drone_capacity_counts
        if capacity <= 0:
            raise ValueError("drone_capacity_counts must be positive")

        self.entity_generation_counts = allocate_cache_aligned_array(capacity, np.uint32)
        self.is_slot_occupied_flags = allocate_cache_aligned_array(capacity, np.uint8)
        self.is_alive_flags = allocate_cache_aligned_array(capacity, np.uint8)
        self.free_slot_indices = allocate_cache_aligned_array(capacity, np.int32)
        self.free_slot_count_counts = allocate_cache_aligned_array(1, np.int32)
        self.active_drone_count_counts = allocate_cache_aligned_array(1, np.int32)
        self.entity_spawn_timestamps_ns = allocate_cache_aligned_array(capacity, np.int64)
        self.entity_termination_timestamps_ns = allocate_cache_aligned_array(capacity, np.int64)

        self.drone_positions_meters = allocate_cache_aligned_array((capacity, 3), np.float64)
        self.drone_velocities_mps = allocate_cache_aligned_array((capacity, 3), np.float64)
        self.drone_accelerations_mps2 = allocate_cache_aligned_array((capacity, 3), np.float64)
        self.commanded_velocities_mps = allocate_cache_aligned_array((capacity, 3), np.float64)
        self.acceleration_time_constants_seconds = allocate_cache_aligned_array(
            capacity, np.float64
        )
        self.maximum_speeds_mps = allocate_cache_aligned_array(capacity, np.float64)
        self.maximum_accelerations_mps2 = allocate_cache_aligned_array(capacity, np.float64)
        self.drone_collision_radii_meters = allocate_cache_aligned_array(capacity, np.float64)
        self.height_above_ground_meters = allocate_cache_aligned_array(capacity, np.float64)

        self.drone_orientation_quaternions = allocate_cache_aligned_array(
            (capacity, 4), np.float64
        )
        self.drone_angular_rates_radps = allocate_cache_aligned_array((capacity, 3), np.float64)

        self.slot_owner_drone_identifiers = allocate_cache_aligned_array(
            self.slot_capacity_counts, np.int32
        )
        self.is_transmitting_flags = allocate_cache_aligned_array(capacity, np.uint8)
        self.can_transmit_packet_flags = allocate_cache_aligned_array(capacity, np.uint8)
        self.last_valid_packet_timestamps_ns = allocate_cache_aligned_array(capacity, np.int64)
        self.transmitted_packet_counts = allocate_cache_aligned_array(capacity, np.int64)

        self.assigned_waypoint_identifiers = allocate_cache_aligned_array(capacity, np.int32)

        self.reset()

    # --- lifecycle ---------------------------------------------------------
    def reset(self) -> None:
        """Return every buffer to its run-start state. Allocates nothing."""
        for buffer in self.iter_component_buffers():
            buffer.fill(0)
        # Identity attitude, not zero: a zero quaternion is not a rotation.
        self.drone_orientation_quaternions[:, 0] = 1.0
        self.entity_termination_timestamps_ns.fill(-1)
        self.assigned_waypoint_identifiers.fill(UNASSIGNED_WAYPOINT_IDENTIFIER)
        self.slot_owner_drone_identifiers.fill(-1)
        # Free list is a lifo, so fill it in reverse to hand out slot 0 first.
        capacity = self.drone_capacity_counts
        for position in range(capacity):
            self.free_slot_indices[position] = capacity - 1 - position
        self.free_slot_count_counts[0] = capacity
        self.active_drone_count_counts[0] = 0

    def spawn_drone(
        self,
        spawn_timestamp_ns: int,
        position_meters: tuple[float, float, float] = (0.0, 0.0, 0.0),
        acceleration_time_constant_seconds: float = 0.30,
        maximum_speed_mps: float = 20.0,
        maximum_acceleration_mps2: float = 8.0,
        collision_radius_meters: float = 0.35,
    ) -> EntityHandle:
        """Claim a free slot and return its generation-checked handle."""
        if self.free_slot_count_counts[0] <= 0:
            raise SimulationError(
                SemanticErrorCode.ERR_SCENARIO_CAPACITY_EXCEEDED,
                "no free entity slot remains",
                {"drone_capacity_counts": self.drone_capacity_counts},
            )
        self.free_slot_count_counts[0] -= 1
        slot_index = int(self.free_slot_indices[self.free_slot_count_counts[0]])

        self.is_slot_occupied_flags[slot_index] = 1
        self.is_alive_flags[slot_index] = 1
        self.entity_spawn_timestamps_ns[slot_index] = spawn_timestamp_ns
        self.entity_termination_timestamps_ns[slot_index] = -1
        self.drone_positions_meters[slot_index, :] = position_meters
        self.drone_velocities_mps[slot_index, :] = 0.0
        self.drone_accelerations_mps2[slot_index, :] = 0.0
        self.commanded_velocities_mps[slot_index, :] = 0.0
        self.drone_orientation_quaternions[slot_index, :] = (1.0, 0.0, 0.0, 0.0)
        self.drone_angular_rates_radps[slot_index, :] = 0.0
        self.acceleration_time_constants_seconds[slot_index] = acceleration_time_constant_seconds
        self.maximum_speeds_mps[slot_index] = maximum_speed_mps
        self.maximum_accelerations_mps2[slot_index] = maximum_acceleration_mps2
        self.drone_collision_radii_meters[slot_index] = collision_radius_meters

        if slot_index + 1 > self.active_drone_count_counts[0]:
            self.active_drone_count_counts[0] = slot_index + 1
        return EntityHandle(slot_index, int(self.entity_generation_counts[slot_index]))

    def release_drone(self, handle: EntityHandle, termination_timestamp_ns: int) -> None:
        """Mark a node removed and recycle its slot, bumping the generation count."""
        slot_index = self.resolve_entity_handle(handle)
        self.is_alive_flags[slot_index] = 0
        self.is_slot_occupied_flags[slot_index] = 0
        self.entity_termination_timestamps_ns[slot_index] = termination_timestamp_ns
        self.entity_generation_counts[slot_index] += 1
        self.free_slot_indices[self.free_slot_count_counts[0]] = slot_index
        self.free_slot_count_counts[0] += 1

    def resolve_entity_handle(self, handle: EntityHandle) -> int:
        """Translate a handle to a slot index, or raise if the generation has moved on."""
        if not 0 <= handle.slot_index < self.drone_capacity_counts:
            raise SimulationError(
                SemanticErrorCode.ERR_ENTITY_HANDLE_STALE,
                "handle slot index is outside capacity",
                {"slot_index": handle.slot_index},
            )
        actual_generation = int(self.entity_generation_counts[handle.slot_index])
        if actual_generation != handle.entity_generation_count:
            raise SimulationError(
                SemanticErrorCode.ERR_ENTITY_HANDLE_STALE,
                "handle generation does not match the live slot, so the node was recycled",
                {
                    "slot_index": handle.slot_index,
                    "handle_generation": handle.entity_generation_count,
                    "actual_generation": actual_generation,
                },
            )
        return handle.slot_index

    # --- introspection -----------------------------------------------------
    def iter_component_buffers(self):
        """Every owned buffer, in a stable declaration order.

        The order is stable because the determinism tests hash the concatenation of
        these buffers, and a reordering would change the digest without changing
        any result.
        """
        for buffer_name in self.component_buffer_names():
            yield getattr(self, buffer_name)

    @staticmethod
    def component_buffer_names() -> tuple[str, ...]:
        """The declaration-ordered names of every owned buffer."""
        return (
            "entity_generation_counts",
            "is_slot_occupied_flags",
            "is_alive_flags",
            "free_slot_indices",
            "free_slot_count_counts",
            "active_drone_count_counts",
            "entity_spawn_timestamps_ns",
            "entity_termination_timestamps_ns",
            "drone_positions_meters",
            "drone_velocities_mps",
            "drone_accelerations_mps2",
            "commanded_velocities_mps",
            "acceleration_time_constants_seconds",
            "maximum_speeds_mps",
            "maximum_accelerations_mps2",
            "drone_collision_radii_meters",
            "height_above_ground_meters",
            "drone_orientation_quaternions",
            "drone_angular_rates_radps",
            "slot_owner_drone_identifiers",
            "is_transmitting_flags",
            "can_transmit_packet_flags",
            "last_valid_packet_timestamps_ns",
            "transmitted_packet_counts",
            "assigned_waypoint_identifiers",
        )

    def compute_state_digest_bytes(self) -> bytes:
        """A byte image of the whole registry, for bit-exactness comparison."""
        return b"".join(
            np.ascontiguousarray(buffer).tobytes() for buffer in self.iter_component_buffers()
        )


def build_registry_with_formation(
    drone_count_counts: int,
    spawn_timestamp_ns: int = 0,
    formation_spacing_meters: float = 10.0,
    drone_capacity_counts: int = DRONE_CAPACITY_COUNTS,
) -> EntityComponentRegistry:
    """A registry populated with a deterministic line formation.

    Placement is arithmetic, not random, so a test that changes the swarm size does
    not also change every initial condition.
    """
    validate_capacity(drone_count_counts, drone_capacity_counts, "drone_capacity_counts")
    registry = EntityComponentRegistry(drone_capacity_counts=drone_capacity_counts)
    for drone_index in range(drone_count_counts):
        registry.spawn_drone(
            spawn_timestamp_ns=spawn_timestamp_ns,
            position_meters=(drone_index * formation_spacing_meters, 0.0, -50.0),
        )
    for slot_index in range(drone_count_counts):
        registry.slot_owner_drone_identifiers[slot_index] = slot_index
    return registry
