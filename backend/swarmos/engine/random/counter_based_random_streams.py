"""Counter-based deterministic random streams.

Every draw is a pure function of ``(global_seed, stream_identifier, frame_index,
entity_id, draw_index)``. There is no generator state anywhere, which has three
consequences that together make the determinism contract provable:

1. Draws are invariant to iteration order, so a parallel loop cannot change a
   result. Thread-local generator state would make every parallel run
   unrepeatable, and no amount of care elsewhere would recover it.
2. Each subsystem draws from an independent stream, so adding a sensor model
   cannot perturb the rf model's numbers.
3. A run is reproducible from the seed specification alone.

The mixing function is the splitmix64 finalizer applied to a composed key. It is
implemented in exact Python integer arithmetic with explicit 64-bit masking, so
results are identical on every platform and every Python build. This module is
deliberately *not* jitted in the minimal subset: ``int64`` wraparound semantics
differ between the interpreted and compiled paths, and correctness here outranks
speed. Jitting it is Phase 2 work, gated on a bit-exactness test against this
reference implementation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from swarmos.domain.errors import SemanticErrorCode, SimulationError

MASK_64_BITS: int = (1 << 64) - 1
_GOLDEN_GAMMA: int = 0x9E3779B97F4A7C15
_MIX_MULTIPLIER_A: int = 0xBF58476D1CE4E5B9
_MIX_MULTIPLIER_B: int = 0x94D049BB133111EB

#: 2**-53, the step of a double in [0, 1).
_DOUBLE_SCALE: float = 1.0 / float(1 << 53)


class RandomStreamIdentifier(IntEnum):
    """One identifier per subsystem that draws. Adding one cannot disturb the others."""

    ENVIRONMENT_TURBULENCE = 1
    IMU_NOISE = 2
    IMU_BIAS_RANDOM_WALK = 3
    OPTICAL_FLOW_NOISE = 4
    GNSS_ERROR = 5
    VISUAL_DETECTOR = 6
    RF_FADING = 7
    RF_PACKET_OUTCOME = 8
    CRYSTAL_CLOCK_RANDOM_WALK = 9
    INITIAL_PLACEMENT = 10
    COMMAND_JITTER = 11


@dataclass(frozen=True)
class SimulationSeedSpecification:
    """The whole reproduction key for a run.

    ``validate_covers_catalog`` exists because an uncovered stream is an
    unreproducible run, and that is an assembly-time abort rather than a surprise
    three hours into a sweep.
    """

    global_seed: int
    covered_stream_identifiers: frozenset[int] = frozenset(
        int(identifier) for identifier in RandomStreamIdentifier
    )

    def validate_covers_catalog(self) -> None:
        missing = {
            identifier.name
            for identifier in RandomStreamIdentifier
            if int(identifier) not in self.covered_stream_identifiers
        }
        if missing:
            raise SimulationError(
                SemanticErrorCode.ERR_SEED_SPECIFICATION_INCOMPLETE,
                "seed specification does not cover every random stream",
                {"missing_streams": ",".join(sorted(missing))},
            )


def _mix_64_bits(value: int) -> int:
    """splitmix64 finalizer. Exact 64-bit integer arithmetic."""
    value &= MASK_64_BITS
    value ^= value >> 30
    value = (value * _MIX_MULTIPLIER_A) & MASK_64_BITS
    value ^= value >> 27
    value = (value * _MIX_MULTIPLIER_B) & MASK_64_BITS
    value ^= value >> 31
    return value


def hash_counter_key(
    global_seed: int,
    stream_identifier: int,
    frame_index: int,
    entity_id: int,
    draw_index: int = 0,
) -> int:
    """Compose the five-part key into one uniformly distributed 64-bit integer.

    Each component is folded in with a distinct odd multiple of the golden gamma,
    so two different keys collide only by chance and never by construction (for
        example swapping ``frame_index`` and ``entity_id`` gives a different value).
    """
    accumulator = (global_seed & MASK_64_BITS)
    for position, component in enumerate(
        (stream_identifier, frame_index, entity_id, draw_index)
    ):
        accumulator = (
            accumulator + ((component & MASK_64_BITS) * (_GOLDEN_GAMMA * (2 * position + 1)))
        ) & MASK_64_BITS
        accumulator = _mix_64_bits(accumulator)
    return accumulator


def sample_uniform_fractions(
    global_seed: int,
    stream_identifier: int,
    frame_index: int,
    entity_id: int,
    draw_index: int = 0,
) -> float:
    """A double drawn uniformly from [0, 1)."""
    return float((hash_counter_key(
        global_seed, stream_identifier, frame_index, entity_id, draw_index
    ) >> 11) * _DOUBLE_SCALE)


def sample_standard_normal(
    global_seed: int,
    stream_identifier: int,
    frame_index: int,
    entity_id: int,
    draw_index: int = 0,
) -> float:
    """A standard normal draw by Box-Muller.

    The two uniforms come from draw indices ``2*draw_index`` and ``2*draw_index+1``,
    so consecutive normal draws never share a uniform and the mapping from
    ``draw_index`` to value stays a pure function.
    """
    first_uniform = sample_uniform_fractions(
        global_seed, stream_identifier, frame_index, entity_id, 2 * draw_index
    )
    second_uniform = sample_uniform_fractions(
        global_seed, stream_identifier, frame_index, entity_id, 2 * draw_index + 1
    )
    # Guard the log against an exact zero, which has probability 2**-53 but is not
    # impossible, and would otherwise produce an infinity once in a long campaign.
    if first_uniform <= 0.0:
        first_uniform = _DOUBLE_SCALE
    return math.sqrt(-2.0 * math.log(first_uniform)) * math.cos(
        2.0 * math.pi * second_uniform
    )


def fill_standard_normal_vector(
    destination: np.ndarray,
    global_seed: int,
    stream_identifier: int,
    frame_index: int,
    entity_id: int,
    draw_index_offset: int = 0,
) -> None:
    """Fill a preallocated vector with independent normal draws. Allocates nothing."""
    for component_index in range(destination.shape[0]):
        destination[component_index] = sample_standard_normal(
            global_seed,
            stream_identifier,
            frame_index,
            entity_id,
            draw_index_offset + component_index,
        )
