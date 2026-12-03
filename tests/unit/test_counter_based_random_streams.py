"""The determinism premise: draws are pure functions of their key.

If any case here fails, no other result the engine produces can be trusted, which
is why this module is built and tested before any physics.
"""

from __future__ import annotations

import numpy as np
import pytest

from swarmos.domain.errors import SemanticErrorCode, SimulationError
from swarmos.engine.random.counter_based_random_streams import (
    RandomStreamIdentifier,
    SimulationSeedSpecification,
    fill_standard_normal_vector,
    hash_counter_key,
    sample_standard_normal,
    sample_uniform_fractions,
)

_SEED = 20_261_203
_STREAM = int(RandomStreamIdentifier.IMU_NOISE)


def should_ProduceIdenticalDraw_When_SameSeedStreamFrameAndEntity() -> None:
    first = sample_uniform_fractions(_SEED, _STREAM, 17, 5, 0)
    second = sample_uniform_fractions(_SEED, _STREAM, 17, 5, 0)
    assert first == second


def should_ProduceIndependentDraws_When_StreamIdentifiersDiffer() -> None:
    imu_draw = sample_uniform_fractions(_SEED, int(RandomStreamIdentifier.IMU_NOISE), 17, 5)
    fading_draw = sample_uniform_fractions(_SEED, int(RandomStreamIdentifier.RF_FADING), 17, 5)
    assert imu_draw != fading_draw


def should_ProduceDifferentDraws_When_FrameAndEntityAreSwapped() -> None:
    """A key that is symmetric in its components would alias frames onto entities."""
    assert sample_uniform_fractions(_SEED, _STREAM, 3, 7) != sample_uniform_fractions(
        _SEED, _STREAM, 7, 3
    )


def should_BeInvariantToIterationOrder_When_DrawnInReverse() -> None:
    forward = [sample_standard_normal(_SEED, _STREAM, 42, entity_id) for entity_id in range(32)]
    reverse = [
        sample_standard_normal(_SEED, _STREAM, 42, entity_id) for entity_id in reversed(range(32))
    ]
    assert forward == list(reversed(reverse))


def should_StayWithinUnitInterval_When_ManyDrawsTaken() -> None:
    draws = [
        sample_uniform_fractions(_SEED, _STREAM, frame_index, 1)
        for frame_index in range(20_000)
    ]
    assert all(0.0 <= draw < 1.0 for draw in draws)


def should_ApproximateUniformMoments_When_ManyDrawsTaken() -> None:
    draws = np.array(
        [sample_uniform_fractions(_SEED, _STREAM, frame_index, 2) for frame_index in range(50_000)]
    )
    assert draws.mean() == pytest.approx(0.5, abs=0.01)
    assert draws.var() == pytest.approx(1.0 / 12.0, abs=0.005)


def should_ApproximateStandardNormalMoments_When_ManyDrawsTaken() -> None:
    draws = np.array(
        [sample_standard_normal(_SEED, _STREAM, frame_index, 3) for frame_index in range(50_000)]
    )
    assert draws.mean() == pytest.approx(0.0, abs=0.02)
    assert draws.std() == pytest.approx(1.0, abs=0.02)


def should_ProduceFiniteValues_When_NormalDrawsTaken() -> None:
    """Box-Muller returns an infinity if its first uniform is exactly zero."""
    draws = np.array(
        [
            sample_standard_normal(_SEED, _STREAM, frame_index, entity_id)
            for frame_index in range(200)
            for entity_id in range(32)
        ]
    )
    assert np.all(np.isfinite(draws))


def should_ReturnSixtyFourBitValues_When_KeyHashed() -> None:
    for frame_index in range(100):
        key = hash_counter_key(_SEED, _STREAM, frame_index, 9, 1)
        assert 0 <= key < (1 << 64)


def should_FillVectorWithoutAllocating_When_WorkspaceSupplied() -> None:
    destination = np.zeros(3, dtype=np.float64)
    fill_standard_normal_vector(destination, _SEED, _STREAM, 11, 4)
    assert np.all(np.isfinite(destination))
    assert destination[0] == sample_standard_normal(_SEED, _STREAM, 11, 4, 0)
    assert destination[2] == sample_standard_normal(_SEED, _STREAM, 11, 4, 2)


def should_AcceptCompleteSpecification_When_Validated() -> None:
    SimulationSeedSpecification(global_seed=_SEED).validate_covers_catalog()


def should_RaiseSeedSpecificationIncomplete_When_StreamUncovered() -> None:
    incomplete = SimulationSeedSpecification(
        global_seed=_SEED,
        covered_stream_identifiers=frozenset({int(RandomStreamIdentifier.IMU_NOISE)}),
    )
    with pytest.raises(SimulationError) as raised:
        incomplete.validate_covers_catalog()
    assert raised.value.semantic_error_code is SemanticErrorCode.ERR_SEED_SPECIFICATION_INCOMPLETE
