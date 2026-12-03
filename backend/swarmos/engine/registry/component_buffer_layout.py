"""Cache-line-aligned allocation, and the one place buffer layout is decided.

Every buffer base address is 64-byte aligned. The reason is concrete: a parallel
loop over drones writing adjacent elements of an unaligned buffer produces false
sharing, where two cores fight over one cache line, and that is the single largest
avoidable cost in a parallel frame kernel.

Padding is never an unnamed gap. ``compute_padded_row_bytes`` reports it, and
``tests/unit/test_component_buffer_layout.py`` asserts on it.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from swarmos.domain.constants import CACHE_LINE_BYTES
from swarmos.domain.errors import SemanticErrorCode, SimulationError


def allocate_cache_aligned_array(
    shape: int | Sequence[int],
    dtype: np.dtype | type,
    alignment_bytes: int = CACHE_LINE_BYTES,
) -> np.ndarray:
    """Allocate a zeroed C-contiguous array whose base address is aligned.

    NumPy gives no alignment guarantee beyond the item size, so the buffer is
    over-allocated as bytes and a correctly aligned window is taken from it. The
    returned view keeps the backing allocation alive through ``.base``, so there is
    no lifetime hazard.
    """
    normalised_shape = (shape,) if isinstance(shape, int) else tuple(shape)
    if any(extent < 0 for extent in normalised_shape):
        raise ValueError(f"shape extents must be non-negative: {normalised_shape}")

    resolved_dtype = np.dtype(dtype)
    element_counts = 1
    for extent in normalised_shape:
        element_counts *= extent
    payload_bytes = element_counts * resolved_dtype.itemsize

    backing_bytes = np.zeros(payload_bytes + alignment_bytes, dtype=np.uint8)
    misalignment_bytes = backing_bytes.ctypes.data % alignment_bytes
    offset_bytes = (alignment_bytes - misalignment_bytes) % alignment_bytes
    window = backing_bytes[offset_bytes : offset_bytes + payload_bytes]
    aligned_array = window.view(resolved_dtype).reshape(normalised_shape)

    if aligned_array.ctypes.data % alignment_bytes != 0:  # pragma: no cover - defensive
        raise SimulationError(
            SemanticErrorCode.ERR_BUFFER_NOT_CACHE_LINE_ALIGNED,
            "aligned allocation failed to produce an aligned base address",
            {"alignment_bytes": alignment_bytes},
        )
    return aligned_array


def is_cache_line_aligned(array: np.ndarray, alignment_bytes: int = CACHE_LINE_BYTES) -> bool:
    """Whether an array's base address sits on an alignment boundary."""
    return array.ctypes.data % alignment_bytes == 0


def compute_padded_row_bytes(
    row_element_counts: int,
    dtype: np.dtype | type,
    alignment_bytes: int = CACHE_LINE_BYTES,
) -> int:
    """The stride a row needs so the next row starts on a fresh cache line.

    A 17-element float64 row is 136 bytes, which pads to 192. That is the stride
    the error-state and covariance buffers use, so no matrix row straddles a line
    and no two drones share one.
    """
    raw_bytes = row_element_counts * np.dtype(dtype).itemsize
    return ((raw_bytes + alignment_bytes - 1) // alignment_bytes) * alignment_bytes


def compute_row_padding_bytes(
    row_element_counts: int,
    dtype: np.dtype | type,
    alignment_bytes: int = CACHE_LINE_BYTES,
) -> int:
    """The named padding a row carries. Reported, never silent."""
    raw_bytes = row_element_counts * np.dtype(dtype).itemsize
    return compute_padded_row_bytes(row_element_counts, dtype, alignment_bytes) - raw_bytes


def validate_capacity(requested_counts: int, capacity_counts: int, capacity_name: str) -> None:
    """Capacity is a build parameter; growing it at run time is forbidden."""
    if requested_counts > capacity_counts:
        raise SimulationError(
            SemanticErrorCode.ERR_SCENARIO_CAPACITY_EXCEEDED,
            "requested count exceeds the compiled capacity",
            {
                "capacity_name": capacity_name,
                "requested_counts": requested_counts,
                "capacity_counts": capacity_counts,
            },
        )
