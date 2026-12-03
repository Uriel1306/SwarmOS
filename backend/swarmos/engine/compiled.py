"""The single place Numba is referenced.

Two rules make the jit boundary safe for a determinism contract:

1. ``fastmath`` is never enabled. It permits reassociation and reciprocal
   substitution, which change results bit-for-bit and would make the replay
   invariant unprovable.
2. Every kernel must produce identical results jitted and interpreted. Setting
   ``SWARMOS_DISABLE_JIT=1`` forces the interpreted path, and
   ``test_point_mass_integration.py`` compares the two.
"""

from __future__ import annotations

import os
from typing import Any, Callable, TypeVar

CallableT = TypeVar("CallableT", bound=Callable[..., Any])

IS_JIT_DISABLED_BY_ENVIRONMENT: bool = os.environ.get("SWARMOS_DISABLE_JIT", "") == "1"

try:  # pragma: no cover - import-time branch
    from numba import njit as _numba_njit

    IS_NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover - import-time branch
    _numba_njit = None
    IS_NUMBA_AVAILABLE = False

IS_JIT_ACTIVE: bool = IS_NUMBA_AVAILABLE and not IS_JIT_DISABLED_BY_ENVIRONMENT


def kernel(**numba_options: Any) -> Callable[[CallableT], CallableT]:
    """Decorate a numeric kernel for compilation, or pass it through unchanged.

    Rejects any attempt to enable ``fastmath``, because a kernel compiled with it
    cannot satisfy the determinism contract.
    """
    if numba_options.get("fastmath"):
        raise ValueError(
            "fastmath breaks bit-exact determinism and is forbidden in swarmos kernels"
        )

    def decorate(function: CallableT) -> CallableT:
        if not IS_JIT_ACTIVE:
            return function
        options = {"cache": False, "fastmath": False, "nogil": True}
        options.update(numba_options)
        return _numba_njit(**options)(function)  # type: ignore[misc]

    return decorate


def describe_compilation_backend() -> str:
    """One line for the diagnostic log and for test reports."""
    if not IS_NUMBA_AVAILABLE:
        return "interpreted (numba not installed)"
    if IS_JIT_DISABLED_BY_ENVIRONMENT:
        return "interpreted (SWARMOS_DISABLE_JIT=1)"
    import numba

    return f"numba {numba.__version__} nopython, fastmath disabled"
