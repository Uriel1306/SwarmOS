"""The air the swarm flies through.

The wind is a mean flow plus a cellular vortex field derived from a stream function,
``psi = (A / k) sin(k x) sin(k y)``, so it is divergence-free by construction:

    u_north = +d(psi)/dy = A sin(k x) cos(k y)
    u_east  = -d(psi)/dx = -A cos(k x) sin(k y)

A divergence-free field moves air around without creating or destroying it, which
is what makes a test of "no net inflow over a closed loop" a check of the kernel
rather than of a coincidence. The vertical component is zero.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class WindFieldParameters:
    """Mean wind plus a vortex lattice of one wavelength, all in SI."""

    mean_north_velocity_mps: float = 0.0
    mean_east_velocity_mps: float = 0.0
    vortex_amplitude_mps: float = 0.0
    vortex_wavelength_meters: float = 200.0

    @property
    def vortex_wavenumber_radians_per_meter(self) -> float:
        return 2.0 * math.pi / self.vortex_wavelength_meters


#: No wind. The default, so a scenario opts in to a disturbance explicitly.
CALM_WIND_FIELD = WindFieldParameters()
