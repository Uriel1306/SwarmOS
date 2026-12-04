"""Samples the divergence-free wind field at every drone position.

The field itself is described in ``domain.environment_parameters``. This kernel only
evaluates it, writing ``wind_velocities_mps`` in place; the integrator reads that
buffer to form the air-relative velocity the drag term acts on.
"""

from __future__ import annotations

import math

import numpy as np

from swarmos.engine.compiled import kernel


@kernel()
def sample_curl_wind_velocities(
    drone_positions_meters: np.ndarray,
    wind_velocities_mps: np.ndarray,
    is_alive_flags: np.ndarray,
    drone_count_counts: int,
    mean_north_velocity_mps: float,
    mean_east_velocity_mps: float,
    vortex_amplitude_mps: float,
    vortex_wavenumber_radians_per_meter: float,
) -> None:
    """Mean flow plus the stream-function vortex lattice. Allocates nothing."""
    for drone_index in range(drone_count_counts):
        if is_alive_flags[drone_index] == 0:
            continue
        phase_north = vortex_wavenumber_radians_per_meter * drone_positions_meters[drone_index, 0]
        phase_east = vortex_wavenumber_radians_per_meter * drone_positions_meters[drone_index, 1]
        wind_velocities_mps[drone_index, 0] = mean_north_velocity_mps + (
            vortex_amplitude_mps * math.sin(phase_north) * math.cos(phase_east)
        )
        wind_velocities_mps[drone_index, 1] = mean_east_velocity_mps - (
            vortex_amplitude_mps * math.cos(phase_north) * math.sin(phase_east)
        )
        wind_velocities_mps[drone_index, 2] = 0.0
