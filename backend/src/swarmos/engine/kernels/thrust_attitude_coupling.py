"""Tilt from thrust, heading from the yaw rate.

A multirotor can only push along its own body axis, so roll and pitch are not free
inputs: they are whatever points the thrust along the specific force the controller
demands. With NED world axes (z down) and gravity ``g = (0, 0, +g)``:

    f = a_control - g                 # thrust specific force, what the rotors supply
    z_body = -f / |f|                 # body z points down, thrust points along -z_body

The tilt is the minimal rotation taking world z onto ``z_body``. Heading is a
separate quaternion propagated by the exponential map from the yaw rate, and the
body attitude is ``q_tilt * q_heading``, so heading is applied first and tilt
second. At hover ``f = (0, 0, -g)``, ``q_tilt`` is exactly the identity, and the
attitude is the heading alone, bit for bit.

The rf kernels read the body z axis of this attitude as the dipole axis, so a
banking drone tilts its antenna null with it.
"""

from __future__ import annotations

import math

import numpy as np

from swarmos.engine.compiled import kernel

#: Below this specific force the rotors supply no usable direction (free fall), and
#: the attitude is held level rather than taken from a division by ~zero.
MINIMUM_THRUST_SPECIFIC_FORCE_MPS2: float = 1.0e-9
_MINIMUM_TILT_QUATERNION_SCALAR: float = 1.0e-12


@kernel()
def resolve_thrust_attitude(
    control_accelerations_mps2: np.ndarray,
    drone_heading_quaternions: np.ndarray,
    drone_orientation_quaternions: np.ndarray,
    thrust_specific_force_magnitudes_mps2: np.ndarray,
    is_alive_flags: np.ndarray,
    drone_count_counts: int,
    gravity_mps2: float,
) -> None:
    """Write body attitude and thrust magnitude for every live drone. Allocates nothing."""
    for drone_index in range(drone_count_counts):
        if is_alive_flags[drone_index] == 0:
            continue
        force_x = control_accelerations_mps2[drone_index, 0]
        force_y = control_accelerations_mps2[drone_index, 1]
        force_z = control_accelerations_mps2[drone_index, 2] - gravity_mps2
        force_magnitude = math.sqrt(force_x * force_x + force_y * force_y + force_z * force_z)
        thrust_specific_force_magnitudes_mps2[drone_index] = force_magnitude

        axis_x = 0.0
        axis_y = 0.0
        axis_z = 1.0
        if force_magnitude > MINIMUM_THRUST_SPECIFIC_FORCE_MPS2:
            axis_x = -force_x / force_magnitude
            axis_y = -force_y / force_magnitude
            axis_z = -force_z / force_magnitude

        # Minimal rotation from (0, 0, 1) to the body axis: (1 + z, -y, x, 0), normed.
        tilt_w = 1.0 + axis_z
        tilt_x = -axis_y
        tilt_y = axis_x
        if tilt_w < _MINIMUM_TILT_QUATERNION_SCALAR:
            # Inverted: any half-turn about a horizontal axis is minimal.
            tilt_w, tilt_x, tilt_y = 0.0, 1.0, 0.0
        tilt_norm = math.sqrt(tilt_w * tilt_w + tilt_x * tilt_x + tilt_y * tilt_y)
        tilt_w /= tilt_norm
        tilt_x /= tilt_norm
        tilt_y /= tilt_norm

        heading_w = drone_heading_quaternions[drone_index, 0]
        heading_x = drone_heading_quaternions[drone_index, 1]
        heading_y = drone_heading_quaternions[drone_index, 2]
        heading_z = drone_heading_quaternions[drone_index, 3]

        # Hamilton product q_tilt * q_heading, with tilt_z identically zero.
        drone_orientation_quaternions[drone_index, 0] = (
            tilt_w * heading_w - tilt_x * heading_x - tilt_y * heading_y
        )
        drone_orientation_quaternions[drone_index, 1] = (
            tilt_w * heading_x + tilt_x * heading_w + tilt_y * heading_z
        )
        drone_orientation_quaternions[drone_index, 2] = (
            tilt_w * heading_y - tilt_x * heading_z + tilt_y * heading_w
        )
        drone_orientation_quaternions[drone_index, 3] = (
            tilt_w * heading_z + tilt_x * heading_y - tilt_y * heading_x
        )


@kernel()
def compute_body_vertical_axis(
    quaternion_w: float, quaternion_x: float, quaternion_y: float, quaternion_z: float
) -> tuple:
    """The world-frame body z axis: third column of the rotation matrix.

    Exactly ``(0, 0, 1)`` for the identity quaternion, which is what keeps the rf
    geometry bit-identical to the old world-vertical dipole for a level drone.
    """
    return (
        2.0 * (quaternion_x * quaternion_z + quaternion_w * quaternion_y),
        2.0 * (quaternion_y * quaternion_z - quaternion_w * quaternion_x),
        1.0 - 2.0 * (quaternion_x * quaternion_x + quaternion_y * quaternion_y),
    )
