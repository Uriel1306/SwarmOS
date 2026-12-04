"""Point-mass kinematics with a first-order acceleration lag, and attitude propagation.

The minimal subset's motion model is a velocity-commanded point mass whose
acceleration tracks the velocity error with time constant ``tau``, plus linear
drag ``c`` on the air-relative velocity (``w`` is the local wind):

    v' = clamp(  (v_command - v) / tau , a_max )  +  c (w - v)
    x' = v

With ``c = 0`` this is the Milestone 1 model exactly. With ``c > 0`` and no clamp
it is still first order, with ``v_ss = (v_command / tau + c w) / (1 / tau + c)``
and time constant ``1 / (1 / tau + c)``, which is what the drag test compares
against.

In the unclamped regime this is linear and has a closed-form solution, which is
what ``tests/unit/test_point_mass_integration.py`` compares against rather than
against a recording of this engine:

    v(t) = v_c + (v_0 - v_c) * exp(-t / tau)
    x(t) = x_0 + v_c * t + (v_0 - v_c) * tau * (1 - exp(-t / tau))

Heading is propagated by the exponential map, which keeps the quaternion on the
unit sphere to machine precision. Roll and pitch are not propagated here at all:
``thrust_attitude_coupling`` derives them from the control acceleration.
"""

from __future__ import annotations

import math

from swarmos.engine.compiled import kernel

_MINIMUM_ROTATION_ANGLE_RAD = 1.0e-14


@kernel()
def clamp_vector_magnitude(
    first_component: float,
    second_component: float,
    third_component: float,
    maximum_magnitude: float,
) -> tuple:
    """Scale a 3-vector down to a magnitude limit, preserving direction.

    Direction preservation matters: clamping components independently would turn a
    diagonal command into a different heading, which looks like a control bug and
    is actually a limiter bug.
    """
    magnitude = math.sqrt(
        first_component * first_component
        + second_component * second_component
        + third_component * third_component
    )
    if magnitude <= maximum_magnitude or magnitude == 0.0:
        return first_component, second_component, third_component
    scale = maximum_magnitude / magnitude
    return first_component * scale, second_component * scale, third_component * scale


@kernel()
def evaluate_point_mass_acceleration(
    command_x: float,
    command_y: float,
    command_z: float,
    velocity_x: float,
    velocity_y: float,
    velocity_z: float,
    wind_x: float,
    wind_y: float,
    wind_z: float,
    time_constant_seconds: float,
    maximum_acceleration: float,
    drag_rate_per_second: float,
) -> tuple:
    """``(control_x, control_y, control_z, total_x, total_y, total_z)``.

    Control is the clamped lag term the rotors supply; total adds linear drag on the
    air-relative velocity, ``c (w - v)``, which the rotors do not supply and which
    therefore does not count against ``maximum_acceleration``.
    """
    control_x, control_y, control_z = clamp_vector_magnitude(
        (command_x - velocity_x) / time_constant_seconds,
        (command_y - velocity_y) / time_constant_seconds,
        (command_z - velocity_z) / time_constant_seconds,
        maximum_acceleration,
    )
    return (
        control_x,
        control_y,
        control_z,
        control_x + drag_rate_per_second * (wind_x - velocity_x),
        control_y + drag_rate_per_second * (wind_y - velocity_y),
        control_z + drag_rate_per_second * (wind_z - velocity_z),
    )


@kernel()
def step_point_mass_integrator(
    drone_positions_meters,
    drone_velocities_mps,
    drone_accelerations_mps2,
    commanded_velocities_mps,
    acceleration_time_constants_seconds,
    maximum_speeds_mps,
    maximum_accelerations_mps2,
    is_alive_flags,
    active_drone_count_counts: int,
    step_duration_seconds: float,
    wind_velocities_mps,
    control_accelerations_mps2,
    aerodynamic_drag_rate_per_second: float,
) -> None:
    """Advance position and velocity by one step with classical fourth-order Runge-Kutta.

    Allocates nothing: every intermediate is a scalar local. Writes the total and
    the control acceleration at the *start* of the step: the total is what an
    inertial sensor sampled at the tick boundary would see, and the control part
    is what the attitude kernel turns into a tilt. Wind is held constant over the
    step, which at 1 ms is far below its spatial scale.
    """
    for drone_index in range(active_drone_count_counts):
        if is_alive_flags[drone_index] == 0:
            continue

        time_constant_seconds = acceleration_time_constants_seconds[drone_index]
        maximum_acceleration = maximum_accelerations_mps2[drone_index]
        drag_rate = aerodynamic_drag_rate_per_second
        wind_x = wind_velocities_mps[drone_index, 0]
        wind_y = wind_velocities_mps[drone_index, 1]
        wind_z = wind_velocities_mps[drone_index, 2]

        command_x, command_y, command_z = clamp_vector_magnitude(
            commanded_velocities_mps[drone_index, 0],
            commanded_velocities_mps[drone_index, 1],
            commanded_velocities_mps[drone_index, 2],
            maximum_speeds_mps[drone_index],
        )

        velocity_x = drone_velocities_mps[drone_index, 0]
        velocity_y = drone_velocities_mps[drone_index, 1]
        velocity_z = drone_velocities_mps[drone_index, 2]
        half_step = 0.5 * step_duration_seconds

        # Stage 1, at the current state.
        control_x, control_y, control_z, stage_one_x, stage_one_y, stage_one_z = (
            evaluate_point_mass_acceleration(
                command_x, command_y, command_z, velocity_x, velocity_y, velocity_z,
                wind_x, wind_y, wind_z, time_constant_seconds, maximum_acceleration, drag_rate,
            )
        )
        control_accelerations_mps2[drone_index, 0] = control_x
        control_accelerations_mps2[drone_index, 1] = control_y
        control_accelerations_mps2[drone_index, 2] = control_z
        drone_accelerations_mps2[drone_index, 0] = stage_one_x
        drone_accelerations_mps2[drone_index, 1] = stage_one_y
        drone_accelerations_mps2[drone_index, 2] = stage_one_z

        # Stage 2, half a step along stage 1.
        stage_two_velocity_x = velocity_x + half_step * stage_one_x
        stage_two_velocity_y = velocity_y + half_step * stage_one_y
        stage_two_velocity_z = velocity_z + half_step * stage_one_z
        _, _, _, stage_two_x, stage_two_y, stage_two_z = evaluate_point_mass_acceleration(
            command_x, command_y, command_z,
            stage_two_velocity_x, stage_two_velocity_y, stage_two_velocity_z,
            wind_x, wind_y, wind_z, time_constant_seconds, maximum_acceleration, drag_rate,
        )

        # Stage 3, half a step along stage 2.
        stage_three_velocity_x = velocity_x + half_step * stage_two_x
        stage_three_velocity_y = velocity_y + half_step * stage_two_y
        stage_three_velocity_z = velocity_z + half_step * stage_two_z
        _, _, _, stage_three_x, stage_three_y, stage_three_z = evaluate_point_mass_acceleration(
            command_x, command_y, command_z,
            stage_three_velocity_x, stage_three_velocity_y, stage_three_velocity_z,
            wind_x, wind_y, wind_z, time_constant_seconds, maximum_acceleration, drag_rate,
        )

        # Stage 4, a full step along stage 3.
        stage_four_velocity_x = velocity_x + step_duration_seconds * stage_three_x
        stage_four_velocity_y = velocity_y + step_duration_seconds * stage_three_y
        stage_four_velocity_z = velocity_z + step_duration_seconds * stage_three_z
        _, _, _, stage_four_x, stage_four_y, stage_four_z = evaluate_point_mass_acceleration(
            command_x, command_y, command_z,
            stage_four_velocity_x, stage_four_velocity_y, stage_four_velocity_z,
            wind_x, wind_y, wind_z, time_constant_seconds, maximum_acceleration, drag_rate,
        )

        sixth_step = step_duration_seconds / 6.0
        drone_velocities_mps[drone_index, 0] = velocity_x + sixth_step * (
            stage_one_x + 2.0 * stage_two_x + 2.0 * stage_three_x + stage_four_x
        )
        drone_velocities_mps[drone_index, 1] = velocity_y + sixth_step * (
            stage_one_y + 2.0 * stage_two_y + 2.0 * stage_three_y + stage_four_y
        )
        drone_velocities_mps[drone_index, 2] = velocity_z + sixth_step * (
            stage_one_z + 2.0 * stage_two_z + 2.0 * stage_three_z + stage_four_z
        )
        drone_positions_meters[drone_index, 0] += sixth_step * (
            velocity_x + 2.0 * stage_two_velocity_x + 2.0 * stage_three_velocity_x
            + stage_four_velocity_x
        )
        drone_positions_meters[drone_index, 1] += sixth_step * (
            velocity_y + 2.0 * stage_two_velocity_y + 2.0 * stage_three_velocity_y
            + stage_four_velocity_y
        )
        drone_positions_meters[drone_index, 2] += sixth_step * (
            velocity_z + 2.0 * stage_two_velocity_z + 2.0 * stage_three_velocity_z
            + stage_four_velocity_z
        )


@kernel()
def propagate_orientation_quaternion(
    drone_orientation_quaternions,
    drone_angular_rates_radps,
    is_alive_flags,
    active_drone_count_counts: int,
    step_duration_seconds: float,
) -> None:
    """Advance body-to-world attitude on the rotation group by the exponential map.

    Scalar-first quaternions, right-multiplied because the rate is body-frame. The
    unit norm is preserved by construction; the trailing renormalisation only
    removes accumulated round-off and is a no-op to within one ulp.
    """
    for drone_index in range(active_drone_count_counts):
        if is_alive_flags[drone_index] == 0:
            continue

        rate_x = drone_angular_rates_radps[drone_index, 0]
        rate_y = drone_angular_rates_radps[drone_index, 1]
        rate_z = drone_angular_rates_radps[drone_index, 2]
        rate_magnitude = math.sqrt(rate_x * rate_x + rate_y * rate_y + rate_z * rate_z)
        rotation_angle_rad = rate_magnitude * step_duration_seconds

        if rotation_angle_rad < _MINIMUM_ROTATION_ANGLE_RAD:
            continue

        half_angle = 0.5 * rotation_angle_rad
        sine_over_magnitude = math.sin(half_angle) / rate_magnitude
        increment_w = math.cos(half_angle)
        increment_x = rate_x * sine_over_magnitude
        increment_y = rate_y * sine_over_magnitude
        increment_z = rate_z * sine_over_magnitude

        current_w = drone_orientation_quaternions[drone_index, 0]
        current_x = drone_orientation_quaternions[drone_index, 1]
        current_y = drone_orientation_quaternions[drone_index, 2]
        current_z = drone_orientation_quaternions[drone_index, 3]

        product_w = (
            current_w * increment_w
            - current_x * increment_x
            - current_y * increment_y
            - current_z * increment_z
        )
        product_x = (
            current_w * increment_x
            + current_x * increment_w
            + current_y * increment_z
            - current_z * increment_y
        )
        product_y = (
            current_w * increment_y
            - current_x * increment_z
            + current_y * increment_w
            + current_z * increment_x
        )
        product_z = (
            current_w * increment_z
            + current_x * increment_y
            - current_y * increment_x
            + current_z * increment_w
        )

        norm = math.sqrt(
            product_w * product_w
            + product_x * product_x
            + product_y * product_y
            + product_z * product_z
        )
        drone_orientation_quaternions[drone_index, 0] = product_w / norm
        drone_orientation_quaternions[drone_index, 1] = product_x / norm
        drone_orientation_quaternions[drone_index, 2] = product_y / norm
        drone_orientation_quaternions[drone_index, 3] = product_z / norm


def compute_analytic_first_order_lag_state(
    initial_position_meters: float,
    initial_velocity_mps: float,
    commanded_velocity_mps: float,
    acceleration_time_constant_seconds: float,
    elapsed_seconds: float,
) -> tuple[float, float]:
    """Closed-form solution of the unclamped model, for the validation tier.

    Deliberately kept here next to the integrator so the two cannot drift apart,
    and deliberately *not* used by the integrator, so the test compares two
    independent derivations rather than one implementation against itself.
    """
    decay = math.exp(-elapsed_seconds / acceleration_time_constant_seconds)
    velocity_mps = commanded_velocity_mps + (initial_velocity_mps - commanded_velocity_mps) * decay
    position_meters = (
        initial_position_meters
        + commanded_velocity_mps * elapsed_seconds
        + (initial_velocity_mps - commanded_velocity_mps)
        * acceleration_time_constant_seconds
        * (1.0 - decay)
    )
    return position_meters, velocity_mps
