"""
Setting any env parameters here, to avoid spaghetti code
"""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np


def _rot_z(theta: float) -> np.ndarray:
    """Rotation matrix about the Z axis."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0],
                     [s,  c, 0.0],
                     [0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class EnvConfig:

    system_xml: ClassVar[str] = 'ball.xml'

    model_tolerance = 1e-12
    model_iterations = 200

    # Observation history
    frame_stack: ClassVar[int] = 5
    vx_max: ClassVar[float] = 0.2
    vy_max: ClassVar[float] = 0.2
    yaw_rate_max: ClassVar[float] = 3.14        # rad/s. So half a revolution per second
    poll_frequency: ClassVar[int] = 200         # Hz
    torque_scaling: ClassVar[float] = 0.065     # Nm
    still_proportion: ClassVar[float] = 1.0     # Proportion for which the target will be [0, 0, 0] for training staying still
    steps_until_resample: ClassVar[int] = 200   # Steps taken by the env until new desired velocities are set
    max_steps: ClassVar[int] = 4000             # maximum amount of steps in an episode (seconds of simulation = max_steps / poll_frequency)
    obs_clip: ClassVar[float] = 5.0             # Clipping the normalized obs 

    w1: ClassVar[float] = 0.45                   # Weights for the reward computation, sum must equal to 1
    w2: ClassVar[float] = 0.15
    w3: ClassVar[float] = 0.4
    max_tilt: ClassVar[float] = np.deg2rad(35)  # maximum allowable tilt measured from the z axis 
    q_vel_sanity_limit: ClassVar[float] = 100.0 # maximum allowed speed for qvel
    acceptable_lin_vel_error: ClassVar[float] = 0.05    # Assuming the maximum desired velocity is 0.2 m/s
    acceptable_yaw_rate_error: ClassVar[float] = 0.5    # Assuming the maximum desired yaw rate is 3.14 rad/s

    max_lqr_shove: ClassVar[float] = 0.6        # N, this force applied at 0.4m for 0.05s was tolerated by the LQR controller, 70% of this is used for the disturbances
    shove_length: ClassVar[float] = 0.4         # m the length at which the disturbance shove is applied (taken from the pole body origin)
    max_init_tilt: ClassVar[float] = np.deg2rad(5)      # Max tilt randomization when initializing the robot, comparable to how it would be in real
    gyro_normalization_constant: ClassVar[float] = 0.25  # 98th percentile of LQR test on the gyro values (0.20 max, and rounded up to 0.25)
    gyro_yaw_normalization_constant: ClassVar[float] = 3.6 # Rounded up from the yaw_rate_max (from 3.14 * 1.15 = 3.6)
    flow_count_size: ClassVar[float] = 0.0254 / 16000   # meters per count of the optical flow sensor PMW3389  (1 inch in meters / CPI of sensor)
    flow_scale: ClassVar[float] = 0.20           # 98th percentile of LQR test on the flow values (0.1588 max, rounded up to 0.20)

    # Using utils/sensor_placement.py, the sensors were placed. The angle chosen for their mounts in this case was alpha = 35 degrees,
    # which gives: r_s_a = [ball_radius * cos(alpha), 0.0, ball_radius * sin(alpha)]
    #              r_s_b = r_s_a rotated 120 degrees about Z
    alpha_sensor: ClassVar[float] = np.deg2rad(35)
    ball_radius: ClassVar[float] = 0.032        # meters
    # Position vector from ball center to surface seen by sensor
    r_s_a: ClassVar[np.ndarray] = np.array([ball_radius * np.cos(alpha_sensor),
                                            0.0,
                                            ball_radius * np.sin(alpha_sensor)])
    r_s_b: ClassVar[np.ndarray] = _rot_z(2.0 * np.pi / 3.0) @ r_s_a

    # Noise and randomization
    # --- sensor noise, from the BMI270 datasheet -------------------------
    # gyro:  0.008 dps/sqrt(Hz) * sqrt(100 Hz) = 0.08 dps
    gyro_noise_sigma: ClassVar[float] = 0.0014      # rad/s
    # accel: 160 ug/sqrt(Hz) * sqrt(100 Hz) = 1.6 mg
    accel_noise_sigma: ClassVar[float] = 0.016      # m/s^2
    # Residual bias after startup calibration. Raw zero-rate offset is
    # +-0.5 dps, but thermal drift at 0.02 dps/K over a 15 K warm-up from
    # the motors dominates what calibration leaves behind.
    gyro_bias_sigma: ClassVar[float] = 0.003        # rad/s
    max_latency_steps: ClassVar[int] = 2            # 0-10 ms at 200 Hz
    torque_scaling_jitter: ClassVar[float] = 0.15   # +- 15% gain jitter
    flow_gain_jitter: ClassVar[float] = 0.15        # +- 15% gain jitter
 


ENV_PARAMS = EnvConfig()