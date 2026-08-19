"""
Setting any parameters here, to avoid spaghetti code
"""

from numpy import deg2rad 
from dataclasses import dataclass, field
from typing import List

@dataclass
class EnvConfig:

    # Observation history
    frame_stack = 5
    vx_max = 0.2
    vy_max = 0.2
    yaw_rate_max = 3.14 # rad/s. So half a revolution per second
    poll_frequency = 200 # Hz
    torque_scaling = 0.065 # Nm
    still_proportion = 0.4 # Proportion for which the target will be [0, 0, 0] for training staying still
    steps_until_resample = 200 # Steps taken by the env until new desired velocities are set
    max_steps = 4000 # maximum amount of steps in an episode (seconds of simulation = max_steps / poll_frequency)

    w1, w2 = 0.7, 0.3 # Weights for the reward computation, sum must equal to 1
    max_tilt = deg2rad(35) # maximum allowable tilt measured from the z axis in degrees
    q_vel_sanity_limit = 3.0 # maximum allowed speed for qvel
    acceptable_lin_vel_error = 0.05 # Assuming the maximum desired velocity is 0.2 m/s 
    acceptable_yaw_rate_error = 0.5 # Assuming the maximum desired yaw rate is 3.14 rad/s

    max_lqr_shove = 0.6 # N, this force applied at 0.4m for 0.05s was tolerated by the LQR controller, 70% of this is used for the disturbances
    shove_length = 0.4 # m the length at which the disturbance shove is applied (taken from the pole body origin)
    max_init_tilt = deg2rad(5) # Max tilt randomization when initializing the robot, comparable to how it would be in real 
    gyro_normalization_constant = 1.0 # 98th percentile of LQR test on the gyro values TODO
    flow_count_size = 0.0254 / 16000 # meters per count of the optical flow sensor PMW3389  (1 inch in meters / CPI of sensor)
    flow_scale = 1.0 # 98th percentile of LQR test on the flow values TODO

    # Using utils/sensor_placement.py, the sensors were placed. The angle chosen for their mounts in this case was alpha = 35 degrees,
    # which gives: r_s_a = [ball_radius * cos(alpha), 0.0, ball_radius * sin(alpha)]
    #              r_s_b = r_s_a rotated 120 degrees about Z
    alpha_sensor = np.deg2rad(35)
    ball_radius = 0.032 # meters
    r_s_a = np.array([ball_radius * np.cos(alpha_sensor), 0.0, ball_radius * np.sin(alpha_sensor)]) # Position vector from ball center to surface seen by sensor
    r_s_b = np.array([0.03, 0.01, 0.01])



ENV_PARAMS = EnvConfig()