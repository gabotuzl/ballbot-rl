"""
Setting any parameters here, to avoid spaghetti code
"""

from numpy import deg2rad 
from dataclasses import dataclass, field
from typing import List

@dataclass
class EnvConfig:
    # Workspace / target sampling
    x_variation: float = 0.1
    y_variation: float = 0.1
    z_variation: float = 0.1
    num_timesteps_per_step: int = 800   # simulation substeps per RL step (ms of learn step/ dt) in this cas 24ms of RL step and dt=3e-5
    episode_time: float = 6.0 #CHANGED HERE

    # Observation history
    frame_stack = 5
    vx_max = 0.1
    vy_max = 0.1
    yaw_rate_max = 3.14 # rad/s. So half a revolution per second
    poll_frequency = 200 # Hz
    torque_scaling = 0.065 # Nm
    still_proportion = 0.4 # Proportion for which the target will be [0, 0, 0] for training staying still
    steps_until_resample = 200 # Steps taken by the env until new desired velocities are set
    max_steps = 4000 # maximum amount of steps in an episode (seconds of simulation = max_steps / poll_frequency)

    w1, w2 = 0.7, 0.3 # Weights for the reward computation, sum must equal to 1
    max_tilt = deg2rad(35) # maximum allowable tilt measured from the z axis in degrees
    q_vel_sanity_limit = 3.0 # maximum allowed speed for qvel
    vels_k_factor = 0.1 # Factor used to scale velocities error to compute reward
    acceptable_lin_vel_error = 0.05 # Assuming the maximum desired velocity is 0.1 m/s
    acceptable_yaw_rate_error = 1.5 # Assuming the maximum desired yaw rate is 3.14 rad/s

    max_init_tilt = deg2rad(5) # Max tilt randomization when initializing the robot, comparable to how it would be in real 
    gyro_normalization_constant = 1234 # 98th percentile of LQR test on the gyro values TODO
    flow_count_size = 12000 # CPI of the optical flow sensor TODO 
    flow_scale = 1.0 # 98th percentile of LQR test on the flow values TODO
    r_s_a = np.array([0.03, 0.01, 0.01]) # TODO verify
    r_s_a = np.array([0.03, 0.01, 0.01]) # TODO verify



ENV_PARAMS = EnvConfig()