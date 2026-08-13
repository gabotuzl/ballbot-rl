import numpy as np 
import random
import time

from gymnasium import Env, spaces
from gymnasium.spaces import Discrete, Box

from ahrs.filters import Mahony
from ahrs.common.orientation import acc2q, q2R
from ahrs import Quaternion

import mujoco
import mujoco.viewer
import matplotlib.pyplot as plt


class ballbot_env(Env):
    def __init__(self):
        super().__init__()

        # Creating model and data
        self.model = mujoco.MjModel.from_xml_path("ball.xml")
        self.data = mujoco.MjData(self.model)

        # Observation space (will be 5x frame stacked)
        # - Mahony filter gravity attitude from fusing accelerometer and gyro in IMU data (3 values)
        # - IMU gyro data (3 values)
        # - XY deltas of 2 optical flow sensors (4 values)
        # - Joint torques (XYZ on ball joint) (3 values)
        # - Desired [vx, vy, yaw] (3 values)

        # Obs will be frame stacked
        self.obs_size = 3 + 3 + 4 + 3 + 3

        # Setting up counters, summers, and state variables
        self.frame_stack = np.zeros((ENV_PARAMS.frame_stack, self.obs_size))
        self.state = np.zeros(obs_size)
        self.step_count = 0
        self.resample_steps = 0
        self.steps_until_resample = 2000 # Initial 2s before resampling target, will be random afterwards
        
        # Setting up observation space      TODO (Get bounds from the sensors themselves)
        low  = np.full(obs_size, -np.inf, dtype=np.float32)
        high = np.full(obs_size,  np.inf, dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(np.size(self.frame_stack),), dtype=np.float32)

        # Will get scaled in step()
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        # Computing the k-values for reward computation
        # As an anchor: k = ln(2) / e_half^2, so that exp(-k*e^2) = 0.5 -> e being the error at acceptable but not good
        # TODO set these up
        self.k_lin_vel
        self.k_yaw

    def _sensor_data(self, sensor_name):
        s = self.model.sensor(sensor_name)
        return self.data.sensordata[s.adr[0] : s.adr[0] + s.dim[0]]

    def _get_state(self):

        gyro = self._sensor_data("imu_gyro") # TODO verify units in radians for gyro TODO VERIFY gyro bias in real IMU 
        acc = self._sensor_data("imu_acc")

        self.q = self.mahony.updateIMU(self.q, gyr=gyro, acc=acc)
        g_body = - q2R(self.q)[2,:] # Takes the rotation vector of the Z axis, which tells orientation of the pole (bounded in [-1, 1], also unitless so no normalization)
        # deltas = 
        action = self.action
        desired_velocities = self.desired_velocities


        self.diverged = not np.isfinite(self.data.qpos).all() \
        or not np.isfinite(self.data.qvel).all() \
        or np.abs(self.data.qvel).max() > ENV_PARAMS.q_vel_sanity_limit

        w, x, y, z = self.data.body('pole').qpos[3:7] # TODO Do this flag correctly
        cos_tilt = 1.0 - 2.0 * (x*x + y*y) # Z component of the Z axis of the body frame of the pole.
        self.fell = cos_tilt < np.cos(ENV_PARAMS.max_tilt)

        # TODO add noise in observations
        # TODO add deltas in the MJCF sensors
        # TODO add normalization for observations

        return np.concatenate(g_body, gyro, deltas, action, desired_velocities)
    
    def _get_velocities(self):

        qvels = self.data.body('ball').qvel

        return np.array([qvels[0], qvels[1], qvels[5]])

    def _get_reward(self):
        # Must use ground-truth values to give rewards
        # Reward/penalization for tilt is not included, because the episode termination already stunts return for falling

        reward = 0.0

        # Highest importance is that the desired velocities are met
        self.vels = _get_velocities()
        vels_error = (self.vels - self.desired_velocities) ** 2
        reward += np.exp(-ENV_PARAMS.vels_k_factor * vels_error) # TODO Change this to the one Claude suggested

        # Tilt is within the acceptable range 
        # TODO find out about this, because tilt range could change based on where the CoM is because desired velocities might need more/less tilt
        # TODO Sensor fusion with gyro and accelerometer for the tilt estimation?

        return reward

    def _randomize_dynamics(self):
        # TODO build this
        pass

    def _target_sample(self):
        # Setting next target, sometimes a zero velocity target will be used to train for staying still as well
        if self.np_random.uniform(0.0, 1.0) > ENV_PARAMS.still_proportion: # Using Gymnasium's per-env NumPy random generator
            self.desired_velocities = np.array([
                np.random.uniform(-ENV_PARAMS.vx_max, ENV_PARAMS.vx_max),
                np.random.uniform(-ENV_PARAMS.vy_max, ENV_PARAMS.vy_max),
                np.random.uniform(-ENV_PARAMS.yaw_max, ENV_PARAMS.yaw_max)
            ])
        else: 
            self.desired_velocities = np.zeros(3)

    def step(self, action):
        self.action = action
        self.scaled_action = action * ENV_PARAMS.torque_scaling # TODO find the right scaling for torque, since action is [-1, 1]
        self.data.ctrl[:] = self.scaled_action

        for _ in range(int(round((1.0/ENV_PARAMS.poll_frequency) / self.model.opt.timestep))): # Units in ms
            mujoco.mj_step(self.model, self.data)

        self.state = self._get_state()

        # Fell over or NaN found or qvel is above acceptable limit
        if self.fell or self.diverged:
            terminated = True
            info["diverged"] = diverged
            return self.frame_stack.flatten(), reward, terminated, truncated, info 

        # Pole is still within acceptable range and no NaN's
        self.frame_stack = np.vstack((self.frame_stack[1:], self.state)) # Adds new state at -1 and removes oldest at 0

        reward = self._get_reward()

        self.step_count += 1
        self.resample_steps += 1

        if self.resample_steps >= self.steps_until_resample:
            self._target_sample()
            self.resample_steps = 0
            self.steps_until_resample = self.np_random.uniform(500, 4000) # between 0.5 and 4s 

        truncated = self.step_count > ENV_PARAMS.max_steps

        info = {'current vels': self.vels}

        # TODO Set up mid-episode disturbances with data.qfrc_applied to drive robot to off-nominal states during the episode (push-recovery robustness)

        return self.frame_stack.flatten(), reward, terminated, truncated, info 
        
    
    def render(self):
        pass


    def reset(self, seed=None):
        # TODO Set the randomization of the system's variables as well.
        super().reset(seed=seed)

        # Initializing the Mahony sensor fusion filter for the IMU
        self.mahony = Mahony(frequency=200.0, k_P=1.0, k_I=0.3)

        # Reset the system's data
        mujoco.mj_resetData(self.model, self.data)

        # Setting new target
        self._target_sample()

        # TODO Set the initial position to be in the region of +- 5 degerees (this is what would happen in reality when initializing the robot)
        self.data.joint('root').qpos[3:7] # TODO

        # TODO Set the system parameters (mass, CoM, inertia, friction, motor gain, latency, sensor noise, torque_scaling, gyro bias residual (10# of raw bias))
        # make sure that it is sampled from stored nominals, instead of current values. To avoid drifting
        self._randomize_dynamics()

        self.action = np.zeros(3)

        # Forward pass and get state
        mujoco.mj_forward(self.model, self.data)
        acc0 = self._sensor_data('imu_acc')
        self.q = acc2q(acc0) # Initialize attitude from gravity
        self.state = self._get_state()

        self.frame_stack = np.zeros((ENV_PARAMS.frame_stack, self.obs_size))  # Resets frame_stack
        self.frame_stack = np.vstack((self.frame_stack[1:], self.state)) # Adds new state at -1 and removes oldest at 0
        self.step_count = 0
        self.diverged = False


        info = {'Env reset'}

        return self.frame_stack, info

