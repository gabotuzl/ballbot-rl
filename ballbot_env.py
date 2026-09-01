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

from config.env_config import ENV_PARAMS


class BallbotEnv(Env):
    def __init__(self, eval_mode=False, perturbations=True, target_resampling=True, privileged=False, eval_seed_base=10_000, n_eval_episodes=20):
        super().__init__()

        # Creating model and data
        self.model = mujoco.MjModel.from_xml_path(f"{ENV_PARAMS.system_xml}")
        self.data = mujoco.MjData(self.model)
        self.model.opt.tolerance = ENV_PARAMS.model_tolerance
        self.model.opt.iterations = ENV_PARAMS.model_iterations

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
        self.state = np.zeros(self.obs_size)
        self.max_shove = 0.70 * ENV_PARAMS.max_lqr_shove # 70% of shove force (@ 0.4m) manageable by the LQR controller, will be used for disturbing the system
        self.shove_length = ENV_PARAMS.shove_length
        self.pole_id = self.model.body("pole").id # used for the shove application
        self.flow_residual = np.zeros(4) # Residuals for flow sensors initialized
        self._cache_nominals() # Sets up the nominals for the dynamics randomization, so that their values don't drift forever

        # Initializing counters
        self.step_count = 0
        self.resample_steps = 0
        self.push_steps_counter = 0
        self.push_steps = -1 # Initializing low so that push is not given at initial steps
        self.steps_until_push = 200 # Initial 1s before getting the first push/shove, will be random afterwards
        self.steps_until_resample = 400 # Initial 2s before resampling target, will be random afterwards


        # Setting up flags
        self.privileged = privileged
        self.eval_mode = eval_mode
        self.perturbations = perturbations
        self.target_resampling = target_resampling

        self.eval_seed_base = eval_seed_base
        self.n_eval_episodes = n_eval_episodes
        self._eval_episode = -1           # first reset increments to 0
        self._dr_rng = np.random.default_rng(eval_seed_base)   # so _randomize_dynamics is safe if called early

        self.n_substeps = int(round((1.0/ENV_PARAMS.poll_frequency) / self.model.opt.timestep))
        assert abs(self.n_substeps * self.model.opt.timestep - 1.0/ENV_PARAMS.poll_frequency) < 1e-9
        self.dt = self.n_substeps * self.model.opt.timestep
        
        # Setting up observation space     
        n = ENV_PARAMS.frame_stack * self.obs_size
        low  = np.full(n, -ENV_PARAMS.obs_clip, dtype=np.float32)
        high = np.full(n,  ENV_PARAMS.obs_clip, dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        # Will get scaled in step()
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.previous_action = np.zeros(3)

        # Computing the k-values for reward computation
        # As an anchor: k = ln(2) / e_half^2, so that exp(-k*e^2) = 0.5 -> e being the error at acceptable but not good
        self.k_lin_vel = np.log(2) / (ENV_PARAMS.acceptable_lin_vel_error)**2
        self.k_yaw = np.log(2) / (ENV_PARAMS.acceptable_yaw_rate_error)**2
        self.k_tilt = np.log(2) / (np.deg2rad(10)) ** 2 # This one doesn't have an ENV_PARAM because it's not something to modify
        self.w1, self.w2, self.w3 = ENV_PARAMS.w1, ENV_PARAMS.w2, ENV_PARAMS.w3

        # Getting the t1 and t2 vectors which are the orthonormal unit vectors perpendicular to r_s, which is the unit vector that describes the
        # position of the optical flow sensor w.r.t the center of the ball. These are used when processing simulated optical flow sensor data
        self.sensor_r = [ENV_PARAMS.r_s_a, ENV_PARAMS.r_s_b]          # chassis frame, |r| = R_ball
        self.sensor_basis = []
        for r in self.sensor_r:
            r_hat = r / np.linalg.norm(r)
            seed = np.array([0.,0.,1.]) if abs(r_hat[2]) < 0.9 else np.array([1.,0.,0.])
            t1 = np.cross(r_hat, seed); t1 /= np.linalg.norm(t1)
            t2 = np.cross(r_hat, t1)
            self.sensor_basis.append((t1, t2))

        if self.privileged:
            self.torque_gain = 1
            self.gyro_bias = 0
            self.flow_gain = 1
            self.latency_steps = 0

    def _cache_nominals(self):
        self._nom_body_mass    = self.model.body_mass.copy()
        self._nom_body_ipos    = self.model.body_ipos.copy()     # CoM in body frame
        self._nom_body_inertia = self.model.body_inertia.copy()
        self._nom_geom_friction = self.model.geom_friction.copy()
        self._nom_dof_damping  = self.model.dof_damping.copy()
    
        self._pole_id = self.model.body('pole').id
        self._ball_id = self.model.body('ball').id
 
        # Latency buffer. Holds raw (unstacked) states, newest last.
        self._obs_buffer = []

    def _sensor_data(self, sensor_name):
        s = self.model.sensor(sensor_name)
        return self.data.sensordata[s.adr[0] : s.adr[0] + s.dim[0]]

    def _get_normalized_obs(self, g_body, gyro, action, desired_velocities):

        # g_body and action are already in [-1, 1]

        GYRO_NORM = np.array([ENV_PARAMS.gyro_normalization_constant,
                              ENV_PARAMS.gyro_normalization_constant,
                              ENV_PARAMS.gyro_yaw_normalization_constant])
        norm_gyro = gyro / GYRO_NORM
        
        norm_desired_velocities = desired_velocities / np.array((ENV_PARAMS.vx_max, ENV_PARAMS.vy_max, ENV_PARAMS.yaw_rate_max))

        # To simulate the reading of deltas from optical flow sensors, this will be derived from the ground-truth data:
        omega_rel = self.data.joint("drive").qvel   # 3 values
        flow = []
        for r, (t1, t2) in zip(self.sensor_r, self.sensor_basis):
            v = np.cross(omega_rel, r)
            flow.extend([v @ t1, v @ t2])
        flow = np.array(flow) * self.flow_gain          # 4 values, with some gain which is randomized
        # quantize in counts, physical fidelity lives here
        total = self.flow_residual + flow * self.dt
        counts = np.round(total / ENV_PARAMS.flow_count_size)
        self.flow_residual = total - counts * ENV_PARAMS.flow_count_size
        # back to m/s
        flow_meas = counts * ENV_PARAMS.flow_count_size / self.dt
        # normalize for obs
        obs_flow = flow_meas / ENV_PARAMS.flow_scale


        # Privileged data for debugging
        omega_rel = self.data.joint("drive").qvel
        flow = []
        for r, (t1, t2) in zip(self.sensor_r, self.sensor_basis):
            v = np.cross(omega_rel, r)
            flow.extend([v @ t1, v @ t2])
        obs_flow = np.array(flow) / ENV_PARAMS.flow_scale


        obs = np.concatenate((g_body, action, norm_gyro, obs_flow, norm_desired_velocities))

        return np.clip(obs, -ENV_PARAMS.obs_clip, ENV_PARAMS.obs_clip)        

    def _get_state(self):
        # Reading gyro and accelerometer and adding noise
        gyro_raw = self._sensor_data("imu_gyro") 
        acc_raw = self._sensor_data("imu_acc")
        gyro = self._noisy_gyro(gyro_raw)      # bias + noise
        acc  = self._noisy_accel(acc_raw)

        # Sensor fusion to get gravity attitude
        self.q = self.mahony.updateIMU(self.q, gyr=gyro, acc=acc)
        g_body = -q2R(self.q)[2,:] # Takes the rotation vector of the Z axis, which tells orientation of the pole (bounded in [-1, 1], also unitless so no normalization)

        # Privileged data for debugging
        if self.privileged:
            Rp = self.data.body("pole").xmat.reshape(3, 3)   # body -> world
            g_body = -Rp[2, :]

            gyro = self.data.joint('root').qvel[3:6]


        self.diverged = not np.isfinite(self.data.qpos).all() \
        or not np.isfinite(self.data.qvel).all() \
        or np.abs(self.data.qvel).max() > ENV_PARAMS.q_vel_sanity_limit

        w, x, y, z = self.data.joint('root').qpos[3:7] 
        self.cos_tilt = 1.0 - 2.0 * (x*x + y*y) # Z component of the Z axis of the body frame of the pole.
        self.fell = self.cos_tilt < np.cos(ENV_PARAMS.max_tilt)

        if self.diverged or self.fell:
            return np.zeros(self.obs_size)
        else:
            normalized_obs = self._get_normalized_obs(g_body, gyro, self.action, self.desired_velocities)

        return normalized_obs

    def _heading(self):
        Rp = self.data.body("pole").xmat.reshape(3, 3)
        return np.arctan2(Rp[1, 0], Rp[0, 0])          # psi

    def _body_vel(self):
        psi = self._heading()
        c, s = np.cos(psi), np.sin(psi)
        v = self.data.joint("root").qvel[0:2]
        return np.array([ c*v[0] + s*v[1],
                        -s*v[0] + c*v[1]])

    def _get_errors(self):

        # XY velocities, and yaw rate 
        lin_vels = self._body_vel()
        yaw_rate = self.data.joint('root').qvel[5]

        # Calculating errors
        linvel_err = (lin_vels - self.desired_velocities[0:2])**2
        r_lin_vel = np.exp(-self.k_lin_vel * np.sum(linvel_err))
        r_yaw = np.exp(-self.k_yaw * (yaw_rate - self.desired_velocities[2])**2)

        tilt = np.arccos(np.clip(self.cos_tilt, -1.0, 1.0))
        r_tilt = np.exp(-self.k_tilt * tilt**2)

        return r_lin_vel, r_yaw, r_tilt

    def _get_reward(self):
        # Must use ground-truth values to give rewards
        # Reward/penalization for tilt is not included, because the episode termination already stunts return for falling

        reward = 0.0

        r_lin_vel, r_yaw, r_tilt = self._get_errors()


        reward += (self.w1 * r_lin_vel) + (self.w2 * r_yaw) + (self.w3 * r_tilt)
        
        components = {
            'r_lin_vel': r_lin_vel,
            'r_yaw': r_yaw,
            'r_tilt': r_tilt
        }

        return reward, components

    def _randomize_dynamics(self):
        rng = self._dr_rng
    
        # --- mass -------------------------------------------------------------
        self.model.body_mass[self._pole_id] = (
            self._nom_body_mass[self._pole_id] * rng.uniform(0.9, 1.1)
        )
    
        # --- centre of mass ---------------------------------------------------
        # This is the parameter the whole study is about. Range is centered based on CAD model #TODO
        ipos = self._nom_body_ipos[self._pole_id].copy()
        ipos[0] += rng.uniform(-0.005, 0.005)      # lateral offset, m
        ipos[1] += rng.uniform(-0.005, 0.005)
        ipos[2] *= rng.uniform(0.85, 1.15)         # height
        self.model.body_ipos[self._pole_id] = ipos
    
        # --- inertia ----------------------------------------------------------
        self.model.body_inertia[self._pole_id] = (
            self._nom_body_inertia[self._pole_id] * rng.uniform(0.8, 1.2, size=3)
        )
    
        # --- contact friction -------------------------------------------------
        # Torsional friction (index 1) is the one yaw tracking depends on.
        self.model.geom_friction[:] = (
            self._nom_geom_friction * rng.uniform(0.7, 1.3)
        )
    
        # --- actuator ---------------------------------------------------------
        # Gear tolerance, battery sag, driver drop. Applied in step().
        self.torque_gain = rng.uniform(
            1.0 - ENV_PARAMS.torque_scaling_jitter,
            1.0 + ENV_PARAMS.torque_scaling_jitter,
        )
    
        # --- sensor systematics ----------------------------------------------
        # Residual gyro bias AFTER startup calibration, so an order of magnitude
        # below the datasheet's raw bias. Yaw is the axis Mahony cannot correct.
        self.gyro_bias = rng.normal(0.0, ENV_PARAMS.gyro_bias_sigma, size=3)
    
        # Standoff error, lens tolerance, CPI calibration. One gain per sensor,
        # shared by that sensor's two channels.
        g = rng.uniform(1.0 - ENV_PARAMS.flow_gain_jitter,
                        1.0 + ENV_PARAMS.flow_gain_jitter, size=2)
        self.flow_gain = np.repeat(g, 2)            # [a, a, b, b]
    
        # --- latency ----------------------------------------------------------
        self.latency_steps = int(rng.integers(0, ENV_PARAMS.max_latency_steps + 1))

    def _noisy_gyro(self, gyro):
        """rad/s in, rad/s out. sigma from the BMI270 datasheet: noise density
        times sqrt(bandwidth)."""
        return gyro + self.gyro_bias + self.np_random.normal(
            0.0, ENV_PARAMS.gyro_noise_sigma, size=3
        )
    
    
    def _noisy_accel(self, acc):
        """m/s^2. Feeds Mahony, so its error propagates into the attitude
        estimate rather than straight into the obs."""
        return acc + self.np_random.normal(
            0.0, ENV_PARAMS.accel_noise_sigma, size=3 
        )
    
    
    def _flow_channels(self, omega_rel):
        """Gain applies to the true surface velocity, before quantization: a
        standoff error changes counts-per-mm, so the sensor reports scaled counts.
        Quantizing first and scaling after would put it on the wrong side."""
        flow = []
        for r, (t1, t2) in zip(self.sensor_r, self.sensor_basis):
            v = np.cross(omega_rel, r)
            flow.extend([v @ t1, v @ t2])
        flow = np.array(flow) * self.flow_gain
    
        # Residual accumulator, so sub-count motion is not lost.
        total = self.flow_residual + flow * self.dt
        counts = np.round(total / ENV_PARAMS.flow_count_size)
        self.flow_residual = total - counts * ENV_PARAMS.flow_count_size
    
        return counts * ENV_PARAMS.flow_count_size / self.dt

    def _delayed_state(self, state):
        """Push the newest state, return one from `latency_steps` ago.
    
        Models the whole pipeline at once: SPI transfer, filter lag, control
        loop scheduling. Individual per-sensor delays would be more faithful
        but you cannot measure them separately on hardware anyway.
        """
        self._obs_buffer.append(state)
        if len(self._obs_buffer) > ENV_PARAMS.max_latency_steps + 1:
            self._obs_buffer.pop(0)
    
        idx = max(0, len(self._obs_buffer) - 1 - self.latency_steps)
        return self._obs_buffer[idx]
 
 
    def _reset_latency_buffer(self, state):
        """Fill with the initial state so early steps are not reading zeros."""
        self._obs_buffer = [state] * (ENV_PARAMS.max_latency_steps + 1)

    def _target_sample(self):
        # Setting next target, sometimes a zero velocity target will be used to train for staying still as well
        if self.np_random.uniform(0.0, 1.0) > ENV_PARAMS.still_proportion: # Using Gymnasium's per-env NumPy random generator
            self.desired_velocities = np.array([
                self.np_random.uniform(-ENV_PARAMS.vx_max, ENV_PARAMS.vx_max),
                self.np_random.uniform(-ENV_PARAMS.vy_max, ENV_PARAMS.vy_max),
                self.np_random.uniform(-ENV_PARAMS.yaw_rate_max, ENV_PARAMS.yaw_rate_max)
            ])
        else: 
            self.desired_velocities = np.zeros(3)

    def _sample_shove(self):
        # Shoves the pole of the robot to introduce disturbances to the system
        theta = self.np_random.uniform(0, 2*np.pi)
        sampled_force = self.np_random.uniform(0, self.max_shove)

        force_vector = sampled_force * np.array([np.cos(theta), np.sin(theta), 0.0])

        return force_vector

    def step(self, action):
        terminated = False
        truncated = False

        info = {
        'reward components': None,
        'last frame': None,
        'current vels': None,
        'shoved': False,
        'diverged': False,
        'fell': False,
        'target': self.desired_velocities,
        'truncated': False,
        'action rate': None
        }

        self.action = action
        self.scaled_action = action * ENV_PARAMS.torque_scaling * self.torque_gain
        self.data.ctrl[:] = self.scaled_action

        for _ in range(self.n_substeps): 
            self.data.xfrc_applied[self.pole_id, :] = 0.0
            # Applies the push/shove torque on the robot's pole
            if self.push_steps_counter <= self.push_steps and self.perturbations == True:
                Rp = self.data.body("pole").xmat.reshape(3, 3)
                r  = Rp[:, 2] * self.shove_length

                # data.xfrc_applied[pole_id, :3] = push
                self.data.xfrc_applied[self.pole_id, 3:] = np.cross(r, self.push_force)
                self.push_steps_counter += 1
                info['shoved'] = True
            
            mujoco.mj_step(self.model, self.data)
            

        raw_state = self._get_state()
        self.state = self._delayed_state(raw_state)

        # Fell over or NaN found or qvel is above acceptable limit
        if self.fell or self.diverged:
            reward = -1
            terminated = True
            info['last frame'] = self.frame_stack[-1]
            info["diverged"] = self.diverged
            info['fell'] = self.fell
            return self.frame_stack.flatten(), reward, terminated, truncated, info 

        # Pole is still within acceptable range and no NaN's
        self.frame_stack = np.vstack((self.frame_stack[1:], self.state)) # Adds new state at -1 and removes oldest at 0

        reward, components = self._get_reward()

        self.step_count += 1
        self.resample_steps += 1
        self.steps_until_push -= 1

        # Resampling the target velocities to simulate change of direction by user
        if self.resample_steps >= self.steps_until_resample and self.target_resampling == True:
            self._target_sample()
            self.resample_steps = 0
            self.steps_until_resample = self.np_random.integers(100, 800) # between 0.5 and 4s 

        # Simulating a push/shove of the robot, better robustness
        if self.steps_until_push <= 0 and self.perturbations == True:
            self.push_force = self._sample_shove() 
            self.push_steps = self.np_random.integers(4, 20)            # 20-100 ms
            self.steps_until_push = self.np_random.integers(200, 800)   # 1-4 s
            self.push_steps_counter = 0

        truncated = self.step_count > ENV_PARAMS.max_steps

        info['reward components'] = components,
        info['last frame'] = self.frame_stack[-1]
        info['current vels'] = self.data.qvel.copy()
        info['truncated'] = truncated
        info['action rate'] = np.linalg.norm(self.previous_action - action)
        
        self.previous_action = action

        return self.frame_stack.flatten(), reward, terminated, truncated, info 
        
    
    def render(self):
        pass


    def reset(self, seed=None):
        super().reset(seed=seed)

        # Initializing the Mahony sensor fusion filter for the IMU
        self.mahony = Mahony(frequency=200.0, k_P=1.0, k_I=0.3)

        # Reset the system's data
        mujoco.mj_resetData(self.model, self.data)

        # Setting new target
        self._target_sample()

        # Random tilt direction in the horizontal plane (this is what would happen in reality when initializing the robot)
        phi  = self.np_random.uniform(0, 2*np.pi)
        axis = np.array([np.cos(phi), np.sin(phi), 0.0])

        # tilt magnitude
        theta = self.np_random.uniform(0, ENV_PARAMS.max_init_tilt)

        q = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q, axis, theta)
        self.data.joint('root').qpos[3:7] = q

        # Randomizing the system's parameters to increase robustness
        # If eval_mode is true, then the dynamics randomization is set and repeated, just to have reproducibility in evaluation
        if self.eval_mode == True:
            self._eval_episode = (self._eval_episode + 1) % self.n_eval_episodes
            self._dr_rng = np.random.default_rng(self.eval_seed_base + self._eval_episode)
        else:
            self._dr_rng = self.np_random

        # self._randomize_dynamics()

        self.action = np.zeros(3)

        # Forward pass and get state
        mujoco.mj_forward(self.model, self.data)
        acc0 = self._sensor_data('imu_acc')
        self.q = acc2q(acc0) # Initialize attitude from gravity
        self.state = self._get_state()
        self._reset_latency_buffer(self.state) # Fills up the 

        self.frame_stack = np.zeros((ENV_PARAMS.frame_stack, self.obs_size))  # Resets frame_stack
        self.frame_stack = np.vstack((self.frame_stack[1:], self.state)) # Adds new state at -1 and removes oldest at 0


        # Resetting counters
        self.step_count = 0
        self.resample_steps = 0
        self.push_steps_counter = 0
        self.push_steps = -1 # Initializing low so that push is not given at initial steps
        self.steps_until_push = 200 # Initial 1s before getting the first push/shove, will be random afterwards
        self.steps_until_resample = 400 # Initial 2s before resampling target, will be random afterwards
        
        self.flow_residual[:] = 0
        self.previous_action[:] = 0

        self.diverged = False


        info = {}

        return self.frame_stack.flatten(), info



