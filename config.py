"""
Setting any parameters here, to avoid spaghetti code
"""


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
    yaw_max = 0.1 # Find out from the 
    poll_frequency = 200 # Hz
    torque_scaling = 0.065 # Nm
    still_proportion = 0.4 # Proportion for which the target will be [0, 0, 0] for training staying still
    vels_k_factor = 0.1 # Factor used to scale velocities error to compute reward
    steps_until_resample = 200 # Steps taken by the env until new desired velocities are set
    q_vel_sanity_limit = 3.0 # maximum allowed speed for qvel
    max_tilt = 35 # maximum allowable tilt measured from the z axis in degrees
    max_steps = 4000 # maximum amount of steps in an episode (seconds of simulation = max_steps / poll_frequency)

@dataclass(frozen=True)
class RodParams:
    n_elements: int = 100                   # Number of elements
    base_length: float = 0.25               # Original length of rod (m)
    base_radius: float = 0.011 / 2          # Original radius of rod (m)
    density: float = 997.7                  # Density of rod (kg/m^3)
    youngs_modulus: float = 3.0e6           # Elastic Modulus (Pa)
    shear_modulus: float = 2.0e6            # Shear Modulus (Pa)
    direction: tuple = (1.0, 0.0, 0.0)      # Direction the rod extends
    normal: tuple = (0.0, 0.0, 1.0)         # Normal vector of rod
    start: tuple = (0.0, 0.0, 0.0)          # Starting position of first node in rod
    dt: float = 3.0e-5                      # Simulation time step, must be lower than dt_max

    @property
    def dt_max(self) -> float:
        """Theoretical maximum stable timestep (CFL condition)."""
        return (self.base_length / self.n_elements) * np.sqrt(
            self.density / max(self.youngs_modulus, self.shear_modulus)
        )

@dataclass
class PPOConfig:
    n_envs: int = 16
    total_timesteps: int = 20_500_000
    n_steps: int = 2048
    batch_size: int = 4096
    n_epochs: int = 6
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.1
    ent_coef: float = 0.005
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    net_arch_pi: List[int] = field(default_factory=lambda: [256, 256])
    net_arch_vf: List[int] = field(default_factory=lambda: [256, 256])


@dataclass
class PathConfig:
    checkpoint_dir: str = "./checkpoints/"
    log_dir: str = "./logs/"
    tensorboard_dir: str = "./tensorboard_data/"
    model_save_name: str = "ppo_CLAWAR"
    vecnorm_save_name: str = "ppo_CLAWAR_env.pkl"
    save_dir: str = "test_runs"


ENV_PARAMS = EnvConfig()
ROD_PARAMS = RodParams() # and so on