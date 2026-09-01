"""
Setting up train parameters here, to avoid spaghetti code

"""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np


@dataclass(frozen=True)
class TrainConfig:

    buffer_size: ClassVar[int] = 300_000        # plenty for most tasks, saves RAM and checkpoint I/O
    learning_starts: ClassVar[int] = 20_000
    batch_size: ClassVar[int] = 128
    train_freq: ClassVar[int] = 1 
    gradient_steps: ClassVar[int] = 1
    policy_kwargs: ClassVar[dict] = dict(net_arch=[128, 128]) # TODO Retrain at 2x64 on the same seed and compare RMSE across the CoM grid
    total_timesteps: ClassVar[int] = 3_000_000
    seed: ClassVar[int] = 420
    gamma: ClassVar[int] = 0.9999 # At 200Hz, gives around a 0.5s horizon, instead of 0.5s for a gamma=0.99 default
    n_eval_episodes: ClassVar[int] = 20 # Number of episodes to be used for evaluation 


TRAIN_PARAMS = TrainConfig()