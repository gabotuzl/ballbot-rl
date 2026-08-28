"""
This is where the training code will live

    python train.py --run-name v1
    tensorboard --logdir runs

"""

import argparse
from pathlib import Path
 
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
 
from ballbot_env import BallbotEnv  
from config.train_config import TRAIN_PARAMS

import torch
torch.set_num_threads(2)
torch.set_num_interop_threads(1) 

class MetricsCallback(BaseCallback):
    """
    Reads optional keys from `info` each step and averages them into
    tensorboard.
 
        info["tilt"]      radians
        info["vel_err"]   m/s, ||v_cmd - v_actual||
        info["fell"]      boolean
        info["diverged"]  boolean
    """
 
    def __init__(self, log_freq=5000):
        super().__init__()
        self.log_freq = log_freq
        self.tilts = []
        self.vel_errs = []
        self.diverges = 0
        self.falls = 0
        self.truncated = 0
 
    def _on_step(self):
        for info in self.locals.get("infos", []):
            if "tilt" in info:
                self.tilts.append(info["tilt"])
            if "vel_err" in info:
                self.vel_errs.append(info["vel_err"])
            if info['diverged']:
                self.diverges += 1
            if info['fell']:
                self.falls += 1
            if info['truncated']:
                self.truncated += 1
 
        if self.n_calls % self.log_freq == 0:
            total_eps = self.truncated + self.falls +self.diverges
            if self.tilts:
                self.logger.record("ballbot/mean_tilt_deg", np.degrees(np.mean(self.tilts)))
                self.logger.record("ballbot/max_tilt_deg", np.degrees(np.max(self.tilts)))
                self.tilts.clear()
            if self.vel_errs:
                self.logger.record("ballbot/vel_rmse", np.sqrt(np.mean(np.square(self.vel_errs))))
                self.vel_errs.clear()
            self.logger.record("ballbot/mean_falls", (self.falls / total_eps))
            self.logger.record("ballbot/mean_diverges", (self.diverges / total_eps))
            self.logger.record("ballbot/mean_truncated", (self.truncated / total_eps))

            
            self.diverges = 0
            self.falls = 0
            self.truncated = 0
        return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--resume", type=str, default=None, help="path to a checkpoint .zip")
    args = p.parse_args()
 
    run_dir = Path("runs") / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
 
    env = Monitor(BallbotEnv(eval_mode=False, perturbations=False, target_resampling=False, n_eval_episodes=TRAIN_PARAMS.n_eval_episodes))
    eval_env = Monitor(BallbotEnv(eval_mode=True, perturbations=False, target_resampling=False, n_eval_episodes=TRAIN_PARAMS.n_eval_episodes))
 
    if args.resume:
        model = SAC.load(args.resume, env=env, tensorboard_log=str(run_dir))
        buf = Path(args.resume).with_name(Path(args.resume).stem + "_buffer.pkl")
        if buf.exists():
            model.load_replay_buffer(buf)
            print(f"resumed with {model.replay_buffer.size()} transitions")
    else:
        model = SAC(
            "MlpPolicy",
            env,
            train_freq=(2, "step"),
            gradient_steps=1,
            buffer_size=TRAIN_PARAMS.buffer_size,
            batch_size=TRAIN_PARAMS.batch_size,
            learning_starts=TRAIN_PARAMS.learning_starts,
            policy_kwargs=TRAIN_PARAMS.policy_kwargs,
            tensorboard_log=str(run_dir),
            seed=TRAIN_PARAMS.seed,
            gamma=TRAIN_PARAMS.gamma,
            verbose=1,
        )
 
    callbacks = [
        MetricsCallback(),
        # Saves best_model.zip by deterministic eval return. Worth having
        # because entropy-tuned SAC can regress late in a run, so the final
        # weights aren't reliably the best weights.
        EvalCallback(
            eval_env,
            best_model_save_path=str(run_dir),
            log_path=str(run_dir),
            eval_freq=10_000,
            n_eval_episodes=TRAIN_PARAMS.n_eval_episodes,
            deterministic=True,
            verbose=1,
        ),
        # Weights only. Add save_replay_buffer=True if you actually want to
        # resume mid-run, but it pickles GBs each time, so keep the freq coarse.
        CheckpointCallback(
            save_freq=100_000,
            save_path=str(run_dir / "checkpoints"),
            name_prefix="sac",
            save_replay_buffer=False,
        ),
    ]
    
    try:
        model.learn(total_timesteps=TRAIN_PARAMS.total_timesteps, callback=callbacks, progress_bar=True)
    except KeyboardInterrupt:
        print("interrupted")
    finally:
        model.save(run_dir / "final.zip")
        model.save_replay_buffer(run_dir / "final_buffer.pkl")  # once, at the end
        print(f"saved to {run_dir}")
 
 
if __name__ == "__main__":
    main()