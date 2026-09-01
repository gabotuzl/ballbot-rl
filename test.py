import time
import mujoco.viewer
from stable_baselines3 import SAC
from ballbot_env import BallbotEnv

env = BallbotEnv(eval_mode=True, perturbations=False, target_resampling=False, privileged=True)
model = SAC.load("runs/v9/best_model.zip")

obs, _ = env.reset()
with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
    while viewer.is_running():
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(action)
        viewer.sync()
        time.sleep(env.dt)  # ~real time
        if term or trunc:
            print(f"episode ended: fell={env.fell}, steps={env.step_count}")
            obs, _ = env.reset()