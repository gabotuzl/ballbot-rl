from ballbot_env import ballbot_env
import mujoco
import numpy as np 

env = ballbot_env()
env.reset()
env.data.joint('root').qpos[3:7] = [1, 0, 0, 0]   # exactly upright
env.data.qvel[:] = 0
mujoco.mj_forward(env.model, env.data)

for i in range(50):
    env.step(np.zeros(3))
    print(i, np.round(env.data.qvel[3:6], 4), np.round(env.data.body('ball').xpos[2], 5))