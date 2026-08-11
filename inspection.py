import mujoco
import mujoco.viewer
import matplotlib.pyplot as plt
import numpy as np
import time

pulse_until = [0.0]

def ball_omega_world(model, data):
    R = data.body("pole").xmat.reshape(3, 3)
    return R @ data.joint("drive").qvel + data.joint("root").qvel[3:6]

def sensor_data(model, data, sensor_name):
    s = model.sensor(sensor_name)
    return data.sensordata[s.adr[0] : s.adr[0] + s.dim[0]]

def sim_viewer(model, data):
    SPEED = 1.0
    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as v:
        while v.is_running():
            t0 = time.time()
            mujoco.mj_step(model, data)
            v.sync()
            dt = model.opt.timestep / SPEED - (time.time() - t0)
            if dt > 0:
                time.sleep(dt)

def key_callback(keycode):
    if chr(keycode) == ' ':
        # pulse_until[0] = data.time + 0.2
        pass
    elif chr(keycode) == 'R':
        mujoco.mj_resetData(model, data)



model = mujoco.MjModel.from_xml_path("ball.xml")
data = mujoco.MjData(model)


model.dof_armature[6:9] = 9e-5
mujoco.mj_resetData(model, data)
data.joint("root").qpos[3:7] = [0.99995, 0, 0.01, 0]
mujoco.mj_forward(model, data)
for i in range(5000):
    mujoco.mj_step(model, data)
print(data.time, data.joint("root").qpos[3:7], data.qvel[:6])

sim_viewer(model, data)