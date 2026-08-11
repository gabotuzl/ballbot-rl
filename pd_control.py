import mujoco
import mujoco.viewer
import matplotlib.pyplot as plt
import numpy as np
import time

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




def pd_controller(kp, kd, error, rate):

    return error*kp + rate*kd

def plotted_pd():
    model = mujoco.MjModel.from_xml_path("ball.xml")
    data = mujoco.MjData(model)
    data.joint("root").qpos[3:7] = [0.99995, 0, 0.01, 0]
    mujoco.mj_forward(model, data)


    log = []
    for step in range(100):
        q = sensor_data(model, data, 'imu_quat')
        tilt = 2 * np.arctan2(q[2], q[0])

        gyro_data = sensor_data(model, data, 'imu_gyro')
        tilt_rate = gyro_data[1]

        u = pd_controller(2.0, 0.25, tilt, tilt_rate)
        data.ctrl[1] = u
        
        for _ in range(5):
            mujoco.mj_step(model, data)

        log.append([data.time, tilt, tilt_rate, u,
                    data.actuator_force[1],
                    data.body("pole").xpos[0]])

    L = np.array(log)
    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(9, 8))
    ax[0].plot(L[:,0], L[:,1]); ax[0].set_ylabel("pitch (rad)"); ax[0].axhline(0, lw=0.5)
    ax[1].plot(L[:,0], L[:,3], label="commanded")
    ax[1].plot(L[:,0], L[:,4], label="applied"); ax[1].legend(); ax[1].set_ylabel("torque")
    ax[2].plot(L[:,0], L[:,5]); ax[2].set_ylabel("x position (m)")
    plt.show()


def viewer_pd():

    def key_callback(keycode):
        c = chr(keycode)
        if c == ' ':
            disturb_until[0] = data.time + 0.03      # 50 ms shove
        elif c == 'R':
            mujoco.mj_resetData(model, data)

    model = mujoco.MjModel.from_xml_path("ball.xml")
    data = mujoco.MjData(model)

    disturb_until = [0.0]

    mujoco.mj_resetData(model, data)
    data.joint("root").qpos[3:7] = [0.99969, 0, 0.02500, 0]   # 0.05 rad
    mujoco.mj_forward(model, data)

    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as v:
        while v.is_running():
            wall = time.time()

            q = sensor_data(model, data, "imu_quat")
            tilt = 2 * np.arctan2(q[2], q[0])
            tilt_rate = sensor_data(model, data, "imu_gyro")[1]

            data.ctrl[:] = 0
            data.ctrl[1] = pd_controller(2.0, 0.25, tilt, tilt_rate)

            
            if data.time < disturb_until[0]:
                data.ctrl[1] += 0.05          # the poke

            for _ in range(5):
                mujoco.mj_step(model, data)
            v.sync()

            dt = 5 * model.opt.timestep - (time.time() - wall)
            if dt > 0:
                time.sleep(dt)

def impulse_test(kp, kd, torque, duration=0.03, sim_time=3.0,
                 tilt_fail=0.6, motor_idx=1, gyro_idx=1):
    """Balance from upright, apply a torque impulse, see if it recovers."""
    model = mujoco.MjModel.from_xml_path("ball.xml")
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    n = int(sim_time / (5 * model.opt.timestep))
    settle = int(0.5 / (5 * model.opt.timestep))     # 0.5 s to settle first

    peak_ctrl = peak_tilt = 0.0
    peak_u_cmd = 0.0
    recovered = True
    log = []

    pole_id = model.body("pole").id
    for i in range(n):
        q = sensor_data(model, data, "imu_quat")
        tilt = 2 * np.arctan2(q[2], q[0])
        rate = sensor_data(model, data, "imu_gyro")[gyro_idx]

        u = pd_controller(kp, kd, tilt, rate)
        data.ctrl[:] = 0
        data.ctrl[motor_idx] = u

        hit = settle <= i < settle + int(duration / (5 * model.opt.timestep))

        data.body("pole").xfrc_applied[:] = 0.0
        if hit:
            data.body("pole").xfrc_applied[4] = torque      # torque about y, N·m
        else:
            data.body("pole").xfrc_applied[4] = 0.0

        for _ in range(5):
            mujoco.mj_step(model, data)

        if i > settle:
            peak_ctrl = max(peak_ctrl, abs(data.actuator_force[motor_idx]))
            peak_tilt = max(peak_tilt, abs(tilt))
            peak_u_cmd = max(peak_u_cmd, abs(u))

        if abs(tilt) > tilt_fail or not np.all(np.isfinite(data.qacc)):
            recovered = False
            break

        log.append([data.time, tilt, u, data.body("pole").xpos[0]])

    return dict(recovered=recovered, peak_u_cmd=peak_u_cmd, peak_ctrl=peak_ctrl, peak_tilt=peak_tilt,
                final_x=data.body("pole").xpos[0], log=np.array(log))

if __name__ == "__main__":
    option = 'sweep'

    if option == 'viewer':
        viewer_pd()
    elif option == 'sweep':
        for kp in [0.1, 0.2, 0.3, 0.5, 1.0]:
            for tq in [0.002, 0.005, 0.01, 0.02, 0.05]:
                r = impulse_test(kp, kp*0.25, tq)
                print(f"kp={kp:5} tq={tq:5}  ok={r['recovered']}  "
                    f"peak_u_cmd={r['peak_u_cmd']:.4f} peak_u={r['peak_ctrl']:.4f}  peak_tilt={r['peak_tilt']:.3f}  "
                    f"x={r['final_x']:+.3f}")

    elif option == 'plotted':
        plotted_pd()

    