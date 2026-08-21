import mujoco
import mujoco.viewer
import matplotlib.pyplot as plt
import numpy as np
import time
from scipy.linalg import solve_discrete_are
from ballbot_env import ballbot_env
from collections import defaultdict
from tqdm import tqdm
from config import ENV_PARAMS
import pandas as pd

from utils.stats_analyzer import stats_analysis

G_BODY  = slice(0, 3)
ACTION  = slice(3, 6)
GYRO    = slice(6, 9)
FLOW    = slice(9, 13)
COMMAND = slice(13, 16)

def sensor_data(model, data, sensor_name):
    s = model.sensor(sensor_name)
    return data.sensordata[s.adr[0] : s.adr[0] + s.dim[0]]

def x_reduced(model, data):
    R   = data.body("pole").xmat.reshape(3, 3)
    psi = np.arctan2(R[1, 0], R[0, 0])
    c, s = np.cos(psi), np.sin(psi)
    Rz_T = np.array([[ c, s, 0.0],
                     [-s, c, 0.0],
                     [0.0, 0.0, 1.0]])          # world -> heading

    zb = Rz_T @ R[:, 2]                          # tilt, heading frame
    rx, ry = -zb[1], zb[0]

    w = Rz_T @ (R @ sensor_data(model, data, "imu_gyro"))   # rates, heading frame
    v = Rz_T @ data.joint("root").qvel[0:3]                 # vel, heading frame

    return np.array([ry, w[1], v[0],
                     rx, w[0], v[1]])

def lqr_control(x, K, v_des):
    """x from x_reduced(), v_des = [vx, vy, yaw_rate]"""
    x_ref = np.array([0.0, 0.0, v_des[0],
                      0.0, 0.0, v_des[1]])
    return -K @ (x - x_ref)


if __name__ == '__main__':

    model = mujoco.MjModel.from_xml_path("ball.xml")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    for _ in range(1000):
        mujoco.mj_step(model, data) # waiting for any settling

    model.opt.tolerance = 1e-12
    model.opt.iterations = 200

    # Setting up the LQR matrices for linearization about the balanced reference point
    nv, nu = model.nv, model.nu
    A = np.zeros((2*nv, 2*nv))
    B = np.zeros((2*nv, nu))

    eps = 1e-4
    mujoco.mjd_transitionFD(model, data, eps=eps, flg_centered=1, A=A, B=B, C=None, D=None)

    """
    0-5    pole free joint, in tangent coords: [dx, dy, dz, drx, dry, drz]
    6-8    drive ball joint rotation
    9-14   pole free joint velocities: [vx, vy, vz, wx, wy, wz]
    15-17  drive joint velocities
    """

    # Velocity-tracking reduction. Position (0, 1) and yaw angle (5) are dropped:
    # they are invariant directions that nothing else depends on, so removing them
    # is exact, and keeping them at zero cost would break DARE detectability.
    # idx = [4, 13, 9,     # ry, wy, vx    (x-z plane)
    #        3, 12, 10,    # rx, wx, vy    (y-z plane)
    #        14]           # wz            (yaw)
    # uidx = [1, 0, 2]     # torque about y, x, z

    idx  = [4, 13, 9,  3, 12, 10]
    uidx = [1, 0]

    Ar = A[np.ix_(idx, idx)]
    Br = B[np.ix_(idx, uidx)]

    print("B[vx,vy] rows:", B[[9,10], :][:, uidx])
    print("B[ball wx,wy] rows:", B[[15,16], :][:, uidx])

    # Bryson's rule: weight = 1 / (max acceptable deviation)^2
    max_tilt_dev  = 0.20    # rad, well inside the 35 deg termination
    max_rate_dev  = 2.0     # rad/s
    max_vel_dev   = 0.05    # m/s, matches acceptable_lin_vel_error
    max_yaw_dev   = 0.5     # rad/s, matches acceptable_yaw_rate_error
    max_torque    = 0.065   # Nm, the ctrlrange

    # Q = np.diag([1/max_tilt_dev**2, 1/max_rate_dev**2, 1/max_vel_dev**2,
    #              1/max_tilt_dev**2, 1/max_rate_dev**2, 1/max_vel_dev**2,
    #              1/max_yaw_dev**2])
    # R = np.eye(3) / max_torque**2

    Q = np.diag([100., 1., 10.,
                100., 1., 10.])
    R = np.eye(2)

    # Lift the FULL system to the 200 Hz period first
    n = 5
    An = np.linalg.matrix_power(A, n)
    Bn = sum(np.linalg.matrix_power(A, i) @ B for i in range(n))

    S = np.diag([0.3, 1.9, 0.155,  0.3, 1.9, 0.155])   # tilt, rate, vel per plane
    T = np.diag([0.065, 0.065])                          # torque scale

    # Reducing
    Arn = An[np.ix_(idx, idx)]
    Brn = Bn[np.ix_(idx, uidx)]

    Q = np.diag([100., 1., 10., 100., 1., 10.])
    R = np.eye(2)

    try:
        P = solve_discrete_are(Arn, Brn, Q, R)
        K = np.linalg.solve(R + Brn.T @ P @ Brn, Brn.T @ P @ Arn)
        print("DARE ok (unscaled)")
    except Exception as e:
        print("unscaled DARE failed:", e)
        # 3. Fallback: plain Riccati iteration, never fails if stabilizable
        P = Q.copy()
        for it in range(20000):
            K = np.linalg.solve(R + Brn.T @ P @ Brn, Brn.T @ P @ Arn)
            P_new = Q + Arn.T @ P @ (Arn - Brn @ K)
            if np.abs(P_new - P).max() < 1e-10:
                break
            P = P_new
        print(f"Riccati iteration converged in {it} steps")

    # 4. Verify the closed loop before touching the simulator
    Acl = Arn - Brn @ K
    # print("closed-loop |eig|:", np.sort(np.abs(np.linalg.eigvals(Acl))))
    # print("K:\n", np.round(K, 4))

    
    # print("A abs max: ", np.abs(A).max())
    # print("eigenvals Ar5: ", np.linalg.eigvals(Arn))
    # print("lambda: ", np.log(np.abs(np.linalg.eigvals(Arn)).max()) / 0.005)
    # print("K: ", K)

    env = ballbot_env(eval_mode=False)
    episodes = 10

    action = np.zeros(3)
    stats = defaultdict(list)
    pbar = tqdm(total=episodes * ENV_PARAMS.max_steps, desc="LQR sweep")
    for episode in range(episodes):
        obs, _ = env.reset()
        done = False

        saturated_count = 0
        step_counter = 0
        while not done:
            x = x_reduced(env.model, env.data)

            u = lqr_control(x, K, env.desired_velocities)      # [τ_y, τ_x] per uidx = [1, 0]
            Rp = env.data.body("pole").xmat.reshape(3, 3)      # pole -> world
            tau_world = np.array([u[1], u[0], 0.0])
            tau_pole  = Rp.T @ tau_world
            action[:2] = tau_pole[:2] / ENV_PARAMS.torque_scaling

            if np.any(np.abs(action) >= 1.0):
                saturated_count += 1

            obs, reward, terminated, truncated, info = env.step(action)

            stats['episode'].append(episode)
            stats['step'].append(step_counter)
            frame = info['last frame']
            for i, v in enumerate(frame[GYRO]):
                stats[f'gyro_{i+1}'].append(v)
            for i, v in enumerate(frame[FLOW]):
                stats[f'flow_{i+1}'].append(v)
            for i, v in enumerate(info['current vels']):
                stats[f'vel_{i}'].append(v)
            for i, v in enumerate(info['target']):
                stats[f'target_{i}'].append(v)
            stats['u_0'].append(u[0])
            stats['u_1'].append(u[1])
            stats['tilt_x'].append(x[0])
            stats['tilt_y'].append(x[3])
            
            stats['reward'].append(reward)
            stats['shoved'].append(info['shoved'])
            stats['diverged'].append(info['diverged'])
            stats['fell'].append(info['fell'])


            done = terminated or truncated

            pbar.update(1)
            step_counter += 1

    pbar.close()
    stats_df = pd.DataFrame(stats)
    stats_df.to_csv('lqr_stats.csv')

stats_analysis('lqr_stats.csv')
