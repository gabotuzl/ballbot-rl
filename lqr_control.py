import mujoco
import mujoco.viewer
import matplotlib.pyplot as plt
import numpy as np
import time
from scipy.linalg import solve_discrete_are

def lqr_controller():

    def x_reduced(model, data):
        q = sensor_data(model, data, "imu_quat")
        tilt = 2 * np.arctan2(q[2], q[0])
        tilt_rate = sensor_data(model, data, "imu_gyro")[1]
        x = data.body("pole").xpos[0]
        xdot = data.joint("root").qvel[0]
        return np.array([tilt, tilt_rate, x, xdot])
    
    def sensor_data(model, data, sensor_name):
        s = model.sensor(sensor_name)
        return data.sensordata[s.adr[0] : s.adr[0] + s.dim[0]]

    def viewer_pd(model, data):

        def key_callback(keycode):
            c = chr(keycode)
            if c == ' ':
                disturb_until[0] = data.time + 0.03      # 50 ms shove
            elif c == 'R':
                mujoco.mj_resetData(model, data)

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

                x_vector = x_reduced(model, data)
                u = -K @ x_vector
                data.ctrl[1] = float(u[0])

                
                if data.time < disturb_until[0]:
                    data.ctrl[1] += 0.05          # the poke
                    # data.ctrl[2] += 0.05          # the poke

                for _ in range(5):
                    mujoco.mj_step(model, data)
                v.sync()

                dt = 5 * model.opt.timestep - (time.time() - wall)
                if dt > 0:
                    time.sleep(dt)



    model = mujoco.MjModel.from_xml_path("ball.xml")
    data = mujoco.MjData(model)

    mujoco.mj_resetData(model, data)

    mujoco.mj_resetData(model, data)
    for _ in range(1000):              # 1 s to settle onto the floor
        mujoco.mj_step(model, data)

    data.qvel[:] = 0                   # kill residual motion
    mujoco.mj_forward(model, data)
    print("ncon: ", data.ncon, "qfrc constraint 2: ",data.qfrc_constraint[2])   # expect 1 and ~2.89

    data.joint("root").qpos[3:7] = [0.9999995, 0, 0.001, 0]   # 0.002 rad
    mujoco.mj_forward(model, data)
    print("joint q pos 3-7: ",data.joint("root").qpos[3:7])
    print("all qacc: ",data.qacc)                       # all 18, not just [4]
    print("qfrc bias: ",data.qfrc_bias[:6])              # gravity/Coriolis term
    print("qacc: ", data.qacc[4])        # expect ≈ 49 * 0.002 ≈ 0.098
    print("root joint doafdr: ",model.joint("root").dofadr, "drive joint doafdr: ",model.joint("drive").dofadr)
    print("dof jntid: ",model.dof_jntid)          # which joint owns each DOF

    model.opt.tolerance = 1e-12
    model.opt.iterations = 200

    nv, nu = model.nv, model.nu
    A = np.zeros((2*nv, 2*nv))
    B = np.zeros((2*nv, nu))

    eps = 1e-6

    mujoco.mj_forward(model, data)
    mujoco.mjd_transitionFD(model, data, eps=eps, flg_centered=1, A=A, B=B, C=None, D=None)

    print("gravity: ",model.opt.gravity)
    print('eps: ',eps)
    print("top left block: ",np.round(A[:6, :6], 4))          # top-left block
    print("velocity block: ",np.round(A[9:15, 9:15], 4))      # velocity block
    print("col 4 :", np.round(A[:, 4], 4))
    print("col 13:", np.round(A[:, 13], 4))
    print("B     :", np.round(B, 6))

    """
    0-5   pole free joint, in tangent coords: [dx, dy, dz, drx, dry, drz]
    6-8   drive ball joint rotation
    9-14  pole free joint velocities
    15-17  drive joint velocities
    """
    idx = [4, 13, 0, 9]
    Ar = A[np.ix_(idx, idx)]
    Br = B[np.ix_(idx, [1])]     # motor index 1, torque about y

    Q = np.diag([100.0, 1.0, 10.0, 1.0])    # tilt, tilt rate, x, x velocity
    R = np.diag([1.0])

    n = 5
    Ar5 = np.linalg.matrix_power(Ar, n)
    Br5 = sum(np.linalg.matrix_power(Ar, i) @ Br for i in range(n))
    P = solve_discrete_are(Ar5, Br5, Q, R)
    K = np.linalg.solve(R + Br5.T @ P @ Br5, Br5.T @ P @ Ar5)

    print("A abs max: ", np.abs(A).max())              # ~1, not 0
    print("eigenvals Ar5: ",np.linalg.eigvals(Ar5))       # one outside unit circle
    print("log of max abs eigenval / 0.005: ",np.log(np.abs(np.linalg.eigvals(Ar5)).max()) / 0.005)   # ≈ 6.68
    print("K: ",K)

    viewer_pd(model, data)


if __name__ == '__main__':

    lqr_controller()