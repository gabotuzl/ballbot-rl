import mujoco
import mujoco.viewer
import matplotlib.pyplot as plt
import numpy as np
import time
from scipy.linalg import solve_discrete_are

def axis_test(model, data):
    def show(label, pole_psi, ball_psi):
        mujoco.mj_resetData(model, data)
        data.joint("root").qpos[3:7] = [np.cos(pole_psi/2), 0, 0, np.sin(pole_psi/2)]
        data.joint("drive").qpos[:]  = [np.cos(ball_psi/2), 0, 0, np.sin(ball_psi/2)]
        mujoco.mj_forward(model, data)
        print(label, np.round(data.cdof[6:9, :3], 3))

    show("both upright:  ", 0.0,      0.0)
    show("ball yawed 90: ", 0.0,      np.pi/2)
    show("pole yawed 90: ", np.pi/2,  0.0)

def lqr_controller():

    def yaw_of(q):
        return 2.0 * np.arctan2(q[3], q[0])       # twist about z, q = [w,x,y,z]

    def x_reduced(model, data):
        R  = data.body("pole").xmat.reshape(3, 3)          # body -> world
        zb = R[:, 2]
        rx, ry = -zb[1], zb[0]                             # yaw-free tilt
        w  = R @ sensor_data(model, data, "imu_gyro")      # body -> world
        p  = data.body("pole").xpos
        v  = data.joint("root").qvel[0:3]
        return np.array([ry, w[1], p[0], v[0],
                        rx, w[0], p[1], v[1]]), w[2]
    
    def sensor_data(model, data, sensor_name):
        s = model.sensor(sensor_name)
        return data.sensordata[s.adr[0] : s.adr[0] + s.dim[0]]

    def viewer_pd(model, data):

        pole_id = model.body("pole").id
        PUSH_F, PUSH_T = 0.6, 0.05        # newtons, seconds
        push, push_steps = np.zeros(3), [0]

        push_steps = [0]
        def shove(theta):
            push[:] = PUSH_F * np.array([np.cos(theta), np.sin(theta), 0.0])
            push_steps[0] = int(PUSH_T / model.opt.timestep)

        def key_callback(keycode):
            if keycode == ord(' '):
                shove(np.random.uniform(0, 2*np.pi))
            elif keycode == ord('R'):
                push[:] = 0
                mujoco.mj_resetData(model, data)
                mujoco.mj_forward(model, data)
            elif keycode in (262, 263, 265, 264):          # → ← ↑ ↓
                shove({262: 0.0, 263: np.pi,
                    265: np.pi/2, 264: -np.pi/2}[keycode])

        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)

        with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as v:
            while v.is_running():
                wall = time.time()

                x, wz = x_reduced(model, data)
                u = -K @ x                                  # [tau_y, tau_x] in world

                psi = np.arctan2(R[1, 0], R[0, 0])
                c, s = np.cos(psi), np.sin(psi)
                tau_world = np.array([u[1], u[0]])          # tau_x, tau_y
                tau_pole  = np.array([ c*tau_world[0] + s*tau_world[1],
                                    -s*tau_world[0] + c*tau_world[1]])
                data.ctrl[0], data.ctrl[1] = tau_pole

                
                for _ in range(5):
                    data.xfrc_applied[:] = 0
                    if push_steps[0] > 0:
                        L = 0.4
                        Rp = data.body("pole").xmat.reshape(3, 3)
                        r  = Rp[:, 2] * L # L = height of poke point, let's say 0.4m

                        # data.xfrc_applied[pole_id, :3] = push
                        data.xfrc_applied[pole_id, 3:] = np.cross(r, push)
                        push_steps[0] -= 1
                    mujoco.mj_step(model, data)
                v.sync()

                dt = 5 * model.opt.timestep - (time.time() - wall)
                if dt > 0:
                    time.sleep(dt)



    model = mujoco.MjModel.from_xml_path("ball.xml")
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    for _ in range(1000):              # 1 s to settle onto the floor
        mujoco.mj_step(model, data)

    data.qvel[:] = 0                   # kill residual motion
    mujoco.mj_forward(model, data)
    print("ncon: ", data.ncon, "qfrc constraint 2: ",data.qfrc_constraint[2])   # expect 1 and ~2.89
    print("joint q pos 3-7: ",data.joint("root").qpos[3:7])
    print("all qacc: ",data.qacc)                       # all 18, not just [4]
    print("qfrc bias: ",data.qfrc_bias[:6])              # gravity/Coriolis term
    print("qacc: ", data.qacc[4])        # expect ≈ 49 * 0.002 ≈ 0.098
    print("root joint doafdr: ",model.joint("root").dofadr, "drive joint doafdr: ",model.joint("drive").dofadr)
    print("dof jntid: ",model.dof_jntid)          # which joint owns each DOF

    model.opt.tolerance = 1e-12
    model.opt.iterations = 200

    # Setting up the LQR matrices for linearization about the balanced reference point
    nv, nu = model.nv, model.nu
    A = np.zeros((2*nv, 2*nv))
    B = np.zeros((2*nv, nu))

    eps = 1e-6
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

    # Computing reduced matrices
    idx = [4, 13, 0, 9,      # ry, wy, x, xdot   (x-z plane)
           3, 12, 1, 10]     # rx, wx, y, ydot   (y-z plane)
    uidx = [1, 0]            # torque about y, torque about x

    Ar = A[np.ix_(idx, idx)]
    Br = B[np.ix_(idx, uidx)]

    Q = np.diag([100., 1., 10., 1.,
                100., 1., 10., 1.])
    R = np.eye(2)

    # Computing K matrix
    n = 5
    Arn = np.linalg.matrix_power(Ar, n)
    Brn = sum(np.linalg.matrix_power(Ar, i) @ Br for i in range(n))
    P = solve_discrete_are(Arn, Brn, Q, R)
    K = np.linalg.solve(R + Brn.T @ P @ Brn, Brn.T @ P @ Arn)   # 2x8

    print("A abs max: ", np.abs(A).max())              # ~1, not 0
    print("eigenvals Ar5: ",np.linalg.eigvals(Arn))       # one outside unit circle
    print("log of max abs eigenval / 0.005: ",np.log(np.abs(np.linalg.eigvals(Arn)).max()) / 0.005)   # ≈ 6.68
    print("K: ",K)

    axis_test(model, data)
    viewer_pd(model, data)


if __name__ == '__main__':

    lqr_controller()