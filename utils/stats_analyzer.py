import pandas as pd
from config import ENV_PARAMS

def stats_analysis(csv_file):
    df = pd.read_csv(f'{csv_file}')
    dt = 1 / ENV_PARAMS.poll_frequency
    df['t'] = df['step'] * dt

    for ep, g in df.groupby('episode'):
        if (g['target_0'].abs().max() == 0) and not g['shoved'].any():
            continue   # skip the trivial episodes

        fig, ax = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
        fig.suptitle(f'episode {ep}')

        ax[0].plot(g.t, g.vel_0, label='vx'); ax[0].plot(g.t, g.target_0, '--', label='vx ref')
        ax[0].plot(g.t, g.vel_1, label='vy'); ax[0].plot(g.t, g.target_1, '--', label='vy ref')
        ax[0].set_ylabel('m/s'); ax[0].legend()

        ax[1].plot(g.t, g.tilt_x, label='rx'); ax[1].plot(g.t, g.tilt_y, label='ry')
        ax[1].set_ylabel('tilt [rad]'); ax[1].legend()

        ax[2].plot(g.t, g.gyro_1, label='wx'); ax[2].plot(g.t, g.gyro_2, label='wy')
        ax[2].set_ylabel('rad/s'); ax[2].legend()

        ax[3].plot(g.t, g.u_0, label='τy'); ax[3].plot(g.t, g.u_1, label='τx')
        ax[3].axhline(0.065, c='r', ls=':'); ax[3].axhline(-0.065, c='r', ls=':')
        ax[3].set_ylabel('Nm'); ax[3].legend()

        for a in ax:
            for ts in g.t[g.shoved.astype(bool)]:
                a.axvline(ts, c='k', alpha=0.2)
        plt.tight_layout()

    # Scalar summary per episode
    last = df.groupby('episode').tail(400)   # final 2 s
    summary = last.groupby('episode').apply(lambda g: pd.Series({
        'vx_err': (g.vel_0 - g.target_0).abs().mean(),
        'vy_err': (g.vel_1 - g.target_1).abs().mean(),
        'tilt_rms': np.sqrt((g.tilt_x**2 + g.tilt_y**2).mean()),
        'reward': g.reward.sum(),
    }))
    print(summary)
    plt.show()