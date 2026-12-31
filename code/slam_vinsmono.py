"""
VINS-Mono - monocular visual-inertial state estimator (Qin, Li, Shen, IEEE T-RO 2018).

One camera cannot measure the scale of the world, an IMU can: accelerations are in metres per second squared.
  1. IMU samples between two images are pre-integrated into one relative motion factor.
  2. A sliding window of 11 frames is optimised: reprojection errors of tracked points + IMU factors + a prior.
  3. Two ways to keep the window small. If the second newest frame has enough parallax it is a KEYFRAME: then the OLDEST frame is
     marginalised. Otherwise the second newest frame is thrown away and only its IMU samples are kept.
  4. (Not in this file: the initialisation procedure and the loop closure with a 4-DOF pose graph.) Points are stored as 3D points here,
     the paper stores one inverse depth per point.
"""
import numpy as np
from vio_core import F, PreInt, Window, dead_reckoning, simulate, start_state

SIZE = 11


def estimate(s, stereo=False):
    x = start_state(s)
    ref = dead_reckoning(s, x)
    w = Window(x, stereo)
    seg = {}                                                 # raw IMU samples in front of every frame, needed when two pieces are joined
    out = [x]
    for f, z in s["frames"][0].items():
        w.obs[f] = {0: z}
    nkey = 0
    for k in range(1, len(s["frames"])):
        a = slice((k - 1) * s["step"], k * s["step"])
        seg[k] = (s["gyro"][a], s["acc"][a])
        pre = PreInt(*seg[k], s["dt"], w.X[-1][3], w.X[-1][4])   # step 1
        w.X.append(pre.predict(w.X[-1]))
        w.keys.append(k)
        w.imu.append(pre)
        for f, z in s["frames"][k].items():
            w.obs.setdefault(f, {})[k] = z
        w.add_landmarks()
        w.optimise()                                         # step 2
        out.append([q.copy() for q in w.X[-1]])
        if len(w.X) == SIZE:                                 # step 3
            a, b = w.keys[-3], w.keys[-2]
            par = [np.linalg.norm(o[a][:2] - o[b][:2]) for o in w.obs.values() if a in o and b in o]
            if len(par) < 20 or np.mean(par) > 10:
                w.marginalise(0)
                nkey += 1
            else:
                n = w.keys[-1]
                seg[n] = tuple(np.concatenate([u, v]) for u, v in zip(seg[b], seg[n]))
                w.discard(len(w.X) - 2, PreInt(*seg[n], s["dt"], w.X[-3][3], w.X[-3][4]))
    return out, ref, w, nkey


def run(seed):
    s = simulate(seed)
    out, ref, w, nkey = estimate(s)
    gt = list(s["p"])
    est = [x[1] for x in out]
    length = np.linalg.norm(np.diff(gt, axis=0), axis=1).sum()
    return est, gt, dict(imu_only=ref, path_length_m=float(length), oldest_frame_marginalised=nkey, frames=len(gt), gyro_bias_error=float(np.linalg.norm(w.X[-1][3] - s["bg"])), acc_bias_error=float(np.linalg.norm(w.X[-1][4] - s["ba"])))
