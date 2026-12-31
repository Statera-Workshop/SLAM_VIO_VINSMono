"""
Shared parts of the visual-inertial study files: simulated sensors, IMU pre-integration and a sliding-window optimiser.

State of one frame: (R, p, v, bg, ba) = rotation and position of the IMU in the world, velocity, gyroscope bias, accelerometer bias.
Error order in all matrices: phi (0:3), p (3:6), v (6:9), bg (9:12), ba (12:15).

PRE-INTEGRATION (Forster et al.): between two images there are many IMU samples. They are summed ONCE into a relative motion (dR, dv, dp)
that does not depend on the state at the start. When the bias estimate changes a little, the sums are corrected to first order.
MARGINALISATION: when an old frame leaves the window, what it knew about the others is kept as a dense quadratic prior (Schur complement).
"""
import numpy as np
from slam_core import exp_so3, hat, huber, jac_right, log_so3

G = np.array([0, 0, -9.81])
SG, SA, SBG, SBA = 2e-3, 2e-2, 2e-5, 2e-4                    # noise densities used by simulation and estimator
F, UV = 300., np.array([320., 240.])                         # focal length, principal point
RBC = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.]])         # camera looks along the x axis of the IMU
BASE = .12                                                   # stereo baseline, right camera at +x of the left one


def simulate(seed, T=40., stereo=False, noise=1., clone_hz=10):
    """Smooth 3D motion in a hall. IMU at 200 Hz with bias and noise, camera at 10 Hz with noisy tracks of point landmarks."""
    r = np.random.RandomState(seed)
    dt = 1 / 200
    n = int(T / dt)
    t = np.arange(n + 1) * dt
    a = 2 * np.pi * t / 20
    ph = r.uniform(0, .6)
    p = np.stack([4 * np.sin(a), 3 * np.sin(2 * a + ph), 1.5 + .4 * np.sin(3 * a) + .1 * np.sin(1.9 * t)], 1)
    v, ac = np.gradient(p, dt, axis=0), None
    ac = np.gradient(v, dt, axis=0)
    yaw = a * 1. + .5 * np.sin(.5 * t)
    e = np.stack([.08 * np.sin(1.1 * t), .07 * np.sin(1.3 * t + 1), yaw], 1)
    Rz = lambda c: np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    R = np.stack([Rz(z) @ exp_so3([0, y, 0]) @ exp_so3([x, 0, 0]) for x, y, z in e])
    w = np.stack([log_so3(R[i].T @ R[i + 1]) / dt for i in range(n)])
    f = np.einsum("nji,nj->ni", R[:-1], (ac[:-1] + ac[1:]) / 2 - G)
    bg, ba = r.normal(0, .01, 3), r.normal(0, .06, 3)
    q = 1 / np.sqrt(dt)
    gyro, acc = w + bg + r.normal(0, SG * q, w.shape), f + ba + r.normal(0, SA * q, f.shape)
    L = r.uniform([-9, -8, -1], [9, 8, 5], (900, 3))         # landmarks: outside the flight area
    L = L[(abs(L[:, 0]) > 5.5) | (abs(L[:, 1]) > 4.5)]
    step = int(200 / clone_hz)
    frames = []
    for i in range(0, n + 1, step):
        c = (L - p[i]) @ R[i] @ RBC
        z = c[:, 2]
        u = F * c[:, :2] / z[:, None] + UV
        ok = (z > .5) & (z < 12) & (abs(u - UV) < UV).all(1)
        ids = np.where(ok)[0]
        m = u[ids] + r.normal(0, noise, (len(ids), 2))
        if stereo:                                           # third number: column in the right image
            m = np.c_[m, u[ids, 0] - F * BASE / z[ids] + r.normal(0, noise, len(ids))]
        bad = r.rand(len(ids)) < .02                         # 2 % wrong matches
        m[bad] += r.uniform(-40, 40, m[bad].shape)
        frames.append(dict(zip(ids.tolist(), m)))
    k = np.arange(0, n + 1, step)
    return dict(dt=dt, gyro=gyro, acc=acc, step=step, frames=frames, R=R[k], p=p[k], v=v[k], bg=bg, ba=ba, L=L, rng=r)


def start_state(s):
    """Start of the estimators: true pose and velocity with small errors, zero biases. (The initialisation procedure of the papers is not part of these files.)"""
    r = s["rng"]
    return [s["R"][0] @ exp_so3(r.normal(0, .005, 3)), s["p"][0].copy(), s["v"][0] + r.normal(0, .03, 3), np.zeros(3), np.zeros(3)]


def dead_reckoning(s, x):
    """Integration of the raw IMU: the reference path."""
    R, p, v = x[0], x[1], x[2]
    out = [p]
    for i in range(len(s["gyro"])):
        a = R @ s["acc"][i] + G
        p, v = p + v * s["dt"] + a * s["dt"] ** 2 / 2, v + a * s["dt"]
        R = R @ exp_so3(s["gyro"][i] * s["dt"])
        if (i + 1) % s["step"] == 0:
            out.append(p)
    return out


class PreInt:
    """Pre-integrated IMU samples between two images."""

    def __init__(s, gyro, acc, dt, bg, ba):
        s.bg, s.ba, s.T = bg.copy(), ba.copy(), 0.
        s.R, s.v, s.p = np.eye(3), np.zeros(3), np.zeros(3)
        s.J = np.zeros((9, 6))                               # d(phi, p, v) / d(bg, ba)
        s.C = np.zeros((9, 9))                               # covariance, order phi, p, v
        for w, a in zip(gyro - bg, acc - ba):
            dR, Jr = exp_so3(w * dt), jac_right(w * dt)
            A = np.eye(9)
            A[:3, :3] = dR.T
            A[3:6, :3], A[3:6, 6:9] = -s.R @ hat(a) * dt ** 2 / 2, np.eye(3) * dt
            A[6:9, :3] = -s.R @ hat(a) * dt
            B = np.zeros((9, 6))
            B[:3, :3], B[3:6, 3:], B[6:9, 3:] = -Jr * dt, -s.R * dt ** 2 / 2, -s.R * dt
            s.J = A @ s.J + B
            s.C = A @ s.C @ A.T + B @ np.diag([SG ** 2 / dt] * 3 + [SA ** 2 / dt] * 3) @ B.T
            s.p = s.p + s.v * dt + s.R @ a * dt ** 2 / 2
            s.v = s.v + s.R @ a * dt
            s.R = s.R @ dR
            s.T += dt
        W = np.zeros((15, 15))
        W[:9, :9] = np.linalg.inv(s.C + 1e-12 * np.eye(9))
        W[9:, 9:] = np.diag([1 / (SBG ** 2 * s.T)] * 3 + [1 / (SBA ** 2 * s.T)] * 3)
        s.W = (W + W.T) / 2

    def predict(s, x):
        R, p, v, bg, ba = x
        d = s.J @ np.r_[bg - s.bg, ba - s.ba]
        return [R @ s.R @ exp_so3(d[:3]), p + v * s.T + G * s.T ** 2 / 2 + R @ (s.p + d[3:6]), v + G * s.T + R @ (s.v + d[6:9]), bg.copy(), ba.copy()]

    def factor(s, a, b):
        """Residual (15) and Jacobians for the states a and b."""
        (Ri, pi, vi, gi, ai), (Rj, pj, vj, gj, aj) = a, b
        d = s.J @ np.r_[gi - s.bg, ai - s.ba]
        rR = log_so3((s.R @ exp_so3(d[:3])).T @ Ri.T @ Rj)
        qp, qv = Ri.T @ (pj - pi - vi * s.T - G * s.T ** 2 / 2), Ri.T @ (vj - vi - G * s.T)
        r = np.r_[rR, qp - s.p - d[3:6], qv - s.v - d[6:9], gj - gi, aj - ai]
        Ji, Jj = np.zeros((15, 15)), np.zeros((15, 15))
        K = np.linalg.inv(jac_right(rR))
        Ji[:3, :3], Jj[:3, :3] = -K @ Rj.T @ Ri, K
        Ji[:3, 9:12] = -K @ exp_so3(rR).T @ jac_right(d[:3]) @ s.J[:3, :3]
        Ji[3:6, :3], Ji[3:6, 3:6], Ji[3:6, 6:9], Jj[3:6, 3:6] = hat(qp), -Ri.T, -Ri.T * s.T, Ri.T
        Ji[6:9, :3], Ji[6:9, 6:9], Jj[6:9, 6:9] = hat(qv), -Ri.T, Ri.T
        Ji[3:9, 9:] = -s.J[3:9]
        Ji[9:, 9:], Jj[9:, 9:] = -np.eye(6), np.eye(6)
        return r, Ji, Jj


def move(x, d):
    return [x[0] @ exp_so3(d[:3]), x[1] + d[3:6], x[2] + d[6:9], x[3] + d[9:12], x[4] + d[12:15]]


def diff(x, y):
    """x minus y in error coordinates."""
    return np.r_[log_so3(y[0].T @ x[0]), x[1] - y[1], x[2] - y[2], x[3] - y[3], x[4] - y[4]]


def point_factor(x, X, z):
    """Reprojection residual and Jacobians (state: phi, p; world point X). z has 2 numbers, or 3 for stereo."""
    b = x[0].T @ (X - x[1])
    c = RBC.T @ b
    if c[2] < .2:
        return None
    u = [F * c[0] / c[2] + UV[0], F * c[1] / c[2] + UV[1]]
    D = [[F / c[2], 0, -F * c[0] / c[2] ** 2], [0, F / c[2], -F * c[1] / c[2] ** 2]]
    if len(z) == 3:
        u.append(u[0] - F * BASE / c[2])
        D.append([F / c[2], 0, -F * (c[0] - BASE) / c[2] ** 2])
    D = np.array(D) @ RBC.T
    return np.array(u) - z, np.c_[D @ hat(b), -D @ x[0].T], D @ x[0].T


def triangulate(obs, X, stereo):
    """Start value of a landmark from its views (list of (state index, z)): stereo depth, or the point nearest to all rays."""
    if stereo:
        k, z = obs[0]
        d = z[0] - z[2]
        if d < .8:
            return None
        Z = F * BASE / d
        return X[k][1] + X[k][0] @ RBC @ np.array([(z[0] - UV[0]) / F * Z, (z[1] - UV[1]) / F * Z, Z])
    A, b = np.zeros((3, 3)), np.zeros(3)
    rays = []
    for k, z in obs:
        q = X[k][0] @ RBC @ np.array([(z[0] - UV[0]) / F, (z[1] - UV[1]) / F, 1.])
        q /= np.linalg.norm(q)
        rays.append(q)
        M = np.eye(3) - np.outer(q, q)
        A, b = A + M, b + M @ X[k][1]
    if max(np.arccos(np.clip(rays[0] @ q, -1, 1)) for q in rays) < np.radians(1.5):
        return None
    return np.linalg.solve(A, b)


class Window:
    """States X, landmarks L (id -> point), observations obs (id -> {frame key: z}), IMU factors between neighbours and one dense prior."""

    def __init__(s, x0, stereo=False):
        s.X, s.keys, s.imu, s.L, s.obs, s.stereo = [x0], [0], [], {}, {}, stereo
        H = np.diag(np.r_[[1 / .005 ** 2] * 3, [1 / .001 ** 2] * 3, [1 / .05 ** 2] * 3, [1 / .015 ** 2] * 3, [1 / .1 ** 2] * 3])
        s.prior = ([x0], H, np.zeros(15))                    # linearisation point, information matrix, information vector

    def add_landmarks(s, min_views=3):
        ix = {k: i for i, k in enumerate(s.keys)}
        for f, o in s.obs.items():
            v = [(ix[k], z) for k, z in o.items() if k in ix]
            if f not in s.L and len(v) >= (1 if s.stereo else min_views):
                P_ = triangulate(v, s.X, s.stereo)
                if P_ is not None and all((RBC.T @ s.X[k][0].T @ (P_ - s.X[k][1]))[2] > .3 for k, _ in v) and np.linalg.norm(P_ - s.X[v[0][0]][1]) < 25:
                    s.L[f] = P_

    def build(s, X, L, use=None):
        """Normal equations with landmarks already eliminated; returns H, b, cost and what is needed for back-substitution."""
        n = 15 * len(X)
        H, b, c = np.zeros((n, n)), np.zeros(n), 0.
        x0, Hp, bp = s.prior
        m = 15 * len(x0)
        d = np.concatenate([diff(a, q) for a, q in zip(X, x0)])
        H[:m, :m] += Hp
        b[:m] += bp - Hp @ d
        c += d @ Hp @ d / 2 - bp @ d
        for i, f in enumerate(s.imu):
            if f is None:
                continue
            r, Ji, Jj = f.factor(X[i], X[i + 1])
            J = np.c_[Ji, Jj]
            k = slice(15 * i, 15 * i + 30)
            H[k, k] += J.T @ f.W @ J
            b[k] -= J.T @ f.W @ r
            c += r @ f.W @ r / 2
        ix = {k: i for i, k in enumerate(s.keys)}
        back = {}
        for f, P_ in L.items():
            if use is not None and f not in use:
                continue
            A, g = np.eye(3) * 1e-4, np.zeros(3)
            cols, W = [], []
            for k, z in s.obs[f].items():
                if k not in ix:
                    continue
                q = point_factor(X[ix[k]], P_, z)
                if q is None:
                    continue
                r, Jx, Jl = q
                e = np.linalg.norm(r)
                w = huber(e, 2.)
                c += e ** 2 / 2 if e < 2 else 2 * e - 2
                i = 15 * ix[k]
                H[i:i + 6, i:i + 6] += w * Jx.T @ Jx
                b[i:i + 6] -= w * Jx.T @ r
                A += w * Jl.T @ Jl
                g -= w * Jl.T @ r
                cols.append(i)
                W.append(w * Jx.T @ Jl)
            if not cols:
                continue
            Ai = np.linalg.inv(A)
            for i, a in zip(cols, W):                        # Schur complement of the landmark
                b[i:i + 6] -= a @ Ai @ g
                for j, q in zip(cols, W):
                    H[i:i + 6, j:j + 6] -= a @ Ai @ q.T
            back[f] = (Ai, g, cols, W)
        return H, b, c, back

    def optimise(s, it=4):
        lam = 1e-5
        H, b, c, back = s.build(s.X, s.L)
        for _ in range(it):
            for _ in range(5):
                d = np.linalg.solve(H + np.diag(np.diag(H) * lam + 1e-9), b)
                X = [move(x, d[15 * i:15 * i + 15]) for i, x in enumerate(s.X)]
                L = dict(s.L)
                for f, (Ai, g, cols, W) in back.items():
                    L[f] = s.L[f] + Ai @ (g - sum(a.T @ d[i:i + 6] for i, a in zip(cols, W)))
                q = s.build(X, L)
                if q[2] < c:
                    break
                lam = max(lam, 1e-7) * 10
            else:
                break
            done = c - q[2] < 1e-4 * abs(c)
            s.X, s.L, (H, b, c, back), lam = X, L, q, lam / 5
            if done:
                break
        ix = {k: i for i, k in enumerate(s.keys)}            # landmarks that do not fit are removed
        for f in list(s.L):
            e = [np.linalg.norm(q[0]) if (q := point_factor(s.X[ix[k]], s.L[f], z)) is not None else 99 for k, z in s.obs[f].items() if k in ix]
            if e and np.mean(e) > 4:
                del s.L[f], s.obs[f]

    def marginalise(s, i):
        """Remove frame i but keep its knowledge: the prior, its IMU factors and the landmarks it saw are condensed into a new prior
        on the remaining frames. The two neighbours of an inner frame are afterwards connected only through that prior."""
        k = s.keys[i]
        use = {f for f in s.L if k in s.obs[f]}
        near = [j for j in (i - 1, i) if 0 <= j < len(s.imu) and s.imu[j] is not None]
        everything, s.imu = s.imu, [f if j in near else None for j, f in enumerate(s.imu)]
        H, b, _, _ = s.build(s.X, s.L, use)
        s.imu = everything
        s._new_prior(H, b, i)
        for f in use:                                        # used landmarks have given their information away and must not be counted twice
            del s.L[f]
            s.obs[f] = {}
        s.imu[max(i - 1, 0):i + 1] = [None] if 0 < i < len(s.imu) else []
        s._forget(i)

    def discard(s, i, preint):
        """Remove frame i and its image; preint joins the IMU samples on both sides, so the motion information is not lost."""
        x0, H, b = s.prior
        if i < len(x0):                                      # the prior speaks about this frame: eliminate it there, too
            d = np.concatenate([diff(a, q) for a, q in zip(s.X, x0)])
            s._new_prior(H, b - H @ d, i, len(x0))
        s.imu[i - 1:i + 1] = [preint]
        s._forget(i)

    def _new_prior(s, H, b, i, m=None):
        m = len(s.X) if m is None else m
        a = np.arange(15 * i, 15 * i + 15)
        o = np.setdiff1d(np.arange(15 * m), a)
        K = np.linalg.solve(H[np.ix_(a, a)] + 1e-9 * np.eye(15), H[np.ix_(a, o)]).T
        N = H[np.ix_(o, o)] - K @ H[np.ix_(a, o)]
        s.prior = ([[q.copy() for q in x] for j, x in enumerate(s.X[:m]) if j != i], (N + N.T) / 2, b[o] - K @ b[a])

    def _forget(s, i):
        k = s.keys[i]
        for f in list(s.obs):
            s.obs[f].pop(k, None)
            if not s.obs[f]:
                del s.obs[f]
                s.L.pop(f, None)
        del s.X[i], s.keys[i]
