"""Pose EKF: state (x, y, theta) per robot.

One filter per solo robot and one centralized filter per swarm (stacked state
of all members, in the collective-localization form of Roumeliotis & Bekey).

    propagate : odometry speed v_o and gyro rate w_g drive the unicycle model
                x <- x + v_o dt cos(th + w_g dt/2),  y <- ...,  th <- th + w_g dt
    update    : magnetometer  z = th_i + n                      (every step)
                landmark      z = [r, b] to a known landmark    (when in range)
                robot-robot   z = [r, b] from robot i to robot j (swarm members)
                range/bearing are used directly as polar measurements:
                h = [ ||d||,  atan2(d_y, d_x) - th_i ],  d = p_j - p_i

Switch the simulator to this filter with POSE_EKF = True (or the
`--pose-ekf` flag of train_hybrid_v2.py).
"""
from __future__ import annotations

import numpy as np

POSE_EKF = False      # module switch read by dynamic_swarm_rl


def wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


# ------------------------------------------------------------------ blocks
def propagate_block(x, P, k, v_o, w_g, dt, sigma_v, sigma_w):
    """Unicycle propagation of robot block k of a stacked pose state, in place.

    Returns the 3x3 Jacobian F_k and noise Q_k used (for testing)."""
    s = 3 * k
    th = x[s + 2]
    a = th + 0.5 * w_g * dt                      # mid-step heading
    c, sn = np.cos(a), np.sin(a)
    x[s] += v_o * dt * c
    x[s + 1] += v_o * dt * sn
    x[s + 2] = wrap(th + w_g * dt)
    F = np.array([[1.0, 0.0, -v_o * dt * sn],
                  [0.0, 1.0,  v_o * dt * c],
                  [0.0, 0.0,  1.0]])
    G = np.array([[dt * c, -0.5 * v_o * dt * dt * sn],
                  [dt * sn, 0.5 * v_o * dt * dt * c],
                  [0.0, dt]])
    Q = G @ np.diag([sigma_v ** 2, sigma_w ** 2]) @ G.T
    # P <- F P F^T + Q, touching only the rows/cols of block k
    idx = slice(s, s + 3)
    P[idx, :] = F @ P[idx, :]
    P[:, idx] = P[:, idx] @ F.T
    P[idx, idx] += Q
    return F, Q


def _rb_rows(x, n, ki, kj, landmark, z, sr, sb):
    """Range-bearing row block (2 x n) for observer ki and target kj or a landmark."""
    pi = x[3 * ki:3 * ki + 2]
    th = x[3 * ki + 2]
    pj = landmark if kj is None else x[3 * kj:3 * kj + 2]
    d = pj - pi
    q = float(d @ d)
    r = np.sqrt(q)
    h = np.array([r, wrap(np.arctan2(d[1], d[0]) - th)])
    H = np.zeros((2, n))
    H[0, 3 * ki:3 * ki + 2] = -d / r
    H[1, 3 * ki:3 * ki + 2] = np.array([d[1], -d[0]]) / q
    H[1, 3 * ki + 2] = -1.0
    if kj is not None:
        H[0, 3 * kj:3 * kj + 2] = d / r
        H[1, 3 * kj:3 * kj + 2] = np.array([-d[1], d[0]]) / q
    y = np.array([z[0] - h[0], wrap(z[1] - h[1])])
    R = np.diag([sr ** 2, sb ** 2])
    return H, y, R


def _apply(x, P, H, y, R):
    """EKF update with Joseph-form covariance, in place. Returns new x."""
    S = H @ P @ H.T + R
    K = np.linalg.solve(S, H @ P).T              # P H^T S^-1  (P symmetric)
    x = x + K @ y
    for k in range(2, len(x), 3):
        x[k] = wrap(x[k])
    IKH = np.eye(len(x)) - K @ H
    P[:] = IKH @ P @ IKH.T + K @ R @ K.T
    P[:] = 0.5 * (P + P.T)
    return x


def measure_rb(p_obs, th_obs, p_tgt, sr, sb):
    """Simulated range-bearing reading (true geometry + noise)."""
    d = p_tgt - p_obs
    r = float(np.hypot(d[0], d[1])) + np.random.randn() * sr
    b = wrap(np.arctan2(d[1], d[0]) - th_obs + np.random.randn() * sb)
    return np.array([r, b])


def update_block(x, P, members, p_true, th_true, phi_meas, landmarks,
                 sense_rr, sense_lm, sr_rr, sb_rr, sr_lm, sb_lm, sigma_phi,
                 sequential=False):
    """Magnetometer + landmark + robot-robot update of a stacked pose state.

    members: list of robot ids in block order. Returns (x, number of 2-D
    range-bearing readings fused)."""
    n = len(x)
    M = len(members)
    rows = []
    # magnetometer, every member, every step
    for k, rid in enumerate(members):
        H = np.zeros((1, n)); H[0, 3 * k + 2] = 1.0
        y = np.array([wrap(phi_meas[rid] - x[3 * k + 2])])
        rows.append((H, y, np.array([[sigma_phi ** 2]])))
    n_rb = 0
    # robot-robot, every ordered pair in range
    for ki in range(M):
        ri = members[ki]
        for kj in range(M):
            if ki == kj:
                continue
            rj = members[kj]
            if np.linalg.norm(p_true[rj] - p_true[ri]) > sense_rr:
                continue
            z = measure_rb(p_true[ri], th_true[ri], p_true[rj], sr_rr, sb_rr)
            rows.append(_rb_rows(x, n, ki, kj, None, z, sr_rr, sb_rr))
            n_rb += 1
    # landmarks
    for ki in range(M):
        ri = members[ki]
        for L in landmarks:
            L = np.asarray(L, dtype=float)
            if np.linalg.norm(L - p_true[ri]) > sense_lm:
                continue
            z = measure_rb(p_true[ri], th_true[ri], L, sr_lm, sb_lm)
            rows.append(_rb_rows(x, n, ki, None, L, z, sr_lm, sb_lm))
            n_rb += 1
    if not rows:
        return x, 0
    if sequential:
        # relinearize at the current estimate for every reading
        for (H, y, R) in rows:
            x = _apply(x, P, H, y, R)
        return x, n_rb
    H = np.vstack([r[0] for r in rows])
    y = np.concatenate([r[1] for r in rows])
    m = len(y)
    R = np.zeros((m, m))
    o = 0
    for (_, yy, RR) in rows:
        R[o:o + len(yy), o:o + len(yy)] = RR
        o += len(yy)
    x = _apply(x, P, H, y, R)
    return x, n_rb


# ------------------------------------------------------------------ class
class CentralizedPoseEKF:
    """Centralized pose EKF over the members of one swarm (state 3M).

    Same interface as centralized_ekf_gpt.CentralizedSwarmEKF for positions
    (get_pos / get_cov return 2-D blocks); poses via get_pose / get_pose_cov.
    add_robot / remove_robot and the constructor take and return 3-D poses."""

    def __init__(self, member_ids, poses, covariances):
        self.member_ids = list(member_ids)
        self.x = np.concatenate([np.asarray(p, dtype=float).reshape(3) for p in poses])
        M = len(self.member_ids)
        self.P = np.zeros((3 * M, 3 * M))
        for k, C in enumerate(covariances):
            self.P[3 * k:3 * k + 3, 3 * k:3 * k + 3] = np.asarray(C, dtype=float)

    @property
    def M(self):
        return len(self.member_ids)

    def _k(self, rid):
        return self.member_ids.index(rid)

    def get_pos(self, rid):
        k = self._k(rid)
        return self.x[3 * k:3 * k + 2].copy()

    def get_cov(self, rid):
        k = self._k(rid)
        return self.P[3 * k:3 * k + 2, 3 * k:3 * k + 2].copy()

    def get_pose(self, rid):
        k = self._k(rid)
        return self.x[3 * k:3 * k + 3].copy()

    def get_pose_cov(self, rid):
        k = self._k(rid)
        return self.P[3 * k:3 * k + 3, 3 * k:3 * k + 3].copy()

    def add_robot(self, rid, pose, cov):
        """Augment with a robot that has no shared history (zero cross-covariance)."""
        if rid in self.member_ids:
            return
        n = len(self.x)
        self.member_ids.append(rid)
        self.x = np.concatenate([self.x, np.asarray(pose, dtype=float).reshape(3)])
        P = np.zeros((n + 3, n + 3))
        P[:n, :n] = self.P
        P[n:, n:] = np.asarray(cov, dtype=float)
        self.P = P

    def remove_robot(self, rid):
        """Remove a robot and return its marginal (pose, 3x3 covariance)."""
        k = self._k(rid)
        pose = self.x[3 * k:3 * k + 3].copy()
        cov = self.P[3 * k:3 * k + 3, 3 * k:3 * k + 3].copy()
        keep = np.r_[0:3 * k, 3 * k + 3:len(self.x)]
        self.x = self.x[keep]
        self.P = self.P[np.ix_(keep, keep)]
        self.member_ids.pop(k)
        return pose, cov

    def propagate(self, v_odo, w_gyro, dt, sigma_v, sigma_w):
        for k, rid in enumerate(self.member_ids):
            propagate_block(self.x, self.P, k, v_odo[rid], w_gyro[rid], dt, sigma_v, sigma_w)

    def update(self, p_true, th_true, phi_meas, landmarks, sense_rr, sense_lm,
               sr_rr, sb_rr, sr_lm, sb_lm, sigma_phi, sequential=False):
        self.x, n = update_block(self.x, self.P, self.member_ids, p_true, th_true, phi_meas,
                                 landmarks, sense_rr, sense_lm, sr_rr, sb_rr, sr_lm, sb_lm,
                                 sigma_phi, sequential)
        return n
