import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

def wrap_to_pi(a):
    return (a + np.pi) % (2*np.pi) - np.pi

def rot2(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s],
                     [s,  c]])

def skew2():
    return np.array([[0., -1.],
                     [1.,  0.]])

J = skew2()

# ---- Paper-consistent noise terms ----
def Qi_paper(dt, phi_hat, sigma_v, sigma_phi, v_m):
    # Eq. (4) at k=k' [1]
    C = rot2(phi_hat)
    Qd = np.array([[dt*dt*sigma_v*sigma_v, 0.0],
                   [0.0, dt*dt*sigma_phi*sigma_phi*(v_m*v_m)]])
    return C @ Qd @ C.T

def R_sensor_from_range_bearing(r_m, b_m, sigma_r, sigma_b):
    # Eq. (11) structure [1]
    Jg = np.array([[np.cos(b_m), -r_m*np.sin(b_m)],
                   [np.sin(b_m),  r_m*np.cos(b_m)]])
    return Jg @ np.diag([sigma_r**2, sigma_b**2]) @ Jg.T

def R_theta_term(h, sigma_phi):
    # Eq. (10): extra covariance due to heading error [1]
    a = J @ h
    return np.outer(a, a) * (sigma_phi**2)

def cross_corr_theta(h_a, h_b, sigma_phi):
    # Eq. (12)-(13) concept: same-observer correlation due to shared heading error [1]
    a = J @ h_a
    b = J @ h_b
    return np.outer(a, b) * (sigma_phi**2)


# ---- Centralized EKF Class ----
class CentralizedSwarmEKF:
    """Centralized EKF for a group of robots (2D position-only state).
    Uses functions above for paper-consistent noise models.
    Heading is measured (magnetometer), not a filter state.
    """
    def __init__(self, member_ids, positions, covariances):
        """Initialize with a list of robot ids and their 2D positions/covariances.
        Args:
            member_ids: list of robot indices (e.g. [0, 1, 2])
            positions: list of (2,) arrays
            covariances: list of (2,2) arrays
        """
        self.member_ids = list(member_ids)
        self.M_count = len(member_ids)
        self._id_to_idx = {rid: i for i, rid in enumerate(self.member_ids)}
        # Stacked state vector (2M,)
        self.x_cl = np.concatenate([p.flatten() for p in positions])
        # Build block-diagonal joint covariance (2M, 2M)
        self.P_cl = np.zeros((2*self.M_count, 2*self.M_count))
        for i in range(self.M_count):
            self.P_cl[2*i:2*i+2, 2*i:2*i+2] = covariances[i]

    @property
    def M(self):
        return self.M_count

    def _rebuild_id_map(self):
        self._id_to_idx = {rid: i for i, rid in enumerate(self.member_ids)}

    def _idx(self, robot_id):
        return self._id_to_idx[robot_id]

    def get_pos(self, robot_id):
        ki = self._idx(robot_id)
        return self.x_cl[2*ki:2*ki+2].copy()

    def get_cov(self, robot_id):
        ki = self._idx(robot_id)
        return self.P_cl[2*ki:2*ki+2, 2*ki:2*ki+2].copy()

    def add_robot(self, robot_id, pos, cov):
        """Add a robot to the centralized state."""
        if robot_id in self._id_to_idx:
            return
        self.member_ids.append(robot_id)
        self.M_count += 1
        self._id_to_idx[robot_id] = self.M_count - 1
        self.x_cl = np.concatenate([self.x_cl, pos.flatten()])
        new_P = np.zeros((2*self.M_count, 2*self.M_count))
        new_P[:-2, :-2] = self.P_cl
        new_P[-2:, -2:] = cov
        self.P_cl = new_P

    def remove_robot(self, robot_id):
        """Remove a robot and return its (pos, cov)."""
        ki = self._idx(robot_id)
        pos = self.x_cl[2*ki:2*ki+2].copy()
        cov = self.P_cl[2*ki:2*ki+2, 2*ki:2*ki+2].copy()
        
        self.member_ids.pop(ki)
        self.M_count -= 1
        self._rebuild_id_map()
        self.x_cl = np.delete(self.x_cl, [2*ki, 2*ki+1])
        self.P_cl = np.delete(self.P_cl, [2*ki, 2*ki+1], axis=0)
        self.P_cl = np.delete(self.P_cl, [2*ki, 2*ki+1], axis=1)
        return pos, cov

    def propagate(self, v_meas, phi_meas, dt, sigma_v, sigma_phi):
        """Propagate all members using measured speed and heading.
        Args:
            v_meas: dict robot_id -> measured speed
            phi_meas: dict robot_id -> measured heading
        """
        Q_cl = np.zeros((2*self.M_count, 2*self.M_count))
        for ki, rid in enumerate(self.member_ids):
            vm = v_meas[rid]
            pm = phi_meas[rid]
            # Update state (position only)
            self.x_cl[2*ki]   += dt * vm * np.cos(pm)
            self.x_cl[2*ki+1] += dt * vm * np.sin(pm)
            # Add process noise
            Q_cl[2*ki:2*ki+2, 2*ki:2*ki+2] = Qi_paper(dt, pm, sigma_v, sigma_phi, vm)
        self.P_cl = self.P_cl + Q_cl

    def _apply_one_meas(self, H, z, h_pred, R):
        """Apply a single 2-D measurement update (sequential EKF step)."""
        M2 = 2 * self.M_count
        y = z - h_pred
        S = H @ self.P_cl @ H.T + R          # (2, 2)
        A = self.P_cl @ H.T                  # (2M, 2)
        K = np.linalg.solve(S, A.T).T        # (2M, 2)
        self.x_cl = self.x_cl + K @ y
        self.P_cl = (np.eye(M2) - K @ H) @ self.P_cl

    def ekf_update(self, p_true, phi_meas_arr, landmarks,
                   sense_rr, sense_lm,
                   sigma_r_rr, sigma_b_rr, sigma_r_lm, sigma_b_lm, sigma_phi,
                   sequential=False):
        """Centralized EKF measurement update (robot-robot + landmarks).

        Args:
            sequential: if True, fuse each 2-D measurement one-by-one with a
                tiny 2x2 Kalman gain (faster for large swarms; ignores
                same-observer heading cross-correlations in R). If False,
                use the joint batch update (original paper-style).
        """
        if sequential:
            return self._ekf_update_sequential(
                p_true, phi_meas_arr, landmarks,
                sense_rr, sense_lm,
                sigma_r_rr, sigma_b_rr, sigma_r_lm, sigma_b_lm, sigma_phi,
            )
        return self._ekf_update_batch(
            p_true, phi_meas_arr, landmarks,
            sense_rr, sense_lm,
            sigma_r_rr, sigma_b_rr, sigma_r_lm, sigma_b_lm, sigma_phi,
        )

    def _ekf_update_sequential(self, p_true, phi_meas_arr, landmarks,
                               sense_rr, sense_lm,
                               sigma_r_rr, sigma_b_rr, sigma_r_lm, sigma_b_lm,
                               sigma_phi):
        """Fuse measurements one-at-a-time (2x2 S each)."""
        M = self.M_count
        if M == 0:
            return 0
        n_meas = 0
        M2 = 2 * M

        # Robot-robot
        for ki, ri in enumerate(self.member_ids):
            CiT = rot2(phi_meas_arr[ri]).T
            for kj, rj in enumerate(self.member_ids):
                if ki == kj:
                    continue
                d_global = p_true[rj] - p_true[ri]
                if np.linalg.norm(d_global) > sense_rr:
                    continue
                d_i = CiT @ d_global
                r_true = np.linalg.norm(d_i)
                b_true = np.arctan2(d_i[1], d_i[0])
                r_m = r_true + np.random.randn() * sigma_r_rr
                b_m = wrap_to_pi(b_true + np.random.randn() * sigma_b_rr)
                z = np.array([r_m * np.cos(b_m), r_m * np.sin(b_m)])
                pi_hat = self.x_cl[2 * ki:2 * ki + 2]
                pj_hat = self.x_cl[2 * kj:2 * kj + 2]
                h = CiT @ (pj_hat - pi_hat)
                H = np.zeros((2, M2))
                H[:, 2 * ki:2 * ki + 2] = -CiT
                H[:, 2 * kj:2 * kj + 2] = CiT
                R = R_sensor_from_range_bearing(r_m, b_m, sigma_r_rr, sigma_b_rr)
                R = R + R_theta_term(h, sigma_phi)
                self._apply_one_meas(H, z, h, R)
                n_meas += 1

        # Landmarks
        for ki, ri in enumerate(self.member_ids):
            CiT = rot2(phi_meas_arr[ri]).T
            pi_true = p_true[ri]
            for pL in landmarks:
                d_global = pL - pi_true
                if np.linalg.norm(d_global) > sense_lm:
                    continue
                d_i = CiT @ d_global
                r_true = np.linalg.norm(d_i)
                b_true = np.arctan2(d_i[1], d_i[0])
                r_m = r_true + np.random.randn() * sigma_r_lm
                b_m = wrap_to_pi(b_true + np.random.randn() * sigma_b_lm)
                z = np.array([r_m * np.cos(b_m), r_m * np.sin(b_m)])
                pi_hat = self.x_cl[2 * ki:2 * ki + 2]
                h = CiT @ (pL - pi_hat)
                H = np.zeros((2, M2))
                H[:, 2 * ki:2 * ki + 2] = -CiT
                R = R_sensor_from_range_bearing(r_m, b_m, sigma_r_lm, sigma_b_lm)
                R = R + R_theta_term(h, sigma_phi)
                self._apply_one_meas(H, z, h, R)
                n_meas += 1

        return n_meas

    def _ekf_update_batch(self, p_true, phi_meas_arr, landmarks,
                          sense_rr, sense_lm,
                          sigma_r_rr, sigma_b_rr, sigma_r_lm, sigma_b_lm,
                          sigma_phi):
        """Joint batch update (original centralized form)."""
        M = self.M_count
        if M == 0: return 0
        edges_by_k = {k: [] for k in range(M)}
        z_blocks, h_blocks, H_blocks = [], [], []
        meta = []

        # Symmetric Robot-robot measurements within swarm
        for ki, ri in enumerate(self.member_ids):
            CiT = rot2(phi_meas_arr[ri]).T
            for kj, rj in enumerate(self.member_ids):
                if ki == kj: continue
                d_global = p_true[rj] - p_true[ri]
                if np.linalg.norm(d_global) > sense_rr: continue
                
                d_i = CiT @ d_global
                r_true = np.linalg.norm(d_i)
                b_true = np.arctan2(d_i[1], d_i[0])
                r_m = r_true + np.random.randn() * sigma_r_rr
                b_m = wrap_to_pi(b_true + np.random.randn() * sigma_b_rr)
                z_ij = np.array([r_m * np.cos(b_m), r_m * np.sin(b_m)])
                
                pi_hat = self.x_cl[2*ki:2*ki+2]
                pj_hat = self.x_cl[2*kj:2*kj+2]
                h_ij = CiT @ (pj_hat - pi_hat)
                
                H_ij = np.zeros((2, 2*M))
                H_ij[:, 2*ki:2*ki+2] = -CiT
                H_ij[:, 2*kj:2*kj+2] = CiT
                
                idx = len(z_blocks)
                z_blocks.append(z_ij)
                h_blocks.append(h_ij)
                H_blocks.append(H_ij)
                meta.append((ki, idx, h_ij, r_m, b_m, sigma_r_rr, sigma_b_rr))
                edges_by_k[ki].append(idx)

        # Robot-landmark measurements
        for ki, ri in enumerate(self.member_ids):
            CiT = rot2(phi_meas_arr[ri]).T
            pi_true = p_true[ri]
            pi_hat = self.x_cl[2*ki:2*ki+2]
            for pL in landmarks:
                d_global = pL - pi_true
                if np.linalg.norm(d_global) > sense_lm: continue
                
                d_i = CiT @ d_global
                r_true = np.linalg.norm(d_i)
                b_true = np.arctan2(d_i[1], d_i[0])
                r_m = r_true + np.random.randn() * sigma_r_lm
                b_m = wrap_to_pi(b_true + np.random.randn() * sigma_b_lm)
                z_iL = np.array([r_m * np.cos(b_m), r_m * np.sin(b_m)])
                h_iL = CiT @ (pL - pi_hat)
                
                H_iL = np.zeros((2, 2*M))
                H_iL[:, 2*ki:2*ki+2] = -CiT
                
                idx = len(z_blocks)
                z_blocks.append(z_iL)
                h_blocks.append(h_iL)
                H_blocks.append(H_iL)
                meta.append((ki, idx, h_iL, r_m, b_m, sigma_r_lm, sigma_b_lm))
                edges_by_k[ki].append(idx)

        m = len(z_blocks)
        if m > 0:
            z = np.concatenate(z_blocks, axis=0)
            h = np.concatenate(h_blocks, axis=0)
            H = np.vstack(H_blocks)
            R = np.zeros((2*m, 2*m))
            for (ki, idx, h_pred, r_m, b_m, sr, sb) in meta:
                R_sensor = R_sensor_from_range_bearing(r_m, b_m, sr, sb)
                R_th = R_theta_term(h_pred, sigma_phi)
                R[2*idx:2*idx+2, 2*idx:2*idx+2] = R_sensor + R_th
            for ki in range(M):
                idxs = edges_by_k[ki]
                if len(idxs) <= 1: continue
                for a in range(len(idxs)):
                    for b in range(a+1, len(idxs)):
                        ia, ib = idxs[a], idxs[b]
                        h_a = meta[ia][2]; h_b = meta[ib][2]
                        C_ab = cross_corr_theta(h_a, h_b, sigma_phi)
                        R[2*ia:2*ia+2, 2*ib:2*ib+2] = C_ab
                        R[2*ib:2*ib+2, 2*ia:2*ia+2] = C_ab.T
            y = z - h
            S = H @ self.P_cl @ H.T + R
            # K = P H^T S^{-1}  via solve (avoids forming inv(S))
            A = self.P_cl @ H.T
            K = np.linalg.solve(S, A.T).T
            self.x_cl = self.x_cl + K @ y
            In = np.eye(2*M)
            self.P_cl = (In - K @ H) @ self.P_cl
        return m


# =============================================
# Standalone simulation (only when run directly)
# =============================================
if __name__ == "__main__":
    # -----------------------------
    # Simulation parameters
    # -----------------------------
    np.random.seed(4)

    N = 3
    dt = 0.1
    T_total = 200.0
    steps = int(T_total/dt)

    # Motion: straight line, omega=0
    v_cmd = 0.5
    sigma_v_true = 0.03
    sigma_v_meas = 0.03

    # Magnetometer (absolute heading), bounded variance [1]
    sigma_phi = np.deg2rad(2.0)

    # Inter-robot range/bearing
    sigma_r_rr = 0.08
    sigma_b_rr = np.deg2rad(2.0)
    R_sense_rr = 3.2

    # Landmark range/bearing (can set same as rr)
    sigma_r_lm = 0.08
    sigma_b_lm = np.deg2rad(2.0)
    R_sense_lm = 1.0

    # Starts/goals
    starts = np.c_[np.zeros(N), np.linspace(0.0, 3.5, N)]
    goals  = np.c_[np.full(N, 8.0),  np.linspace(0.5, 4.0, N)]

    # True state
    p_true = starts.copy()
    phi_true = np.arctan2(goals[:, 1] - starts[:, 1], goals[:, 0] - starts[:, 0])
    phi_true = wrap_to_pi(phi_true)

    # ---- Known landmarks in global frame ----
    landmarks = np.array([
        [6.2, 1.8],
        [80, 6]
    ], dtype=float)
    L = landmarks.shape[0]

    # -----------------------------
    # Estimators
    # -----------------------------
    # Dead reckoning
    x_dr = starts.copy()

    # Central CL EKF (stacked positions only) [1]
    x_cl = starts.copy().reshape(-1)   # 2N
    P_cl = np.eye(2*N) * (0.05**2)
    I2N = np.eye(2*N)

    # Logs
    true_log = np.zeros((steps, N, 2))
    dr_log   = np.zeros((steps, N, 2))
    cl_log   = np.zeros((steps, N, 2))
    phi_meas_log = np.zeros((steps, N))

    # -----------------------------
    # Main loop
    # -----------------------------
    for k in range(steps):
        # True motion
        v_true = v_cmd + np.random.randn(N)*sigma_v_true
        p_true[:, 0] += dt * v_true * np.cos(phi_true)
        p_true[:, 1] += dt * v_true * np.sin(phi_true)

        # Magnetometer heading measurements (absolute orientation) [1]
        phi_meas = wrap_to_pi(phi_true + np.random.randn(N)*sigma_phi)
        phi_meas_log[k] = phi_meas

        # Velocity measurements used by filters [1]
        v_m = v_cmd + np.random.randn(N)*sigma_v_meas

        # --- DR propagation
        x_dr[:, 0] += dt * v_m * np.cos(phi_meas)
        x_dr[:, 1] += dt * v_m * np.sin(phi_meas)

        # --- CL propagation
        x_rs = x_cl.reshape(N, 2)
        x_rs[:, 0] += dt * v_m * np.cos(phi_meas)
        x_rs[:, 1] += dt * v_m * np.sin(phi_meas)
        x_cl = x_rs.reshape(-1)

        # Q from paper Eq. (4)-(5) [1]
        Q_cl = np.zeros((2*N, 2*N))
        for i in range(N):
            Q_i = Qi_paper(dt, phi_meas[i], sigma_v_meas, sigma_phi, v_m[i])
            Q_cl[2*i:2*i+2, 2*i:2*i+2] = Q_i
        P_cl = P_cl + Q_cl  # F=I (position-only propagation) [1]

        # -----------------------------
        # Build stacked measurements:
        #  - robot->robot (directed, within R_sense_rr)
        #  - robot->landmark (within R_sense_lm)
        # and include same-observer correlations across BOTH types [1].
        # -----------------------------
        edges_by_i = {i: [] for i in range(N)}  # measurement block indices per observer

        z_blocks, h_blocks, H_blocks = [], [], []
        meta = []  # (observer i, block_idx, h_pred, r_m, b_m, sigma_r, sigma_b)

        # --- robot->robot measurements
        for i in range(N):
            CiT = rot2(phi_meas[i]).T
            for j in range(N):
                if i == j:
                    continue
                d_global = p_true[j] - p_true[i]
                if np.linalg.norm(d_global) > R_sense_rr:
                    continue

                d_i = CiT @ d_global
                r_true = np.linalg.norm(d_i)
                b_true = np.arctan2(d_i[1], d_i[0])

                r_m_ij = r_true + np.random.randn()*sigma_r_rr
                b_m_ij = wrap_to_pi(b_true + np.random.randn()*sigma_b_rr)

                z_ij = np.array([r_m_ij*np.cos(b_m_ij), r_m_ij*np.sin(b_m_ij)])

                pi_hat = x_cl[2*i:2*i+2]
                pj_hat = x_cl[2*j:2*j+2]
                h_ij = CiT @ (pj_hat - pi_hat)  # Eq. (7) structure [1]

                H_ij = np.zeros((2, 2*N))
                H_ij[:, 2*i:2*i+2] = -CiT
                H_ij[:, 2*j:2*j+2] =  CiT

                idx = len(z_blocks)
                z_blocks.append(z_ij)
                h_blocks.append(h_ij)
                H_blocks.append(H_ij)
                meta.append((i, idx, h_ij, r_m_ij, b_m_ij, sigma_r_rr, sigma_b_rr))
                edges_by_i[i].append(idx)

        # --- robot->landmark measurements
        for i in range(N):
            CiT = rot2(phi_meas[i]).T
            pi_true = p_true[i]
            pi_hat = x_cl[2*i:2*i+2]
            for ell in range(L):
                pL = landmarks[ell]
                d_global = pL - pi_true
                if np.linalg.norm(d_global) > R_sense_lm:
                    continue

                # true in robot frame
                d_i = CiT @ d_global
                r_true = np.linalg.norm(d_i)
                b_true = np.arctan2(d_i[1], d_i[0])

                # noisy range/bearing
                r_m = r_true + np.random.randn()*sigma_r_lm
                b_m = wrap_to_pi(b_true + np.random.randn()*sigma_b_lm)

                z_iL = np.array([r_m*np.cos(b_m), r_m*np.sin(b_m)])

                # predicted: C^T(pL - p_i_hat) (same structure as Eq. (7)) [1]
                h_iL = CiT @ (pL - pi_hat)

                # Jacobian only wrt robot i position block
                H_iL = np.zeros((2, 2*N))
                H_iL[:, 2*i:2*i+2] = -CiT

                idx = len(z_blocks)
                z_blocks.append(z_iL)
                h_blocks.append(h_iL)
                H_blocks.append(H_iL)
                meta.append((i, idx, h_iL, r_m, b_m, sigma_r_lm, sigma_b_lm))
                edges_by_i[i].append(idx)

        # --- EKF update with stacked measurements
        m = len(z_blocks)
        if m > 0:
            z = np.concatenate(z_blocks, axis=0)   # (2m,)
            h = np.concatenate(h_blocks, axis=0)   # (2m,)
            H = np.vstack(H_blocks)                # (2m,2N)

            R = np.zeros((2*m, 2*m))

            # diagonal blocks: R_sensor + R_theta [1]
            for (i, idx, h_pred, r_m, b_m, sr, sb) in meta:
                R_sensor = R_sensor_from_range_bearing(r_m, b_m, sr, sb)  # Eq.(11) [1]
                R_th = R_theta_term(h_pred, sigma_phi)                   # Eq.(10) [1]
                R[2*idx:2*idx+2, 2*idx:2*idx+2] = R_sensor + R_th

            # off-diagonal blocks: same-observer correlations across ALL meas types [1]
            for i in range(N):
                idxs = edges_by_i[i]
                if len(idxs) <= 1:
                    continue
                for a in range(len(idxs)):
                    for b in range(a+1, len(idxs)):
                        ia, ib = idxs[a], idxs[b]
                        h_a = meta[ia][2]
                        h_b = meta[ib][2]
                        C_ab = cross_corr_theta(h_a, h_b, sigma_phi)  # Eq.(12)-(13) idea [1]
                        R[2*ia:2*ia+2, 2*ib:2*ib+2] = C_ab
                        R[2*ib:2*ib+2, 2*ia:2*ia+2] = C_ab.T

            y = z - h
            S = H @ P_cl @ H.T + R
            K = np.linalg.solve(S, (P_cl @ H.T).T).T
            x_cl = x_cl + K @ y
            P_cl = (I2N - K @ H) @ P_cl

        # logs
        true_log[k] = p_true
        dr_log[k] = x_dr
        cl_log[k] = x_cl.reshape(N, 2)

    # -----------------------------
    # Animation
    # -----------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_title("True vs DR vs Central EKF CL (robot-robot + landmark range/bearing)")
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, alpha=0.3)

    ax.scatter(starts[:,0], starts[:,1], c="tab:blue", s=25, label="starts")
    ax.scatter(goals[:,0], goals[:,1], c="tab:green", s=25, label="goals")
    ax.scatter(landmarks[:,0], landmarks[:,1], c="tab:purple", s=50, marker="*", label="landmarks")

    sc_true = ax.scatter(true_log[0,:,0], true_log[0,:,1], c="k", s=28, label="true")
    sc_dr   = ax.scatter(dr_log[0,:,0],   dr_log[0,:,1],   c="tab:red", s=28, label="DR")
    sc_cl   = ax.scatter(cl_log[0,:,0],   cl_log[0,:,1],   c="tab:orange", s=28, label="EKF CL")

    true_lines = [ax.plot([], [], color="k", lw=1, alpha=0.6)[0] for _ in range(N)]
    dr_lines   = [ax.plot([], [], color="tab:red", lw=1, alpha=0.6)[0] for _ in range(N)]
    cl_lines   = [ax.plot([], [], color="tab:orange", lw=1.2, alpha=0.8)[0] for _ in range(N)]

    quiv = ax.quiver(cl_log[0,:,0], cl_log[0,:,1],
                     np.cos(phi_meas_log[0]), np.sin(phi_meas_log[0]),
                     angles='xy', scale_units='xy', scale=3.2, width=0.004,
                     color="tab:gray", alpha=0.7, label="mag heading (meas)")

    all_x = np.r_[starts[:,0], goals[:,0], landmarks[:,0], true_log[:,:,0].ravel(), dr_log[:,:,0].ravel(), cl_log[:,:,0].ravel()]
    all_y = np.r_[starts[:,1], goals[:,1], landmarks[:,1], true_log[:,:,1].ravel(), dr_log[:,:,1].ravel(), cl_log[:,:,1].ravel()]
    pad = 0.8
    ax.set_xlim(all_x.min()-pad, all_x.max()+pad)
    ax.set_ylim(all_y.min()-pad, all_y.max()+pad)
    ax.legend(loc="upper left")

    time_text = ax.text(0.02, 0.02, "", transform=ax.transAxes)

    def init():
        return [sc_true, sc_dr, sc_cl, quiv, *true_lines, *dr_lines, *cl_lines, time_text]

    def update(frame):
        sc_true.set_offsets(true_log[frame])
        sc_dr.set_offsets(dr_log[frame])
        sc_cl.set_offsets(cl_log[frame])

        for i in range(N):
            true_lines[i].set_data(true_log[:frame+1, i, 0], true_log[:frame+1, i, 1])
            dr_lines[i].set_data(dr_log[:frame+1, i, 0], dr_log[:frame+1, i, 1])
            cl_lines[i].set_data(cl_log[:frame+1, i, 0], cl_log[:frame+1, i, 1])

        pts = cl_log[frame]
        quiv.set_offsets(pts)
        quiv.set_UVC(np.cos(phi_meas_log[frame]), np.sin(phi_meas_log[frame]))

        time_text.set_text(f"t = {frame*dt:.1f} s")
        return [sc_true, sc_dr, sc_cl, quiv, *true_lines, *dr_lines, *cl_lines, time_text]

    ani = FuncAnimation(fig, update, frames=steps, init_func=init, interval=50, blit=True)
    plt.show()

    # -----------------------------
    # RMSE
    # -----------------------------
    err_dr = np.linalg.norm(dr_log - true_log, axis=2)
    err_cl = np.linalg.norm(cl_log - true_log, axis=2)
    rmse_dr = np.sqrt(np.mean(err_dr**2, axis=1))
    rmse_cl = np.sqrt(np.mean(err_cl**2, axis=1))

    plt.figure(figsize=(8,4))
    plt.plot(np.arange(steps)*dt, rmse_dr, label="DR (prop-only) RMSE")
    plt.plot(np.arange(steps)*dt, rmse_cl, label="EKF CL + landmarks RMSE")
    plt.xlabel("time [s]")
    plt.ylabel("RMSE [m] (avg over robots)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.title("RMSE: DR vs Central EKF (robot-robot + landmark updates)")
    plt.show()
