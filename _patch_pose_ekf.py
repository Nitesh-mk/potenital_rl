"""One-off patch: add the (x, y, theta) pose EKF to dynamic_swarm_rl.py behind
pose_ekf.POSE_EKF. Idempotent-guarded; run from the project folder."""
import sys

P = "dynamic_swarm_rl.py"
s = open(P, encoding="utf-8").read()
if "import pose_ekf as _pose" in s:
    print("already patched"); sys.exit(0)


def rep(old, new, count=1):
    global s
    n = s.count(old)
    if n != count:
        raise SystemExit(f"expected {count} match(es), found {n}: {old[:70]!r}")
    s = s.replace(old, new)


# 1. import
rep("import centralized_ekf_gpt as _ekf_mod\n",
    "import centralized_ekf_gpt as _ekf_mod\nimport pose_ekf as _pose\n")

# 2. initial pose state (separate rng so the existing random stream is unchanged)
rep("""        self.P_hat = [np.diag([3.0, 3.0]) for _ in range(N)]  # list of (2,2)
""", """        self.P_hat = [np.diag([3.0, 3.0]) for _ in range(N)]  # list of (2,2)

        # Pose EKF (x, y, theta) -- see pose_ekf.py. Heading is part of the
        # state; the magnetometer is a measurement. Initial heading: one
        # magnetometer reading.
        self.pose_ekf = bool(_pose.POSE_EKF)
        _hrng = np.random.default_rng(int(seed) + 7919)
        self.th_hat = wrap_to_pi(self.phi_true + _hrng.normal(0.0, self.sigma_phi, N))
        self.P_full = [np.diag([3.0, 3.0, self.sigma_phi ** 2]) for _ in range(N)]
        if self.pose_ekf:
            self.phi_hat = self.th_hat.copy()
""")

# 3. helpers (placed before get_pos)
rep("""    def get_pos(self, true=True):
""", """    # ---- solo/swarm state hand-over (position EKF or pose EKF) ----------
    def _robot_state(self, i):
        \"\"\"Solo filter state of robot i in the form the swarm filter takes.\"\"\"
        if self.pose_ekf:
            return (np.r_[self.x_hat[i], self.th_hat[i]], self.P_full[i].copy())
        return (self.x_hat[i].copy(), self.P_hat[i].copy())

    def _set_robot_state(self, i, st):
        \"\"\"Write a (state, covariance) pair back into robot i's solo filter.\"\"\"
        x, C = st
        if self.pose_ekf:
            self.x_hat[i] = np.asarray(x[:2], dtype=float)
            self.th_hat[i] = wrap_to_pi(float(x[2]))
            self.P_full[i] = np.asarray(C, dtype=float).copy()
            self.P_hat[i] = self.P_full[i][:2, :2].copy()
        else:
            self.x_hat[i] = x
            self.P_hat[i] = C

    def _ekf_extract(self, ekf, m):
        if self.pose_ekf:
            return (ekf.get_pose(m), ekf.get_pose_cov(m))
        return (ekf.get_pos(m).copy(), ekf.get_cov(m).copy())

    def _new_ekf(self, ids, states):
        if self.pose_ekf:
            return _pose.CentralizedPoseEKF(ids, [st[0] for st in states], [st[1] for st in states])
        return CentralizedSwarmEKF(member_ids=ids, positions=[st[0] for st in states],
                                   covariances=[st[1] for st in states])

    def get_pos(self, true=True):
""")

# 4. create_swarm
rep("""        ekf = CentralizedSwarmEKF(
            member_ids=[i, j],
            positions=[self.x_hat[i].copy(), self.x_hat[j].copy()],
            covariances=[self.P_hat[i].copy(), self.P_hat[j].copy()]
        )""", """        ekf = self._new_ekf([i, j], [self._robot_state(i), self._robot_state(j)])""")

# 5. join_swarm
rep("""        self.swarms[sid]['ekf'].add_robot(i, self.x_hat[i].copy(), self.P_hat[i].copy())""",
    """        self.swarms[sid]['ekf'].add_robot(i, *self._robot_state(i))""")

# 6. leave_swarm (leaving robot and last member)
rep("""            pos, cov = self.swarms[sid]['ekf'].remove_robot(i)
            self.x_hat[i] = pos
            self.P_hat[i] = cov""", """            self._set_robot_state(i, self.swarms[sid]['ekf'].remove_robot(i))""")
rep("""                    pos, cov = self.swarms[sid]['ekf'].remove_robot(last)
                    self.x_hat[last] = pos
                    self.P_hat[last] = cov""", """                    self._set_robot_state(last, self.swarms[sid]['ekf'].remove_robot(last))""")

# 7. split_disconnected_swarms
rep("""                extracted[m] = (ekf.get_pos(m).copy(), ekf.get_cov(m).copy())""",
    """                extracted[m] = self._ekf_extract(ekf, m)""")
rep("""                    self.x_hat[m] = extracted[m][0]
                    self.P_hat[m] = extracted[m][1]
                    self.swarm_ids[m] = None""", """                    self._set_robot_state(m, extracted[m])
                    self.swarm_ids[m] = None""")
rep("""                    new_ekf = CentralizedSwarmEKF(
                        member_ids=comp,
                        positions=[extracted[m][0].copy() for m in comp],
                        covariances=[extracted[m][1].copy() for m in comp]
                    )""", """                    new_ekf = self._new_ekf(list(comp), [extracted[m] for m in comp])""")

# 8. legacy merges
rep("""                        pos = ekf_sj.get_pos(m)
                        cov = ekf_sj.get_cov(m)
                        ekf_si.add_robot(m, pos, cov)""", """                        ekf_si.add_robot(m, *self._ekf_extract(ekf_sj, m))""")
rep("""                        pos_m = ekf_sj.get_pos(m)
                        cov_m = ekf_sj.get_cov(m)
                        ekf_si.add_robot(m, pos_m, cov_m)""", """                        ekf_si.add_robot(m, *self._ekf_extract(ekf_sj, m))""")

# 9. heading: the scalar filter is replaced by the pose EKF heading
rep("""    def _update_heading(self):
        K = self.P_phi""", """    def _update_heading(self):
        if self.pose_ekf:
            return   # heading is estimated by the pose EKF (see _pose_ekf_step)
        K = self.P_phi""")

# 10. remember the true heading before motion (for the gyro)
rep("""        _x_prev = self.x_true.copy()   # for odometry-consistent DR
""", """        _x_prev = self.x_true.copy()   # for odometry-consistent DR
        _phi_prev = self.phi_true.copy()   # for the gyro reading (pose EKF)
""")

# 11. pose EKF branch in place of DR + EKF updates
rep("""        # --- DR propagation and EKF updates ---
""", """        # --- Pose EKF (x, y, theta): odometry + gyro, magnetometer, range-bearing ---
        if self.pose_ekf:
            _t0 = _time.perf_counter()
            self._pose_ekf_step(_phi_prev)
            self._phys_prof["ekf_swarm"] += _time.perf_counter() - _t0
            return

        # --- DR propagation and EKF updates ---
""")

# 12. the pose EKF step itself (placed before solo_landmark_update)
rep("""    def solo_landmark_update(self, i, p_true_i, phi_meas_i):
""", """    def _pose_ekf_step(self, phi_prev):
        \"\"\"One pose-EKF cycle for every solo robot and every swarm.

        Inputs: odometry speed v_m (path length / dt + noise), gyro rate
        (true heading change / dt + noise), magnetometer phi_meas, and range-
        bearing readings to landmarks (<= landmark_sense) and swarm-mates
        (<= sense_radius).\"\"\"
        N = self.N
        w_true = wrap_to_pi(self.phi_true - phi_prev) / self.dt
        self.w_gyro = w_true + np.random.randn(N) * self.sigma_omega
        v_o = {i: float(self.v_meas[i]) for i in range(N)}
        w_g = {i: float(self.w_gyro[i]) for i in range(N)}
        p_true = {i: self.x_true[i].copy() for i in range(N)}
        th_true = {i: float(self.phi_true[i]) for i in range(N)}
        phi_m = {i: float(self.phi_meas[i]) for i in range(N)}
        args = (self.landmarks, self.sense_radius, self.landmark_sense,
                self.sigma_r_rr, self.sigma_b_rr, self.sigma_r_lm, self.sigma_b_lm, self.sigma_phi)
        for i in range(N):
            if self.swarm_ids[i] is not None:
                continue
            x, C = self._robot_state(i)
            _pose.propagate_block(x, C, 0, v_o[i], w_g[i], self.dt, self.sigma_v_meas, self.sigma_omega)
            x, n = _pose.update_block(x, C, [i], p_true, th_true, phi_m, *args)
            self.lm_count += n
            self._set_robot_state(i, (x, C))
        for sid, sw in self.swarms.items():
            ekf = sw['ekf']
            ekf.propagate(v_o, w_g, self.dt, self.sigma_v_meas, self.sigma_omega)
            self.rr_count += ekf.update(p_true, th_true, phi_m, *args, sequential=self.ekf_sequential)
        # controller heading = filter heading
        for i in range(N):
            sid = self.swarm_ids[i]
            if sid is not None and sid in self.swarms:
                ekf = self.swarms[sid]['ekf']
                self.phi_hat[i] = ekf.get_pose(i)[2]
                self.P_phi[i] = ekf.get_pose_cov(i)[2, 2]
            else:
                self.phi_hat[i] = self.th_hat[i]
                self.P_phi[i] = self.P_full[i][2, 2]

    def solo_landmark_update(self, i, p_true_i, phi_meas_i):
""")

open(P, "w", encoding="utf-8").write(s)
print("patched", P)
