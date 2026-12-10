"""One-off patch: with the pose EKF, the heading belief get_heading(true=False)
is the EKF heading instead of the raw magnetometer reading."""
P = "dynamic_swarm_rl.py"
s = open(P, encoding="utf-8").read()
old = """        return self.phi_meas.copy()  # heading is measured, not filtered
"""
new = """        if getattr(self, "pose_ekf", False):
            return self.phi_hat.copy()  # pose EKF heading estimate
        return self.phi_meas.copy()  # heading is measured, not filtered
"""
if new in s:
    print("already patched")
else:
    assert s.count(old) == 1, s.count(old)
    open(P, "w", encoding="utf-8").write(s.replace(old, new)); print("patched", P)
