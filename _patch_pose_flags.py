"""One-off patch: expose the pose EKF switch in train_hybrid_v2.py,
conic_sim_server.py and interactive_conic_sim.html. Run from the project folder."""
import sys


def patch(path, pairs, marker):
    s = open(path, encoding="utf-8").read()
    if marker in s:
        print("already patched", path); return
    for old, new in pairs:
        n = s.count(old)
        if n != 1:
            raise SystemExit(f"{path}: expected 1 match, found {n}: {old[:70]!r}")
        s = s.replace(old, new)
    open(path, "w", encoding="utf-8").write(s)
    print("patched", path)


patch("train_hybrid_v2.py", [
    ("""          consistent_ekf=False, critic_kind="rolled",
          c_time=0.4,""",
     """          consistent_ekf=False, critic_kind="rolled", pose_ekf=False,
          c_time=0.4,"""),
    ("""    _ekf_mod.CONSISTENT_EKF = bool(consistent_ekf)
""", """    _ekf_mod.CONSISTENT_EKF = bool(consistent_ekf)
    import pose_ekf as _pose_mod
    _pose_mod.POSE_EKF = bool(pose_ekf)
"""),
    ("""                       consistent_ekf=bool(consistent_ekf),
                       critic_kind=str(critic_kind),
                       reward_mode=str(reward_mode),""",
     """                       consistent_ekf=bool(consistent_ekf),
                       pose_ekf=bool(pose_ekf),
                       critic_kind=str(critic_kind),
                       reward_mode=str(reward_mode),"""),
    ("""    p.add_argument("--critic", type=str, default="rolled", choices=["rolled", "set"],""",
     """    p.add_argument("--pose-ekf", action="store_true",
                   help="(x, y, theta) pose EKF: odometry + gyro propagation, "
                        "magnetometer, landmark and robot-robot range-bearing "
                        "updates (pose_ekf.py)")
    p.add_argument("--critic", type=str, default="rolled", choices=["rolled", "set"],"""),
    ("""          consistent_ekf=bool(a.consistent_ekf), critic_kind=a.critic,
          c_time=a.c_time,""",
     """          consistent_ekf=bool(a.consistent_ekf), critic_kind=a.critic,
          pose_ekf=bool(a.pose_ekf),
          c_time=a.c_time,"""),
], "pose_ekf=bool(a.pose_ekf)")

patch("conic_sim_server.py", [
    ('''    "map", "consistent_ekf", "flows_n", "flows_spacing", "flows_scale",
)''', '''    "map", "consistent_ekf", "flows_n", "flows_spacing", "flows_scale",
    "pose_ekf",
)'''),
    ("""        consistent_ekf=False,
    )""", """        consistent_ekf=False,
        # (x, y, theta) pose EKF (pose_ekf.py); overrides the position filter.
        pose_ekf=False,
    )"""),
    ("""    _ekf.CONSISTENT_EKF = bool(p.get("consistent_ekf", False))
""", """    _ekf.CONSISTENT_EKF = bool(p.get("consistent_ekf", False))
    import pose_ekf as _pose_mod
    _pose_mod.POSE_EKF = bool(p.get("pose_ekf", False))
"""),
    ("""        consistent_ekf=bool((_state.get("params") or {}).get("consistent_ekf", False)),
    )""", """        consistent_ekf=bool((_state.get("params") or {}).get("consistent_ekf", False)),
        pose_ekf=bool((_state.get("params") or {}).get("pose_ekf", False)),
    )"""),
], '"pose_ekf",')

patch("interactive_conic_sim.html", [
    ("""        <input type="checkbox" id="ekfChk" onchange="P.consistent_ekf=this.checked; doReset()">
      </label>""", """        <input type="checkbox" id="ekfChk" onchange="P.consistent_ekf=this.checked; doReset()">
      </label>
      <label class="slider-label" style="cursor:pointer;margin-top:4px">
        <span>Pose EKF (x, y, &theta;)</span>
        <input type="checkbox" id="poseChk" onchange="P.pose_ekf=this.checked; doReset()">
      </label>"""),
    ("""  map: 'depot', consistent_ekf: false,
""", """  map: 'depot', consistent_ekf: false, pose_ekf: false,
"""),
], "poseChk")
