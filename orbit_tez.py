"""Goal near an obstacle, TEZ off vs on, single robot, dashboard gains."""
import numpy as np
import interactive_pg_controller as ipg

ipg.configure(w_goal=2.5, w_info=0.3, w_coll=1.0, w_threat=5.0, r_star=27.0,
              d_min=10.0, eta=0.5, w_max=np.radians(25.0))
ipg.R_threat, ipg.V_cmd = 20.0, 5.0
ipg.r_safe, ipg.mu, ipg.eps_A = 2.0, 0.5, np.radians(40.0)

print("TEZ boundary radius vs relative bearing xi (0 = heading straight at it)")
for xd in (0, 30, 60, 90, 120, 150, 180):
    print("  xi=%3d deg  rho=%5.1f m   (+SENSE_MARGIN -> repulsion starts at %5.1f m)"
          % (xd, ipg.tez_rho(np.radians(xd)), ipg.tez_rho(np.radians(xd)) + ipg.SENSE_MARGIN))

V, DT, T_MAX = 5.0, 0.1, 3000
T = np.zeros(2)


def run(goal, start, tez):
    ipg.use_tez = tez
    pos = np.array(start, float); goal = np.array(goal, float)
    d = goal - pos; th = np.arctan2(d[1], d[0])
    wind, prev = 0.0, np.arctan2(pos[1], pos[0])
    hull = ipg.update_threat_hulls([T], ipg.R_threat)
    for k in range(T_MAX):
        if np.linalg.norm(goal - pos) < 3.0:
            return "reached %4.0fs" % (k * DT), abs(wind) / (2 * np.pi)
        th += ipg.compute_omega(pos, th, goal, [], [], hull, threats=[T]) * DT
        pos = pos + V * DT * np.array([np.cos(th), np.sin(th)])
        a = np.arctan2(pos[1], pos[0]); wind += ipg._wrap(a - prev); prev = a
    return "STUCK", abs(wind) / (2 * np.pi)


print("\ngoal at distance dg from the obstacle, robot approaching from the far side")
print("%-10s %-30s %-30s" % ("dg", "TEZ off", "TEZ on"))
for dg in (22, 25, 30, 35, 40, 50, 60):
    row = "%-10s" % ("%d m" % dg)
    for tez in (False, True):
        res, loops = run((dg, 0.0), (-150, 5.0), tez)
        row += "%-30s" % ("%s  %4.1f loops" % (res, loops))
    print(row)
print("\ngoal at distance dg, robot approaching from the SAME side as the goal")
for dg in (22, 25, 30, 35, 40, 50, 60):
    row = "%-10s" % ("%d m" % dg)
    for tez in (False, True):
        res, loops = run((dg, 0.0), (200, 5.0), tez)
        row += "%-30s" % ("%s  %4.1f loops" % (res, loops))
    print(row)
