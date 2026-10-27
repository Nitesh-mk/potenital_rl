"""Seed-9101 conic layout with STRATIFIED goal-Y spread (new sampling).

Same plot style as make_layout_seed9101.py: starts (o) -> goals (X) lines
per robot, landmarks grey. Old goal Y's are read from
leave_components_seed9101.csv (pre-change conic run, frac=0 rows) for an
old-vs-new comparison printed to stdout.
Outputs fig_start_goal_layout_seed9101_spread.png (does not overwrite the
original fig_start_goal_layout_seed9101.png).
"""
import csv, os
import numpy as np

SEED = 9101
proj = os.getcwd()

# --- old goals (CSV, pre-change) ---
old = {}
with open(os.path.join(proj, "leave_components_seed9101.csv"), newline="") as fh:
    for row in csv.DictReader(fh):
        if row.get("condition") == "conic" and int(row["robot"]) not in old:
            old[int(row["robot"])] = row
robots = sorted(old)
old_starts = np.array([[float(old[i]["start_x"]), float(old[i]["start_y"])] for i in robots], float)
old_goals = np.array([[float(old[i]["goal_x"]), float(old[i]["goal_y"])] for i in robots], float)

# --- new goals (regenerated with stratified conic layout) ---
from leave_sweep import build_kw
from swarm_pettingzoo_env import SwarmParallelEnv
np.random.seed(SEED)
kw = build_kw("conic", 600)
env = SwarmParallelEnv(seed=SEED, **{**kw, "max_steps": 600, "resample_seed": False})
env.reset(seed=SEED)
sim = env.sim
starts = np.array(sim.get_pos(True), float)
goals = np.array(sim.final_goals, float)
landmarks = np.array(sim.landmarks, float) if len(sim.landmarks) else np.zeros((0, 2))
regions = sim.cluster_regions
env.close()
print(f"NEW regions={len(regions)} cluster_ids={sim.cluster_ids if hasattr(sim,'cluster_ids') else 'n/a'}")
for i, r in enumerate(regions or []):
    print(f" region r{i}: start={r[0]} goal={r[1]}")

def stats(name, s, g):
    gy = np.sort(g[:, 1]); gaps = np.diff(gy)
    d = np.linalg.norm(g - s, axis=1)
    print(f"{name} goal_y (robot order)={np.round(g[:,1],1).tolist()}")
    print(f"{name} goal_y sorted={np.round(gy,1).tolist()}")
    print(f"{name} goal_y range=({gy.min():.1f},{gy.max():.1f}) span={gy.max()-gy.min():.1f} "
          f"min_gap={gaps.min():.1f} median_gap={np.median(gaps):.1f}")
    print(f"{name} dist min={d.min():.1f} median={np.median(d):.1f} max={d.max():.1f}")
    return d

print("TABLE robot,old_goal_y,new_goal_y,new_goal_x,start_x,start_y,dist_new")
d_new = np.linalg.norm(goals - starts, axis=1)
for i in robots:
    print(f"{i},{old_goals[i,1]:.1f},{goals[i,1]:.1f},{goals[i,0]:.1f},{starts[i,0]:.1f},{starts[i,1]:.1f},{d_new[i]:.1f}")
stats("OLD", old_starts, old_goals)
stats("NEW", starts, goals)
# paired conic_nolm check: same starts/goals, 0 landmarks
np.random.seed(SEED)
env2 = SwarmParallelEnv(seed=SEED, **{**build_kw("conic_nolm", 600), "max_steps": 600, "resample_seed": False})
env2.reset(seed=SEED)
print(f"PAIRED_NOLM landmarks={len(env2.sim.landmarks)} starts_equal={np.allclose(env2.sim.get_pos(True), starts)} goals_equal={np.allclose(env2.sim.final_goals, goals)}")
env2.close()

# --- plot (same style as make_layout_seed9101.py) ---
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
fig, ax = plt.subplots(figsize=(13, 8))
if len(landmarks):
    ax.scatter(landmarks[:, 0], landmarks[:, 1], s=22, c="0.75", marker=".", edgecolors="none", zorder=1, label=f"landmark (n={len(landmarks)})")
cmap = plt.get_cmap("tab20")
for i in robots:
    c = cmap(i % 20)
    sx, sy = starts[i]; gx, gy = goals[i]
    ax.plot([sx, gx], [sy, gy], color=c, lw=1.6, alpha=0.85, zorder=3, label=f"r{i}")
    ax.scatter([sx], [sy], color=c, edgecolors="k", linewidths=0.6, s=70, marker="o", zorder=5)
    ax.scatter([gx], [gy], color=c, edgecolors="k", linewidths=0.6, s=110, marker="X", zorder=5)
    ax.annotate(f"r{i}", (sx, sy), textcoords="offset points", xytext=(6, 6), fontsize=9, color=c, weight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75), zorder=6)
    ax.annotate(f"r{i}", (gx, gy), textcoords="offset points", xytext=(6, -10), fontsize=8, color=c, weight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.6), zorder=6)
handles, labels = ax.get_legend_handles_labels()
extra = [Line2D([0], [0], marker="o", color="k", linestyle="None", markersize=7, markerfacecolor="white", label="start (o)"),
         Line2D([0], [0], marker="X", color="k", linestyle="None", markersize=9, markerfacecolor="white", label="goal (X)")]
ax.legend(handles=handles + extra, loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8, framealpha=0.95, title="robot / symbol")
ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
ax.set_title("Conic seed 9101 (stratified goal-Y spread): start (o) to goal (x) per robot")
ax.set_aspect("equal", adjustable="datalim"); ax.grid(alpha=0.3)
fig.tight_layout()
out = os.path.join(proj, "fig_start_goal_layout_seed9101_spread.png")
fig.savefig(out, dpi=200, bbox_inches="tight")
print(f"SAVED {out} size={os.path.getsize(out)} landmarks={len(landmarks)}")
