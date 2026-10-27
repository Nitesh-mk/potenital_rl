import csv, json, os, sys
import numpy as np

SEED=9101
proj=os.getcwd()
csv_path=os.path.join(proj,"leave_components_seed9101.csv")
rows=[]
with open(csv_path, newline="") as fh:
    r=csv.DictReader(fh)
    for row in r:
        if row.get("condition")=="conic":
            rows.append(row)
# dedup by robot, first occurrence (frac 0.0)
by={}
for row in rows:
    i=int(row["robot"])
    if i not in by:
        by[i]=row
robots=sorted(by)
print(f"CSV conic unique robots: {robots} count={len(robots)}")
starts_csv=np.array([[float(by[i]["start_x"]), float(by[i]["start_y"])] for i in robots], float)
goals_csv=np.array([[float(by[i]["goal_x"]), float(by[i]["goal_y"])] for i in robots], float)
init_csv=np.array([float(by[i]["init_dist"]) for i in robots], float)
print("CSV init_dist:", np.round(init_csv,3).tolist())

# Regenerate deterministically
starts=starts_csv; goals=goals_csv; landmarks=None; regen_ok=False; verify_msg=""
try:
    from leave_sweep import build_kw
    from swarm_pettingzoo_env import SwarmParallelEnv
    np.random.seed(SEED)
    kw=build_kw("conic", 600)
    print("build_kw keys sample:", {k:kw[k] for k in list(kw)[:5]})
    env=SwarmParallelEnv(seed=SEED, **{**kw, "max_steps":600, "resample_seed":False})
    env.reset(seed=SEED)
    sim=env.sim
    starts_reg=np.array(sim.get_pos(True), float)
    goals_reg=np.array(sim.final_goals, float)
    try:
        landmarks=np.array(sim.landmarks, float)
    except Exception as e:
        print("landmarks attr error", e)
        landmarks=None
    env.close()
    print(f"REGEN N={starts_reg.shape} landmarks shape={None if landmarks is None else landmarks.shape}")
    if landmarks is not None:
        print("landmarks head:", np.round(landmarks[:5],2).tolist())
    max_ds=float(np.max(np.abs(starts_reg-starts_csv))) if starts_reg.shape==starts_csv.shape else float("nan")
    max_dg=float(np.max(np.abs(goals_reg-goals_csv))) if goals_reg.shape==goals_csv.shape else float("nan")
    verify_msg=f"max|regen-CSV| start={max_ds:.3e} goal={max_dg:.3e}"
    print("VERIFY", verify_msg)
    if starts_reg.shape==(12,2) and goals_reg.shape==(12,2) and max_ds<1e-6 and max_dg<1e-6:
        starts, goals = starts_reg, goals_reg
        regen_ok=True
        print("Using REGENERATED starts/goals (match CSV)")
    else:
        print("WARNING regen mismatch/shape; using CSV starts/goals")
except Exception as e:
    import traceback; traceback.print_exc()
    print(f"REGEN FAILED: {e}; using CSV")

dists=np.linalg.norm(goals-starts, axis=1)
print("TABLE robot,start_x,start_y,goal_x,goal_y,dist")
for i in robots:
    sx,sy=starts[i]; gx,gy=goals[i]
    print(f"{i},{sx:.3f},{sy:.3f},{gx:.3f},{gy:.3f},{dists[i]:.3f}")
print(f"DIST min={dists.min():.3f} median={np.median(dists):.3f} max={dists.max():.3f} mean={dists.mean():.3f}")
# also compare dist to init_dist csv
print(f"DIST vs CSV init_dist maxdiff={np.max(np.abs(dists-init_csv)):.3e}")

# Plot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(13,8))
# landmarks background first
if landmarks is not None and len(landmarks)>0:
    lm=np.asarray(landmarks,float)
    # landmarks may be >2 cols; take first 2
    if lm.ndim==2 and lm.shape[1]>=2:
        ax.scatter(lm[:,0], lm[:,1], s=22, c="0.75", marker=".", edgecolors="none", zorder=1, label=f"landmark (n={len(lm)})")
cmap=plt.get_cmap("tab20")
for i in robots:
    c=cmap(i % 20)
    sx,sy=starts[i]; gx,gy=goals[i]
    ax.plot([sx,gx],[sy,gy], color=c, lw=1.6, alpha=0.85, zorder=3, label=f"r{i}")
    ax.scatter([sx],[sy], color=c, edgecolors="k", linewidths=0.6, s=70, marker="o", zorder=5)
    ax.scatter([gx],[gy], color=c, edgecolors="k", linewidths=0.6, s=110, marker="X", zorder=5)
    ax.annotate(f"r{i}", (sx,sy), textcoords="offset points", xytext=(6,6), fontsize=9, color=c, weight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75), zorder=6)
    ax.annotate(f"r{i}", (gx,gy), textcoords="offset points", xytext=(6,-10), fontsize=8, color=c, weight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.6), zorder=6)
# generic marker legend proxies
from matplotlib.lines import Line2D
handles, labels = ax.get_legend_handles_labels()
extra=[Line2D([0],[0], marker="o", color="k", linestyle="None", markersize=7, markerfacecolor="white", label="start (o)"),
       Line2D([0],[0], marker="X", color="k", linestyle="None", markersize=9, markerfacecolor="white", label="goal (X)")]
# combine: robot handles + extra (landmark already in handles if present)
ax.legend(handles=handles+extra, loc="upper left", bbox_to_anchor=(1.02,1.0), fontsize=8, framealpha=0.95, title="robot / symbol")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.set_title("Conic seed 9101: start (o) to goal (x) per robot")
ax.set_aspect("equal", adjustable="datalim")
ax.grid(alpha=0.3)
fig.tight_layout()
out=os.path.join(proj,"fig_start_goal_layout_seed9101.png")
fig.savefig(out, dpi=200, bbox_inches="tight")
print(f"SAVED {out} size={os.path.getsize(out)} landmarks={0 if landmarks is None else len(landmarks)} regen_ok={regen_ok} verify={verify_msg}")
