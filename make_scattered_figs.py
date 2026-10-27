import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
best="scattered_s1_dense"; d=pd.read_csv(f"scattered_sweep_{best}.csv"); c=pd.read_csv(f"scattered_coords_{best}.csv")
fig,axs=plt.subplots(1,2,figsize=(11,4.2))
for r,g in d.groupby("robot"):
    g=g.sort_values("frac"); axs[0].plot(g.frac*100,g.mean_trace,marker="o",ms=3,label=f"R{int(r)}")
    a=g[g.arrived.astype(str).isin(["True","true","1"])]; axs[1].plot(a.frac*100,a.arrival_step,marker="o",ms=3)
tm=d.groupby("frac").mean_trace.mean(); axs[0].plot(tm.index*100,tm.values,color="k",lw=3,label="team mean")
ta=d[d.arrived.astype(str).isin(["True","true","1"])].groupby("frac").arrival_step.mean(); axs[1].plot(ta.index*100,ta.values,color="k",lw=3,label="team mean (arrived)")
axs[0].set_xlabel("forced-leave f (%)"); axs[0].set_ylabel("mean trace (cov_trace_sum/steps)"); axs[0].set_title(f"{best}: trace vs f"); axs[0].grid(alpha=.3); axs[0].legend(fontsize=6,ncol=3)
axs[1].set_xlabel("forced-leave f (%)"); axs[1].set_ylabel("arrival step"); axs[1].set_title(f"{best}: arrival vs f (arrived only)"); axs[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig("fig_scattered_trace_time.png",dpi=200); plt.close()
fig,ax=plt.subplots(figsize=(7,6))
for i,r in c.iterrows():
    ax.annotate("",xy=(r.goal_x,r.goal_y),xytext=(r.start_x,r.start_y),arrowprops=dict(arrowstyle="->",lw=1))
    ax.plot(r.start_x,r.start_y,"o",ms=5); ax.text(r.start_x,r.start_y,f" {int(r.robot)}",fontsize=7)
ax.set_title("Best scattered: scattered_s1_dense (4x3 grid 200x150 spacing, goal=-start)"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.grid(alpha=.3); ax.set_aspect("equal")
plt.tight_layout(); plt.savefig("fig_scattered_geometry.png",dpi=200); print("figs ok")
