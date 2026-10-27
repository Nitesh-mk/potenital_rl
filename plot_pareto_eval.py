import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
RL, HEUR, SOLO, TUNED = "#2a78d6", "#eb6834", "#eda100", "#eb6834"
cfgs = [("any50", "Any-direction, 50 robots (3 maps)"), ("flows", "Big map (flows), 60 robots (3 maps)")]
gates = ["H0.95/0.70", "H0.85/0.70", "H0.70/0.70", "H0.50/0.50", "H0.30/0.30", "H0.00/0.00"]
fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.2))
summary = {}
for ax, (c, title) in zip(axs, cfgs):
    r = json.load(open(f"pareto_eval/{c}.json")); maps = sorted({k.split("|")[0] for k in r})
    m = lambda n, f: float(np.mean([r[f"{ms}|{n}"][f] for ms in maps]))
    hx = [m(g, "arrival") for g in gates]; hy = [m(g, "rms_err") for g in gates]
    ax.plot(hx, hy, "-o", color=HEUR, lw=2, ms=6, label="Heuristic, gate sweep (join/stay)", zorder=2)
    for g, x, y in zip(gates, hx, hy):
        ax.annotate(g[1:], (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8, color="#555")
    ax.plot(hx[1], hy[1], "o", ms=12, mfc="none", mec=TUNED, mew=2, label="Tuned heuristic (0.85/0.70)")
    ax.plot(m("RL", "arrival"), m("RL", "rms_err"), "D", color=RL, ms=11, label="RL (rrf_R3)", zorder=3)
    ax.plot(m("solo", "arrival"), m("solo", "rms_err"), "s", color=SOLO, ms=9, label="Always solo")
    ax.set_title(title, fontsize=11); ax.set_xlabel("Mean arrival time per robot (s)  → slower")
    ax.set_ylabel("RMS true position error (m)  → worse"); ax.grid(alpha=.25)
    ax.text(0.02, 0.03, "better = lower-left", transform=ax.transAxes, fontsize=8, color="#777")
    summary[c] = {n: {f: round(m(n, f), 2) for f in ("arrival", "rms_err", "phys_1x", "phys_4x", "in_swarm", "goals_frac")}
                  for n in ["RL", "solo"] + gates}
axs[0].legend(fontsize=8, loc="upper right")
fig.suptitle("RL vs every heuristic gate setting on the same maps (fixed EKF)", fontsize=12)
fig.tight_layout(); fig.savefig("pareto_eval/pareto_rl_vs_heuristic_sweep.png", dpi=150)
json.dump(summary, open("pareto_eval/summary.json", "w"), indent=1)
for c in summary:
    print(c); [print(f"  {n:12s}", v) for n, v in summary[c].items()]
