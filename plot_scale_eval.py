"""Summary figure for scale_eval.py results.  python plot_scale_eval.py results.json OUT.png"""
import sys, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = json.load(open(sys.argv[1])); OUT = sys.argv[2]
CFG = [("any_N50_S0.71_lm320", "Any-direction · 50 robots · 0.71× arena"),
       ("any_N100_S1_lm320", "Any-direction · 100 robots · 1× arena"),
       ("any_N200_S1.41_lm320", "Any-direction · 200 robots · 1.41× arena"),
       ("any_N200_S1_lm320_dense", "Any-direction · 200 robots · 1× (2× density)"),
       ("any_N100_S1_lm640", "Any-direction · 100 robots · sparse landmarks (640 m)"),
       ("any_N100_S1_nolm", "Any-direction · 100 robots · no landmarks"),
       ("conic_N50_lm320", "Conic (one depot) · 50 robots")]
POL = ["R3f", "heur_tuned", "heur_default", "solo"]
LAB = {"R3f": "RL (rrf_R3)", "heur_tuned": "Heuristic tuned", "heur_default": "Heuristic default", "solo": "Always solo"}
COL = {"R3f": "#2a78d6", "heur_tuned": "#eb6834", "heur_default": "#1baf7a", "solo": "#eda100"}
MK = {"R3f": "o", "heur_tuned": "D", "heur_default": "s", "solo": "^"}
PAN = [("phys_4x", "Score phys_4x (higher = better)"), ("arrival", "Mean arrival time [s]"),
       ("rms_err", "True RMS position error [m]"), ("in_swarm", "Fraction of time in a swarm")]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#52514e", "xtick.color": "#52514e",
    "ytick.color": "#52514e", "axes.grid": True, "grid.color": "#e8e7e3", "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})
fig, axes = plt.subplots(1, 4, figsize=(17, 5.6), sharey=True)
y = np.arange(len(CFG))[::-1]; off = {p: (k - 1.5) * 0.15 for k, p in enumerate(POL)}
for ax, (key, title) in zip(axes, PAN):
    for p in POL:
        v = np.array([[R[f"{c}|{m}|{p}"][key] for m in (700, 701)] for c, _ in CFG])
        for yy, row in zip(y + off[p], v):
            ax.plot([row.min(), row.max()], [yy, yy], color=COL[p], lw=1.2, zorder=2)
        ax.scatter(v.mean(1), y + off[p], marker=MK[p], s=34, color=COL[p], edgecolor="#fcfcfb", linewidth=0.8, zorder=3, label=LAB[p])
    ax.set_title(title, fontsize=9.5, color="#0b0b0b", loc="left"); ax.grid(axis="y", visible=False)
axes[0].set_yticks(y); axes[0].set_yticklabels([lab for _, lab in CFG])
for c_i, (c, _) in enumerate(CFG):
    g = np.mean([R[f"{c}|{m}|R3f"]["goals_frac"] for m in (700, 701)])
    if g < 1: axes[1].annotate(f"RL: {100*(1-g):.1f}% of robots\ndid not arrive", (axes[1].get_xlim()[1], y[c_i]), fontsize=7.5,
                               color="#52514e", ha="right", va="center", xytext=(0, 9), textcoords="offset points")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.55, 1.03))
fig.suptitle("Generalization of the 12-robot RL policy (rrf_R3) vs heuristics — dot = mean of 2 unseen maps, bar = range",
             y=1.08, fontsize=10.5, color="#0b0b0b")
fig.tight_layout(); fig.savefig(OUT, dpi=150, bbox_inches="tight"); print("saved", OUT)
