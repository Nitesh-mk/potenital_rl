"""Time vs accuracy trade-off per config from scale_eval.py results.
    python plot_scale_tradeoff.py results.json OUT.png"""
import sys, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = json.load(open(sys.argv[1])); OUT = sys.argv[2]
CFG = [("any_N50_S0.71_lm320", "Any-direction · 50 robots · 0.71× arena"),
       ("any_N100_S1_lm320", "Any-direction · 100 robots · 1× arena"),
       ("any_N200_S1.41_lm320", "Any-direction · 200 robots · 1.41× arena"),
       ("any_N200_S1_lm320_dense", "Any-direction · 200 robots · 2× density"),
       ("any_N100_S1_lm640", "Any-direction · 100 robots · sparse landmarks"),
       ("any_N100_S1_nolm", "Any-direction · 100 robots · no landmarks"),
       ("conic_N50_lm320", "Conic (one depot) · 50 robots")]
POL = ["R3f", "heur_tuned", "heur_default", "solo"]
LAB = {"R3f": "RL (rrf_R3)", "heur_tuned": "Heuristic tuned", "heur_default": "Heuristic default", "solo": "Always solo"}
COL = {"R3f": "#2a78d6", "heur_tuned": "#eb6834", "heur_default": "#1baf7a", "solo": "#eda100"}
MK = {"R3f": "o", "heur_tuned": "D", "heur_default": "s", "solo": "^"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#52514e", "xtick.color": "#52514e",
    "ytick.color": "#52514e", "axes.grid": True, "grid.color": "#e8e7e3", "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})
fig, axes = plt.subplots(2, 4, figsize=(17, 8.2))
for ax, (c, title) in zip(axes.ravel(), CFG):
    for p in POL:
        pts = np.array([[R[f"{c}|{m}|{p}"]["arrival"], R[f"{c}|{m}|{p}"]["rms_err"]] for m in (700, 701)])
        ax.scatter(pts[:, 0], pts[:, 1], marker=MK[p], s=26, facecolor="none", edgecolor=COL[p], linewidth=1.0, alpha=0.75, zorder=2)
        ax.plot(pts[:, 0], pts[:, 1], color=COL[p], lw=0.8, alpha=0.5, zorder=1)
        mu = pts.mean(0)
        ax.scatter(*mu, marker=MK[p], s=70, color=COL[p], edgecolor="#fcfcfb", linewidth=1.0, zorder=3)
        g = np.mean([R[f"{c}|{m}|{p}"]["goals_frac"] for m in (700, 701)])
        if g < 1:
            ax.annotate(f"{100*(1-g):.1f}% did not arrive", mu, xytext=(6, 6), textcoords="offset points", fontsize=7.5, color="#52514e")
    ax.set_title(title, fontsize=9.5, color="#0b0b0b", loc="left")
    ax.set_xlabel("mean arrival time [s]"); ax.set_ylabel("true RMS position error [m]")
    ax.margins(0.18)
# last panel: legend + how to read
ax = axes.ravel()[-1]; ax.axis("off")
h = [plt.Line2D([], [], marker=MK[p], ls="", color=COL[p], ms=8, label=LAB[p]) for p in POL]
h += [plt.Line2D([], [], marker="o", ls="", mfc="none", mec="#52514e", ms=6, label="single map (thin line joins the 2 maps)")]
ax.legend(handles=h, loc="upper left", frameon=False, fontsize=9.5)
ax.text(0.0, 0.38, "How to read: lower = better localized,\nleft = faster. Filled marker = mean of\n2 unseen maps.\n\nRL sits lower but further right on\nany-direction maps: it buys accuracy\nwith travel time by joining more swarms.",
        transform=ax.transAxes, fontsize=9, color="#52514e", va="top")
fig.suptitle("Time vs localization trade-off: 12-robot RL policy vs heuristics on unseen layouts", y=1.0, fontsize=11, color="#0b0b0b")
fig.tight_layout(); fig.savefig(OUT, dpi=150, bbox_inches="tight"); print("saved", OUT)
