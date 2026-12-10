"""Held-out comparison figure: cost relative to the heuristic per map type (dot plot).
    python ev_fig.py [cost_tr|cost_true]"""
import sys, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
OUT = "/root/impl/v3eval"
KEY = sys.argv[1] if len(sys.argv) > 1 else "cost_tr"
S = json.load(open(f"{OUT}/summary_held_{KEY}.json"))
SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
C_T, C_P = "#2a78d6", "#eb6834"            # best thresholds (categorical slot 1), learned policy (slot 2)
GROUPS = [("Robots travel alone", [("hubs_alone", "Hub maps, every robot on its own route"), ("any", "Any direction")]),
          ("Pairs and lanes", [("hubs_shared", "Hub maps, robots share routes"), ("ew", "East–west lanes")]),
          ("Convoys from depots", [("conic", "One depot"), ("fork", "Fork"), ("merge", "Merge"), ("cross", "Crossing depots"), ("shallow", "Shallow crossing")])]
W_ALL = {"hubs_alone": 0.20, "hubs_shared": 0.20, "any": 0.20, "ew": 0.15, "conic": 0.10, "fork": 0.045, "merge": 0.0375, "cross": 0.045, "shallow": 0.0225}

rows = []           # (y, kind, key, label)
y = 0.0
for gname, items in GROUPS:
    rows.append((y, "group", None, gname)); y -= 0.78
    for key, lab in items:
        rows.append((y, "row", key, lab)); y -= 1.0
    y -= 0.38
y -= 0.05
rows.append((y, "all", None, "Whole training mix"))
ymin = y - 0.9


def wall(k):
    return sum(W_ALL[c] * S[c][k] for c in W_ALL)


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.facecolor": SURF, "figure.facecolor": SURF})
fig = plt.figure(figsize=(13.6, 8.6))
ax = fig.add_axes([0.305, 0.085, 0.475, 0.705]); XL = -0.611; DY = 0.13
vals = []
for yy, kind, key, lab in rows:
    if kind == "group":
        ax.text(XL, yy, lab, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=11, fontweight="bold", color=INK, clip_on=False)
        continue
    if kind == "row":
        s = S[key]
        mix, se = s["mix_vs_heur"]; con = s["con_vs_heur"][0]; best = 100 * (s["best_gate_cost"] / s["heuristic"] - 1)
        n, h, p = s["n"], s["heuristic"], s["mix"]
        sub = f"{n} maps"
    else:
        h, p, c = wall("heuristic"), wall("mix"), wall("con")
        # the best thresholds of each map type, weighted like the others (the stronger comparator)
        mix, se, con, best = 100 * (p / h - 1), None, 100 * (c / h - 1), 100 * (wall("best_gate_cost") / h - 1)
        sub = "weighted like training"
        ax.axhline(yy + 0.72, color=GRID, lw=1.0, zorder=1)
    vals += [mix, con, best]
    ax.plot([min(mix, con, best, 0), max(mix, con, best, 0)], [yy, yy], color=GRID, lw=1.2, zorder=1)
    ax.scatter([best], [yy], marker="D", s=62, color=C_T, edgecolor=SURF, linewidth=1.2, zorder=4)
    ax.scatter([con], [yy - DY], marker="o", s=74, facecolor=SURF, edgecolor=C_P, linewidth=1.9, zorder=5)
    if se is not None:
        ax.plot([mix - se, mix + se], [yy + DY, yy + DY], color=C_P, lw=2.0, zorder=5, solid_capstyle="butt")
    ax.scatter([mix], [yy + DY], marker="o", s=96, color=C_P, edgecolor=SURF, linewidth=1.2, zorder=6)
    ax.text(XL, yy + 0.02, lab, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=10.5,
            color=INK, fontweight=("bold" if kind == "all" else "normal"), clip_on=False)
    ax.text(-0.012, yy + 0.02, sub, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8.8, color=MUTED, clip_on=False)
    ax.text(1.025, yy + 0.02, f"{h:.0f}", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=10, color=INK2, clip_on=False)
    ax.text(1.135, yy + 0.02, f"{p:.0f}", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=10, color=INK, fontweight="bold", clip_on=False)
    ax.text(1.235, yy + 0.02, (("0%" if round(mix) == 0 else f"{mix:+.0f}%".replace("-", "−")) + (f" ± {se:.0f}" if se is not None else "")), transform=ax.get_yaxis_transform(),
            ha="left", va="center", fontsize=10, color=INK, clip_on=False)
top = rows[0][0] + 0.75
for xx, t, wgt in ((1.025, "heuristic", "normal"), (1.135, "policy", "bold"), (1.235, "difference", "normal")):
    ax.text(xx, top, t, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=9, color=MUTED, fontweight=wgt, clip_on=False)
ax.text(1.025, top + 0.55, "Cost; policy = trained on the mix", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=9, color=MUTED, clip_on=False)
lo = 5 * np.floor((min(vals) - 3) / 5); hi = 5 * np.ceil((max(vals) + 3) / 5)
ax.set_xlim(lo, hi); ax.set_ylim(ymin, rows[0][0] + 0.45)
ax.axvline(0, color=INK2, lw=1.2, zorder=2)
ax.text(0, rows[0][0] + 0.62, "heuristic", ha="center", va="bottom", fontsize=9.5, color=INK2)
ax.set_yticks([])
ax.set_xticks(np.arange(lo, hi + 1, 10 if hi - lo > 60 else 5))
ax.set_xticklabels([f"{v:+.0f}%".replace("-", "−") if v else "0" for v in ax.get_xticks()], color=INK2, fontsize=9.5)
ax.tick_params(axis="x", length=0, pad=6)
ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xlabel("Cost relative to the heuristic on the same maps (left of the line = better)", color=INK2, fontsize=10, labelpad=8)
handles = [Line2D([], [], ls="none", marker="o", ms=10, color=C_P, markeredgecolor=SURF, label="Policy trained on the map mix (mean of 2 seeds, ± SE over maps)"),
           Line2D([], [], ls="none", marker="o", ms=9, markerfacecolor=SURF, markeredgecolor=C_P, markeredgewidth=1.9, label="Policy trained on one-depot maps only"),
           Line2D([], [], ls="none", marker="D", ms=8, color=C_T, markeredgecolor=SURF, label="Best fixed thresholds for that map type")]
fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.018, 0.880), ncol=3, frameon=False, fontsize=9.8, handletextpad=0.4, columnspacing=1.8)
TITLE = open(f"{OUT}/fig_title_{KEY}.txt").read().strip().split("\n")
fig.text(0.024, 0.972, TITLE[0], ha="left", va="top", fontsize=15.5, fontweight="bold", color=INK)
fig.text(0.024, 0.935, "\n".join(TITLE[1:]), ha="left", va="top", fontsize=10.2, color=INK2, linespacing=1.45)
fig.savefig(f"{OUT}/heldout_{KEY}.png", dpi=140)
print("saved", f"{OUT}/heldout_{KEY}.png", "xlim", lo, hi)
