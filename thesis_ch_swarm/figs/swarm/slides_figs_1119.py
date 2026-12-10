"""Three figures for the status slides (2026-11-19): training curves, 9 against 16 inputs, 5-action check."""
import json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = "/root/impl/slides"
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
C1, C2 = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "xtick.color": INK2, "ytick.color": INK2})
CATS = ["hubs_alone", "any", "hubs_shared", "ew", "conic", "fork", "merge", "cross", "shallow"]
NAMES = {"hubs_alone": "Hub maps, own route each", "hubs_shared": "Hub maps, shared routes", "any": "Any direction", "ew": "East-west lanes",
         "conic": "One depot", "fork": "Fork", "merge": "Merge", "cross": "Crossing depots", "shallow": "Shallow crossing"}

# ---------------------------------------------------------------- 1. training curves (cost = minus phys_4x in the logs)
P = lambda s: np.array([[float(x.split(":")[0]) / 1000, float(x.split(":")[1])] for x in s.split()])
R = {
 "16 inputs, seed 71": P("147:290.1 296:338.7 441:235.1 592:321.7 741:215.7 896:207.4 1047:214.2 1192:206.4 1351:219.3 1505:203.8 1658:203.3 1803:204.3 1956:202.2 2111:205.4 2262:203.2 2412:201.4 2566:199.1 2716:203.8 2866:202.4 3017:203.6 3165:202.6 3310:206.0 3464:196.0 3611:199.4 3771:192.6 3925:199.8 4076:193.8 4232:208.2 4385:202.4 4537:202.4 4693:199.5 4842:197.8 4990:200.9"),
 "16 inputs, seed 72": P("146:331.3 286:463.2 438:259.1 588:292.9 733:231.7 875:220.9 1026:216.4 1172:204.8 1325:215.3 1473:220.1 1625:216.5 1780:214.2 1927:218.9 2085:221.1 2237:206.6 2391:207.3 2538:210.9 2688:212.3 2845:203.2 3001:209.2 3152:212.9 3299:207.6 3454:202.0 3606:204.9 3761:206.8 3916:206.9 4065:201.6 4220:216.0 4373:205.7 4525:202.7 4683:206.9 4833:202.7 4990:205.7"),
 "9 inputs, seed 81": P("156:279.3 309:277.7 457:230.8 609:233.7 752:213.4 899:211.4 1044:213.6 1189:209.2 1346:199.9 1502:205.4 1659:212.6 1807:212.2 1963:204.4 2109:204.9 2264:204.2 2412:202.6 2560:199.6 2714:212.4 2869:200.2 3021:202.6 3177:202.1 3335:198.7 3489:203.8 3640:201.8 3779:197.7 3934:204.1 4078:203.7 4229:207.5 4387:203.3 4540:203.1 4691:204.2 4836:209.7 4980:204.2"),
 "9 inputs, seed 82": P("145:340.6 295:351.6 442:316.9 593:237.1 743:238.6 896:233.9 1044:237.5 1193:235.9 1344:224.6 1489:224.8 1645:230.3 1800:227.1 1954:218.5 2103:218.4 2259:220.9 2411:210.6 2567:217.3 2718:214.0 2876:215.0 3021:204.3 3177:203.9 3330:202.8 3472:196.5 3622:194.5 3770:199.2 3923:197.6 4077:200.9 4224:207.1 4372:200.1 4522:201.6 4675:219.2 4821:212.6 4975:209.8"),
}
fig, ax = plt.subplots(figsize=(11.2, 5.4)); fig.subplots_adjust(left=0.075, right=0.80, top=0.84, bottom=0.12)
ax.axhline(217.5, color=INK2, lw=1.4, ls=(0, (5, 3)), zorder=1)
ax.text(5.06, 217.5, "heuristic 217.5", va="center", ha="left", fontsize=10.5, color=INK2)
for (nm, d), col, ls, lw in zip(R.items(), (C1, C1, C2, C2), ("-", (0, (4, 2)), "-", (0, (4, 2))), (2.2, 1.7, 2.2, 1.7)):
    ax.plot(d[:, 0], np.minimum(d[:, 1], 262), color=col, ls=ls, lw=lw, solid_capstyle="round", zorder=3)
best = {"16 inputs, seed 71": (4.076, 193.8), "16 inputs, seed 72": (4.833, 202.7), "9 inputs, seed 81": (3.335, 198.7), "9 inputs, seed 82": (3.770, 199.2)}
for nm, (x, y) in best.items():
    ax.scatter([x], [y], s=46, color=(C1 if nm.startswith("16") else C2), edgecolor=SURF, linewidth=1.4, zorder=5)
ys = {"16 inputs, seed 71": 197.5, "16 inputs, seed 72": 205.0, "9 inputs, seed 81": 201.2, "9 inputs, seed 82": 209.6}
for nm, y in ys.items():
    ax.text(5.06, y, f"{nm}", va="center", ha="left", fontsize=10.5, color=(C1 if nm.startswith("16") else C2))
ax.text(5.06, 190.5, "dots: saved best checkpoint\n(194, 203, 199, 199)", va="center", ha="left", fontsize=9.5, color=MUTED, linespacing=1.35)
ax.set_xlim(0, 5.03); ax.set_ylim(186, 262); ax.set_xlabel("training steps (millions)", color=INK2); ax.set_ylabel("cost on the ten evaluation maps", color=INK2)
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.text(2.2, 256.5, "solo flight costs 341 (off the chart)", fontsize=9.5, color=MUTED, va="center")
fig.text(0.075, 0.955, "All four runs fall below the heuristic and level off near 200", fontsize=14.5, fontweight="bold", color=INK, ha="left", va="top")
fig.text(0.075, 0.895, "Cost on the ten evaluation maps during training, lower is better. Solid and dashed are the two seeds of each input set.", fontsize=10.2, color=INK2, ha="left", va="top")
fig.savefig(f"{OUT}/training_curves.png", dpi=150); plt.close(fig)


def bars(ax, rows, a, b, la, lb, ca, cb, xlim):
    y = np.arange(len(rows))[::-1].astype(float)
    ax.barh(y + 0.19, a, height=0.34, color=ca, zorder=3); ax.barh(y - 0.19, b, height=0.34, color=cb, zorder=3)
    for yy, va_, vb_ in zip(y, a, b):
        for v, off in ((va_, 0.19), (vb_, -0.19)):
            ax.text(v + (0.5 if v >= 0 else -0.5), yy + off, f"{v:+.1f}", va="center", ha="left" if v >= 0 else "right", fontsize=9.3, color=INK2)
    ax.axvline(0, color=INK2, lw=1.1, zorder=4); ax.set_yticks(y); ax.set_yticklabels(rows, fontsize=10.5, color=INK); ax.set_xlim(*xlim)
    ax.tick_params(axis="y", length=0); ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.spines["left"].set_visible(False)
    ax.set_xlabel("cost against the heuristic (%), negative is better", color=INK2, fontsize=10)
    ax.barh([-9], [0], color=ca, label=la); ax.barh([-9], [0], color=cb, label=lb); ax.set_ylim(-0.75, len(rows) - 0.35)


# ---------------------------------------------------------------- 2. 9 against 16 inputs
S = json.load(open("/root/impl/v3eval/summary_k9_cost_tr.json"))
rows = [NAMES[c] for c in CATS] + ["Whole mix"]
a = [S[c]["v16"][0] for c in CATS] + [-14.2]; b = [S[c]["v9"][0] for c in CATS] + [-13.7]
fig, ax = plt.subplots(figsize=(11.2, 5.6)); fig.subplots_adjust(left=0.235, right=0.97, top=0.80, bottom=0.115)
bars(ax, rows, a, b, "16 inputs", "9 inputs", C1, C2, (-31, 19))
ax.axhline(0.5, color=GRID, lw=1.0)
ax.legend(loc="upper right", frameon=False, fontsize=10.5)
fig.text(0.03, 0.955, "Nine inputs do as well where robots fly alone, slightly worse in convoys", fontsize=14.5, fontweight="bold", color=INK, ha="left", va="top")
fig.text(0.03, 0.895, "98 new maps, both seeds of each input set, same maps and noise. One depot +3.4% and merge +5.0% against 16 inputs; fork 4.5% better.", fontsize=10.2, color=INK2, ha="left", va="top")
fig.savefig(f"{OUT}/inputs_9_vs_16.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- 3. five-choice action, check run
T = json.load(open("/root/impl/lv5/summary_held5_cost_tr.json"))["rl:lv5"]
a = [T[c]["start_vs_heur"][0] for c in CATS] + [-14.0]; b = [T[c]["new_vs_heur"][0] for c in CATS] + [-13.3]
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.6), gridspec_kw={"width_ratios": [1.45, 1.0]}); fig.subplots_adjust(left=0.205, right=0.975, top=0.80, bottom=0.115, wspace=0.07)
bars(ax, rows, a, b, "two actions (starting policy)", "five choices (check run)", "#9aa3ad", C2, (-31, 19))
ax.axhline(0.5, color=GRID, lw=1.0); ax.legend(loc="upper right", frameon=False, fontsize=10)
ax.set_title("Cost against the heuristic", loc="left", fontsize=11.5, color=INK, pad=8)
lev = np.array([T[c]["levels"] for c in CATS], float)            # any, solo, 46, 30, 18
y = np.arange(len(rows))[::-1].astype(float)[: len(CATS)]
parts = [("any (old cooperate)", lev[:, 0], "#c9d6e6"), ("limit 30\N{DEGREE SIGN}", lev[:, 3], C2), ("limit 18\N{DEGREE SIGN}", lev[:, 4], "#8a3312"), ("solo", lev[:, 1], "#6f6e69")]
left = np.zeros(len(CATS))
for nm, v, col in parts:
    ax2.barh(y, v, left=left, height=0.62, color=col, label=nm, zorder=3, edgecolor=SURF, linewidth=0.8)
    for yy, l0, vv in zip(y, left, v):
        if vv >= 9:
            ax2.text(l0 + vv / 2, yy, f"{vv:.0f}", ha="center", va="center", fontsize=9.3, color=(INK if col == "#c9d6e6" else "white"))
    left += v
ax2.set_xlim(0, 100); ax2.set_ylim(-0.75, len(rows) - 0.35); ax2.set_yticks([]); ax2.spines["left"].set_visible(False)
ax2.set_xlabel("share of decisions (%)", color=INK2, fontsize=10); ax2.set_title("Which choice it takes", loc="left", fontsize=11.5, color=INK, pad=8)
ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.005), ncol=2, frameon=False, fontsize=9.6, columnspacing=1.2, handlelength=1.2)
fig.text(0.03, 0.955, "With five choices the fork loss is gone; crossing-traffic maps are about 4% worse", fontsize=14.5, fontweight="bold", color=INK, ha="left", va="top")
fig.text(0.03, 0.895, "Check run: 1.3M steps from the trained two-action policy, with more fork maps in training. 98 new maps, most likely action. The 46\N{DEGREE SIGN} limit is never chosen.", fontsize=10.2, color=INK2, ha="left", va="top")
fig.savefig(f"{OUT}/five_choices_check.png", dpi=150); plt.close(fig)
print("saved")
