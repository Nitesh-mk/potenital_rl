"""Hide test of the trained 16-input policies: change in cost when inputs are replaced by their average value.
Rows: the seven input groups, then the joint removal set of seven. Which inputs were kept or removed is written under each row.
Data: summary_ablate_cost_tr.json and summary_dropset_cost_tr.json (on the PC in eval_mix_v3\\ablation\\); set AB and OUT to run it there."""
import json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = "/root/impl/slides"; AB = "/root/impl/ablation_v3"
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
C1, C2, GREY = "#2a78d6", "#eb6834", "#b9b8b1"
A = json.load(open(f"{AB}/summary_ablate_cost_tr.json")); D = json.load(open(f"{AB}/summary_dropset_cost_tr.json"))
ROWS = [  # key, source, name, kept inputs, removed inputs
    ("swarm_alignment", A, "Swarm's goals against mine", "swarm's goals agree with mine  ·  swarm heading toward my goal", ""),
    ("in_swarm_flag", A, "In-a-swarm flag", "in-a-swarm flag", ""),
    ("route_landmarks", A, "Landmarks on my route", "distance to next landmark  ·  longest landmark-free stretch", "landmarks left on my route"),
    ("neighbour", A, "Neighbour", "neighbour is ahead of me  ·  neighbour's goal agrees  ·  robots nearby", ""),
    ("goal_progress", A, "My goal and trip stage", "share of trip done", "distance to my goal  ·  heading toward my goal  ·  arrived"),
    ("swarm_time_size", A, "Swarm time and size", "", "time already in the swarm  ·  swarm size"),
    ("own_uncertainty", A, "Own uncertainty", "", "my own position uncertainty"),
    ("drop7", D, "All seven removed inputs at once", "", "the seven inputs marked “removed” above"),
]
vals = [(src[k]["all"]["mean"], src[k]["all"]["se"], src[k]["all"].get("goals"), src[k]["n"]) for k, src, *_ in ROWS]
for (k, *_), v in zip(ROWS, vals):
    print(f"{k:16s} {v[0]:+7.1f} ± {v[1]:4.1f}  goals {v[2]}  n {v[3]}")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "xtick.color": INK2})
fig, ax = plt.subplots(figsize=(12.4, 6.9)); fig.subplots_adjust(left=0.475, right=0.965, top=0.845, bottom=0.095)
XMAX = 13.0; n = len(ROWS); ys = np.arange(n)[::-1] * 1.0
ys[-1] -= 0.45                                             # a gap before the joint row
ax.axvspan(-1.4, 1.4, color="#ecebe6", zorder=0)
ax.text(0.0, ys[0] + 1.0, "no measurable\nchange", ha="center", va="top", fontsize=8.2, color=INK2, linespacing=1.15, zorder=7,
        bbox=dict(facecolor="#ecebe6", edgecolor="none", pad=1.2))
for (k, src, name, kept, rem), (m, se, goals, nn), y in zip(ROWS, vals, ys):
    sig = abs(m) > 2 * se; joint = k == "drop7"
    col = C1 if joint else (C2 if (sig and m > 0) else GREY)
    w = min(m, XMAX - 0.3)
    ax.barh(y, w, height=0.5, color=col, zorder=3)
    if m > XMAX:                                           # clipped bar
        ax.text(XMAX - 0.45, y, f"+{m:.0f}%: only {100 * goals:.0f}% of the robots arrive", ha="right", va="center", fontsize=10.5, color="white", fontweight="bold", zorder=5)
        ax.plot([XMAX - 0.3, XMAX + 0.05], [y - 0.25, y + 0.25], color=SURF, lw=3, zorder=6, clip_on=False)
    else:
        ax.errorbar([m], [y], xerr=[se], color=INK2, lw=1.2, capsize=3, zorder=4)
        x = max(m + se, 0) + 0.3 if m >= 0 else min(m - se, 0) - 0.3
        ax.text(x, y, f"{m:+.1f}% ± {se:.1f}".replace("-", "−"), ha="left" if m >= 0 else "right", va="center", fontsize=10.5, color=INK, fontweight="bold" if (joint or sig) else "normal", zorder=5)
    tx = -0.035
    ax.text(tx, y + 0.19, name, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=11.5, fontweight="bold", color=INK)
    if kept and rem:
        ax.text(tx, y - 0.10, "kept: " + kept, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8.8, color=INK2)
        ax.text(tx, y - 0.34, "removed: " + rem, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8.8, color="#b0460f")
    elif kept:
        ax.text(tx, y - 0.12, "kept: " + kept, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8.8, color=INK2)
    else:
        ax.text(tx, y - 0.12, "removed: " + rem, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8.8, color="#b0460f")
ax.axhline((ys[-2] + ys[-1]) / 2, color=GRID, lw=1.0, xmin=-0.9, clip_on=False)
ax.axvline(0, color=INK2, lw=1.1, zorder=4)
ax.set_xlim(-4.2, XMAX); ax.set_ylim(ys[-1] - 0.65, ys[0] + 1.0); ax.set_yticks([])
ax.set_xlabel("change in cost per robot when hidden (%), positive is worse", color=INK2, fontsize=10.5); ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
fig.text(0.02, 0.972, "Seven inputs can be hidden from the trained policy at no cost", fontsize=15.5, fontweight="bold", color=INK, ha="left", va="top")
fig.text(0.02, 0.915, "Hide test on the trained 16-input policies: the inputs of one group are replaced by their average value for the whole episode.\n"
         "36 new maps, both seeds, 20 robots; mean ± SE; cost = 0.4 × arrival time + position uncertainty. The first row uses 16 of the maps.",
         fontsize=9.8, color=INK2, ha="left", va="top", linespacing=1.45)
fig.savefig(f"{OUT}/inputs_hide_test.png", dpi=150); print("saved")
