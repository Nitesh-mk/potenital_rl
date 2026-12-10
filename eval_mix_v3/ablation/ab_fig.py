"""Figure of the input study for the mix-v3 policies, in the layout and colours of the earlier input
studies (actor_inputs_nohold.png): (a) JOIN and (b) STAY decisions that change when one input is
scrambled, (c) cost change when one input group is hidden."""
import sys, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
OUT = "/root/impl/ablation_v3"
S = json.load(open(f"{OUT}/scramble.json"))
AB = json.load(open(f"{OUT}/summary_ablate_cost_tr.json"))
AB["drop7"] = json.load(open(f"{OUT}/summary_dropset_cost_tr.json"))["drop7"]
C_UP, C_DN, C_MIX, C_NS = "#500000", "#2a6ebb", "#9c8fb8", "#c8c8c8"
INK, GREY, GRID, AXIS = "#3e3e3e", "#707373", "#ebebeb", "#aaaaaa"
ROWS = [("Neighbour", None), ("neighbour is ahead of me", "nbr_align"), ("neighbour's goal agrees with mine", "goal_vs_nbr"), ("robots nearby", "n_nbrs"),
        ("Landmarks on my route", None), ("distance to next landmark on my route", "route_first_lm"), ("longest landmark-free stretch ahead", "route_max_gap"),
        ("landmarks left on my route", "route_n_lm"),
        ("My goal / trip stage", None), ("share of trip done", "progress"), ("distance to my goal", "goal_dist_km"), ("heading toward my goal", "goal_align"),
        ("Swarm I am in", None), ("swarm's goals agree with mine", "swarm_mean_align"), ("swarm heading toward my goal", "swarm_head_vs_goal"),
        ("time already in the swarm (always 0)", "frames_norm"), ("swarm size", "swarm_size"),
        ("Own uncertainty", None), ("my own position uncertainty", "log_unc")]
HIDE = [("Swarm's goals vs mine", "swarm_alignment"), ("Neighbour", "neighbour"), ("Landmarks on my route", "route_landmarks"),
        ("My goal / trip stage", "goal_progress"), ("Swarm time & size", "swarm_time_size"), ("In-a-swarm flag", "in_swarm_flag"),
        ("Own uncertainty", "own_uncertainty"), ("Seven inputs at once*", "drop7")]
SIT = [("alone", "o", "alone"), ("lanes", "D", "pairs/lanes"), ("convoy", "s", "convoys")]
MINUS = chr(0x2212)
si = lambda v: "0" if round(v) == 0 else f"{v:+.0f}".replace("-", MINUS)
CLIP = float(sys.argv[1]) if len(sys.argv) > 1 else 40.0


def colour(st, key):
    a, b = S["A"][st]["all"], S["B"][st]["all"]
    f = 50 * (a["flips"][key] + b["flips"][key])
    if f < 1.0:
        return C_NS
    da, db = a["dir"][key], b["dir"][key]
    if da * db < 0:
        return C_MIX
    return C_UP if da + db > 0 else C_DN


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11.5})
fig = plt.figure(figsize=(20.0, 10.8))
n = len(ROWS)
ys = np.arange(n)[::-1]
panels = [("join", [0.205, 0.135, 0.222, 0.635], 36), ("stay", [0.438, 0.135, 0.177, 0.635], 12)]
for st, rect, xmax in panels:
    ax = fig.add_axes(rect)
    for (lab, key), y in zip(ROWS, ys):
        if key is None:
            continue
        fa, fb = 100 * S["A"][st]["all"]["flips"][key], 100 * S["B"][st]["all"]["flips"][key]
        m = (fa + fb) / 2
        ax.barh(y, m, height=0.72, color=colour(st, key), zorder=2)
        ax.scatter([fa], [y], marker="o", s=44, color=INK, edgecolor="white", linewidth=0.9, zorder=4)
        ax.scatter([fb], [y], marker="D", s=38, color=INK, edgecolor="white", linewidth=0.9, zorder=4)
        ax.text(max(m, fa, fb) + xmax * 0.022, y, f"{m:.1f}", va="center", ha="left", fontsize=10.5, color=INK)
    ax.set_xlim(0, xmax); ax.set_ylim(-0.7, n - 0.3)
    ax.set_yticks(ys)
    if st == "join":
        ax.set_yticklabels([lab for lab, _ in ROWS])
        for tick, (lab, key) in zip(ax.get_yticklabels(), ROWS):
            tick.set_color(GREY if key is None else INK)
            tick.set_fontweight("bold" if key is None else "normal")
    else:
        ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=GREY)
    ax.xaxis.grid(True, color=GRID, lw=1.0, zorder=0); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(AXIS)
    ax.set_xlabel("% of decisions that change when\nthis input is scrambled", color=INK)
    a, b = S["A"][st]["all"], S["B"][st]["all"]
    rate = 50 * (a["coop_rate"] + b["coop_rate"])
    if st == "join":
        t = f"JOIN?  solo, someone in range\nall {a['n']:,} (seed 71) / {b['n']:,} (72) moments\njoins {rate:.0f}% of the time"
    else:
        t = f"STAY?  already in a swarm\n{a['n']:,} / {b['n']:,} moments, one per robot\nevery 10 s · stays {rate:.0f}% of the time"
    ax.set_title(t, loc="left", fontsize=11.5, color=INK, pad=8, linespacing=1.35)

ax = fig.add_axes([0.755, 0.135, 0.222, 0.60])
m7 = len(HIDE); yh = np.arange(m7)[::-1] * 1.0
for (lab, key), y in zip(HIDE, yh):
    if key not in AB or "all" not in AB[key]:
        ax.text(1.0, y, "not run", va="center", ha="left", fontsize=10.5, color=GREY); continue
    s = AB[key]; v, se = s["all"]["mean"], s["all"]["se"]
    sig = abs(v) > 2 * se
    col = (C_UP if v > 0 else C_DN) if sig else C_NS
    ax.barh(y, min(v, CLIP), height=0.56, color=col, zorder=2)
    if v > CLIP:
        ax.text(CLIP * 0.985, y + 0.13, f"+{v:.0f}%, only {100 * s['all']['goals']:.0f}% reach their goal", va="center", ha="right", fontsize=10, color="white", fontweight="bold", zorder=5)
        ax.text(CLIP * 0.985, y - 0.15, ",  ".join(f"{nm} +{s[sc]['mean']:.0f}" for sc, _, nm in SIT), va="center", ha="right", fontsize=9.3, color="white", zorder=5)
        continue
    ax.plot([v - se, v + se], [y, y], color=INK, lw=1.2, zorder=3)
    x0 = max(v + se, 0) + CLIP * 0.025
    ax.text(x0, y + 0.13, f"{v:+.1f}%".replace("-", MINUS) + ("" if sig else "  (n.s.)"), va="center", ha="left", fontsize=10.5, color=INK)
    ax.text(x0, y - 0.17, ",  ".join(f"{nm} {si(s[sc]['mean'])}" for sc, _, nm in SIT), va="center", ha="left", fontsize=9.3, color=GREY)
lo = min(-4.0, min((AB[k][sc]["mean"] for _, k in HIDE if k in AB for sc, *_ in SIT if sc in AB[k] and "all" in AB[k] and AB[k]["all"]["mean"] <= CLIP), default=0) - 2)
ax.set_xlim(lo, CLIP); ax.set_ylim(-0.6, m7 - 0.4)
ax.axvline(0, color=GREY, lw=1.2, zorder=1)
ax.axhline(0.5, color=AXIS, lw=0.8, ls=(0, (4, 3)), zorder=1)
ax.set_yticks(yh); ax.set_yticklabels([lab for lab, _ in HIDE], color=INK)
ax.tick_params(axis="y", length=3, color=AXIS); ax.tick_params(axis="x", colors=GREY)
ax.xaxis.grid(True, color=GRID, lw=1.0, zorder=0); ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
    ax.spines[sp].set_color(AXIS)
ax.set_xlabel("change in cost per robot when the robot cannot see\nthis input group (mean \u00b1 SE; grey text: by situation)", color=INK)
ax.set_title("ABLATION: hide one input group\n(full episodes; positive = worse)", loc="left", fontsize=11.5, color=INK, pad=8, linespacing=1.35)

fig.text(0.094, 0.972, "What the mixed-map policy looks at when it decides (no 30 s hold)", ha="left", va="center", fontsize=16, fontweight="bold", color=INK)
h1 = [Patch(color=C_UP, label="higher value → cooperates more"), Patch(color=C_DN, label="higher value → cooperates less"),
      Patch(color=C_MIX, label="seeds disagree on direction"), Patch(color=C_NS, label="under 1 % / not significant"),
      Line2D([], [], ls="none", marker="o", ms=6.5, color=INK, label="seed 71"), Line2D([], [], ls="none", marker="D", ms=6, color=INK, label="seed 72")]
fig.legend(handles=h1, loc="upper left", bbox_to_anchor=(0.094, 0.935), ncol=6, frameon=False, fontsize=11.5, columnspacing=2.2, handlelength=2.6)
fig.text(0.094, 0.036, "Bars in (a)/(b): mean over both seeds of the % of decisions that flip (50 shuffles each); dots = each seed.  In (c), cost = 0.4 " + chr(215) + " arrival time + position uncertainty "
         "(the cost used in training); grey = within 2 SE of zero (n.s.).\n36 new maps of the training mix (12 where robots travel alone, 12 with pairs or lanes, 12 with convoys; weighted like the mix), 20 robots, "
         "best checkpoint of each mixed-map run.\n* time already in the swarm, arrived, distance to my goal, heading toward my goal, swarm size, own uncertainty, landmarks left on my route.",
         ha="left", va="center", fontsize=10, color=GREY, linespacing=1.4)
fig.savefig(f"{OUT}/actor_inputs_mix_v3.png", dpi=147)
print("saved", f"{OUT}/actor_inputs_mix_v3.png")
