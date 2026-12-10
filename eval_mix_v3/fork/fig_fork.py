"""Why the fork is a loss: true paths of the heuristic and of the learned policy on one fork map
(same map, same noise), coloured by destination."""
import sys, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
OUT = "/root/impl/fork"
MS = int(sys.argv[1]) if len(sys.argv) > 1 else 2141
POL = sys.argv[2] if len(sys.argv) > 2 else "mixA"
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
C1, C2 = "#2a78d6", "#eb6834"                      # the two destinations (categorical slots 1 and 2)
DOT, DEG = chr(183), chr(176)


def load(rule):
    d = dict(np.load(f"{OUT}/trace_{MS}_{rule}.npz"))
    X, SW, GR = d["X"], d["SW"], d["GR"]
    n = X.shape[1]
    arr = np.array([(np.argmax(GR[:, i]) + 1) if GR[:, i].any() else 700 for i in range(n)])
    path = np.array([np.linalg.norm(np.diff(X[: arr[i] + 1, i], axis=0), axis=1).sum() for i in range(n)])
    big = np.array([max([np.sum(SW[t] == s) for s in set(SW[t]) if s >= 0] or [0]) for t in range(len(SW))])
    tr = np.array([d["TR"][: arr[i], i].sum() for i in range(n)])
    d.update(arr=arr, path=path, big=big, cost=float(np.mean(0.4 * arr + tr / 630.0)))
    return d


H, P = load("heur"), load(POL)
st, go = H["starts"], H["goals"]
c0 = st.mean(0); u = go.mean(0) - c0; u /= np.linalg.norm(u)
R = np.array([[u[0], u[1]], [-u[1], u[0]]])        # rotate so the depot is on the left and the trip runs to the right
rot = lambda A: (np.asarray(A) - c0) @ R.T
up = (rot(go)[:, 1] > 0)                           # destination group of every robot: upper / lower in the picture
straight = float(np.linalg.norm(go - st, axis=1).mean())
g1, g2 = go[up].mean(0) - c0, go[~up].mean(0) - c0
apart = float(np.degrees(np.arccos(np.clip(g1 @ g2 / np.linalg.norm(g1) / np.linalg.norm(g2), -1, 1))))
allxy = np.concatenate([rot(H["X"].reshape(-1, 2)), rot(P["X"].reshape(-1, 2)), rot(go), rot(H["lms"])])
lo, hi = allxy.min(0) - 110, allxy.max(0) + 110
lo[0] -= 130                                       # room for the depot label

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.facecolor": SURF, "figure.facecolor": SURF})
fig, axes = plt.subplots(1, 2, figsize=(12.6, 9.9))
fig.subplots_adjust(left=0.035, right=0.975, top=0.83, bottom=0.135, wspace=0.07)
for ax, d, name in ((axes[0], H, "Heuristic"), (axes[1], P, "Learned policy")):
    X = d["X"]; n = X.shape[1]
    lm = rot(d["lms"]) if len(d["lms"]) else np.zeros((0, 2))
    if len(lm):
        ax.scatter(lm[:, 0], lm[:, 1], marker="^", s=30, color="#c3c2b7", edgecolor=SURF, linewidth=0.5, zorder=1)
    for i in range(n):
        xy = rot(X[: d["arr"][i] + 1, i])
        ax.plot(xy[:, 0], xy[:, 1], color=(C1 if up[i] else C2), lw=1.1, alpha=0.85, zorder=2, solid_capstyle="round")
    gxy = rot(go); sxy = rot(st)
    obst = np.concatenate([rot(X[: d["arr"][i] + 1, i]) for i in range(n)])
    over = np.where(d["big"] > 12)[0]
    split = len(over) > 0 and over[-1] > 20           # one big swarm for a while
    note_xy = np.array([0.36 * hi[0], 0.70 * lo[1]])
    if split:
        ts = int(over[-1]) + 1
        obst = np.concatenate([obst, np.linspace(rot(X[ts]).mean(0), note_xy, 40)])
    clear = lambda q: float(np.min(np.linalg.norm(obst - q, axis=1)))
    for tm in (100, 200, 300, 400):
        if tm >= len(X):
            continue
        live = np.array([d["arr"][i] > tm for i in range(n)])
        if live.sum() < 4:
            continue
        pts = rot(X[tm])[live]
        ax.scatter(pts[:, 0], pts[:, 1], s=13, color=INK, zorder=4, edgecolor=SURF, linewidth=0.4)
        cu = rot(X[tm])[live & up].mean(0) if (live & up).any() else None
        cl = rot(X[tm])[live & ~up].mean(0) if (live & ~up).any() else None
        together = cu is not None and cl is not None and np.linalg.norm(cu - cl) < 150
        for c, grp, goalc in ((cu, True, gxy[up].mean(0)), (cl, False, gxy[~up].mean(0))):
            if c is None or np.linalg.norm(c - goalc) < 140 or (together and not grp):
                continue
            m = live if together else (live & up if grp else live & ~up)
            if together:
                c = rot(X[tm])[live].mean(0)
            a = rot(X[max(tm - 8, 0)])[m].mean(0); b = rot(X[min(tm + 8, len(X) - 1)])[m].mean(0)
            v = (b - a) / max(np.linalg.norm(b - a), 1e-9); nrm = np.array([-v[1], v[0]])
            below = together or not grp                       # shared path and lower group: label below the path
            if (nrm[1] < 0) != below:
                nrm = -nrm
            q = c + 80.0 * nrm
            if clear(q) < 45:                                 # default spot is on a path: take the clearest spot around the cluster
                q = max((c + r * np.array([np.cos(a), np.sin(a)]) for r in (100.0, 130.0, 160.0) for a in np.radians(np.arange(0, 360, 15))), key=clear)
            ax.annotate(f"{tm} s", xy=q, ha="center", va="center", fontsize=9, color=INK2, zorder=6)
    ax.scatter(gxy[:, 0], gxy[:, 1], marker="x", s=30, color=INK, linewidth=1.3, zorder=5)
    ax.scatter(sxy[:, 0], sxy[:, 1], s=16, color=INK, zorder=5)
    ax.annotate("depot", xy=(sxy[:, 0].min() - 50, sxy[:, 1].mean()), ha="right", va="center", fontsize=9.5, color=INK2)
    if split:                                         # mark where the big swarm breaks up
        t1 = next(t + 1 for t in range(40, len(d["big"])) if d["big"][t] <= 12)
        c = rot(X[ts]).mean(0)
        when = f"it breaks up at {ts} s" if ts - t1 < 6 else f"it breaks up at {t1}{chr(8211)}{ts} s"
        ax.annotate(f"one swarm of {int(np.median(d['big'][30:t1]))};\n{when}", xy=(c[0], c[1]), xytext=tuple(note_xy), fontsize=11, color=INK, ha="center", va="center",
                    linespacing=1.3, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.9, shrinkA=16, shrinkB=8), zorder=6)
    else:
        ax.annotate("two convoys of 10\nfrom the first second", xy=(0.62 * hi[0], 0.0), fontsize=11, color=INK, ha="center", va="center", linespacing=1.3)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.set_title(name, loc="left", fontsize=13.5, fontweight="bold", color=INK, pad=8)
    a_up, a_lo = d["arr"][up].mean(), d["arr"][~up].mean()
    txt = f"arrival {d['arr'].mean():.0f} s"
    txt += f" (upper group {a_up:.0f} s, lower group {a_lo:.0f} s)" if abs(a_up - a_lo) > 30 else " (both groups)"
    txt += f"\npath flown {d['path'].mean() / 1000:.2f} km   {DOT}   cost {d['cost']:.0f}"
    ax.set_xlabel(txt, fontsize=11, color=INK, labelpad=9, loc="left", linespacing=1.45)
    ax.plot([lo[0] + 60, lo[0] + 560], [lo[1] + 60, lo[1] + 60], color=MUTED, lw=3, solid_capstyle="butt")
    ax.text(lo[0] + 310, lo[1] + 85, "500 m", ha="center", va="bottom", fontsize=8.5, color=MUTED)
late = max(P["arr"][up].mean() - H["arr"][up].mean(), P["arr"][~up].mean() - H["arr"][~up].mean())
over = np.where(P["big"] > 12)[0]; ts = int(over[-1]) + 1
car = up if P["arr"][up].mean() > P["arr"][~up].mean() else ~up            # the group that is carried along
togo = lambda t: float(np.linalg.norm(go[car].mean(0) - P["X"][t][car].mean(0)))
which = "upper" if car is up else "lower"; other = "lower" if car is up else "upper"
fig.text(0.035, 0.982, "On a fork the policy keeps one convoy, and half the robots are carried the wrong way", ha="left", va="top", fontsize=15, fontweight="bold", color=INK)
fig.text(0.035, 0.945, f"One depot, two destinations {straight / 1000:.1f} km away and {apart:.0f}{DEG} apart (fork map {MS}); 20 robots, same map and same noise in both panels. Lines are the true paths.\n"
         f"A swarm flies one common route, here down the {other} lane. When it has broken up, at {ts} s, the robots bound for the {which} destination are still {togo(ts) / 1000:.2f} km\n"
         f"from it ({togo(0) / 1000:.2f} km at the start), and they arrive {late:.0f} s late. Both rules fly at the same speed, and the policy's position uncertainty is no lower.",
         ha="left", va="top", fontsize=10.6, color=INK2, linespacing=1.45)
handles = [Line2D([], [], color=C1, lw=2, label="bound for the upper destination"), Line2D([], [], color=C2, lw=2, label="bound for the lower destination"),
           Line2D([], [], ls="none", marker="o", ms=4.5, color=INK, label="positions every 100 s"), Line2D([], [], ls="none", marker="x", ms=6.5, mew=1.4, color=INK, label="goal"),
           Line2D([], [], ls="none", marker="^", ms=7, color="#c3c2b7", label="landmark")]
fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.026, 0.006), ncol=5, frameon=False, fontsize=9.8, columnspacing=1.5, handletextpad=0.5)
fig.savefig(f"{OUT}/fork_paths_{MS}_{POL}.png", dpi=140)
print("saved", f"{OUT}/fork_paths_{MS}_{POL}.png", "| apart", round(apart), "| split at", ts, "| late", round(late))
