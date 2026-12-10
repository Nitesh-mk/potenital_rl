"""Fork map, same map and noise: true paths of the heuristic, the two-action policy and the five-choice policy."""
import sys, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
OUT = "/root/impl/fork"; MS = int(sys.argv[1]) if len(sys.argv) > 1 else 2141
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
C1, C2 = "#2a78d6", "#eb6834"; DOT, DEG, EN = chr(183), chr(176), chr(8211)


def load(rule):
    d = dict(np.load(f"{OUT}/trace_{MS}_{rule}.npz")); X, SW, GR = d["X"], d["SW"], d["GR"]; n = X.shape[1]
    arr = np.array([(np.argmax(GR[:, i]) + 1) if GR[:, i].any() else 700 for i in range(n)])
    path = np.array([np.linalg.norm(np.diff(X[: arr[i] + 1, i], axis=0), axis=1).sum() for i in range(n)])
    big = np.array([max([np.sum(SW[t] == s) for s in set(SW[t]) if s >= 0] or [0]) for t in range(len(SW))])
    tr = np.array([d["TR"][: arr[i], i].sum() for i in range(n)])
    d.update(arr=arr, path=path, big=big, cost=float(np.mean(0.4 * arr + tr / 630.0)))
    return d


RUNS = [(load("heur"), "Heuristic"), (load("mixA"), "Learned policy, two actions"), (load("lv5"), "Learned policy, five choices")]
H = RUNS[0][0]; st, go = H["starts"], H["goals"]
c0 = st.mean(0); u = go.mean(0) - c0; u /= np.linalg.norm(u); R = np.array([[u[0], u[1]], [-u[1], u[0]]])
rot = lambda A: (np.asarray(A) - c0) @ R.T
up = rot(go)[:, 1] > 0
straight = float(np.linalg.norm(go - st, axis=1).mean())
g1, g2 = go[up].mean(0) - c0, go[~up].mean(0) - c0
apart = float(np.degrees(np.arccos(np.clip(g1 @ g2 / np.linalg.norm(g1) / np.linalg.norm(g2), -1, 1))))
allxy = np.concatenate([rot(d["X"].reshape(-1, 2)) for d, _ in RUNS] + [rot(go), rot(H["lms"])])
lo, hi = allxy.min(0) - 110, allxy.max(0) + 110; lo[0] -= 150
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.facecolor": SURF, "figure.facecolor": SURF})
fig, axes = plt.subplots(1, 3, figsize=(17.4, 8.7)); fig.subplots_adjust(left=0.018, right=0.988, top=0.815, bottom=0.145, wspace=0.045)
notes = []
for ax, (d, name) in zip(axes, RUNS):
    X = d["X"]; n = X.shape[1]; lm = rot(d["lms"])
    ax.scatter(lm[:, 0], lm[:, 1], marker="^", s=34, color="#c3c2b7", edgecolor=SURF, linewidth=0.5, zorder=1)
    for i in range(n):
        xy = rot(X[: d["arr"][i] + 1, i]); ax.plot(xy[:, 0], xy[:, 1], color=(C1 if up[i] else C2), lw=1.15, alpha=0.85, zorder=2, solid_capstyle="round")
    gxy, sxy = rot(go), rot(st)
    obst = np.concatenate([rot(X[: d["arr"][i] + 1, i]) for i in range(n)])
    over = np.where(d["big"] > 12)[0]; split = len(over) > 0 and over[-1] > 20
    ts = int(over[-1]) + 1 if split else 0
    # a short joint start: put the note between the two lanes, otherwise below the paths
    note_xy = np.array([0.60 * hi[0], 0.0]) if (split and ts < 100) else np.array([0.36 * hi[0], 0.72 * lo[1]])
    if split:
        obst = np.concatenate([obst, np.linspace(rot(X[ts]).mean(0), note_xy, 40)])
    clear = lambda q: float(np.min(np.linalg.norm(obst - q, axis=1)))
    for tm in (100, 200, 300, 400):
        if tm >= len(X):
            continue
        live = np.array([d["arr"][i] > tm for i in range(n)])
        if live.sum() < 4:
            continue
        pts = rot(X[tm])[live]; ax.scatter(pts[:, 0], pts[:, 1], s=14, color=INK, zorder=4, edgecolor=SURF, linewidth=0.4)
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
            if (nrm[1] < 0) != (together or not grp):
                nrm = -nrm
            q = c + 84.0 * nrm
            if clear(q) < 48:
                q = max((c + r * np.array([np.cos(t), np.sin(t)]) for r in (105.0, 135.0, 165.0) for t in np.radians(np.arange(0, 360, 15))), key=clear)
            ax.annotate(f"{tm} s", xy=q, ha="center", va="center", fontsize=10.5, color=INK2, zorder=6)
    ax.scatter(gxy[:, 0], gxy[:, 1], marker="x", s=34, color=INK, linewidth=1.3, zorder=5); ax.scatter(sxy[:, 0], sxy[:, 1], s=17, color=INK, zorder=5)
    ax.annotate("depot", xy=(sxy[:, 0].min() - 50, sxy[:, 1].mean()), ha="right", va="center", fontsize=11, color=INK2)
    if split:
        t1 = next(t + 1 for t in range(3, len(d["big"])) if d["big"][t] <= 12); c = rot(X[ts]).mean(0)
        txt = (f"one swarm of 20 for {ts} s,\nthen two convoys" if ts < 100 else (f"one swarm of 20;\nit breaks up at {t1}{EN}{ts} s" if ts - t1 >= 6 else f"one swarm of 20;\nit breaks up at {ts} s"))
        ax.annotate(txt, xy=(c[0], c[1]), xytext=tuple(note_xy), fontsize=12.5, color=INK, ha="center", va="center", linespacing=1.3,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.9, shrinkA=18, shrinkB=8), zorder=6)
        notes.append(ts)
    else:
        ax.annotate("two convoys of 10\nfrom the first second", xy=(0.62 * hi[0], 0.0), fontsize=12.5, color=INK, ha="center", va="center", linespacing=1.3)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal", adjustable="box"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.set_title(name, loc="left", fontsize=14.5, fontweight="bold", color=INK, pad=8)
    a_up, a_lo = d["arr"][up].mean(), d["arr"][~up].mean()
    txt = f"arrival {d['arr'].mean():.0f} s" + (f" (upper group {a_up:.0f} s, lower group {a_lo:.0f} s)" if abs(a_up - a_lo) > 12 else " (both groups)")
    txt += f"\npath flown {d['path'].mean() / 1000:.2f} km   {DOT}   cost {d['cost']:.0f}"
    ax.set_xlabel(txt, fontsize=12.5, color=INK, labelpad=9, loc="left", linespacing=1.45)
    ax.plot([lo[0] + 60, lo[0] + 560], [lo[1] + 60, lo[1] + 60], color=MUTED, lw=3, solid_capstyle="butt"); ax.text(lo[0] + 310, lo[1] + 88, "500 m", ha="center", va="bottom", fontsize=9.5, color=MUTED)
N = RUNS[2][0]; ts5 = int(np.where(N["big"] > 12)[0][-1]) + 1
fig.text(0.018, 0.982, f"With five choices the swarm sorts itself by destination after {ts5} s", ha="left", va="top", fontsize=18, fontweight="bold", color=INK)
fig.text(0.018, 0.936, f"One depot, two destinations {straight / 1000:.1f} km away and {apart:.0f}{DEG} apart (fork map {MS}); 20 robots, same map and same noise in all three panels. Lines are the true paths.\n"
         f"With five choices the robots start together, take the 30{DEG} limit, and split into two convoys. The five-choice policy is the check run, trained with more fork maps.",
         ha="left", va="top", fontsize=12.2, color=INK2, linespacing=1.45)
handles = [Line2D([], [], color=C1, lw=2, label="bound for the upper destination"), Line2D([], [], color=C2, lw=2, label="bound for the lower destination"),
           Line2D([], [], ls="none", marker="o", ms=4.8, color=INK, label="positions every 100 s"), Line2D([], [], ls="none", marker="x", ms=7, mew=1.4, color=INK, label="goal"),
           Line2D([], [], ls="none", marker="^", ms=7.5, color="#c3c2b7", label="landmark")]
fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.012, 0.004), ncol=5, frameon=False, fontsize=11.5, columnspacing=1.6, handletextpad=0.5)
fig.savefig(f"{OUT}/fork_paths3_{MS}.png", dpi=130)
print("saved", f"{OUT}/fork_paths3_{MS}.png", "| five-choice swarm of 20 until", ts5, "s | costs", [round(d["cost"]) for d, _ in RUNS], "| arrivals", [round(float(d["arr"].mean())) for d, _ in RUNS])
