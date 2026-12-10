"""Fork map, same map and noise in all three panels: true paths of the heuristic, the two-action policy under the old
rule (whole groups merge) and the starting policy of the individual-moves run (each robot moves only itself).
Traces from trace_fork.py.        python fig_fork_move.py MAP"""
import sys, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
D = "/root/impl/move/fork_fig"; MS = int(sys.argv[1]) if len(sys.argv) > 1 else 2141
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
COLS = {"upper": "#2a78d6", "middle": "#2e9d5b", "lower": "#eb6834"}
DOT, DEG, EN = chr(183), chr(176), chr(8211)
HZ = 700
WORD = {2: "two", 3: "three", 4: "four"}


def load(tag):
    d = dict(np.load(f"{D}/trace_{MS}_{tag}.npz")); X, SW, GR = d["X"], d["SW"], d["GR"]; n = X.shape[1]
    arr = np.array([(np.argmax(GR[:, i]) + 1) if GR[:, i].any() else HZ for i in range(n)])
    path = np.array([np.linalg.norm(np.diff(X[: arr[i] + 1, i], axis=0), axis=1).sum() for i in range(n)])
    big = np.array([max([np.sum(SW[t] == s) for s in set(SW[t]) if s >= 0] or [0]) for t in range(len(SW))])
    tr = np.array([d["TR"][: arr[i], i].sum() for i in range(n)])
    dest = d["dest"]
    mixed = np.array([any(len({dest[m] for m in np.where(SW[t] == s)[0]}) > 1 for s in set(SW[t]) if s >= 0)
                      for t in range(len(SW))])
    d.update(arr=arr, path=path, big=big, cost=float(np.mean(0.4 * arr + tr / 630.0)), mixed=mixed,
             sorted_at=int(max([t + 1 for t in range(len(mixed)) if mixed[t]] or [0])))
    return d


RUNS = [(load("heur"), "Heuristic"), (load("two"), "Learned policy, old rule"), (load("start"), "Starting policy, individual moves")]
Hd = RUNS[0][0]; st, go, dest = Hd["starts"], Hd["goals"], Hd["dest"]; n = len(st)
c0 = st.mean(0); u = go.mean(0) - c0; u /= np.linalg.norm(u); R = np.array([[u[0], u[1]], [-u[1], u[0]]])
rot = lambda A: (np.asarray(A) - c0) @ R.T
labs = sorted(set(dest.tolist()), key=lambda L: -rot(go[dest == L].mean(0))[1])          # upper first
K = len(labs)
names = ["upper", "lower"] if K == 2 else ["upper", "middle", "lower"][:K]
dname = {L: names[k] for k, L in enumerate(labs)}
col = np.array([COLS[dname[L]] for L in dest])
straight = float(np.linalg.norm(go - st, axis=1).mean())
gdir = [go[dest == L].mean(0) - c0 for L in labs]
ang = lambda a, b: float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))
apart = [ang(gdir[k], gdir[k + 1]) for k in range(K - 1)]
allxy = np.concatenate([rot(d["X"].reshape(-1, 2)) for d, _ in RUNS] + [rot(go), rot(Hd["lms"])])
lo, hi = allxy.min(0) - 110, allxy.max(0) + 110; lo[0] -= 150
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.facecolor": SURF, "figure.facecolor": SURF})
fig, axes = plt.subplots(1, 3, figsize=(17.4, 8.9)); fig.subplots_adjust(left=0.018, right=0.988, top=0.80, bottom=0.15, wspace=0.045)
renderer = fig.canvas.get_renderer()
hc = Hd["cost"]
for ax, (d, title) in zip(axes, RUNS):
    X = d["X"]; lm = rot(d["lms"]); arr = d["arr"]
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal", adjustable="box")
    ax.scatter(lm[:, 0], lm[:, 1], marker="^", s=34, color="#c3c2b7", edgecolor=SURF, linewidth=0.5, zorder=1)
    paths = [rot(X[: arr[i] + 1, i]) for i in range(n)]
    for i in range(n):
        ax.plot(paths[i][:, 0], paths[i][:, 1], color=col[i], lw=1.15, alpha=0.85, zorder=2, solid_capstyle="round")
    gxy, sxy = rot(go), rot(st)
    obst = [np.concatenate(paths), gxy, lm, sxy]
    clear = lambda q: float(np.min(np.linalg.norm(np.concatenate(obst) - q, axis=1)))

    def bclear(q, hw=62.0, hh=24.0):
        # clearance of a time label's box (about 'NNN s' at 10.5 pt) from paths, goals, landmarks and other labels
        O = np.concatenate(obst)
        return float(np.min(np.hypot(np.maximum(np.abs(O[:, 0] - q[0]) - hw, 0), np.maximum(np.abs(O[:, 1] - q[1]) - hh, 0))))
    # positions every 100 s, with a time label beside each group (groups closer than 150 m share one label)
    for tm in (100, 200, 300, 400, 500):
        if tm >= len(X):
            continue
        live = arr > tm
        if live.sum() < 4:
            continue
        pts = rot(X[tm]); ax.scatter(pts[live, 0], pts[live, 1], s=14, color=INK, zorder=4, edgecolor=SURF, linewidth=0.4)
        clus = []
        for L in labs:
            m = live & (dest == L)
            if m.sum() < 2:
                continue
            c = pts[m].mean(0)
            for cl in clus:
                if np.linalg.norm(cl["c"] - c) < 150:
                    cl["m"] |= m; cl["c"] = pts[cl["m"]].mean(0); break
            else:
                clus.append(dict(m=m.copy(), c=c))
        for cl in clus:
            m, c = cl["m"], cl["c"]
            if np.linalg.norm(c - gxy[m].mean(0)) < 140:
                continue
            a = rot(X[max(tm - 8, 0)])[m].mean(0); b = rot(X[min(tm + 8, len(X) - 1)])[m].mean(0)
            v = (b - a) / max(np.linalg.norm(b - a), 1e-9); nrm = np.array([-v[1], v[0]])
            q = max((c + 84.0 * nrm, c - 84.0 * nrm), key=bclear)
            if bclear(q) < 20:
                q = max((c + r * np.array([np.cos(t), np.sin(t)]) for r in (95.0, 120.0, 150.0, 180.0)
                         for t in np.radians(np.arange(0, 360, 15))), key=bclear)
            ax.annotate(f"{tm} s", xy=q, ha="center", va="center", fontsize=10.5, color=INK2, zorder=6)
            obst.append(q[None, :] + np.array([[x, y] for x in (-60, -30, 0, 30, 60) for y in (-20, 0, 20)]))
    ax.scatter(gxy[:, 0], gxy[:, 1], marker="x", s=34, color=INK, linewidth=1.3, zorder=5)
    ax.scatter(sxy[:, 0], sxy[:, 1], s=17, color=INK, zorder=5)
    dp = np.array([sxy[:, 0].min() - 50, sxy[:, 1].mean()])
    ax.annotate("depot", xy=dp, ha="right", va="center", fontsize=11, color=INK2)
    obst.append(dp[None, :] + np.array([[-130, 0], [-60, 0], [0, 0]]))
    obst.append(np.array([[lo[0] + x, lo[1] + 75] for x in np.linspace(60, 560, 11)]))        # scale bar
    # what happened, in one note placed where it is clearest; an arrow points at the place it describes
    big, srt = d["big"], d["sorted_at"]
    sizes = sorted([int((dest == L).sum()) for L in labs], reverse=True)
    conv = (f"{WORD[K]} convoys of {sizes[0]}" if len(set(sizes)) == 1 else
            f"{WORD[K]} convoys of " + ", ".join(str(s) for s in sizes[:-1]) + f" and {sizes[-1]}")
    target = None
    if srt == 0:
        txt = f"{conv}\nfrom the first second"
    elif big.max() >= n - 1:
        t_form = int(np.argmax(big >= n - 2))                      # the swarm of (nearly) all robots has formed
        t2 = int(np.where(big > 0.6 * n)[0][-1]) + 1                  # last second with more than 12 together
        t1 = next((t + 1 for t in range(t_form, len(big)) if big[t] <= 0.6 * n), t2)
        txt = (f"one swarm of {big.max()};\nit breaks up at {t1}{EN}{t2} s" if t2 - t1 >= 6 else
               f"one swarm of {big.max()};\nit breaks up at {t2} s")
        target = rot(X[t2]).mean(0)
    elif srt <= 10:
        txt = f"{conv}\nafter {srt} s"
        target = rot(X[srt]).mean(0)
    else:
        mm = np.where(d["mixed"])[0]
        txt = f"{conv}; two neighbouring\ndestinations share a convoy\nuntil {srt} s"
        target = rot(X[srt]).mean(0)
    t_ = ax.text(0, 0, txt, fontsize=12.5, color=INK, ha="center", va="center", linespacing=1.3, zorder=7)
    bb = t_.get_window_extent(renderer).transformed(ax.transData.inverted()); hw, hh = bb.width / 2 + 25, bb.height / 2 + 20
    t_.remove()
    O = np.concatenate(obst)
    best, bq = -1, None
    for x in np.linspace(lo[0] + hw + 30, hi[0] - hw - 30, 40):
        for y in np.linspace(lo[1] + hh + 30, hi[1] - hh - 30, 40):
            dx = np.maximum(np.abs(O[:, 0] - x) - hw, 0); dy = np.maximum(np.abs(O[:, 1] - y) - hh, 0)
            cl = float(np.min(np.hypot(dx, dy)))
            score = min(cl, 120) - 0.02 * (abs(y) + (0 if target is None else 0.5 * np.linalg.norm(target - [x, y])))
            if score > best:
                best, bq = score, (x, y)
    if target is not None:
        ax.annotate(txt, xy=tuple(target), xytext=bq, fontsize=12.5, color=INK, ha="center", va="center", linespacing=1.3,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.9, shrinkA=18, shrinkB=8), zorder=7)
    else:
        ax.text(*bq, txt, fontsize=12.5, color=INK, ha="center", va="center", linespacing=1.3, zorder=7)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.set_title(title, loc="left", fontsize=14.5, fontweight="bold", color=INK, pad=8)
    ga = [arr[dest == L].mean() for L in labs]
    txt = f"arrival {arr.mean():.0f} s" + ("" if max(ga) - min(ga) <= 12 else
                                          " (groups " + " / ".join(f"{x:.0f}" for x in ga) + " s)")
    rel = "" if d is Hd else f" ({100 * (d['cost'] - hc) / hc:+.1f}% vs heuristic)"
    txt += f"\npath flown {d['path'].mean() / 1000:.2f} km   {DOT}   cost {d['cost']:.0f}{rel}"
    ax.set_xlabel(txt, fontsize=12.2, color=INK, labelpad=9, loc="left", linespacing=1.45)
    ax.plot([lo[0] + 60, lo[0] + 560], [lo[1] + 60, lo[1] + 60], color=MUTED, lw=3, solid_capstyle="butt")
    ax.text(lo[0] + 310, lo[1] + 88, "500 m", ha="center", va="bottom", fontsize=9.5, color=MUTED)
S = RUNS[2][0]
head = (f"With individual moves the fork is fixed: {WORD[K]} convoys within {S['sorted_at']} s, as with the heuristic"
        if S["sorted_at"] <= 10 else f"With individual moves: no swarm of 20, convoys sorted by destination after {S['sorted_at']} s")
fig.text(0.018, 0.982, head, ha="left", va="top", fontsize=18, fontweight="bold", color=INK)
apart_txt = (f"{apart[0]:.0f}{DEG} apart" if K == 2 else "neighbours " + " and ".join(f"{a:.0f}{DEG}" for a in apart) + " apart")
fig.text(0.018, 0.936,
         f"One depot, {WORD[K]} destinations {straight / 1000:.1f} km away and {apart_txt} (fork map {MS}); {n} robots; same map and same noise "
         f"in all three panels; lines are the true paths.\nOld rule: when two groups meet, they merge as a whole. Individual moves: each robot "
         f"only moves itself (the starting policy, before training).",
         ha="left", va="top", fontsize=12.2, color=INK2, linespacing=1.45)
handles = [Line2D([], [], color=COLS[nm], lw=2, label=f"bound for the {nm} destination") for nm in names]
handles += [Line2D([], [], ls="none", marker="o", ms=4.8, color=INK, label="positions every 100 s"),
            Line2D([], [], ls="none", marker="x", ms=7, mew=1.4, color=INK, label="goal"),
            Line2D([], [], ls="none", marker="^", ms=7.5, color="#c3c2b7", label="landmark")]
fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.012, 0.004), ncol=len(handles), frameon=False, fontsize=11.5,
           columnspacing=1.6, handletextpad=0.5)
out = f"{D}/fork_move_{MS}.png"
fig.savefig(out, dpi=130)
print("saved", out, "| costs", [round(d["cost"], 1) for d, _ in RUNS], "| sorted by destination after", [d["sorted_at"] for d, _ in RUNS],
      "| largest swarm", [int(d["big"].max()) for d, _ in RUNS])
