"""Per-robot figures from per_robot_rr.py output.
    python plot_per_robot_rr.py per_robot_rr_a.npz per_robot_rr_b.npz OUTDIR
sigma = sqrt(tr(P)) [m] of each robot's own position covariance, before its arrival.
Progress = running max of 1 - d_true/d0. Arrival = first step goal_reached flips."""
import sys, os, csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
FILES, OUT = sys.argv[1:-1], sys.argv[-1]; os.makedirs(OUT, exist_ok=True)
METHODS = ["R3f", "heur_tuned", "heur_default", "solo"]
LABEL = {"R3f": "RL (rrf_R3)", "heur_tuned": "Heuristic tuned (0.85/0.70)", "heur_default": "Heuristic default (0.95/0.70)", "solo": "Always solo"}
COLOR = {"R3f": "#2a78d6", "heur_tuned": "#eb6834", "heur_default": "#1baf7a", "solo": "#eda100"}
LS = {"R3f": "-", "heur_tuned": "-", "heur_default": (0, (6, 2, 1.5, 2)), "solo": (0, (5, 3))}
LW = {"R3f": 1.9, "heur_tuned": 1.4, "heur_default": 1.3, "solo": 1.3}
BINS = np.linspace(0, 1, 51); BC = 0.5 * (BINS[1:] + BINS[:-1])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#52514e",
    "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.grid": True, "grid.color": "#e8e7e3",
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb", "legend.frameon": False})
D = {}
for f in FILES:
    z = np.load(f)
    for k in z.files:
        m, ms, ns, fld = k.split("|"); D.setdefault((m, int(ms), int(ns)), {})[fld] = z[k]
MAPS = sorted({k[1] for k in D}, key=lambda m: -float(D[[k for k in D if k[1] == m][0]]["spacing"]))
NOISE = {ms: sorted({k[2] for k in D if k[1] == ms}) for ms in MAPS}
SPC = {ms: float(D[[k for k in D if k[1] == ms][0]]["spacing"]) for ms in MAPS}
N = 12
def per_run(r):
    xt, tr, gr, g = r["xt"], r["tr"], r["gr"], r["goals"]; T_ = len(tr)
    d = np.linalg.norm(xt - g[None], axis=-1); prog = np.maximum.accumulate(np.clip(1 - d / np.maximum(d[0], 1), 0, 1), 0)
    arr = np.where(gr.any(0), gr.argmax(0), -1); out = []
    for i in range(N):
        end = arr[i] if arr[i] > 0 else T_ - 1
        sig = np.sqrt(tr[:end + 1, i]); p = prog[:end + 1, i]
        idx = np.clip(np.digitize(p, BINS) - 1, 0, len(BC) - 1); sb = np.full(len(BC), np.nan)
        for b in np.unique(idx): sb[b] = sig[idx == b].mean()
        e = np.linalg.norm(r["xh"][:end + 1, i] - xt[:end + 1, i], axis=-1)
        out.append(dict(arr=int(arr[i]) if arr[i] > 0 else None, sig_t=sig, sb=sb, sig_mean=float(sig.mean()),
                        sig_prog=float(np.nanmean(sb)), rms=float(np.sqrt((e ** 2).mean())), insw=float(r["sw"][:end + 1, i].mean())))
    return out
R = {k: per_run(v) for k, v in D.items()}
def agg(m, ms, i, key): return [R[(m, ms, ns)][i][key] for ns in NOISE[ms]]
def fmt_log(ax):
    ax.yaxis.set_major_locator(FixedLocator([1, 2, 3, 5, 10, 20, 30, 50, 100])); ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))
handles = [plt.Line2D([], [], color=COLOR[m], ls=LS[m], lw=LW[m], label=LABEL[m]) for m in METHODS]
# ---- per-map covariance grids
for ms in MAPS:
    for axis in ("progress", "time"):
        fig, axes = plt.subplots(3, 4, figsize=(12, 7.6), sharex=True, sharey=True)
        for i, ax in enumerate(axes.ravel()):
            for m in METHODS:
                runs = [R[(m, ms, ns)][i] for ns in NOISE[ms]]
                if axis == "progress":
                    ax.plot(BC, np.nanmean(np.stack([r["sb"] for r in runs]), 0), color=COLOR[m], ls=LS[m], lw=LW[m])
                else:
                    L = max(len(r["sig_t"]) for r in runs); A = np.full((len(runs), L), np.nan)
                    for k, r in enumerate(runs): A[k, :len(r["sig_t"])] = r["sig_t"]
                    y = np.where(np.sum(~np.isnan(A), 0) >= max(1, len(runs) // 2), np.nanmean(A, 0), np.nan)
                    ax.plot(np.arange(L), y, color=COLOR[m], ls=LS[m], lw=LW[m])
                    ok = [r["arr"] for r in runs if r["arr"]]
                    if len(ok) == len(runs):
                        ta = int(round(np.mean(ok))); ax.plot(ta, np.nanmean(A[:, min(ta, L - 1)]), "o", ms=5, color=COLOR[m], mec="#fcfcfb", mew=1)
            ax.set_yscale("log"); fmt_log(ax); ax.set_title(f"R{i}", fontsize=9, color="#0b0b0b", loc="left")
        for ax in axes[-1]: ax.set_xlabel("route progress  1 − d/d₀" if axis == "progress" else "time [s]")
        for ax in axes[:, 0]: ax.set_ylabel("σ = √tr(P) [m]")
        fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
        what = "vs route progress" if axis == "progress" else "vs time (dot = mean arrival; curve stops at arrival)"
        fig.suptitle(f"Map {ms} (landmark spacing {SPC[ms]:.0f} m): per-robot position uncertainty {what}, mean of {len(NOISE[ms])} noise seeds",
                     y=1.03, fontsize=10.5, color="#0b0b0b")
        fig.tight_layout(); fig.savefig(os.path.join(OUT, f"{'cov_vs_progress' if axis == 'progress' else 'cov_vs_time'}_map{ms}.png"), dpi=150, bbox_inches="tight"); plt.close(fig)
# ---- arrival time per robot
off = {m: (k - 1.5) * 0.18 for k, m in enumerate(METHODS)}
fig, axes = plt.subplots(len(MAPS), 1, figsize=(10, 2.4 * len(MAPS) + 0.6), sharex=True)
for ax, ms in zip(np.atleast_1d(axes), MAPS):
    for m in METHODS:
        for i in range(N):
            ok = np.array([a for a in agg(m, ms, i, "arr") if a], float); x = i + off[m]
            if len(ok):
                ax.plot([x, x], [ok.min(), ok.max()], color=COLOR[m], lw=1.2)
                ax.plot(x, ok.mean(), "o", ms=5, color=COLOR[m], mec="#fcfcfb", mew=1)
    ax.set_ylabel(f"map {ms} ({SPC[ms]:.0f} m)\narrival [s]")
ax.set_xticks(range(N)); ax.set_xticklabels([f"R{i}" for i in range(N)]); ax.set_xlabel("robot")
fig.legend(handles=[plt.Line2D([], [], color=COLOR[m], marker="o", lw=1.2, label=LABEL[m]) for m in METHODS], loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
fig.suptitle(f"Time to reach own goal, per robot (dot = mean, bar = min–max over {len(NOISE[MAPS[0]])} noise seeds)", y=1.035, fontsize=10.5, color="#0b0b0b")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "arrival_per_robot.png"), dpi=160, bbox_inches="tight"); plt.close(fig)
# ---- progress-averaged sigma per robot
fig, axes = plt.subplots(len(MAPS), 1, figsize=(10, 2.4 * len(MAPS) + 0.6), sharex=True)
for ax, ms in zip(np.atleast_1d(axes), MAPS):
    for m in METHODS:
        for i in range(N):
            v = np.array(agg(m, ms, i, "sig_prog")); x = i + off[m]
            ax.plot([x, x], [v.min(), v.max()], color=COLOR[m], lw=1.2); ax.plot(x, v.mean(), "o", ms=5, color=COLOR[m], mec="#fcfcfb", mew=1)
    ax.set_ylabel(f"map {ms} ({SPC[ms]:.0f} m)\nmean σ [m]")
ax.set_xticks(range(N)); ax.set_xticklabels([f"R{i}" for i in range(N)]); ax.set_xlabel("robot")
fig.legend(handles=[plt.Line2D([], [], color=COLOR[m], marker="o", lw=1.2, label=LABEL[m]) for m in METHODS], loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
fig.suptitle("Progress-averaged position uncertainty σ per robot (lower is better)", y=1.035, fontsize=10.5, color="#0b0b0b")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "sigma_per_robot.png"), dpi=160, bbox_inches="tight"); plt.close(fig)
# ---- trade-off: per robot (mean over noise), RL vs tuned heuristic
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ref, ax in zip(["heur_tuned", "solo"], axes):
    for ms in MAPS:
        da = [np.mean([a for a in agg("R3f", ms, i, "arr") if a]) - np.mean([a for a in agg(ref, ms, i, "arr") if a]) for i in range(N)]
        ds = [np.mean(agg("R3f", ms, i, "sig_prog")) - np.mean(agg(ref, ms, i, "sig_prog")) for i in range(N)]
        mk = "o" if SPC[ms] >= 560 else "s"
        ax.scatter(da, ds, s=34, marker=mk, color="#2a78d6" if SPC[ms] >= 560 else "#8fb9ea", edgecolor="#fcfcfb", linewidth=0.8,
                   label=f"map {ms} ({SPC[ms]:.0f} m)")
    ax.axhline(0, color="#8a8984", lw=0.8); ax.axvline(0, color="#8a8984", lw=0.8)
    ax.set_xlabel(f"Δ arrival, RL − {LABEL[ref]} [s]"); ax.set_ylabel("Δ mean σ [m] (below 0 = RL better localized)")
    ax.set_title(f"Each dot = one robot: RL vs {LABEL[ref]}", fontsize=9.5, color="#0b0b0b", loc="left")
axes[0].legend(fontsize=8, loc="best")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "tradeoff_per_robot.png"), dpi=160, bbox_inches="tight"); plt.close(fig)
# ---- CSV + console summary
rows = []
for (m, ms, ns), rr in sorted(R.items()):
    for i, r in enumerate(rr):
        rows.append(dict(method=m, map=ms, spacing=round(SPC[ms]), noise=ns, robot=i, arrival=r["arr"] or "DNF",
                         sigma_prog_avg=round(r["sig_prog"], 3), sigma_time_avg=round(r["sig_mean"], 3), rms_true_err=round(r["rms"], 3), frac_in_swarm=round(r["insw"], 3)))
with open(os.path.join(OUT, "per_robot_rr.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
print("%-13s %8s %8s %8s %8s" % ("method", "arrival", "sigma", "rmsErr", "inSwarm"))
for m in METHODS:
    rs = [r for (mm, _, _), rr in R.items() if mm == m for r in rr]
    print("%-13s %8.1f %8.2f %8.2f %8.2f" % (m, np.mean([r["arr"] for r in rs if r["arr"]]), np.mean([r["sig_prog"] for r in rs]), np.mean([r["rms"] for r in rs]), np.mean([r["insw"] for r in rs])))
for ref in ["heur_tuned", "heur_default", "solo"]:
    da, ds = [], []
    for ms in MAPS:
        for i in range(N):
            da.append(np.mean([a for a in agg("R3f", ms, i, "arr") if a]) - np.mean([a for a in agg(ref, ms, i, "arr") if a]))
            ds.append(np.mean(agg("R3f", ms, i, "sig_prog")) - np.mean(agg(ref, ms, i, "sig_prog")))
    da, ds = np.array(da), np.array(ds)
    print(f"RL vs {ref:12s}: arrival {da.mean():+.1f} s (RL faster on {int((da<0).sum())}/{len(da)}), sigma {ds.mean():+.2f} m (RL lower on {int((ds<0).sum())}/{len(ds)})")
