"""Figures + CSV from per_robot_compare_v16.py output.

Metric choices
--------------
* Time to goal: first step at which sim.goal_reached[i] flips (dt = 1 s, so steps = s).
  Robots that never arrive within 600 steps are DNF (censored at 600).
* Covariance: sigma_pos = sqrt(trace(P_i)) [m], P_i the robot's 2x2 position
  covariance (swarm EKF block when in a swarm, own DR covariance when solo).
  sqrt keeps it in metres (directly comparable to the 40 m goal radius / 50 m
  sense radius) and tames solo's 10x range; tr(P) itself is also in the CSV.
* x-axis: normalized route progress p = 1 - d_true(goal)/d_0, taken as the running
  max so a detour does not fold the curve back. Progress is the primary axis
  because the four policies arrive at different times: on a time axis the same
  step is a different stage of the route for each policy. A time-axis version
  (each curve stopped at the robot's own arrival, marked with a dot) is also drawn.
* Only pre-arrival samples are used for covariance (after arrival the robot is
  retired in the RL setup and its covariance is no longer a decision consequence).
"""
import sys, csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FILES = sys.argv[1:-1] or ["pr_a.npz", "pr_b.npz"]
OUT = sys.argv[-1] if len(sys.argv) > 2 else "per_robot_v16_out"
os.makedirs(OUT, exist_ok=True)

METHODS = ["rl", "heuristic", "solo", "coop"]
LABEL = {"rl": "RL (v16)", "heuristic": "Heuristic", "solo": "Always solo", "coop": "Always swarm"}
COLOR = {"rl": "#2a78d6", "heuristic": "#eb6834", "solo": "#1baf7a", "coop": "#eda100"}
LS = {"rl": "-", "heuristic": "-", "solo": (0, (5, 3)), "coop": (0, (1.5, 2))}
HORIZON = 600
BINS = np.linspace(0, 1, 51)                     # 2 % progress bins
BC = 0.5 * (BINS[1:] + BINS[:-1])

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#52514e",
    "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.grid": True,
    "grid.color": "#e8e7e3", "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "savefig.facecolor": "#fcfcfb", "legend.frameon": False,
})

# ---------------------------------------------------------------- load
D = {}
for f in FILES:
    z = np.load(f)
    for k in z.files:
        m, ms, ns, fld = k.split("|")
        D.setdefault((m, int(ms), int(ns)), {})[fld] = z[k]
MAPS = sorted({k[1] for k in D})
NOISE = {ms: sorted({k[2] for k in D if k[1] == ms}) for ms in MAPS}
N = 12


def per_run(r):
    """Per-robot arrays for one episode."""
    xt, tr, gr, goals = r["xt"], r["tr"], r["gr"], r["goals"]
    T = len(tr)
    d = np.linalg.norm(xt - goals[None], axis=-1)                      # (T, N)
    prog = np.clip(1 - d / np.maximum(d[0], 1.0), 0, 1)
    prog = np.maximum.accumulate(prog, axis=0)
    arr = np.where(gr.any(0), gr.argmax(0), -1)                       # step index
    out = []
    for i in range(N):
        end = arr[i] if arr[i] > 0 else T - 1                         # inclusive
        sig = np.sqrt(tr[: end + 1, i])
        p = prog[: end + 1, i]
        # progress-binned sigma (mean of samples falling in each bin)
        idx = np.clip(np.digitize(p, BINS) - 1, 0, len(BC) - 1)
        sb = np.full(len(BC), np.nan)
        for b in np.unique(idx):
            sb[b] = sig[idx == b].mean()
        if arr[i] > 0:
            sb[-1] = sig[-1] if np.isnan(sb[-1]) else sb[-1]
        out.append(dict(arr=int(arr[i]) if arr[i] > 0 else None, sig_t=sig,
                        tr_pre=float(tr[: end + 1, i].mean()), sig_pre=float(sig.mean()),
                        sig_prog=float(np.nanmean(sb)), sb=sb, maxp=float(p[-1]),
                        sig_arr=float(sig[-1])))
    return out


R = {k: per_run(v) for k, v in D.items()}


def _fmt(ax):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ax.yaxis.set_major_locator(FixedLocator([1, 2, 3, 5, 10, 20, 30, 50, 100]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))

# ---------------------------------------------------------------- CSV
rows = []
for (m, ms, ns), rr in sorted(R.items()):
    for i, r in enumerate(rr):
        rows.append(dict(method=m, map=ms, noise=ns, robot=i,
                         arrival_step=r["arr"] if r["arr"] else "DNF",
                         max_progress=round(r["maxp"], 3),
                         mean_trP_pre_arrival=round(r["tr_pre"], 2),
                         mean_sigma_pre_arrival_m=round(r["sig_pre"], 3),
                         progress_avg_sigma_m=round(r["sig_prog"], 3),
                         sigma_at_arrival_m=round(r["sig_arr"], 3)))
with open(os.path.join(OUT, "per_robot_v16_runs.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

# per (method, map, robot): mean over noise seeds
def agg(m, ms, i, key):
    vals = [R[(m, ms, ns)][i][key] for ns in NOISE[ms]]
    return vals

summary = []
for ms in MAPS:
    for i in range(N):
        row = dict(map=ms, robot=i)
        for m in METHODS:
            arr = agg(m, ms, i, "arr")
            ok = [a for a in arr if a]
            row[f"{m}_arrival_mean"] = round(np.mean(ok), 1) if ok else "DNF"
            row[f"{m}_arrived_frac"] = f"{len(ok)}/{len(arr)}"
            row[f"{m}_sigma_prog_m"] = round(np.mean(agg(m, ms, i, "sig_prog")), 2)
        summary.append(row)
with open(os.path.join(OUT, "per_robot_v16_summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=summary[0].keys()); w.writeheader(); w.writerows(summary)

# ---------------------------------------------------------------- Fig 1: arrival time
fig, axes = plt.subplots(len(MAPS), 1, figsize=(10, 2.3 * len(MAPS) + 0.6), sharex=True)
axes = np.atleast_1d(axes)
off = {m: (k - 1.5) * 0.18 for k, m in enumerate(METHODS)}
for ax, ms in zip(axes, MAPS):
    for m in METHODS:
        for i in range(N):
            arr = agg(m, ms, i, "arr")
            ok = np.array([a for a in arr if a], float)
            x = i + off[m]
            if len(ok):
                ax.plot([x, x], [ok.min(), ok.max()], color=COLOR[m], lw=1.2, solid_capstyle="round")
                ax.plot(x, ok.mean(), "o", ms=5, color=COLOR[m], mec="#fcfcfb", mew=1)
            if len(ok) < len(arr):
                ax.plot(x, HORIZON + 8, marker="x", ms=5, color=COLOR[m], mew=1.4)
    ax.axhline(HORIZON, color="#8a8984", lw=0.8, ls=":")
    ax.text(-0.75, HORIZON + 8, "DNF ×", va="center", ha="left", fontsize=7.5, color="#52514e")
    ax.set_ylim(250, HORIZON + 25); ax.set_xlim(-0.8, N - 0.4)
    ax.set_ylabel(f"map {ms}\narrival step [s]")
axes[-1].set_xticks(range(N)); axes[-1].set_xticklabels([f"R{i}" for i in range(N)])
axes[-1].set_xlabel("robot")
h = [plt.Line2D([], [], color=COLOR[m], marker="o", lw=1.2, label=LABEL[m]) for m in METHODS]
fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
fig.suptitle("Time to reach own goal, per robot  (dot = mean, bar = min–max over %d noise seeds)"
             % len(NOISE[MAPS[0]]), y=1.035, fontsize=10.5, color="#0b0b0b")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_arrival_per_robot.png"), dpi=160, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- Fig 2/3: per-robot covariance
def cov_fig(ms, axis):
    fig, axes = plt.subplots(3, 4, figsize=(12, 7.6), sharex=True, sharey=True)
    for i, ax in enumerate(axes.ravel()):
        for m in METHODS:
            runs = [R[(m, ms, ns)][i] for ns in NOISE[ms]]
            if axis == "progress":
                y = np.nanmean(np.stack([r["sb"] for r in runs]), 0)
                ax.plot(BC, y, color=COLOR[m], ls=LS[m], lw=1.6 if m == "rl" else 1.3)
            else:
                L = max(len(r["sig_t"]) for r in runs)
                A = np.full((len(runs), L), np.nan)
                for k, r in enumerate(runs):
                    A[k, : len(r["sig_t"])] = r["sig_t"]
                cnt = np.sum(~np.isnan(A), 0)
                y = np.where(cnt >= max(1, len(runs) // 2), np.nanmean(A, 0), np.nan)
                ax.plot(np.arange(L), y, color=COLOR[m], ls=LS[m], lw=1.6 if m == "rl" else 1.3)
                ok = [r["arr"] for r in runs if r["arr"]]
                if len(ok) == len(runs):
                    t_a = int(round(np.mean(ok)))
                    yv = np.nanmean(A[:, min(t_a, L - 1)])
                    ax.plot(t_a, yv, "o", ms=5, color=COLOR[m], mec="#fcfcfb", mew=1)
        ax.set_yscale("log"); _fmt(ax)
        ax.set_title(f"R{i}", fontsize=9, color="#0b0b0b", loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("route progress  1 − d/d₀" if axis == "progress" else "time [s]")
    for ax in axes[:, 0]:
        ax.set_ylabel("σ_pos = √tr(P) [m]")
    h = [plt.Line2D([], [], color=COLOR[m], ls=LS[m], lw=1.6, label=LABEL[m]) for m in METHODS]
    fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    ttl = ("vs route progress" if axis == "progress"
           else "vs time (dot = mean arrival; curve stops at arrival)")
    fig.suptitle(f"Map {ms}: per-robot position uncertainty {ttl} — mean of {len(NOISE[ms])} noise seeds",
                 y=1.03, fontsize=10.5, color="#0b0b0b")
    fig.tight_layout()
    fn = f"fig2_cov_vs_progress_map{ms}.png" if axis == "progress" else f"fig3_cov_vs_time_map{ms}.png"
    fig.savefig(os.path.join(OUT, fn), dpi=150, bbox_inches="tight")
    plt.close(fig)

for ms in MAPS:
    cov_fig(ms, "progress")
    cov_fig(ms, "time")

# ---------------------------------------------------------------- Fig 4: per-robot scalar summary
fig, axes = plt.subplots(len(MAPS), 1, figsize=(10, 2.3 * len(MAPS) + 0.6), sharex=True)
axes = np.atleast_1d(axes)
for ax, ms in zip(axes, MAPS):
    for m in METHODS:
        for i in range(N):
            v = np.array(agg(m, ms, i, "sig_prog"))
            x = i + off[m]
            ax.plot([x, x], [v.min(), v.max()], color=COLOR[m], lw=1.2)
            ax.plot(x, v.mean(), "o", ms=5, color=COLOR[m], mec="#fcfcfb", mew=1)
    ax.set_yscale("log"); _fmt(ax); ax.set_ylabel(f"map {ms}\nprogress-avg σ [m]")
axes[-1].set_xticks(range(N)); axes[-1].set_xticklabels([f"R{i}" for i in range(N)])
axes[-1].set_xlabel("robot")
fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
fig.suptitle("Progress-averaged position uncertainty per robot (lower is better; coop DNF robots averaged over the route they covered)",
             y=1.035, fontsize=10.5, color="#0b0b0b")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_cov_summary_per_robot.png"), dpi=160, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- console summary
print("\nOverall (all maps x noise x robots):")
print("%-10s %8s %10s %12s %12s %12s" % ("method", "arrived", "arr_mean", "sig_prog[m]", "trP_pre", "sig@arr[m]"))
for m in METHODS:
    rs = [r for (mm, _, _), rr in R.items() if mm == m for r in rr]
    ok = [r["arr"] for r in rs if r["arr"]]
    print("%-10s %4d/%-4d %10.1f %12.1f %12.1f %12.1f" % (
        m, len(ok), len(rs), np.mean(ok) if ok else np.nan,
        np.mean([r["sig_prog"] for r in rs]), np.mean([r["tr_pre"] for r in rs]),
        np.mean([r["sig_arr"] for r in rs if r["arr"]]) if ok else np.nan))

# RL vs heuristic per robot (seed-mean), paired
d_arr, d_sig, n_faster, n_better = [], [], 0, 0
for ms in MAPS:
    for i in range(N):
        a_rl = np.mean([a for a in agg("rl", ms, i, "arr") if a])
        a_h = np.mean([a for a in agg("heuristic", ms, i, "arr") if a])
        s_rl = np.mean(agg("rl", ms, i, "sig_prog")); s_h = np.mean(agg("heuristic", ms, i, "sig_prog"))
        d_arr.append(a_rl - a_h); d_sig.append(s_rl / s_h - 1)
        n_faster += a_rl < a_h; n_better += s_rl < s_h
print("\nRL vs heuristic, per robot (%d robot-map pairs):" % len(d_arr))
print("  arrival  RL - heur : mean %+.1f s  median %+.1f  range [%+.0f, %+.0f]  RL faster on %d"
      % (np.mean(d_arr), np.median(d_arr), min(d_arr), max(d_arr), n_faster))
print("  sigma    RL / heur - 1 : mean %+.1f%%  median %+.1f%%  range [%+.0f%%, %+.0f%%]  RL lower on %d"
      % (100 * np.mean(d_sig), 100 * np.median(d_sig), 100 * min(d_sig), 100 * max(d_sig), n_better))
print("saved to", OUT)
