"""Plots for conic_compare.py (RL rrf_R3 vs heuristic on the default conic layout)."""
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from conic_compare import POLICIES, NOISE, C_TIME, C_COV, C_SW

D = np.load("conic_compare/runs.npz")
COL = {"RL (rrf_R3)": "#2a78d6", "Heuristic (sim default 0.95/0.70)": "#1baf7a",
       "Heuristic (tuned 0.85/0.70)": "#eb6834"}
NAMES = ["RL (rrf_R3)", "Heuristic (sim default 0.95/0.70)"]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def get(n, ns, k):
    return D[f"{n}|{ns}|{k}"]


def live_mask(arr):
    """True while the robot has not yet arrived (step of arrival counts as live)."""
    return ~np.vstack([np.zeros((1, arr.shape[1]), bool), arr[:-1]])


def per_robot(n, fn):
    return np.array([fn(ns) for ns in NOISE])          # (seeds, 12)


def sigma_pre(n, ns):
    tr, lv = get(n, ns, "tr"), live_mask(get(n, ns, "arr"))
    return np.sqrt((tr * lv).sum(0) / lv.sum(0))


# ---------------- summary figure ----------------
fig, ax = plt.subplots(2, 2, figsize=(15, 9.5))
# (A) team-mean sigma vs time (robots still en route)
a = ax[0, 0]
for n in NAMES:
    T = max(len(get(n, ns, "tr")) for ns in NOISE)
    M = np.full((len(NOISE), T), np.nan)
    for i, ns in enumerate(NOISE):
        tr, lv = get(n, ns, "tr"), live_mask(get(n, ns, "arr"))
        s = np.sqrt(tr); s[~lv] = np.nan
        with np.errstate(all="ignore"):
            M[i, :len(tr)] = np.nanmean(s, axis=1)
    t = np.arange(1, T + 1)
    with np.errstate(all="ignore"):
        a.plot(t, np.nanmean(M, 0), color=COL[n], lw=2, label=n)
        a.fill_between(t, np.nanmin(M, 0), np.nanmax(M, 0), color=COL[n], alpha=.12, lw=0)
a.set_xlabel("time [s]"); a.set_ylabel("σ = √tr(P) [m], mean over robots still en route")
a.set_title("A · Position uncertainty over time (line = mean of 5 noise seeds, band = range)", loc="left", fontsize=11)
a.legend(frameon=False, fontsize=9); a.grid(alpha=.25)

# (B) arrival per robot, (C) sigma per robot
for a, key, ttl, yl in [(ax[0, 1], "arrival", "B · Arrival time per robot", "arrival time [s]"),
                        (ax[1, 0], "sigma", "C · Average uncertainty per robot (before arrival)", "time-averaged σ [m]")]:
    for j, n in enumerate(NAMES):
        V = per_robot(n, (lambda ns, n=n: get(n, ns, "arrival")) if key == "arrival" else (lambda ns, n=n: sigma_pre(n, ns)))
        x = np.arange(12) + (j - (len(NAMES) - 1) / 2) * 0.3
        m = V.mean(0)
        a.errorbar(x, m, yerr=[m - V.min(0), V.max(0) - m], fmt="o", color=COL[n], ms=5, capsize=2, lw=1,
                   label=f"{n}: mean {V.mean():.1f}")
    a.set_xticks(range(12)); a.set_xticklabels([f"R{i}" for i in range(12)])
    a.set_ylabel(yl); a.set_title(ttl + " (dot = mean of 5 seeds, bar = range)", loc="left", fontsize=11)
    a.legend(frameon=False, fontsize=9); a.grid(axis="y", alpha=.25)

# (D) cumulative reward vs time (mean per robot)
a = ax[1, 1]
for n in NAMES:
    T = max(len(get(n, ns, "rew")) for ns in NOISE)
    M = np.zeros((len(NOISE), T))
    for i, ns in enumerate(NOISE):
        c = np.cumsum(get(n, ns, "rew").mean(1)); M[i, :len(c)] = c; M[i, len(c):] = c[-1]
    t = np.arange(1, T + 1)
    a.plot(t, M.mean(0), color=COL[n], lw=2, label=f"{n}: final {M[:, -1].mean():.1f} ± {M[:, -1].std(ddof=1)/np.sqrt(len(NOISE)):.1f}")
    a.fill_between(t, M.min(0), M.max(0), color=COL[n], alpha=.12, lw=0)
a.set_xlabel("time [s]"); a.set_ylabel("cumulative reward per robot (higher = better)")
a.set_title("D · Training reward  r = −0.4·dt − tr(P)/630·dt − 0.2·[join/leave]", loc="left", fontsize=11)
a.legend(frameon=False, fontsize=9, loc="lower left"); a.grid(alpha=.25)
fig.suptitle("Default conic layout of the interactive sim (depot, 12 robots, map seed 43, fixed EKF): RL rrf_R3 vs heuristic",
             fontsize=13, x=0.01, ha="left")
fig.tight_layout(); fig.savefig("conic_compare/conic_2way_summary.png", dpi=150)

# ---------------- reward breakdown ----------------
fig, ax = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw=dict(width_ratios=[0.8, 2.2]))
a = ax[0]
for j, n in enumerate(NAMES):
    tc, cc, sc = [], [], []
    for ns in NOISE:
        tr, lv, sw = get(n, ns, "tr"), live_mask(get(n, ns, "arr")), get(n, ns, "sw")
        tc.append((C_TIME * lv).sum(0).mean()); cc.append((C_COV * tr * lv).sum(0).mean())
        ch = np.vstack([sw[:1] != False, sw[1:] != sw[:-1]]) & lv
        sc.append((C_SW * ch).sum(0).mean())
    parts = [np.mean(tc), np.mean(cc), np.mean(sc)]
    bottom = 0
    for p, lab, alpha in zip(parts, ["time cost", "covariance cost", "join/leave cost"], [1.0, 0.55, 0.25]):
        a.bar(j, p, bottom=bottom, color=COL[n], alpha=alpha, edgecolor="white",
              label=lab if j == 0 else None)
        if p >= 3:
            a.text(j, bottom + p / 2, f"{p:.0f}", ha="center", va="center", fontsize=9, color="#14213D")
        bottom += p
    a.text(j, bottom + 2, f"total {bottom:.0f}\n(join/leave {parts[2]:.1f})", ha="center", va="bottom", fontsize=9.5, weight="bold")
a.set_xticks(range(len(NAMES))); a.set_xticklabels([n.replace(" (", "\n(") for n in NAMES], fontsize=9)
a.set_ylabel("cost per robot per episode (= −reward)"); a.legend(frameon=False, fontsize=9, loc="lower left"); a.set_ylim(0, 245)
a.set_title("Where the reward goes (mean of 5 seeds)", loc="left", fontsize=11); a.grid(axis="y", alpha=.25)
a = ax[1]
for j, n in enumerate(NAMES):
    V = per_robot(n, lambda ns, n=n: get(n, ns, "rew").sum(0))
    x = np.arange(12) + (j - (len(NAMES) - 1) / 2) * 0.3; m = V.mean(0)
    a.errorbar(x, m, yerr=[m - V.min(0), V.max(0) - m], fmt="o", color=COL[n], ms=5, capsize=2, lw=1, label=n)
a.set_xticks(range(12)); a.set_xticklabels([f"R{i}" for i in range(12)])
a.set_ylabel("episode reward per robot (higher = better)")
a.set_title("Episode reward per robot (dot = mean of 5 seeds, bar = range)", loc="left", fontsize=11)
a.legend(frameon=False, fontsize=9); a.grid(axis="y", alpha=.25)
fig.tight_layout(); fig.savefig("conic_compare/conic_2way_reward_breakdown.png", dpi=150)

# ---------------- per-robot sigma traces, default noise seed 7 ----------------
fig, ax = plt.subplots(3, 4, figsize=(16, 9), sharex=True, sharey=True)
for i in range(12):
    a = ax.flat[i]
    for n in NAMES:
        tr, arr, sw = get(n, 7, "tr"), get(n, 7, "arr"), get(n, 7, "sw")
        s = np.sqrt(tr[:, i]); t = np.arange(1, len(s) + 1)
        k = int(get(n, 7, "arrival")[i])
        a.plot(t[:k], s[:k], color=COL[n], lw=1.4)
        a.plot(k, s[k - 1], "|", color=COL[n], ms=10, mew=2)
    a.set_title(f"R{i}", loc="left", fontsize=10); a.grid(alpha=.2)
for a in ax[-1]: a.set_xlabel("time [s]")
for a in ax[:, 0]: a.set_ylabel("σ [m]")
h = [plt.Line2D([], [], color=COL[n], lw=2) for n in NAMES]
fig.legend(h, NAMES, loc="upper right", ncol=2, frameon=False, fontsize=10)
fig.suptitle("Per-robot uncertainty, page default run (noise seed 7); tick = arrival", x=0.01, ha="left", fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig("conic_compare/conic_2way_sigma_per_robot_seed7.png", dpi=150)

# numbers
for n in NAMES:
    arr = per_robot(n, lambda ns, n=n: get(n, ns, "arrival")); sig = per_robot(n, lambda ns, n=n: sigma_pre(n, ns))
    err = per_robot(n, lambda ns, n=n: np.sqrt((get(n, ns, "err") ** 2 * live_mask(get(n, ns, "arr"))).sum(0) / live_mask(get(n, ns, "arr")).sum(0)))
    rw = per_robot(n, lambda ns, n=n: get(n, ns, "rew").sum(0))
    print(f"{n:36s} arrival {arr.mean():6.1f}  sigma {sig.mean():5.2f}  true RMS err {err.mean():5.2f}  reward/robot {rw.mean():7.1f} ± {rw.mean(1).std(ddof=1)/np.sqrt(len(NOISE)):.1f}")
