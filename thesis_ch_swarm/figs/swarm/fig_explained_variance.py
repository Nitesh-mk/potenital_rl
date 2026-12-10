"""Explained variance of the critic during training, 16-input and 9-input runs (two seeds each), read from the PC training logs.
python fig_explained_variance.py LOGDIR"""
import re, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = sys.argv[1] if len(sys.argv) > 1 else "/mnt/user-data/uploads/potential_game_RL"
RUNS = [("train_mix_v3_A.log", "16 inputs, seed 71", "#2a78d6", "-"), ("train_mix_v3_B.log", "16 inputs, seed 72", "#2a78d6", "--"),
        ("train_mix_v3_k9_A.log", "9 inputs, seed 81", "#eb6834", "-"), ("train_mix_v3_k9_B.log", "9 inputs, seed 82", "#eb6834", "--")]
pat = re.compile(r"steps=\s*([\d,]+)/[\d,]+\s+upd=\s*(\d+)\s+ev=([+-]?[\d.]+)")
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "xtick.color": INK2, "ytick.color": INK2})
fig, ax = plt.subplots(figsize=(12.4, 6.2)); fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.11)
K = 15
for f, lab, col, ls in RUNS:
    rows = [(int(m.group(1).replace(",", "")), float(m.group(3))) for m in pat.finditer(open(f"{D}/{f}").read())]
    s = np.array([r[0] for r in rows]) / 1e6; ev = np.array([r[1] for r in rows])
    late_mean = ev[s >= 4.0].mean()
    sm = np.convolve(ev, np.ones(K) / K, mode="valid"); xs = s[K - 1:]
    ax.plot(s, ev, color=col, lw=0.6, alpha=0.18, zorder=1)
    ax.plot(xs, sm, color=col, lw=2.2, ls=ls, zorder=3, label=f"{lab}   last million steps: {late_mean:.2f}")
    late = ev[s >= 4.0]
    print(f"{lab:20s} updates {len(ev)}  last step {s[-1]:.2f}M  EV>0.8 first at {s[np.argmax(sm > 0.8) + K - 1]:.2f}M  mean EV 4-5M {late.mean():.3f}  min 4-5M {late.min():.3f}")
ax.set_xlim(0, 5); ax.set_ylim(-0.05, 1.02); ax.axhline(1.0, color=GRID, lw=1)
ax.grid(color=GRID, lw=0.8); ax.set_xlabel("training steps (millions)", color=INK2); ax.set_ylabel("explained variance of the critic", color=INK2)
fig.text(0.07, 0.965, "The critic explains the returns equally well with 9 and 16 actor inputs", fontsize=15, fontweight="bold", color=INK, va="top")
fig.text(0.07, 0.905, f"Explained variance at each PPO update (faint) and its mean over {K} updates (bold); the legend gives the mean over the last million steps.\n"
         "1 = the critic predicts the returns perfectly, 0 = no better than their average. The critic gets the same 16 inputs in both cases; only the actor differs.",
         fontsize=9.8, color=INK2, va="top", linespacing=1.4)
ax.legend(loc="lower right", frameon=False, fontsize=10.8, handlelength=2.6, labelcolor=INK2)
fig.savefig("/root/impl/slides/ev/explained_variance_9_vs_16.png", dpi=150); print("saved")
