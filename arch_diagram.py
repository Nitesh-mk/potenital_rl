"""Draws the MAPPO architecture actually implemented in train_hybrid_v2.py."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BLUE, GREY, RED, GREEN = "#1b5e7e", "#8d99a6", "#b3412c", "#2e7d4f"
fig, ax = plt.subplots(figsize=(14.5, 8.2))
ax.set_xlim(0, 14.5); ax.set_ylim(0, 8.2); ax.axis("off")


def box(x, y, w, h, label, sub="", fc=BLUE, tc="white", fs=12):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06",
                                fc=fc, ec="none"))
    ax.text(x + w / 2, y + h / 2 + (0.16 if sub else 0), label, ha="center",
            va="center", color=tc, fontsize=fs, fontweight="bold")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.22, sub, ha="center", va="center",
                color=tc, fontsize=8.5)


def arrow(p, q, label="", c=BLUE, style="-", off=0.18, fs=9.5, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=15,
                                 lw=1.6, color=c, linestyle=style,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + off, label,
                ha="center", va="bottom", fontsize=fs, color="#222")


# --- execution path (always on) ------------------------------------------
box(0.3, 4.9, 2.5, 1.5, "Env", "12 robots, PG controller\n+ swarm manager")
box(4.0, 6.3, 3.0, 1.2, "Actor  pi(a|o_i)", "(4,64,64) img + 5-D\nLOCAL, per agent")
box(9.0, 6.4, 2.3, 1.0, "Action a_i", "join / stay solo", fc=GREEN)

arrow((2.8, 6.1), (4.0, 6.9), "local obs  o_i")
arrow((7.0, 6.9), (9.0, 6.9))
arrow((10.1, 6.4), (10.1, 5.6), "", GREEN)
ax.add_patch(FancyArrowPatch((10.1, 5.6), (1.55, 4.9), arrowstyle="-|>",
                             mutation_scale=15, lw=1.6, color=GREEN,
                             connectionstyle="angle,angleA=0,angleB=90,rad=8"))
ax.text(5.8, 5.35, "force_solo bit -> swarm manager", fontsize=9.5,
        color=GREEN)

# --- training-only path ---------------------------------------------------
box(4.0, 2.6, 3.0, 1.2, "Critic  V(s_i)", "(3,96,96) img + 120-D\nGLOBAL, agent-rolled",
    fc=GREY)
arrow((2.8, 5.2), (4.0, 3.4), "", GREY)
ax.text(2.62, 4.16, "global state  s_i", fontsize=9.5, color="#222",
        ha="right", va="center")

box(8.6, 2.6, 3.1, 1.2, "Rollout buffer", "160 steps x 6 envs\n(o, a, logp, r, V)",
    fc="#4a6b7c")
arrow((7.0, 3.2), (8.6, 3.2), "V(s_i)", GREY)

box(8.6, 0.6, 3.1, 1.1, "GAE", "gamma=0.999  lambda=0.995\nhorizon ~167 steps", fc=RED)
arrow((10.15, 2.6), (10.15, 1.7), "", RED)

arrow((8.6, 1.15), (5.5, 1.15), "advantage A_i", RED, rad=0.0)
arrow((5.5, 1.15), (5.5, 2.6), "", RED)
ax.text(5.65, 1.9, "critic loss\n(returns)", fontsize=9, color=RED, va="center")

ax.add_patch(FancyArrowPatch((7.6, 1.15), (7.6, 6.3), arrowstyle="-|>",
                             mutation_scale=15, lw=1.8, color=RED,
                             linestyle="--"))
ax.text(7.75, 4.9, "PPO clipped loss\n(gradient only, computed\noffline over the buffer)",
        fontsize=9.5, color=RED, ha="left", va="center")

ax.plot([3.55, 3.55], [0.35, 4.45], color="#aaa", lw=1.2, ls=":")
ax.text(3.65, 0.42, "training only - critic is discarded at deploy",
        fontsize=9, color="#666", va="bottom")
ax.text(0.3, 7.95, "MAPPO (CTDE) as implemented", fontsize=14,
        fontweight="bold", color="#111")
ax.text(0.3, 7.62, "Critic takes NO action.  Actor and critic see DIFFERENT "
        "observations.  Feedback is a loss term, not a live signal.",
        fontsize=10, color="#555")

fig.tight_layout()
fig.savefig("arch_actual.png", dpi=130, bbox_inches="tight",
            facecolor="white")
print("wrote arch_actual.png")
