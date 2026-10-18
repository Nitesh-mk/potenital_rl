"""Heuristic vs centralized on the three hybrid curriculum layouts.

No RL. Writes cov-vs-progress plots into hybrid_baseline_eval/.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import eval_spread_pose as ev
from train_and_compare import _curriculum_physics
from train_mappo_hybrid import HYBRID_STAGES, _hybrid_stage_kw

OUT_DIR = "./hybrid_baseline_eval"
SEED = 43
N_STEPS = 8000


def stage_dyn_cfg(stage, seed):
    kw = _hybrid_stage_kw(stage, seed)
    return dict(
        N=stage["n_robots"],
        seed=seed,
        cluster_regions=kw["cluster_regions"],
        landmark_list=kw["landmark_list"],
        **_curriculum_physics(),
    )


def _summary(name, sim):
    cov = float(np.mean([np.trace(sim.get_cov(i)) for i in range(sim.N)]))
    err = np.asarray(sim.history["pos_err"])
    return dict(
        name=name,
        goals=int(sum(sim.goal_reached)),
        n=sim.N,
        joins=int(sim.join_events),
        leaves=int(sim.leave_events),
        cov=cov,
        err=float(np.mean(err)),
        n_lm=len(sim.landmarks),
    )


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    panel = []
    rows = []
    print("=" * 72)
    print("Heuristic vs Centralized on hybrid curriculum layouts  seed=%d" % SEED)
    print("=" * 72)

    for stage in HYBRID_STAGES:
        cfg = stage_dyn_cfg(stage, SEED)
        print("\n>>> %s  landmarks=%d  layout=%s" % (
            stage["name"], len(cfg["landmark_list"]), stage["layout_mode"]))
        print("[HEURISTIC]")
        sim_h = ev.run_dyn("heur", cfg, N_STEPS)
        print("[CENTRALIZED]")
        sim_c = ev.run_dyn("cent", cfg, N_STEPS)
        entries = [
            ("Centralized (share, no replan)", sim_c, "gray", ":"),
            ("Heuristic swarm", sim_h, "C2", "-"),
        ]
        out = os.path.join(OUT_DIR, "fig_cov_vs_progress_%s.png" % stage["name"])
        ev.save_vs_progress(
            entries, out, ev._cov_series,
            "Mean covariance trace (smoothed)",
            "Covariance vs. progress — %s" % stage["name"],
        )
        layout = os.path.join(OUT_DIR, "fig_layout_%s.png" % stage["name"])
        fig, ax = plt.subplots(figsize=(9, 6.5))
        ax.scatter([lm[0] for lm in sim_h.landmarks], [lm[1] for lm in sim_h.landmarks],
                   c="0.65", s=18, zorder=1, label="Landmarks (%d)" % len(sim_h.landmarks))
        for i in range(sim_h.N):
            ax.plot(sim_h.starts[i][0], sim_h.starts[i][1], "o", color="green", ms=6, zorder=3)
            ax.plot(sim_h.final_goals[i][0], sim_h.final_goals[i][1], "*", color="red", ms=10, zorder=3)
        ax.set_aspect("equal")
        ax.set_title("%s layout" % stage["name"])
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left")
        fig.tight_layout()
        fig.savefig(layout, dpi=160, bbox_inches="tight")
        plt.close(fig)
        print("[OK] Saved", layout)
        panel.append((stage["name"], entries))
        sh = _summary("heur", sim_h)
        sc = _summary("cent", sim_c)
        rows.append((stage["name"], sh, sc))
        print("  heur  goals=%d/%d  cov=%.1f  joins=%d  leaves=%d" % (
            sh["goals"], sh["n"], sh["cov"], sh["joins"], sh["leaves"]))
        print("  cent  goals=%d/%d  cov=%.1f  joins=%d  leaves=%d" % (
            sc["goals"], sc["n"], sc["cov"], sc["joins"], sc["leaves"]))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), sharey=True)
    xbins = np.linspace(-560, 1120, 46)
    for ax, (name, entries) in zip(axes, panel):
        for lab, sims, col, ls in entries:
            xc, mean = ev._bin_vs_x(sims, ev._cov_series, xbins)
            ax.plot(xc, ev._smooth(mean), ls=ls, lw=2.2, color=col, label=lab)
        ax.set_title(name)
        ax.set_xlabel("Progress x [m]")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Mean covariance trace")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Heuristic vs centralized  — covariance vs progress", y=1.03)
    fig.tight_layout()
    grid = os.path.join(OUT_DIR, "fig_cov_vs_progress_all_stages.png")
    fig.savefig(grid, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("\n[OK]", os.path.abspath(grid))
    print("\n%-10s  %-22s  goals   cov    joins  leaves" % ("stage", "policy"))
    for name, sh, sc in rows:
        print("%-10s  %-22s  %2d/%d  %6.1f  %5d  %6d" % (
            name, "heuristic", sh["goals"], sh["n"], sh["cov"], sh["joins"], sh["leaves"]))
        print("%-10s  %-22s  %2d/%d  %6.1f  %5d  %6d" % (
            name, "centralized", sc["goals"], sc["n"], sc["cov"], sc["joins"], sc["leaves"]))


if __name__ == "__main__":
    main()
