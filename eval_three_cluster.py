"""Three-cluster sparse eval: Solo / Centralized / Heuristic / RL.

Writes every figure into three_cluster_eval_mix/.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import train_and_compare as tc
import eval_spread_pose as ev

OUT_DIR = "./three_cluster_eval_mix"
MODEL = "./models_curriculum_mix/best_actor.pt"
SEED = 43
N_STEPS = 8000
DEVICE = "cpu"
N_ROBOTS = 12
Y_CENTERS = (340.0, 0.0, -340.0)
START_H = 45.0
GOAL_H = 160.0


def make_three_cluster_sparse():
    regions = []
    for y in Y_CENTERS:
        regions.append((
            ((-540.0, -490.0), (y - START_H, y + START_H)),
            ((950.0, 1050.0), (y - GOAL_H, y + GOAL_H)),
        ))
    rng = tc.np.random.default_rng(107)
    lms = []
    for y in Y_CENTERS:
        lms.extend(tc._sparse_cluster_landmarks(y, rng))
    return regions, lms


def save_layout(sim, path):
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.scatter([lm[0] for lm in sim.landmarks], [lm[1] for lm in sim.landmarks],
               c="lightgray", s=22, label="Landmarks (%d)" % len(sim.landmarks), zorder=1)
    for i in range(sim.N):
        ax.plot(sim.starts[i][0], sim.starts[i][1], "o", color="green", ms=7, zorder=3)
        ax.plot(sim.final_goals[i][0], sim.final_goals[i][1], "*", color="red", ms=11, zorder=3)
        ax.plot([sim.starts[i][0], sim.final_goals[i][0]],
                [sim.starts[i][1], sim.final_goals[i][1]],
                color="0.75", lw=0.6, zorder=0)
    ax.plot([], [], "o", color="green", label="Starts")
    ax.plot([], [], "*", color="red", label="Goals")
    ax.set_aspect("equal")
    ax.set_title("Three-cluster sparse layout  (seed=%d, %d landmarks)" % (
        SEED, len(sim.landmarks)))
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("[OK] Saved %s" % path)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    regions, lms = make_three_cluster_sparse()
    skip = {"start_region", "goal_region", "cluster_regions", "landmark_list", "N", "seed"}
    phys = {k: tc.CONIC_ARENA_CONFIG[k] for k in tc._PHYSICS_KEYS
            if k in tc.CONIC_ARENA_CONFIG and k not in skip}
    phys["max_hop"] = 950.0
    cfg = dict(
        N=N_ROBOTS,
        seed=SEED,
        cluster_regions=regions,
        landmark_list=lms,
        start_region=((-540.0, -490.0), (-420.0, 420.0)),
        goal_region=((950.0, 1050.0), (-540.0, 540.0)),
        **phys,
    )
    print("=" * 70)
    print("Three-cluster sparse eval  seed=%d  clusters=3  robots=%d  landmarks=%d" % (
        SEED, N_ROBOTS, len(lms)))
    print("  model: %s" % MODEL)
    print("  Output dir: %s" % os.path.abspath(OUT_DIR))
    print("=" * 70)

    print("\n[RL]")
    sim_rl = ev.run_rl(MODEL, cfg, N_STEPS, DEVICE)
    print("\n[HEURISTIC]")
    sim_h = ev.run_dyn("heur", cfg, N_STEPS)
    print("\n[CENTRALIZED]")
    sim_c = ev.run_dyn("cent", cfg, N_STEPS)
    print("\n[SOLO]")
    sim_s = ev.run_dyn("solo", cfg, N_STEPS)

    entries = [
        ("Solo (no swarm)", sim_s, "C3", "--"),
        ("Centralized (share, no replan)", sim_c, "gray", ":"),
        ("Heuristic swarm", sim_h, "C2", "-."),
        ("RL (curriculum)", sim_rl, "C0", "-"),
    ]

    save_layout(sim_rl, os.path.join(OUT_DIR, "fig_layout.png"))
    ev.save_vs_progress(
        entries, os.path.join(OUT_DIR, "fig_cov_vs_progress_4way.png"),
        ev._cov_series, "Mean covariance trace (smoothed)",
        "Covariance vs. progress — three-cluster sparse",
    )
    ev.save_vs_progress(
        entries, os.path.join(OUT_DIR, "fig_error_vs_progress_4way.png"),
        ev._err_series, "Mean localization error [m] (smoothed)",
        "Localization error vs. progress — three-cluster sparse",
    )
    ev.save_vs_time(
        entries, os.path.join(OUT_DIR, "fig_cov_vs_time_4way.png"),
        ev._cov_series, "Mean covariance trace (smoothed)",
        "Covariance vs. time — three-cluster sparse",
    )
    ev.save_vs_time(
        entries, os.path.join(OUT_DIR, "fig_error_vs_time_4way.png"),
        ev._err_series, "Mean localization error [m] (smoothed)",
        "Localization error vs. time — three-cluster sparse",
    )

    for sim, name, fname in (
        (sim_rl, "RL curriculum", "fig_trajectories_rl.png"),
        (sim_h, "Heuristic", "fig_trajectories_heuristic.png"),
        (sim_c, "Centralized / no replan", "fig_trajectories_centralized.png"),
        (sim_s, "Solo / no swarm", "fig_trajectories_solo.png"),
    ):
        m = ev._metrics(sim)
        tc.save_trajectory_plot(
            sim,
            "%s  (three-cluster sparse, seed=%d)\nGoals %d/%d  joins=%d  leaves=%d  cov=%.1f  err=%.1fm" % (
                name, SEED, m["goals"], m["n"], m["joins"], m["leaves"], m["cov"], m["err_mean"]),
            os.path.join(OUT_DIR, fname),
        )
    tc.save_covariance_comparison_plot(
        sim_h, sim_rl, sim_s, sim_c,
        output_path=os.path.join(OUT_DIR, "fig_covariance_per_robot.png"),
    )

    print("\n" + "=" * 88)
    print("%-28s%7s%8s%8s%10s%10s%10s" % ("Policy", "goals", "joins", "leaves", "cov", "err", "p95"))
    print("-" * 88)
    for lab, sim, _, _ in entries:
        m = ev._metrics(sim)
        print("%-28s%7d%8d%8d%10.1f%10.2f%10.2f" % (
            lab, m["goals"], m["joins"], m["leaves"], m["cov"], m["err_mean"], m["err_p95"]))
    print("=" * 88)
    print("All figures -> %s" % os.path.abspath(OUT_DIR))


if __name__ == "__main__":
    main()
