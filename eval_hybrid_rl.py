"""Evaluate hybrid MAPPO on the three curriculum layouts.

Compares Solo / Centralized / Heuristic / RL (hybrid). Writes figures into
hybrid_rl_eval/ and does not overwrite mix or baseline eval folders.

    python eval_hybrid_rl.py --device cuda
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import eval_spread_pose as ev
import train_and_compare as tc
from swarm_pettingzoo_env import SwarmParallelEnv
from train_mappo_hybrid import (
    HYBRID_STAGES,
    HybridActor,
    _hybrid_stage_kw,
    _img_t,
    _vec_t,
)

OUT_DIR = "./hybrid_rl_eval"
MODEL = "./models_curriculum_hybrid/best_actor.pt"
SEED = 43
N_STEPS = 8000


def stage_dyn_cfg(stage, seed):
    kw = _hybrid_stage_kw(stage, seed)
    return dict(
        N=stage["n_robots"],
        seed=seed,
        cluster_regions=kw["cluster_regions"],
        landmark_list=kw["landmark_list"],
        **tc._curriculum_physics(),
    )


def run_hybrid_rl(actor, stage, seed, n_steps, device):
    kw = _hybrid_stage_kw(stage, seed)
    kw["resample_seed"] = False
    kw["layout_mode"] = "fixed"
    kw["max_steps"] = n_steps
    env = SwarmParallelEnv(seed=seed, **kw)
    obs, _ = env.reset(seed=seed)
    for step in range(n_steps):
        if not env.agents:
            break
        agents = list(env.agents)
        imgs = np.stack([obs[ag]["image"] for ag in agents], axis=0)
        vecs = np.stack([obs[ag]["vec"] for ag in agents], axis=0)
        with torch.no_grad():
            dist = actor(_img_t(imgs, device), _vec_t(vecs, device))
            acts = dist.probs.argmax(-1).cpu().numpy()
        actions = {ag: int(a) for ag, a in zip(agents, acts)}
        obs, _, _, _, _ = env.step(actions)
        if all(env.sim.goal_reached):
            print("  RL all goals at step %d" % step, flush=True)
            break
        if step % 1000 == 0:
            print("  RL step %d: %d/%d goals, %d swarms" % (
                step, sum(env.sim.goal_reached), env.sim.N, len(env.sim.swarms)),
                flush=True)
    sim = env.sim
    env.close()
    return sim


def save_layout(sim, path, stage_name, seed):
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
    ax.set_title("Hybrid eval — %s  (seed=%d, %d landmarks)" % (
        stage_name, seed, len(sim.landmarks)))
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("[OK] Saved %s" % path, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Hybrid RL eval on curriculum layouts")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--model", type=str, default=MODEL)
    parser.add_argument("--out-dir", type=str, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--steps", type=int, default=N_STEPS)
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    os.makedirs(args.out_dir, exist_ok=True)
    actor = HybridActor().to(device)
    actor.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))
    actor.eval()

    print("=" * 72, flush=True)
    print("Hybrid RL eval  seed=%d  steps=%d  device=%s" % (args.seed, args.steps, device))
    print("  model : %s" % args.model)
    print("  out   : %s" % os.path.abspath(args.out_dir))
    print("=" * 72, flush=True)

    panel = []
    rows = []
    for stage in HYBRID_STAGES:
        name = stage["name"]
        cfg = stage_dyn_cfg(stage, args.seed)
        print("\n>>> %s  landmarks=%d  layout=%s" % (
            name, len(cfg["landmark_list"]), stage["layout_mode"]), flush=True)

        print("[RL]", flush=True)
        sim_rl = run_hybrid_rl(actor, stage, args.seed, args.steps, device)
        print("[HEURISTIC]", flush=True)
        sim_h = ev.run_dyn("heur", cfg, args.steps)
        print("[CENTRALIZED]", flush=True)
        sim_c = ev.run_dyn("cent", cfg, args.steps)
        print("[SOLO]", flush=True)
        sim_s = ev.run_dyn("solo", cfg, args.steps)

        entries = [
            ("Solo (no swarm)", sim_s, "C3", "--"),
            ("Centralized (share, no replan)", sim_c, "gray", ":"),
            ("Heuristic swarm", sim_h, "C2", "-."),
            ("RL (hybrid)", sim_rl, "C0", "-"),
        ]
        panel.append((name, entries))

        save_layout(sim_rl, os.path.join(args.out_dir, "fig_layout_%s.png" % name),
                    name, args.seed)
        ev.save_vs_progress(
            entries, os.path.join(args.out_dir, "fig_cov_vs_progress_%s.png" % name),
            ev._cov_series, "Mean covariance trace (smoothed)",
            "Covariance vs. progress — %s" % name,
        )
        ev.save_vs_progress(
            entries, os.path.join(args.out_dir, "fig_error_vs_progress_%s.png" % name),
            ev._err_series, "Mean localization error [m] (smoothed)",
            "Localization error vs. progress — %s" % name,
        )
        ev.save_vs_time(
            entries, os.path.join(args.out_dir, "fig_cov_vs_time_%s.png" % name),
            ev._cov_series, "Mean covariance trace (smoothed)",
            "Covariance vs. time — %s" % name,
        )
        ev.save_vs_time(
            entries, os.path.join(args.out_dir, "fig_error_vs_time_%s.png" % name),
            ev._err_series, "Mean localization error [m] (smoothed)",
            "Localization error vs. time — %s" % name,
        )
        for sim, lab, fname in (
            (sim_rl, "RL hybrid", "fig_trajectories_rl_%s.png" % name),
            (sim_h, "Heuristic", "fig_trajectories_heuristic_%s.png" % name),
            (sim_c, "Centralized / no replan", "fig_trajectories_centralized_%s.png" % name),
            (sim_s, "Solo / no swarm", "fig_trajectories_solo_%s.png" % name),
        ):
            m = ev._metrics(sim)
            tc.save_trajectory_plot(
                sim,
                "%s  (%s, seed=%d)\nGoals %d/%d  joins=%d  leaves=%d  cov=%.1f  err=%.1fm" % (
                    lab, name, args.seed, m["goals"], m["n"], m["joins"], m["leaves"],
                    m["cov"], m["err_mean"]),
                os.path.join(args.out_dir, fname),
            )
        tc.save_covariance_comparison_plot(
            sim_h, sim_rl, sim_s, sim_c,
            output_path=os.path.join(args.out_dir, "fig_covariance_per_robot_%s.png" % name),
        )

        mets = [(lab, ev._metrics(sim)) for lab, sim, _, _ in entries]
        rows.append((name, mets))
        print("\n%-28s%7s%8s%8s%10s%10s%10s" % (
            name, "goals", "joins", "leaves", "cov", "err", "p95"), flush=True)
        for lab, m in mets:
            print("%-28s%7d%8d%8d%10.1f%10.2f%10.2f" % (
                lab, m["goals"], m["joins"], m["leaves"], m["cov"], m["err_mean"], m["err_p95"]),
                flush=True)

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
    fig.suptitle("Hybrid RL vs baselines — covariance vs progress", y=1.03)
    fig.tight_layout()
    grid = os.path.join(args.out_dir, "fig_cov_vs_progress_all_stages.png")
    fig.savefig(grid, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("\n[OK]", os.path.abspath(grid), flush=True)

    lines = []
    lines.append("Hybrid RL eval  seed=%d  model=%s" % (args.seed, args.model))
    lines.append("%-10s  %-28s  goals   cov     err   joins  leaves" % ("stage", "policy"))
    for name, mets in rows:
        for lab, m in mets:
            lines.append("%-10s  %-28s  %2d/%d  %6.1f  %6.2f  %5d  %6d" % (
                name, lab, m["goals"], m["n"], m["cov"], m["err_mean"],
                m["joins"], m["leaves"]))
    summary = "\n".join(lines) + "\n"
    summary_path = os.path.join(args.out_dir, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary)
    print("\n" + summary, flush=True)
    print("[OK] All figures -> %s" % os.path.abspath(args.out_dir), flush=True)


if __name__ == "__main__":
    main()
