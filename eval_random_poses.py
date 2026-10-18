"""Evaluate the curriculum actor on 5 held-out random start/goal layouts."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import train_and_compare as tc
from swarm_pettingzoo_env import SwarmParallelEnv
from train_mappo import Actor
from dynamic_swarm_rl import DynamicSwarmRL

MODEL = "./models_curriculum/best_actor.pt"
SEEDS = [201, 317, 421, 533, 647]
N_STEPS = 5500
DEVICE = "cpu"
OUT_DIR = "./random_pose_eval"


def _metrics(sim):
    err = np.asarray(sim.history["pos_err"])
    cov = float(np.mean([np.trace(sim.get_cov(i)) for i in range(sim.N)]))
    T = err.shape[1] if err.ndim == 2 else len(err)
    return dict(
        goals=int(sum(sim.goal_reached)),
        n=sim.N,
        joins=int(sim.join_events),
        leaves=int(sim.leave_events),
        cov=cov,
        err_mean=float(np.mean(err)),
        err_p95=float(np.percentile(err, 95)),
        steps=T,
        n_clusters=len(set(getattr(sim, "cluster_ids", [0] * sim.N))),
    )


def run_rl(model_path, env_kw, seed, n_steps, device):
    np.random.seed(seed)
    env = SwarmParallelEnv(seed=seed, **{**env_kw, "max_steps": n_steps, "resample_seed": False})
    actor = Actor(env.observation_space("robot_0").shape[0],
                  env.action_space("robot_0").n, hidden=128).to(device)
    actor.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    actor.eval()
    obs, _ = env.reset(seed=seed)
    layout = dict(
        cluster_regions=env._sim_kwargs["cluster_regions"],
        landmark_list=[np.asarray(p) for p in env._sim_kwargs["landmark_list"]],
    )
    for step in range(n_steps):
        if not env.agents:
            break
        with torch.no_grad():
            actions = {
                ag: int(actor(torch.tensor(o, dtype=torch.float32, device=device).unsqueeze(0)
                              ).probs.argmax(-1).item())
                for ag, o in obs.items()
            }
        obs, _, _, _, _ = env.step(actions)
        if all(env.sim.goal_reached):
            print(f"    RL all goals at step {step}")
            break
        if step % 1000 == 0:
            print(f"    RL step {step}: {sum(env.sim.goal_reached)}/{env.sim.N} goals")
    sim = env.sim
    env.close()
    return sim, layout


def run_baseline(kind, layout, seed, n_steps, n_robots=12):
    np.random.seed(seed)
    cfg = dict(N=n_robots, seed=seed, **tc._curriculum_physics(), **layout)
    sim = DynamicSwarmRL(**cfg)
    force_solo = [True] * sim.N if kind == "solo" else None
    for step in range(n_steps):
        if kind == "solo":
            sim.step_physics(force_solo_flags=force_solo)
        else:
            sim.step()
        if all(sim.goal_reached):
            print(f"    {kind} all goals at step {step}")
            break
    return sim


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    stage = tc.CURRICULUM_STAGES[-1]
    rows = []
    rl_sims = []

    print("=" * 70)
    print(f"Random-pose eval  model={MODEL}  seeds={SEEDS}")
    print("=" * 70)

    for k, seed in enumerate(SEEDS, 1):
        print(f"\n--- Pose {k}/5  seed={seed} ---")
        kw = tc._stage_env_kwargs(stage, seed)
        sim_rl, layout = run_rl(MODEL, kw, seed, N_STEPS, DEVICE)
        sim_h = run_baseline("heur", layout, seed, N_STEPS)
        sim_s = run_baseline("solo", layout, seed, N_STEPS)
        m_rl, m_h, m_s = _metrics(sim_rl), _metrics(sim_h), _metrics(sim_s)
        rows.append((k, seed, m_rl, m_h, m_s))
        rl_sims.append(sim_rl)
        tc.save_trajectory_plot(
            sim_rl,
            f"RL curriculum  pose {k} (seed={seed}, {m_rl['n_clusters']} clusters)\n"
            f"Goals {m_rl['goals']}/{m_rl['n']}  cov={m_rl['cov']:.1f}  err={m_rl['err_mean']:.1f}m",
            os.path.join(OUT_DIR, f"fig_random_pose{k}_rl.png"),
        )
        tc.save_trajectory_plot(
            sim_h,
            f"Heuristic  pose {k} (seed={seed})\n"
            f"Goals {m_h['goals']}/{m_h['n']}  cov={m_h['cov']:.1f}  err={m_h['err_mean']:.1f}m",
            os.path.join(OUT_DIR, f"fig_random_pose{k}_heur.png"),
        )

    # Summary grid of RL trajectories
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.6))
    for ax, sim, (k, seed, m_rl, _, _) in zip(axes, rl_sims, rows):
        ax.scatter([lm[0] for lm in sim.landmarks], [lm[1] for lm in sim.landmarks],
                   c="lightgray", s=8, zorder=1)
        for i in range(sim.N):
            ax.plot(sim.history["x"][i], sim.history["y"][i], lw=0.8, alpha=0.85)
            ax.plot(*sim.starts[i], "o", color="green", ms=3)
            ax.plot(*sim.final_goals[i], "*", color="red", ms=6)
        ax.set_aspect("equal")
        ax.set_title(f"#{k}  {m_rl['n_clusters']}cl  "
                     f"g={m_rl['goals']}/{m_rl['n']}\ncov={m_rl['cov']:.0f}  "
                     f"err={m_rl['err_mean']:.0f}m", fontsize=9)
        ax.grid(True, alpha=0.25)
        ax.tick_params(labelsize=7)
    fig.suptitle("Curriculum RL on 5 held-out random start/goal layouts", fontsize=12)
    fig.tight_layout()
    grid_path = os.path.join(OUT_DIR, "fig_random_pose_5grid.png")
    fig.savefig(grid_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {grid_path}")

    print("\n" + "=" * 98)
    print(f"{'pose':<6}{'seed':<8}{'cl':<4}{'policy':<12}{'goals':>7}{'joins':>7}{'leaves':>8}"
          f"{'cov':>8}{'err':>8}{'p95':>8}")
    print("-" * 98)
    acc = {"rl": [], "heur": [], "solo": []}
    for k, seed, m_rl, m_h, m_s in rows:
        for name, m in (("RL", m_rl), ("Heuristic", m_h), ("Solo", m_s)):
            print(f"{k:<6}{seed:<8}{m_rl['n_clusters']:<4}{name:<12}"
                  f"{m['goals']:>7}{m['joins']:>7}{m['leaves']:>8}"
                  f"{m['cov']:>8.1f}{m['err_mean']:>8.2f}{m['err_p95']:>8.2f}")
            acc[{"RL": "rl", "Heuristic": "heur", "Solo": "solo"}[name]].append(m)
        print("-" * 98)
    print("MEAN")
    for name, key in (("RL", "rl"), ("Heuristic", "heur"), ("Solo", "solo")):
        ms = acc[key]
        print(f"{'':6}{'':8}{'':4}{name:<12}"
              f"{np.mean([m['goals'] for m in ms]):>7.1f}"
              f"{np.mean([m['joins'] for m in ms]):>7.1f}"
              f"{np.mean([m['leaves'] for m in ms]):>8.1f}"
              f"{np.mean([m['cov'] for m in ms]):>8.1f}"
              f"{np.mean([m['err_mean'] for m in ms]):>8.2f}"
              f"{np.mean([m['err_p95'] for m in ms]):>8.2f}")
    print("=" * 98)

    try:
        import wandb
        run = wandb.init(project="swarm-mappo", name="eval_5_random_poses", job_type="eval",
                         config=dict(model=MODEL, seeds=SEEDS, n_steps=N_STEPS))
        table = wandb.Table(columns=["pose", "seed", "n_clusters", "policy",
                                     "goals", "joins", "leaves", "cov", "err_mean", "err_p95"])
        for k, seed, m_rl, m_h, m_s in rows:
            for name, m in (("RL", m_rl), ("Heuristic", m_h), ("Solo", m_s)):
                table.add_data(k, seed, m_rl["n_clusters"], name,
                               m["goals"], m["joins"], m["leaves"],
                               m["cov"], m["err_mean"], m["err_p95"])
        log = {"random_pose/table": table, "random_pose/grid": wandb.Image(grid_path)}
        for name, key in (("rl", "rl"), ("heur", "heur"), ("solo", "solo")):
            ms = acc[key]
            log[f"random_pose/{name}/goals"] = float(np.mean([m["goals"] for m in ms]))
            log[f"random_pose/{name}/cov"] = float(np.mean([m["cov"] for m in ms]))
            log[f"random_pose/{name}/err"] = float(np.mean([m["err_mean"] for m in ms]))
        for k in range(1, 6):
            p = os.path.join(OUT_DIR, f"fig_random_pose{k}_rl.png")
            if os.path.exists(p):
                log[f"random_pose/traj_{k}"] = wandb.Image(p)
        run.log(log)
        run.finish()
        print("[OK] Logged to W&B eval_5_random_poses")
    except Exception as e:
        print(f"[WARN] W&B skip: {e}")


if __name__ == "__main__":
    main()
