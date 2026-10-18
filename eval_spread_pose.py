"""One spread-out random pose: unclustered starts/goals, moderate landmarks.

Compares Solo / Centralized / Heuristic / RL (curriculum) and writes every
figure into spread_pose_eval_mix/.
"""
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
from dynamic_swarm_rl import DynamicSwarmRL, generate_conic_landmarks

OUT_DIR = "./spread_pose_eval_mix"
MODEL = "./models_curriculum_mix/best_actor.pt"
SEED = 701
N_ROBOTS = 12
N_STEPS = 6000
DEVICE = "cpu"


def make_spread_layout(seed, n=12):
    rng = np.random.default_rng(seed)
    ys_s = np.linspace(-420.0, 420.0, n) + rng.uniform(-28.0, 28.0, n)
    ys_g = np.linspace(-520.0, 520.0, n) + rng.uniform(-45.0, 45.0, n)
    rng.shuffle(ys_g)
    xs_s = rng.uniform(-555.0, -475.0, n)
    xs_g = rng.uniform(940.0, 1080.0, n)
    cluster_regions = []
    for i in range(n):
        cluster_regions.append((
            ((float(xs_s[i] - 12), float(xs_s[i] + 12)),
             (float(ys_s[i] - 18), float(ys_s[i] + 18))),
            ((float(xs_g[i] - 25), float(xs_g[i] + 25)),
             (float(ys_g[i] - 40), float(ys_g[i] + 40))),
        ))
    lms = generate_conic_landmarks(
        x_start=-540, x_end=1120,
        yhalf_start=430, yhalf_end=600,
        spacing=340.0, rng=rng, jitter_ratio=0.28,
    )
    return cluster_regions, lms


def _metrics(sim):
    err = np.asarray(sim.history["pos_err"])
    cov = float(np.mean([np.trace(sim.get_cov(i)) for i in range(sim.N)]))
    return dict(
        goals=int(sum(sim.goal_reached)),
        n=sim.N,
        joins=int(sim.join_events),
        leaves=int(sim.leave_events),
        cov=cov,
        err_mean=float(np.mean(err)),
        err_p95=float(np.percentile(err, 95)),
        steps=int(err.shape[1]) if err.ndim == 2 else int(len(err)),
    )


def run_rl(model_path, cfg, n_steps, device):
    np.random.seed(cfg["seed"])
    env_kw = dict(
        n_robots=cfg["N"],
        max_steps=n_steps,
        w_cov=0.8, w_goal=12.0, w_time=0.2,
        max_uncertainty=100.0, max_distance=2000.0,
        layout_mode="fixed",
        resample_seed=False,
        cluster_regions=cfg["cluster_regions"],
        landmark_list=cfg["landmark_list"],
        **tc._curriculum_physics(),
    )
    env = SwarmParallelEnv(seed=cfg["seed"], **env_kw)
    actor = Actor(env.observation_space("robot_0").shape[0],
                  env.action_space("robot_0").n, hidden=128).to(device)
    actor.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    actor.eval()
    obs, _ = env.reset(seed=cfg["seed"])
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
            print(f"  RL all goals at step {step}")
            break
        if step % 1000 == 0:
            print(f"  RL step {step}: {sum(env.sim.goal_reached)}/{env.sim.N} goals, "
                  f"{len(env.sim.swarms)} swarms")
    sim = env.sim
    env.close()
    return sim


def run_dyn(kind, cfg, n_steps):
    np.random.seed(cfg["seed"])
    kw = {k: v for k, v in cfg.items()}
    if kind == "cent":
        kw["disable_replan"] = True
    sim = DynamicSwarmRL(**kw)
    force_solo = [True] * sim.N if kind == "solo" else None
    for step in range(n_steps):
        if kind == "solo":
            sim.step_physics(force_solo_flags=force_solo)
        else:
            sim.step()
        if step % 1000 == 0:
            print(f"  {kind} step {step}: {sum(sim.goal_reached)}/{sim.N} goals, "
                  f"{len(sim.swarms)} swarms")
        if all(sim.goal_reached):
            print(f"  {kind} all goals at step {step}")
            break
    return sim


def _as_list(x):
    return x if isinstance(x, (list, tuple)) else [x]


def _bin_vs_x(sims, value_fn, xbins):
    xs_all, vs_all = [], []
    for sim in _as_list(sims):
        for i in range(sim.N):
            xs = np.asarray(sim.history["x"][i], dtype=float)
            vs = np.asarray(value_fn(sim, i), dtype=float)
            n = min(len(xs), len(vs))
            xs_all.append(xs[:n])
            vs_all.append(vs[:n])
    xs = np.concatenate(xs_all)
    vs = np.concatenate(vs_all)
    idx = np.digitize(xs, xbins)
    xc = 0.5 * (xbins[:-1] + xbins[1:])
    mean = np.full(len(xc), np.nan)
    for b in range(1, len(xbins)):
        v = vs[idx == b]
        if v.size:
            mean[b - 1] = np.mean(v)
    return xc, mean


def _smooth(y, k=3):
    y = np.asarray(y, float)
    out = y.copy()
    for i in range(len(y)):
        wv = y[max(0, i - k):min(len(y), i + k + 1)]
        wv = wv[np.isfinite(wv)]
        if wv.size:
            out[i] = np.mean(wv)
    return out


def _cov_series(sim, i):
    return sim.history["cov_trace"][i]


def _err_series(sim, i):
    return np.asarray(sim.history["pos_err"][i])


def save_vs_progress(entries, out_path, value_fn, ylabel, title):
    xbins = np.linspace(-560, 1120, 46)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for lab, sims, col, ls in entries:
        xc, mean = _bin_vs_x(sims, value_fn, xbins)
        ax.plot(xc, _smooth(mean), ls=ls, lw=2.4, color=col, label=lab)
    ax.set_xlabel("Progress across arena  (x position) [m]")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def save_vs_time(entries, out_path, series_fn, ylabel, title):
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for lab, sims, col, ls in entries:
        all_s = []
        for sim in _as_list(sims):
            parts = [np.asarray(series_fn(sim, i), dtype=float) for i in range(sim.N)]
            max_len = max(len(p) for p in parts)
            pad = np.full((len(parts), max_len), np.nan)
            for i, p in enumerate(parts):
                pad[i, :len(p)] = p
            all_s.append(np.nanmean(pad, axis=0))
        max_len = max(len(s) for s in all_s)
        pad = np.full((len(all_s), max_len), np.nan)
        for i, s in enumerate(all_s):
            pad[i, :len(s)] = s
        ax.plot(_smooth(np.nanmean(pad, axis=0), k=10), ls=ls, lw=2.4, color=col, label=lab)
    ax.set_xlabel("Simulation step")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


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
    ax.set_title("Spread pose layout  (seed=%d, %d landmarks)" % (SEED, len(sim.landmarks)))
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
    regions, lms = make_spread_layout(SEED, N_ROBOTS)
    cfg = dict(
        N=N_ROBOTS, seed=SEED,
        cluster_regions=regions,
        landmark_list=lms,
        **tc._curriculum_physics(),
    )
    print("=" * 70)
    print("Spread-pose eval  seed=%d  landmarks=%d  model=%s" % (SEED, len(lms), MODEL))
    print("  Output dir: %s" % OUT_DIR)
    print("=" * 70)

    print("\n[RL]")
    sim_rl = run_rl(MODEL, cfg, N_STEPS, DEVICE)
    print("\n[HEURISTIC]")
    sim_h = run_dyn("heur", cfg, N_STEPS)
    print("\n[CENTRALIZED]")
    sim_c = run_dyn("cent", cfg, N_STEPS)
    print("\n[SOLO]")
    sim_s = run_dyn("solo", cfg, N_STEPS)

    entries = [
        ("Solo (no swarm)", sim_s, "C3", "--"),
        ("Centralized (share, no replan)", sim_c, "gray", ":"),
        ("Heuristic swarm", sim_h, "C2", "-."),
        ("RL (curriculum)", sim_rl, "C0", "-"),
    ]

    save_layout(sim_rl, os.path.join(OUT_DIR, "fig_layout.png"))
    save_vs_progress(
        entries, os.path.join(OUT_DIR, "fig_cov_vs_progress_4way.png"),
        _cov_series, "Mean covariance trace (smoothed)",
        "Covariance vs. progress — Solo / Centralized / Heuristic / RL",
    )
    save_vs_progress(
        entries, os.path.join(OUT_DIR, "fig_error_vs_progress_4way.png"),
        _err_series, "Mean localization error [m] (smoothed)",
        "Localization error vs. progress — Solo / Centralized / Heuristic / RL",
    )
    save_vs_time(
        entries, os.path.join(OUT_DIR, "fig_cov_vs_time_4way.png"),
        _cov_series, "Mean covariance trace (smoothed)",
        "Covariance vs. time — Solo / Centralized / Heuristic / RL",
    )
    save_vs_time(
        entries, os.path.join(OUT_DIR, "fig_error_vs_time_4way.png"),
        _err_series, "Mean localization error [m] (smoothed)",
        "Localization error vs. time — Solo / Centralized / Heuristic / RL",
    )

    for sim, name, fname in (
        (sim_rl, "RL curriculum", "fig_trajectories_rl.png"),
        (sim_h, "Heuristic", "fig_trajectories_heuristic.png"),
        (sim_c, "Centralized / no replan", "fig_trajectories_centralized.png"),
        (sim_s, "Solo / no swarm", "fig_trajectories_solo.png"),
    ):
        m = _metrics(sim)
        tc.save_trajectory_plot(
            sim,
            "%s  (spread pose, seed=%d)\nGoals %d/%d  joins=%d  leaves=%d  cov=%.1f  err=%.1fm" % (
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
        m = _metrics(sim)
        print("%-28s%7d%8d%8d%10.1f%10.2f%10.2f" % (
            lab, m["goals"], m["joins"], m["leaves"], m["cov"], m["err_mean"], m["err_p95"]))
    print("=" * 88)
    print("All figures -> %s" % os.path.abspath(OUT_DIR))


if __name__ == "__main__":
    main()
