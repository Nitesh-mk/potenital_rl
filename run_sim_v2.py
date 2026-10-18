"""Roll out the trained depot1-v2 hybrid policy and plot the result.

Runs the RL policy deterministically (argmax) and, for context, the heuristic
potential-game controller on the byte-identical layout and seed.

    python run_sim_v2.py --model ./models_depot1_v2/best_actor.pt --seed 43
"""
from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from swarm_image_obs_v2 import ACTOR_CH_V2, VEC_ACTOR_V2
from swarm_pettingzoo_env import SwarmParallelEnv
from train_mappo_hybrid import HybridActor
from train_hybrid_v2 import depot1_kwargs

_PAL = plt.cm.tab20(np.linspace(0, 1, 20))


def rl_rollout(model_path, kw, seed, device, max_steps, noise_seed):
    # dynamic_swarm_rl pulls all EKF noise from the global numpy RNG, so this
    # must be reseeded for the RL and heuristic runs to see the same stream.
    np.random.seed(int(noise_seed))
    env = SwarmParallelEnv(seed=seed, **{**kw, "max_steps": max_steps,
                                         "resample_seed": False})
    actor = HybridActor(img_ch=ACTOR_CH_V2, vec_dim=VEC_ACTOR_V2).to(device)
    actor.load_state_dict(torch.load(model_path, map_location=device,
                                     weights_only=True))
    actor.eval()

    obs, _ = env.reset(seed=seed)
    sim_kwargs = dict(env._sim_kwargs)
    solo_n = act_n = 0
    finish = max_steps
    for t in range(max_steps):
        if not env.agents:
            finish = t
            break
        ags = list(env.agents)
        imgs = np.stack([obs[a]["image"] for a in ags])
        vecs = np.stack([obs[a]["vec"] for a in ags]).astype(np.float32)
        with torch.no_grad():
            probs = actor(torch.as_tensor(imgs, device=device),
                          torch.as_tensor(vecs, device=device)).probs
            am = torch.argmax(probs, dim=-1).cpu().numpy()
        acts = {a: int(v) for a, v in zip(ags, am)}
        solo_n += int((am == 1).sum())
        act_n += len(am)
        obs, _, _, _, _ = env.step(acts)
        if all(env.sim.goal_reached):
            finish = t + 1
            break
        if t % 100 == 0:
            print(f"  step {t:>4d}: {sum(env.sim.goal_reached)}/{env.sim.N} goals, "
                  f"{len(env.sim.swarms)} swarms", flush=True)
    sim = env.sim
    return sim, sim_kwargs, finish, solo_n / max(act_n, 1)


def heuristic_rollout(sim_kwargs, seed, max_steps, noise_seed):
    from dynamic_swarm_rl import DynamicSwarmRL
    np.random.seed(int(noise_seed))
    sim = DynamicSwarmRL(seed=seed, **sim_kwargs)
    finish = max_steps
    for t in range(max_steps):
        sim.step()
        if all(sim.goal_reached):
            finish = t + 1
            break
    return sim, finish


def summarize(sim, finish, label):
    cov = [float(np.trace(sim.get_cov(i))) for i in range(sim.N)]
    errs = [h[-1] for h in sim.history["pos_err"] if h]
    all_err = np.concatenate([np.asarray(h) for h in sim.history["pos_err"] if h])
    return dict(
        label=label,
        goals=int(sum(sim.goal_reached)),
        n=int(sim.N),
        finish=int(finish),
        cov_final=float(np.mean(cov)),
        err_final=float(np.mean(errs)) if errs else float("nan"),
        err_mean=float(all_err.mean()),
        err_max=float(all_err.max()),
        joins=int(getattr(sim, "join_events", 0)),
        leaves=int(getattr(sim, "leave_events", 0)),
    )


def swarm_count_series(sim):
    per = sim.history["swarm_id"]
    T = min(len(h) for h in per)
    return [sum(1 for i in range(len(per)) if per[i][t] is not None)
            for t in range(T)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="./models_depot1_v2/best_actor.pt")
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--device", default="cpu")
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--dt", type=float, default=1.0)
    p.add_argument("--sense-radius", type=float, default=50.0)
    p.add_argument("--max-uncertainty", type=float, default=1000.0)
    p.add_argument("--out", default="sim_depot1_v2.png")
    p.add_argument("--no-heuristic", action="store_true")
    p.add_argument("--noise-seed", type=int, default=7,
                   help="Seeds the global numpy RNG that drives all EKF noise")
    a = p.parse_args()

    kw = depot1_kwargs(a.seed, a.dt, a.sense_radius, 64, 96,
                       a.max_steps, a.max_uncertainty)
    kw["record_history"] = True

    print(f"[RL] rolling out {a.model} (deterministic argmax, seed={a.seed})")
    sim_rl, sim_kwargs, fin_rl, solo_frac = rl_rollout(
        a.model, kw, a.seed, a.device, a.max_steps, a.noise_seed)
    s_rl = summarize(sim_rl, fin_rl, "MAPPO (v2 hybrid)")

    sim_h = None
    if not a.no_heuristic:
        print("[HEURISTIC] same layout, same seed, same noise stream")
        sim_h, fin_h = heuristic_rollout(sim_kwargs, a.seed, a.max_steps,
                                         a.noise_seed)
        s_h = summarize(sim_h, fin_h, "Heuristic")

    rows = [s_rl] + ([s_h] if sim_h is not None else [])
    print("\n%-20s %7s %7s %10s %10s %9s %7s %7s" % (
        "policy", "goals", "finish", "cov_final", "err_mean", "err_final",
        "joins", "leaves"))
    for r in rows:
        print("%-20s %4d/%-2d %7d %10.1f %10.2f %9.2f %7d %7d" % (
            r["label"], r["goals"], r["n"], r["finish"], r["cov_final"],
            r["err_mean"], r["err_final"], r["joins"], r["leaves"]))
    print(f"\nsolo-action fraction (RL): {solo_frac:.3f}")

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    ax = axes[0, 0]
    ax.scatter([l[0] for l in sim_rl.landmarks], [l[1] for l in sim_rl.landmarks],
               c="lightgray", s=20, label="Landmarks", zorder=1)
    for i in range(sim_rl.N):
        ax.plot(sim_rl.history["x"][i], sim_rl.history["y"][i], "-",
                color=_PAL[i % 20], lw=1.1, alpha=0.9)
        ax.plot(sim_rl.starts[i][0], sim_rl.starts[i][1], "o", color="green",
                ms=5, zorder=3)
        ax.plot(sim_rl.final_goals[i][0], sim_rl.final_goals[i][1], "*",
                color="red", ms=11, zorder=3)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_title(f"MAPPO v2 trajectories — {s_rl['goals']}/{s_rl['n']} goals "
                 f"in {s_rl['finish']} steps")
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[0, 1]
    for i in range(sim_rl.N):
        ax.plot(sim_rl.history["cov_trace"][i], color=_PAL[i % 20], lw=0.9, alpha=0.8)
    if sim_h is not None:
        mh = np.mean([np.asarray(h) for h in sim_h.history["cov_trace"]
                      if len(h) == len(sim_h.history["cov_trace"][0])], axis=0)
        ax.plot(mh, "k--", lw=2.0, label="Heuristic mean")
    mr = np.mean([np.asarray(h) for h in sim_rl.history["cov_trace"]
                  if len(h) == len(sim_rl.history["cov_trace"][0])], axis=0)
    ax.plot(mr, "b-", lw=2.2, label="MAPPO mean")
    ax.axhline(a.max_uncertainty, color="r", ls=":", lw=1.2,
               label=f"max_uncertainty={a.max_uncertainty:g}")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.set_xlabel("step")
    ax.set_ylabel("cov trace")
    ax.set_title("Covariance trace (thin = per robot)")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    for i in range(sim_rl.N):
        ax.plot(sim_rl.history["pos_err"][i], color=_PAL[i % 20], lw=0.9, alpha=0.8)
    me = np.mean([np.asarray(h) for h in sim_rl.history["pos_err"]
                  if len(h) == len(sim_rl.history["pos_err"][0])], axis=0)
    ax.plot(me, "b-", lw=2.2, label="MAPPO mean")
    if sim_h is not None:
        mhe = np.mean([np.asarray(h) for h in sim_h.history["pos_err"]
                       if len(h) == len(sim_h.history["pos_err"][0])], axis=0)
        ax.plot(mhe, "k--", lw=2.0, label="Heuristic mean")
    ax.grid(alpha=0.3)
    ax.set_xlabel("step")
    ax.set_ylabel("|true - estimate| [m]")
    ax.set_title("Localization error")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.plot(swarm_count_series(sim_rl), "b-", lw=1.6, label="MAPPO")
    if sim_h is not None:
        ax.plot(swarm_count_series(sim_h), "k--", lw=1.6, label="Heuristic")
    ax.grid(alpha=0.3)
    ax.set_xlabel("step")
    ax.set_ylabel("robots in a swarm")
    ax.set_ylim(-0.5, sim_rl.N + 0.5)
    ax.set_title(f"Swarm membership over time "
                 f"(RL joins={s_rl['joins']}, leaves={s_rl['leaves']})")
    ax.legend(fontsize=8)

    fig.suptitle("Trained single-depot MAPPO (v2 two-stream hybrid obs)  "
                 f"seed={a.seed}  dt={a.dt}  sense={a.sense_radius:g} m",
                 fontsize=14)
    fig.tight_layout()
    fig.savefig(a.out, dpi=135, bbox_inches="tight")
    print("\nSaved", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
