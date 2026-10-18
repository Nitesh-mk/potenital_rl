"""Roll out the trained evalmatch policy and save a GIF animation.

Coloring: solo robots are gray; each swarm gets one shared color (red, blue, ...).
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
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Ellipse
from matplotlib.lines import Line2D

from swarm_image_obs_v2 import ACTOR_CH_V2, VEC_ACTOR_V2
from swarm_pettingzoo_env import SwarmParallelEnv
from train_mappo_hybrid import HybridActor
from train_hybrid_v2 import depot1_kwargs

_SOLO_COLOR = "#888888"
_SWARM_COLORS = (
    "#e41a1c",  # red
    "#377eb8",  # blue
    "#4daf4a",  # green
    "#984ea3",  # purple
    "#ff7f00",  # orange
    "#a65628",  # brown
    "#f781bf",  # pink
    "#66c2a5",  # teal
)


def _swarm_color_map(sim):
    ids = []
    for i in range(sim.N):
        for sid in sim.history["swarm_id"][i]:
            if sid is not None and sid not in ids:
                ids.append(sid)
    ids.sort(key=lambda s: (str(type(s)), str(s)))
    return {sid: _SWARM_COLORS[k % len(_SWARM_COLORS)]
            for k, sid in enumerate(ids)}


def _color_at(sim, robot_i, idx, sid_colors):
    if idx >= len(sim.history["swarm_id"][robot_i]):
        return _SOLO_COLOR
    sid = sim.history["swarm_id"][robot_i][idx]
    if sid is None:
        return _SOLO_COLOR
    return sid_colors.get(sid, _SOLO_COLOR)


def rollout(model_path, seed, noise_seed, max_steps, device="cpu",
            dt=1.0, sense_radius=250.0):
    kw = depot1_kwargs(
        seed, dt=dt, sense_radius=sense_radius, actor_size=64, critic_size=96,
        max_steps=max_steps, max_uncertainty=2000.0, w_cov=0.8,
        layout_mode="fixed", cluster_jitter=0.0,
        reward_mode="evalmatch", fixed_horizon=True,
    )
    print(f"  physics: dt={kw['dt']}  eta={kw['eta']:.4f}  "
          f"max_turn={np.rad2deg(kw['max_turn']):.2f} deg/s", flush=True)
    kw["record_history"] = True
    np.random.seed(int(noise_seed))
    env = SwarmParallelEnv(seed=seed, **{**kw, "resample_seed": False})
    actor = HybridActor(img_ch=ACTOR_CH_V2, vec_dim=VEC_ACTOR_V2).to(device)
    actor.load_state_dict(torch.load(model_path, map_location=device,
                                     weights_only=True))
    actor.eval()

    obs, _ = env.reset(seed=seed)
    solo_n = act_n = 0
    finish = max_steps
    solo_by_step = []
    for t in range(max_steps):
        if not env.agents:
            finish = min(finish, t)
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
        solo_by_step.append(float((am == 1).mean()))
        obs, _, _, _, _ = env.step(acts)
        if all(env.sim.goal_reached):
            finish = min(finish, t + 1)
            if t + 1 >= finish + 40:
                break
        if t % 100 == 0:
            print(f"  step {t:>4d}: goals={sum(env.sim.goal_reached)}/"
                  f"{env.sim.N}  swarms={len(env.sim.swarms)}  "
                  f"solo={solo_by_step[-1]:.2f}", flush=True)
    sim = env.sim
    stats = dict(
        goals=int(sum(sim.goal_reached)),
        finish=int(finish),
        solo_frac=solo_n / max(act_n, 1),
        leaves=int(sim.leave_events),
        cov_final=float(np.mean([np.trace(sim.get_cov(i))
                                 for i in range(sim.N)])),
        n_frames=len(sim.history["x"][0]) if sim.history["x"] else 0,
    )
    env.close()
    return sim, stats, solo_by_step


def animate(sim, solo_by_step, out_path, title, max_frames=600, interval=50):
    n_frames = len(sim.history["x"][0]) if sim.history["x"][0] else 0
    if n_frames == 0:
        raise RuntimeError("no history recorded")
    stride = max(1, n_frames // max_frames)
    idxs = list(range(0, n_frames, stride))
    sid_colors = _swarm_color_map(sim)

    all_x = ([lm[0] for lm in sim.landmarks] + [s[0] for s in sim.starts]
             + [g[0] for g in sim.final_goals])
    all_y = ([lm[1] for lm in sim.landmarks] + [s[1] for s in sim.starts]
             + [g[1] for g in sim.final_goals])
    pad = 80
    xlim = (min(all_x) - pad, max(all_x) + pad)
    ylim = (min(all_y) - pad, max(all_y) + pad)

    fig, ax = plt.subplots(figsize=(11, 7.5))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.grid(True, alpha=0.3)

    for lm in sim.landmarks:
        ax.plot(lm[0], lm[1], "^", color="0.55", ms=5, zorder=1, alpha=0.8)
    for s in sim.starts:
        ax.plot(s[0], s[1], "o", color="green", ms=7, alpha=0.45, zorder=2)
    for g in sim.final_goals:
        ax.plot(g[0], g[1], "*", color="gold", ms=12, markeredgecolor="k",
                markeredgewidth=0.4, zorder=2)

    legend_elems = [Line2D([0], [0], marker="o", color="w",
                           markerfacecolor=_SOLO_COLOR, markersize=8,
                           label="solo")]
    for sid, col in sid_colors.items():
        legend_elems.append(Line2D([0], [0], marker="o", color="w",
                                   markerfacecolor=col, markersize=8,
                                   label=f"swarm {sid}"))
    ax.legend(handles=legend_elems, loc="lower right", fontsize=8,
              framealpha=0.85)

    trails, dots, ells = [], [], []
    for _ in range(sim.N):
        (tline,) = ax.plot([], [], "-", color=_SOLO_COLOR, lw=0.9, alpha=0.4)
        (d,) = ax.plot([], [], "o", color=_SOLO_COLOR, ms=7,
                       markeredgecolor="k", markeredgewidth=0.4, zorder=8)
        trails.append(tline)
        dots.append(d)
        e = Ellipse((0, 0), 1, 1, angle=0, fill=False, ec=_SOLO_COLOR,
                    lw=0.8, alpha=0.55)
        ax.add_patch(e)
        ells.append(e)

    info = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top",
                   fontsize=9,
                   bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))

    def update(fi):
        idx = idxs[fi]
        active_sids = set()
        for i in range(sim.N):
            xs = sim.history["x"][i][: idx + 1]
            ys = sim.history["y"][i][: idx + 1]
            c = _color_at(sim, i, idx, sid_colors)
            if idx < len(sim.history["swarm_id"][i]):
                sid = sim.history["swarm_id"][i][idx]
                if sid is not None:
                    active_sids.add(sid)
            trails[i].set_data(xs, ys)
            trails[i].set_color(c)
            if xs:
                dots[i].set_data([xs[-1]], [ys[-1]])
                dots[i].set_color(c)
                tr = (sim.history["cov_trace"][i][idx]
                      if idx < len(sim.history["cov_trace"][i]) else 1.0)
                r = 2.0 * np.sqrt(max(tr / 2.0, 1e-6))
                ells[i].set_center((xs[-1], ys[-1]))
                ells[i].width = r
                ells[i].height = r
                ells[i].set_edgecolor(c)
        n_in = sum(
            1 for i in range(sim.N)
            if idx < len(sim.history["swarm_id"][i])
            and sim.history["swarm_id"][i][idx] is not None)
        mean_cov = float(np.mean([
            sim.history["cov_trace"][i][idx]
            for i in range(sim.N)
            if idx < len(sim.history["cov_trace"][i])]))
        solo = solo_by_step[min(idx, len(solo_by_step) - 1)] if solo_by_step else 0
        info.set_text(
            f"Step: {idx}\n"
            f"Swarms: {len(active_sids)}  in-swarm: {n_in}/{sim.N}\n"
            f"Solo frac: {solo:.0%}\n"
            f"Mean cov: {mean_cov:.0f}")
        return trails + dots + ells + [info]

    anim = FuncAnimation(fig, update, frames=len(idxs), interval=interval,
                         blit=False)
    print(f"Saving GIF ({len(idxs)} frames) -> {out_path} ...", flush=True)
    anim.save(out_path, writer=PillowWriter(fps=max(1, 1000 // interval)),
              dpi=100)
    plt.close(fig)
    print(f"Done -> {out_path}", flush=True)


def heuristic_rollout(seed, noise_seed, max_steps, dt=1.0, sense_radius=50.0,
                      controller_mode="cartesian_pg", v_cmd=None):
    """Potential-game join/leave (no RL). Same physics / layout as RL rollouts."""
    from dynamic_swarm_rl import DynamicSwarmRL
    kw = depot1_kwargs(
        seed, dt=dt, sense_radius=sense_radius, actor_size=64, critic_size=96,
        max_steps=max_steps, max_uncertainty=2000.0, w_cov=0.8,
        layout_mode="fixed", cluster_jitter=0.0,
        reward_mode="evalmatch", fixed_horizon=True,
    )
    kw["record_history"] = True
    kw["controller_mode"] = str(controller_mode)
    if controller_mode == "cartesian_pg":
        kw["pg_dt"] = float(dt)
        kw["pg_sense_radius"] = float(sense_radius)
        if v_cmd is not None:
            kw["pg_v_cmd"] = float(v_cmd)
    env = SwarmParallelEnv(seed=seed, **{**kw, "resample_seed": False})
    env.reset(seed=seed)
    sk = dict(env._sim_kwargs)
    sk["controller_mode"] = str(controller_mode)
    sk["record_history"] = True
    if controller_mode == "cartesian_pg":
        sk["pg_dt"] = float(dt)
        sk["pg_sense_radius"] = float(sense_radius)
        if v_cmd is not None:
            sk["pg_v_cmd"] = float(v_cmd)
    env.close()

    np.random.seed(int(noise_seed))
    sim = DynamicSwarmRL(seed=seed, **sk)
    print(f"  physics: dt={sim.dt}  v={sim.v_cmd}  eta={sim.eta:.4f}  "
          f"max_turn={np.rad2deg(sim.max_turn):.2f} deg/s  "
          f"sense={sim.sense_radius} m  controller={sim.controller_mode}",
          flush=True)
    finish = max_steps
    solo_by_step = []
    for t in range(max_steps):
        sim.step()  # heuristic join/leave inside
        n_in = sum(1 for sid in sim.swarm_ids if sid is not None)
        solo_by_step.append(1.0 - n_in / max(sim.N, 1))
        if all(sim.goal_reached):
            finish = min(finish, t + 1)
            if t + 1 >= finish + 40:
                break
        if t % 100 == 0:
            print(f"  step {t:>4d} (t={t*sim.dt:.0f}s): "
                  f"goals={sum(sim.goal_reached)}/{sim.N}  "
                  f"swarms={len(sim.swarms)}  solo={solo_by_step[-1]:.2f}",
                  flush=True)
    stats = dict(
        goals=int(sum(sim.goal_reached)),
        finish=int(finish),
        finish_s=float(finish * sim.dt),
        solo_frac=float(np.mean(solo_by_step)) if solo_by_step else 0.0,
        leaves=int(sim.leave_events),
        cov_final=float(np.mean([np.trace(sim.get_cov(i))
                                 for i in range(sim.N)])),
        n_frames=len(sim.history["x"][0]) if sim.history["x"] else 0,
        dt=float(sim.dt),
        controller=sim.controller_mode,
    )
    return sim, stats, solo_by_step


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="./models_evalmatch2/best_actor.pt")
    p.add_argument("--out", default="animation_swarm_colors.gif")
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--noise-seed", type=int, default=7)
    p.add_argument("--max-steps", type=int, default=1500)
    p.add_argument("--max-frames", type=int, default=450)
    p.add_argument("--dt", type=float, default=1.0)
    p.add_argument("--sense-radius", type=float, default=250.0)
    p.add_argument("--v-cmd", type=float, default=None,
                   help="Override forward speed (cartesian_pg default 1.2)")
    p.add_argument("--heuristic", action="store_true",
                   help="Use potential-game join/leave instead of the RL policy")
    p.add_argument("--controller", type=str, default="cartesian_pg",
                   choices=["legacy", "cartesian_pg"],
                   help="Motion/swarm controller (cartesian_pg = exact reference)")
    a = p.parse_args()

    if a.heuristic:
        print("Rolling out heuristic controller ...", flush=True)
        sim, stats, solo_hist = heuristic_rollout(
            a.seed, a.noise_seed, a.max_steps, dt=a.dt,
            sense_radius=a.sense_radius, controller_mode=a.controller,
            v_cmd=a.v_cmd)
        tag = f"heuristic/{a.controller}"
    else:
        print(f"Rolling out {a.model} ...", flush=True)
        sim, stats, solo_hist = rollout(
            a.model, a.seed, a.noise_seed, a.max_steps, dt=a.dt,
            sense_radius=a.sense_radius)
        tag = "MAPPO"
    print("stats:", stats, flush=True)
    title = (f"{tag}  dt={stats.get('dt', a.dt)}  v={sim.v_cmd}  "
             f"sense={getattr(sim, 'sense_radius', a.sense_radius):g}m  |  "
             f"goals={stats['goals']}/12  finish={stats['finish']}  "
             f"solo={stats['solo_frac']:.0%}  cov={stats['cov_final']:.0f}  "
             f"(gray=solo, colored=swarm)")
    animate(sim, solo_hist, a.out, title, max_frames=a.max_frames)


if __name__ == "__main__":
    main()
