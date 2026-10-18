"""
MAPPO Training + 4-way Comparison on the conic (depot → fanned goals) arena.

Trains MAPPO on the same conic landmark field as dynamic_swarm_clean.py, then
compares four policies on identical starts/goals/landmarks:
  1. Solo (no swarm) — landmark-only EKF
  2. Centralized (share info, no replan)
  3. Heuristic swarm (potential game + replan)
  4. Trained MAPPO (learned cooperate / solo)

Usage
-----
    # Train new conic model + 4-way compare (recommended):
    python train_and_compare.py --device cuda --mode 0 --timesteps 400000 --n-envs 4

    # Skip training, use existing model:
    python train_and_compare.py --skip-training --model-path ./models_conic/best_actor.pt

    # Train only:
    python train_and_compare.py --train-only --device cuda --timesteps 400000 --n-envs 4
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import math
import argparse
import numpy as np
import time
from datetime import datetime
from typing import Optional, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Ellipse

# ──────────────────────────────────────────────────────────────────────────────
# Configuration — matches dynamic_swarm_clean.py conic scenario exactly
# ──────────────────────────────────────────────────────────────────────────────

# ── CONIC landmark field (depot → fanned goals) ─────────────────────────
# Same scenario as dynamic_swarm_clean.py: a narrow depot fanning out to
# diverse goals, with landmarks scattered in the SAME conic fashion so drift
# stays bounded (~tens of metres) while cooperation still clearly helps.
from dynamic_swarm_rl import generate_conic_landmarks

_LM_RNG = np.random.default_rng(43)
# Conical landmark field: narrow at depot → wide at goals (covers most of the
# figure at the far end). Uniform spacing within the cone — no denser edges.
CONE_LANDMARKS = generate_conic_landmarks(
    x_start=-520, x_end=1020,
    yhalf_start=160, yhalf_end=680,   # conical fan; wide enough to fill the plot
    spacing=320.0, rng=_LM_RNG, jitter_ratio=0.30,  # sparser
)

# Add extra landmarks near the goal side (x in [750, 1000])
extra_rng = np.random.default_rng(44)
xs_extra = np.arange(800, 1200, 150.0)
for x in xs_extra:
    t = (x - (-520)) / 1540.0
    yhalf = 160.0 + t * 520.0
    ys_extra = np.linspace(-yhalf * 0.9, yhalf * 0.9, 4)
    for y in ys_extra:
        jx = extra_rng.uniform(-20.0, 20.0)
        jy = extra_rng.uniform(-20.0, 20.0)
        CONE_LANDMARKS.append(np.array([x + jx, y + jy]))

BIG_ARENA_CONFIG = dict(
    N=12,
    start_region=((-540, -490), (-60, 60)),
    goal_region=((950, 1050), (-620, 620)),
    landmark_list=CONE_LANDMARKS,          # conic landmarks (explicit positions)
    seed=43,
    # Physics — must match DynamicSwarmRL / dynamic_swarm_clean conic scenario
    v_cmd=5.0,
    dt=0.1,
    sense_radius=38.0,                     # fragile contact: replanned swarm stays
                                           # connected; no-replan fragments
    landmark_sense=60.0,
    r_star=26.0,
    d_min=4.0,
    w_goal=3.5,
    w_info=0.35,
    w_coll=1.0,
    eta=0.35,
    max_turn=np.deg2rad(15.0),
    goal_threshold=3.0,
    join_threshold=0.30,                   # group by proximity
    stay_threshold=0.55,                   # heuristic leave when goal dir misaligns
    max_hop=800.0,
)

# Domain-randomization layouts (kept for API compatibility; not used for the
# fixed-conic comparison the user asked for).
START_REGION_CHOICES = [BIG_ARENA_CONFIG["start_region"]]
GOAL_REGION_CHOICES = [BIG_ARENA_CONFIG["goal_region"]]
LANDMARK_CHOICES = [len(CONE_LANDMARKS)]

# Physics keys forwarded into DynamicSwarmRL via SwarmParallelEnv(**sim_kwargs).
_PHYSICS_KEYS = (
    "start_region", "goal_region", "cluster_regions", "landmark_list",
    "v_cmd", "dt", "sense_radius", "landmark_sense", "r_star", "d_min",
    "w_info", "w_coll", "eta", "max_turn", "goal_threshold",
    "join_threshold", "stay_threshold", "max_hop",
)

# ── TWO-CLUSTER conic scenario ─────────────────────────────────────────
# Two depots separated in Y, each fanning out to its own goal band. Robots
# must cooperate within their cluster (and may meet the other cluster in the
# middle corridor), then peel off to personal goals.
_TC_RNG = np.random.default_rng(101)


def _shifted_cone(y_shift, rng, yhalf_start=120, yhalf_end=340, spacing=300.0,
                 extra=True):
    """One conic landmark corridor, translated in Y.

    `extra=True` adds goal-side landmarks so density matches the single-cluster
    cone. `extra=False` keeps only the sparse corridor (cooperation must earn
    its keep — solo EKF drifts between rare landmark sightings).
    """
    lms = generate_conic_landmarks(
        x_start=-520, x_end=1020,
        yhalf_start=yhalf_start, yhalf_end=yhalf_end,
        spacing=spacing, rng=rng, jitter_ratio=0.30,
    )
    if extra:
        for x in np.arange(800, 1200, 175.0):
            t = (x - (-520)) / 1540.0
            yhalf = yhalf_start + t * (yhalf_end - yhalf_start)
            for y in np.linspace(-yhalf * 0.9, yhalf * 0.9, 3):
                lms.append(np.array([x + rng.uniform(-20, 20), y + rng.uniform(-20, 20)]))
    return [p + np.array([0.0, y_shift]) for p in lms]


# One conic landmark corridor per cluster (upper / lower)
TWO_CLUSTER_LANDMARKS = (
    _shifted_cone(+290.0, _TC_RNG) + _shifted_cone(-290.0, _TC_RNG)
)
_TC_SPARSE_RNG = np.random.default_rng(103)


def _sparse_cluster_landmarks(y_shift, rng):
    """Sparse cone (~5 landmarks) covering depot through goal fan."""
    lms = generate_conic_landmarks(
        x_start=-520, x_end=1100,
        yhalf_start=80, yhalf_end=220,
        spacing=540.0, rng=rng, jitter_ratio=0.28,
    )
    return [p + np.array([0.0, y_shift]) for p in lms]


TWO_CLUSTER_SPARSE_LANDMARKS = (
    _sparse_cluster_landmarks(+290.0, _TC_SPARSE_RNG)
    + _sparse_cluster_landmarks(-290.0, _TC_SPARSE_RNG)
)

# Immutable snapshot of the single-cluster conic arena (set_scenario mutates
# BIG_ARENA_CONFIG in place, so the registry must hold copies).
CONIC_ARENA_CONFIG = dict(BIG_ARENA_CONFIG)

TWO_CLUSTER_ARENA_CONFIG = dict(
    CONIC_ARENA_CONFIG,
    landmark_list=TWO_CLUSTER_LANDMARKS,
    # Union bounding boxes (kept for API compatibility / plot limits)
    start_region=((-540, -490), (-360, 360)),
    goal_region=((950, 1050), (-680, 680)),
    cluster_regions=[
        # cluster 0: upper depot → upper goal fan
        (((-540, -490), (240, 340)), ((950, 1050), (60, 600))),
        # cluster 1: lower depot → lower goal fan
        (((-540, -490), (-340, -240)), ((950, 1050), (-600, -60))),
    ],
)

TWO_CLUSTER_SPARSE_ARENA_CONFIG = dict(
    TWO_CLUSTER_ARENA_CONFIG,
    landmark_list=TWO_CLUSTER_SPARSE_LANDMARKS,
    max_hop=950.0,   # slightly longer hops so Dijkstra still connects the sparse field
)


def _make_pz_config(arena_cfg: dict, max_steps: int = 4500) -> dict:
    """Build the PettingZoo env config from an arena (physics) config."""
    return dict(
        n_robots=arena_cfg["N"],
        max_steps=max_steps,       # room to finish; late time tax discourages dragging
        # Reward: swarm early (low cov) → leave while localized → finish fast
        w_cov=0.8,
        w_goal=12.0,               # sparse goal bonus (reward scale ~1, not ×100)
        w_time=0.2,                # step living cost penalty → speed/efficiency
        max_uncertainty=100.0,
        max_distance=2000.0,
        # Shared physics with heuristic baseline
        **{k: arena_cfg[k] for k in _PHYSICS_KEYS if k in arena_cfg},
    )


PZ_ENV_CONFIG = _make_pz_config(BIG_ARENA_CONFIG)

PZ_ENV_CONFIG_DIVERSE = {
    **{k: v for k, v in PZ_ENV_CONFIG.items() if k != "max_steps"},
    "max_steps": 4000,
    "domain_randomize": False,   # conic env uses an explicit landmark_list
}

# Active scenario ("conic" or "two_cluster"); artifacts get a matching suffix.
SCENARIO = "conic"
ARTIFACT_SUFFIX = ""

SCENARIOS = {
    "conic": CONIC_ARENA_CONFIG,
    "two_cluster": TWO_CLUSTER_ARENA_CONFIG,
    "two_cluster_sparse": TWO_CLUSTER_SPARSE_ARENA_CONFIG,
}


def set_scenario(name: str):
    """Switch the module-level arena/env configs in place (conic ↔ two_cluster)."""
    global SCENARIO, ARTIFACT_SUFFIX
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}; choose from {sorted(SCENARIOS)}")
    SCENARIO = name
    ARTIFACT_SUFFIX = "" if name == "conic" else f"_{name}"

    arena = SCENARIOS[name]
    BIG_ARENA_CONFIG.clear()
    BIG_ARENA_CONFIG.update(arena)

    PZ_ENV_CONFIG.clear()
    PZ_ENV_CONFIG.update(_make_pz_config(arena))

    PZ_ENV_CONFIG_DIVERSE.clear()
    PZ_ENV_CONFIG_DIVERSE.update({
        **{k: v for k, v in PZ_ENV_CONFIG.items() if k != "max_steps"},
        "max_steps": 4000,
        "domain_randomize": False,
    })

    n_cl = len(arena.get("cluster_regions") or [1])
    print(f"[SCENARIO] {name}: {arena['N']} robots in {n_cl} cluster(s), "
          f"{len(arena['landmark_list'])} landmarks")


def out_path(name: str) -> str:
    """Insert the scenario suffix before a filename extension."""
    if not ARTIFACT_SUFFIX:
        return name
    root, ext = os.path.splitext(name)
    return f"{root}{ARTIFACT_SUFFIX}{ext}"


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def covariance_ellipse_params(P, scale=2.0):
    S = P[:2, :2]
    S = (S + S.T) / 2.0
    w, V = np.linalg.eigh(S)
    idx = np.argsort(w)[::-1]
    w, V = w[idx], V[:, idx]
    width  = 2.0 * scale * np.sqrt(max(w[0], 1e-12))
    height = 2.0 * scale * np.sqrt(max(w[1], 1e-12))
    angle  = np.degrees(np.arctan2(V[1, 0], V[0, 0]))
    return width, height, angle


# ──────────────────────────────────────────────────────────────────────────────
# MAPPO Training
# ──────────────────────────────────────────────────────────────────────────────

def train_mappo_big_arena(
    total_timesteps: int = 400_000,
    n_envs: int = 4,
    n_steps: int = 3000,
    batch_size: int = 64,
    n_epochs: int = 5,
    learning_rate: float = 3e-4,
    seed: int = 42,
    model_dir: str = "./models_conic",
    device: str = "cpu",
    diverse: bool = False,
    resume_path: str = None,
    use_wandb: bool = False,
    wandb_project: str = "swarm-mappo",
    wandb_run_name: str = None,
    ekf_sequential: bool = False,
):
    """Train MAPPO on the fixed conic arena (or domain-randomized if diverse)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.distributions import Categorical

    from swarm_pettingzoo_env import SwarmParallelEnv
    from train_mappo import Actor, Critic, RolloutBuffer, compute_gae, mappo_update

    os.makedirs(model_dir, exist_ok=True)
    env_cfg = PZ_ENV_CONFIG_DIVERSE if diverse else PZ_ENV_CONFIG
    env_cfg = {**env_cfg, "ekf_sequential": bool(ekf_sequential)}
    n_clusters = len(BIG_ARENA_CONFIG.get("cluster_regions") or [1])
    run_name = wandb_run_name or f"{SCENARIO}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    # total_timesteps counts agent-steps, so one update collects
    # n_steps * n_envs * n_robots of them. Scale the print / eval cadence to the
    # number of updates the budget actually allows (else short runs log nothing).
    steps_per_update = n_steps * n_envs * BIG_ARENA_CONFIG["N"]
    planned_updates = max(1, math.ceil(total_timesteps / steps_per_update))
    # Always print each update so short n_steps runs are visible quickly.
    print_every = 1
    eval_every = max(1, planned_updates // 6)

    print("=" * 70)
    print(f"MAPPO Training — {SCENARIO} arena" + (" [DIVERSE]" if diverse else " [FIXED]"))
    print("=" * 70)
    print(f"  Timesteps  : {total_timesteps:,}")
    print(f"  Parallel   : {n_envs}")
    print(f"  N-steps    : {n_steps}")
    print(f"  Device     : {device}")
    print(f"  Model dir  : {model_dir}")
    print(f"  Resume     : {resume_path or '(from scratch)'}")
    print(f"  EKF mode   : {'sequential' if ekf_sequential else 'batch (centralized)'}")
    print(f"  Landmarks  : {len(BIG_ARENA_CONFIG['landmark_list'])}")
    print(f"  Robots     : {BIG_ARENA_CONFIG['N']} in {n_clusters} cluster(s)")
    print(f"  Updates    : ~{planned_updates} ({steps_per_update:,} agent-steps each)")
    print(f"  Log / eval : every {print_every} / {eval_every} update(s)")
    print(f"  W&B        : {'ON -> ' + wandb_project if use_wandb else 'off'}")
    print("=" * 70, flush=True)

    # Mild entropy bonus when fine-tuning into a new scenario, annealed to 0.
    ent_coef_start = 0.01 if resume_path else 0.0
    ent_coef_end = 0.0
    vf_coef = 0.25

    wb = None
    if use_wandb:
        import wandb
        wb = wandb.init(
            project=wandb_project,
            name=run_name,
            settings=wandb.Settings(x_service_wait=180),
            config=dict(
                total_timesteps=total_timesteps,
                n_envs=n_envs,
                n_steps=n_steps,
                batch_size=batch_size,
                n_epochs=n_epochs,
                learning_rate=learning_rate,
                seed=seed,
                device=device,
                diverse=diverse,
                ent_coef_start=ent_coef_start,
                ent_coef_end=ent_coef_end,
                vf_coef=vf_coef,
                steps_per_update=steps_per_update,
                planned_updates=planned_updates,
                reward_scale="~1 clipped",
                model_dir=model_dir,
                scenario=SCENARIO,
                n_clusters=n_clusters,
                n_landmarks=len(BIG_ARENA_CONFIG["landmark_list"]),
                warm_start=resume_path or "none",
                ekf_sequential=bool(ekf_sequential),
            ),
        )
        print(f"  W&B run: {wb.url}", flush=True)

    def make_env(rank):
        return SwarmParallelEnv(
            seed=seed + rank * 997,
            record_history=False,
            lite_info=True,
            **env_cfg,
        )

    def task_eval(actor_net, eval_seed: int = 43, max_eval_steps: int = 8000):
        """Deterministic rollout: finish time + cov + leaves (true learning signal)."""
        eval_env = SwarmParallelEnv(
            seed=eval_seed,
            record_history=False,
            lite_info=True,
            **{**env_cfg, "max_steps": max_eval_steps},
        )
        obs_e, _ = eval_env.reset(seed=eval_seed)
        finish_step = max_eval_steps
        for t in range(max_eval_steps):
            if not eval_env.agents:
                finish_step = t
                break
            acts = {}
            with torch.no_grad():
                for ag in eval_env.agents:
                    o = torch.tensor(obs_e[ag], dtype=torch.float32, device=device).unsqueeze(0)
                    dist = actor_net(o)
                    acts[ag] = int(torch.argmax(dist.probs, dim=-1).item())
            obs_e, _, terms, truncs, _ = eval_env.step(acts)
            if all(eval_env.sim.goal_reached):
                finish_step = t + 1
                break
        sim = eval_env.sim
        mean_cov = float(np.mean([np.trace(sim.get_cov(i)) for i in range(sim.N)]))
        n_goals = int(sum(sim.goal_reached))
        # Higher better: finish early, low cov, all goals. leaves is reported
        # but not scored — the manager's cooldown handles thrash now.
        leaves = int(sim.leave_events)
        score = (
            100.0 * n_goals
            - 0.015 * finish_step
            - 1.2 * mean_cov          # stronger cov weight → avoid early-leave "best"
        )
        return dict(
            score=score, finish_step=finish_step, mean_cov=mean_cov,
            goals=n_goals, leaves=leaves,
        )

    envs = [make_env(i) for i in range(n_envs)]

    probe = envs[0]
    obs, _ = probe.reset()
    obs_dim   = probe.observation_space("robot_0").shape[0]
    act_dim   = probe.action_space("robot_0").n
    state_dim = probe.state_space.shape[0]
    n_agents  = len(probe.possible_agents)
    print(f"\n  obs_dim={obs_dim}  act_dim={act_dim}  state_dim={state_dim}  n_agents={n_agents}\n", flush=True)

    actor  = Actor(obs_dim, act_dim, hidden=128).to(device)
    critic = Critic(state_dim, hidden=256).to(device)

    if resume_path and os.path.exists(resume_path):
        actor.load_state_dict(torch.load(resume_path, map_location=device, weights_only=True))
        print(f"  [OK] Resumed actor from {resume_path}", flush=True)
    else:
        # Mild cooperate bias; solo allowed
        with torch.no_grad():
            actor.net[-1].bias.data[:] = torch.tensor([0.4, 0.1], device=device)

    actor_opt  = torch.optim.Adam(actor.parameters(),  lr=learning_rate, eps=1e-5)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=learning_rate, eps=1e-5)

    obs_dicts = []
    for env in envs:
        obs, _ = env.reset()
        obs_dicts.append(obs)

    buf = RolloutBuffer()
    total_steps = 0
    update_count = 0
    best_task_score = -float("inf")
    ep_rewards_buf = []
    ep_lens_buf = []
    current_ep_rewards = [0.0] * n_envs
    current_ep_lens = [0] * n_envs
    best_model_path = os.path.join(model_dir, "best_actor.pt")
    t_start = time.time()
    t_rollout_total = 0.0
    t_update_total = 0.0
    # Fine-grained rollout timers (seconds)
    t_actor = 0.0       # policy forward + sample + log_prob
    t_critic = 0.0      # value forward
    t_env_step = 0.0    # env.step (sim physics + rewards)
    t_buf = 0.0         # buffer writes / reward bookkeeping
    t_reset = 0.0       # env.reset on episode end / empty agents
    # Rollout reward-component accumulators (for W&B reward signal curves)
    rew_part_acc: dict = {}
    rew_part_n = 0
    step_rew_acc = 0.0
    step_rew_n = 0
    solo_n = 0
    act_n = 0

    try:
        while total_steps < total_timesteps:
            finished_eps_this_update = []
            t_rollout_0 = time.perf_counter()
            for _step in range(n_steps):
                for env_idx, env in enumerate(envs):
                    agents = env.agents
                    if not agents:
                        _t0 = time.perf_counter()
                        obs_dicts[env_idx], _ = env.reset()
                        t_reset += time.perf_counter() - _t0
                        current_ep_rewards[env_idx] = 0.0
                        current_ep_lens[env_idx] = 0
                        continue

                    global_state = env.state()
                    actions = {}
                    for agent in agents:
                        obs_arr = obs_dicts[env_idx][agent]
                        _t0 = time.perf_counter()
                        o_t = torch.tensor(obs_arr, dtype=torch.float32, device=device).unsqueeze(0)
                        with torch.no_grad():
                            dist = actor(o_t)
                            a    = dist.sample()
                            lp   = dist.log_prob(a)
                        t_actor += time.perf_counter() - _t0
                        _t0 = time.perf_counter()
                        with torch.no_grad():
                            val  = critic(torch.tensor(global_state, device=device, dtype=torch.float32).unsqueeze(0))
                        t_critic += time.perf_counter() - _t0
                        ai = int(a.item())
                        actions[agent] = ai
                        if ai == 1:
                            solo_n += 1
                        act_n += 1
                        _t0 = time.perf_counter()
                        buf.add(obs_arr, global_state, ai,
                                float(lp.item()), 0.0, False, float(val.item()))
                        t_buf += time.perf_counter() - _t0

                    _t0 = time.perf_counter()
                    next_obs, rewards, terms, truncs, infos = env.step(actions)
                    t_env_step += time.perf_counter() - _t0

                    _t0 = time.perf_counter()
                    agent_list = list(agents)
                    for i_a, agent in enumerate(agent_list):
                        buf_idx = -(len(agent_list) - i_a)
                        buf.rewards[buf_idx] = rewards.get(agent, 0.0) * 0.02
                        buf.dones[buf_idx]   = terms.get(agent, False) or truncs.get(agent, False)
                        current_ep_rewards[env_idx] += rewards.get(agent, 0.0)
                    current_ep_lens[env_idx] += 1

                    # Accumulate reward signal (per-agent mean parts from env)
                    parts = getattr(env, "_last_reward_parts", None) or {}
                    if parts:
                        for k, v in parts.items():
                            if k == "raw_unclipped":
                                continue
                            rew_part_acc[k] = rew_part_acc.get(k, 0.0) + float(v)
                        rew_part_n += 1
                    if rewards:
                        step_rew_acc += float(np.mean(list(rewards.values())))
                        step_rew_n += 1

                    obs_dicts[env_idx] = next_obs
                    total_steps += len(agents)
                    t_buf += time.perf_counter() - _t0

                    if not env.agents:
                        ep_rewards_buf.append(current_ep_rewards[env_idx])
                        ep_lens_buf.append(current_ep_lens[env_idx])
                        finished_eps_this_update.append((current_ep_rewards[env_idx], current_ep_lens[env_idx], total_steps))
                        current_ep_rewards[env_idx] = 0.0
                        current_ep_lens[env_idx] = 0
                        _t0 = time.perf_counter()
                        obs_dicts[env_idx], _ = env.reset()
                        t_reset += time.perf_counter() - _t0

            last_state = envs[0].state() if envs[0].agents else np.zeros(state_dim, dtype=np.float32)
            with torch.no_grad():
                last_val = float(critic(
                    torch.tensor(last_state, dtype=torch.float32, device=device).unsqueeze(0)
                ).item())
            t_rollout_dt = time.perf_counter() - t_rollout_0
            t_rollout_total += t_rollout_dt

            progress = min(total_steps / total_timesteps, 1.0)
            ent_coef = ent_coef_start + (ent_coef_end - ent_coef_start) * progress
            t_update_0 = time.time()
            stats = mappo_update(
                actor, critic, actor_opt, critic_opt, buf, last_val,
                n_epochs=n_epochs, batch_size=batch_size, device=device,
                ent_coef=ent_coef, vf_coef=vf_coef,
            )
            t_update_dt = time.time() - t_update_0
            t_update_total += t_update_dt
            buf.clear()
            update_count += 1

            new_lr = learning_rate * (1.0 - 0.9 * progress)
            for pg in actor_opt.param_groups + critic_opt.param_groups:
                pg["lr"] = new_lr

            mean_rew = float(np.mean(ep_rewards_buf[-20:])) if ep_rewards_buf else float("nan")
            mean_ep_len = float(np.mean(ep_lens_buf[-20:])) if ep_lens_buf else float("nan")
            # Length-normalized ep reward — comparable across episode lengths
            mean_rew_norm = float(np.mean([
                r / max(l, 1) for r, l in zip(ep_rewards_buf[-20:], ep_lens_buf[-20:])
            ])) if ep_rewards_buf and ep_lens_buf else float("nan")
            elapsed = time.time() - t_start
            sps = total_steps / max(elapsed, 1e-6)
            mean_step_rew = step_rew_acc / max(step_rew_n, 1)
            solo_frac = solo_n / max(act_n, 1)

            if update_count % print_every == 0 or total_steps >= total_timesteps:
                loop_dt = t_rollout_dt + t_update_dt
                print(
                    f"[{datetime.now().strftime('%H:%M:%S')}] "
                    f"steps={total_steps:>8,}/{total_timesteps:,}  "
                    f"upd={update_count:>4d}  "
                    f"step_r={mean_step_rew:7.3f}  "
                    f"ep_r_norm={mean_rew_norm:7.3f}  "
                    f"actor={stats['actor_loss']:.4f}  "
                    f"critic={stats['critic_loss']:.3f}  "
                    f"ent={stats['entropy_loss']:.3f}  "
                    f"solo={solo_frac:.2f}  "
                    f"sps={sps:.0f}  "
                    f"rollout={100.0 * t_rollout_dt / max(loop_dt, 1e-9):.1f}%  "
                    f"train={100.0 * t_update_dt / max(loop_dt, 1e-9):.1f}%",
                    flush=True,
                )
                latest = os.path.join(model_dir, "latest_actor.pt")
                torch.save(actor.state_dict(), latest)

            # Periodic task eval — THIS selects best_actor
            if update_count % eval_every == 0 or total_steps >= total_timesteps:
                ev = task_eval(actor, eval_seed=seed)
                print(
                    f"  [EVAL] score={ev['score']:.1f}  finish={ev['finish_step']}  "
                    f"cov={ev['mean_cov']:.1f}  goals={ev['goals']}  leaves={ev['leaves']}",
                    flush=True,
                )
                if use_wandb:
                    import wandb
                    wandb.log({
                        "eval/score": ev["score"],
                        "eval/finish_step": ev["finish_step"],
                        "eval/mean_cov": ev["mean_cov"],
                        "eval/goals": ev["goals"],
                        "eval/leaves": ev["leaves"],
                    }, step=total_steps)
                if ev["score"] > best_task_score:
                    best_task_score = ev["score"]
                    torch.save(actor.state_dict(), best_model_path)
                    print(f"  * new best task_score={best_task_score:.1f} -> {best_model_path}", flush=True)
                    if use_wandb:
                        import wandb
                        wandb.run.summary["best_task_score"] = best_task_score
                        wandb.run.summary["best_finish_step"] = ev["finish_step"]
                        wandb.run.summary["best_mean_cov"] = ev["mean_cov"]

            if use_wandb:
                import wandb
                # Log completed episodes individually
                for ep_rew, ep_len, ep_step in finished_eps_this_update:
                    wandb.log({
                        "train/mean_ep_reward": ep_rew,
                        "train/mean_ep_len": float(ep_len),
                        "train/mean_ep_reward_norm": ep_rew / max(ep_len, 1),
                    }, step=ep_step)

                log = {
                    "train/timesteps": total_steps,
                    "train/update": update_count,
                    "train/mean_step_reward": mean_step_rew,
                    "train/solo_action_frac": solo_frac,
                    "train/actor_loss": stats["actor_loss"],
                    "train/critic_loss": stats["critic_loss"],
                    "train/entropy": stats["entropy_loss"],
                    "train/entropy_coef": ent_coef,
                    "train/learning_rate": new_lr,
                    "train/sps": sps,
                    "train/value_pred": last_val,
                    "train/ret_mean": stats.get("ret_mean", 0.0),
                    "train/ret_std": stats.get("ret_std", 0.0),
                    "train/clip_fraction": stats.get("clip_fraction", 0.0),
                    "train/ratio_mean": stats.get("ratio_mean", 0.0),
                    "train/explained_var": stats.get("explained_var", 0.0),
                }
                if rew_part_n > 0:
                    for k, v in rew_part_acc.items():
                        log[f"reward/{k}"] = v / rew_part_n
                if update_count % max(1, planned_updates // 4) == 0:
                    for name, param in actor.named_parameters():
                        log[f"actor_weights/{name}"] = wandb.Histogram(param.data.detach().cpu().numpy())
                    for name, param in critic.named_parameters():
                        log[f"critic_weights/{name}"] = wandb.Histogram(param.data.detach().cpu().numpy())
                wandb.log(log, step=total_steps)

            # Reset reward accumulators each update
            rew_part_acc, rew_part_n = {}, 0
            step_rew_acc, step_rew_n = 0.0, 0
            solo_n, act_n = 0, 0

            if update_count % max(2, planned_updates // 3) == 0:
                ckpt = os.path.join(model_dir, f"actor_upd{update_count}.pt")
                torch.save(actor.state_dict(), ckpt)

    except KeyboardInterrupt:
        print("\n[WARN] Training interrupted — saving current actor.", flush=True)

    final_path = os.path.join(model_dir, "final_actor.pt")
    torch.save(actor.state_dict(), final_path)
    print(f"\n[OK] Saved final actor -> {final_path}", flush=True)
    latest = os.path.join(model_dir, "latest_actor.pt")
    if not os.path.exists(latest):
        torch.save(actor.state_dict(), latest)

    timed = t_rollout_total + t_update_total
    wall = time.time() - t_start
    print("=" * 70, flush=True)
    print("TIMING BREAKDOWN (rollout collect vs PPO update)", flush=True)
    print(f"  Rollout    : {t_rollout_total:8.2f}s  ({100.0 * t_rollout_total / max(timed, 1e-9):5.1f}%)", flush=True)
    print(f"  Train/PPO  : {t_update_total:8.2f}s  ({100.0 * t_update_total / max(timed, 1e-9):5.1f}%)", flush=True)
    print(f"  Timed sum  : {timed:8.2f}s  |  wall={wall:.2f}s  updates={update_count}", flush=True)
    rden = max(t_rollout_total, 1e-9)
    t_rollout_accounted = t_actor + t_critic + t_env_step + t_buf + t_reset
    t_rollout_other = max(0.0, t_rollout_total - t_rollout_accounted)
    print("ROLLOUT BREAKDOWN (share of rollout time)", flush=True)
    print(f"  Actor/policy : {t_actor:8.2f}s  ({100.0 * t_actor / rden:5.1f}%)", flush=True)
    print(f"  Critic/value : {t_critic:8.2f}s  ({100.0 * t_critic / rden:5.1f}%)", flush=True)
    print(f"  env.step     : {t_env_step:8.2f}s  ({100.0 * t_env_step / rden:5.1f}%)", flush=True)
    print(f"  Buffer/book  : {t_buf:8.2f}s  ({100.0 * t_buf / rden:5.1f}%)", flush=True)
    print(f"  env.reset    : {t_reset:8.2f}s  ({100.0 * t_reset / rden:5.1f}%)", flush=True)
    print(f"  Other/overhead: {t_rollout_other:7.2f}s  ({100.0 * t_rollout_other / rden:5.1f}%)", flush=True)

    # Aggregate env.step / physics profiling across parallel envs
    step_acc: dict = {}
    phys_acc: dict = {}
    for env in envs:
        for k, v in getattr(env, "_step_prof", {}).items():
            step_acc[k] = step_acc.get(k, 0.0) + float(v)
        for k, v in getattr(env, "_phys_prof_acc", {}).items():
            phys_acc[k] = phys_acc.get(k, 0.0) + float(v)
    sden = max(sum(step_acc.values()), 1e-9)
    print("ENV.STEP BREAKDOWN (share of env.step time)", flush=True)
    for k in ("force_solo", "physics", "reward", "term_info", "obs", "agent_mgmt"):
        v = step_acc.get(k, 0.0)
        print(f"  {k:12s}: {v:8.2f}s  ({100.0 * v / sden:5.1f}%)", flush=True)
    pden = max(sum(phys_acc.values()), 1e-9)
    print("PHYSICS BREAKDOWN (share of step_physics time)", flush=True)
    for k in ("swarm_mgmt", "history", "goals_waypoints", "control_grad",
              "motion", "ekf_solo", "ekf_swarm"):
        v = phys_acc.get(k, 0.0)
        print(f"  {k:16s}: {v:8.2f}s  ({100.0 * v / pden:5.1f}%)", flush=True)
    print("=" * 70, flush=True)

    if use_wandb:
        import wandb
        try:
            wandb.save(best_model_path if os.path.exists(best_model_path) else final_path)
        except Exception:
            pass
        wandb.finish()

    if os.path.exists(best_model_path):
        print(f"[OK] Best actor (task_score={best_task_score:.1f}) -> {best_model_path}", flush=True)
        return best_model_path
    if os.path.exists(latest):
        print(f"[OK] Using latest actor -> {latest}", flush=True)
        return latest
    return final_path


# ──────────────────────────────────────────────────────────────────────────────
# Curriculum: small clusters → randomized start/goal (generalization)
# ──────────────────────────────────────────────────────────────────────────────

def _one_cluster_regions(y=0.0, start_h=50.0, goal_h=250.0):
    return [(((-540.0, -490.0), (y - start_h, y + start_h)),
             ((950.0, 1050.0), (y - goal_h, y + goal_h)))]


def _two_cluster_regions(sep=280.0, start_h=50.0, goal_h=220.0):
    return [
        (((-540.0, -490.0), (sep - start_h, sep + start_h)),
         ((950.0, 1050.0), (sep - goal_h, sep + goal_h))),
        (((-540.0, -490.0), (-sep - start_h, -sep + start_h)),
         ((950.0, 1050.0), (-sep - goal_h, -sep + goal_h))),
    ]


def _curriculum_physics() -> dict:
    skip = {"start_region", "goal_region", "cluster_regions", "landmark_list", "N"}
    phys = {k: CONIC_ARENA_CONFIG[k] for k in _PHYSICS_KEYS
            if k in CONIC_ARENA_CONFIG and k not in skip}
    phys["max_hop"] = 950.0
    return phys


# Easy → hard. `frac` is the share of --timesteps (agent-steps).
# Mix N=12 layouts every episode so the policy learns join/leave, not a
# fixed depot count. Tiny warm-up on 3–4 robots, then all mixed 12-robot maps.
CURRICULUM_STAGES = [
    dict(name="expand_y_50", n_robots=12, n_clusters=1, frac=0.25,
         layout_mode="expanding", resample_seed=True, cluster_jitter=0.0,
         regions=_one_cluster_regions(0.0, 50, 620), landmark_spacing=380.0),
    dict(name="expand_y_200", n_robots=12, n_clusters=1, frac=0.25,
         layout_mode="expanding", resample_seed=True, cluster_jitter=0.0,
         regions=_one_cluster_regions(0.0, 200, 620), landmark_spacing=380.0),
    dict(name="expand_y_350", n_robots=12, n_clusters=1, frac=0.25,
         layout_mode="expanding", resample_seed=True, cluster_jitter=0.0,
         regions=_one_cluster_regions(0.0, 350, 620), landmark_spacing=380.0),
    dict(name="expand_y_500", n_robots=12, n_clusters=1, frac=0.25,
         layout_mode="expanding", resample_seed=True, cluster_jitter=0.0,
         regions=_one_cluster_regions(0.0, 500, 620), landmark_spacing=380.0),
]


def _stage_env_kwargs(stage: dict, seed: int) -> dict:
    from swarm_pettingzoo_env import (
        make_cluster_mission, landmarks_along_clusters, make_spread_layout,
        make_mix_layout,
    )
    rng = np.random.default_rng(seed)
    regions = stage.get("regions")
    spacing = stage["landmark_spacing"]
    mode = stage.get("layout_mode")
    if mode == "mix":
        regions, lms = make_mix_layout(rng, n=stage["n_robots"], landmark_spacing=spacing)
    elif mode == "spread":
        regions, lms = make_spread_layout(rng, n=stage["n_robots"], landmark_spacing=spacing)
    elif mode == "expanding":
        lms = CONE_LANDMARKS
    elif regions is None:
        regions, lms = make_cluster_mission(
            rng, n_clusters=stage["n_clusters"], fully_random=True,
            landmark_spacing=spacing)
    else:
        lms = landmarks_along_clusters(regions, rng, spacing=spacing)
    return dict(
        n_robots=stage["n_robots"],
        max_steps=4500,
        w_cov=0.8, w_goal=12.0, w_time=0.2,
        max_uncertainty=100.0, max_distance=2000.0,
        layout_mode=stage["layout_mode"],
        n_clusters=stage["n_clusters"],
        n_clusters_max=stage.get("n_clusters_max", stage["n_clusters"]),
        cluster_jitter=stage.get("cluster_jitter", 80.0),
        resample_seed=stage.get("resample_seed", True),
        landmark_spacing=spacing,
        cluster_regions=regions,
        landmark_list=lms,
        **_curriculum_physics(),
    )


def _pad_state(env, max_dim: int) -> np.ndarray:
    s = np.asarray(env.state(), dtype=np.float32).ravel()
    if s.size < max_dim:
        s = np.concatenate([s, np.zeros(max_dim - s.size, dtype=np.float32)])
    return s[:max_dim]


def train_mappo_curriculum(
    total_timesteps: int = 1_200_000,
    n_envs: int = 4,
    n_steps: int = 500,
    batch_size: int = 64,
    n_epochs: int = 5,
    learning_rate: float = 1.5e-4,
    seed: int = 42,
    model_dir: str = "./models_curriculum",
    device: str = "cpu",
    resume_path: str = None,
    use_wandb: bool = False,
    wandb_project: str = "swarm-mappo",
    wandb_run_name: str = None,
    ekf_sequential: bool = False,
):
    """Curriculum MAPPO: 3-robot cluster → 4 → two clusters → random start/goal."""
    import torch
    from swarm_pettingzoo_env import SwarmParallelEnv
    from train_mappo import Actor, Critic, RolloutBuffer, mappo_update

    os.makedirs(model_dir, exist_ok=True)
    max_agents = max(s["n_robots"] for s in CURRICULUM_STAGES)
    state_dim = max_agents * 10  # 10 features per robot in _get_vec_state()
    run_name = wandb_run_name or f"curriculum_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    print("=" * 70)
    print("MAPPO Curriculum  (cluster-3/4 -> jitter -> random start/goal)")
    print("=" * 70)
    print(f"  Timesteps  : {total_timesteps:,} agent-steps")
    print(f"  Stages     : {len(CURRICULUM_STAGES)}")
    for i, st in enumerate(CURRICULUM_STAGES):
        print(f"    {i}: {st['name']:<16} N={st['n_robots']:<2} "
              f"cl={st['n_clusters']}-{st.get('n_clusters_max', st['n_clusters'])}  "
              f"{st['layout_mode']:<6}  frac={st['frac']:.2f}")
    print(f"  Parallel   : {n_envs}   n_steps={n_steps}")
    print(f"  Device     : {device}")
    print(f"  Resume     : {resume_path or '(from scratch)'}")
    print(f"  Model dir  : {model_dir}")
    print(f"  W&B        : {'ON -> ' + wandb_project if use_wandb else 'off'}")
    print("=" * 70, flush=True)

    wb = None
    if use_wandb:
        import wandb
        wb = wandb.init(
            project=wandb_project, name=run_name,
            config=dict(
                total_timesteps=total_timesteps, n_envs=n_envs, n_steps=n_steps,
                learning_rate=learning_rate, seed=seed, device=device,
                model_dir=model_dir, warm_start=resume_path or "none",
                stages=[s["name"] for s in CURRICULUM_STAGES],
                max_agents=max_agents,
            ),
        )
        print(f"  W&B run: {wb.url}", flush=True)

    probe = SwarmParallelEnv(seed=seed, **_stage_env_kwargs(CURRICULUM_STAGES[0], seed))
    obs_dim = probe.observation_space("robot_0").shape[0]
    act_dim = probe.action_space("robot_0").n
    probe.close()
    print(f"\n  obs_dim={obs_dim}  act_dim={act_dim}  critic_state_dim={state_dim} "
          f"(padded to {max_agents} agents)\n", flush=True)

    actor = Actor(obs_dim, act_dim, hidden=128).to(device)
    critic = Critic(state_dim, hidden=256).to(device)
    if resume_path and os.path.exists(resume_path):
        actor.load_state_dict(torch.load(resume_path, map_location=device, weights_only=True))
        print(f"  [OK] Resumed actor from {resume_path}", flush=True)

    actor_opt = torch.optim.Adam(actor.parameters(), lr=learning_rate, eps=1e-5)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=learning_rate, eps=1e-5)

    def make_envs(stage, base_seed):
        kw = _stage_env_kwargs(stage, base_seed)
        envs = [
            SwarmParallelEnv(
                seed=base_seed + r * 997,
                record_history=False,
                lite_info=True,
                ekf_sequential=bool(ekf_sequential),
                **kw,
            )
            for r in range(n_envs)
        ]
        obs_dicts = []
        for env in envs:
            obs, _ = env.reset()
            obs_dicts.append(obs)
        return envs, obs_dicts

    def close_envs(envs):
        for env in envs:
            try:
                env.close()
            except Exception:
                pass

    def task_eval(actor_net, stage_or_kw, eval_seed=43, max_eval_steps=5000):
        if isinstance(stage_or_kw, dict) and "w_cov" in stage_or_kw:
            kw = dict(stage_or_kw)
        else:
            kw = _stage_env_kwargs(stage_or_kw, eval_seed)
        eval_env = SwarmParallelEnv(
            seed=eval_seed,
            record_history=False,
            lite_info=True,
            **{**kw, "max_steps": max_eval_steps, "resample_seed": False},
        )
        obs_e, _ = eval_env.reset(seed=eval_seed)
        finish_step = max_eval_steps
        for t in range(max_eval_steps):
            if not eval_env.agents:
                finish_step = t
                break
            acts = {}
            with torch.no_grad():
                for ag in eval_env.agents:
                    o = torch.tensor(obs_e[ag], dtype=torch.float32, device=device).unsqueeze(0)
                    dist = actor_net(o)
                    acts[ag] = int(torch.argmax(dist.probs, dim=-1).item())
            obs_e, _, _, _, _ = eval_env.step(acts)
            if all(eval_env.sim.goal_reached):
                finish_step = t + 1
                break
        sim = eval_env.sim
        mean_cov = float(np.mean([np.trace(sim.get_cov(i)) for i in range(sim.N)]))
        n_goals = int(sum(sim.goal_reached))
        leaves = int(sim.leave_events)   # diagnostic only, not part of the score
        score = 100.0 * n_goals - 0.015 * finish_step - 1.2 * mean_cov
        eval_env.close()
        return dict(score=score, finish_step=finish_step, mean_cov=mean_cov,
                    goals=n_goals, leaves=leaves, n_robots=sim.N)

    def gen_eval(actor_net, eval_seed=99):
        """Held-out mix of random groups, spread pose, and two-cluster sparse.

        Two-cluster used to dominate checkpoint selection, so the saved actor
        overfit depots. Mix/spread now carry most of the score.
        """
        from swarm_pettingzoo_env import make_mix_layout, make_spread_layout
        rng = np.random.default_rng(eval_seed)
        mix_reg, mix_lms = make_mix_layout(rng, n=12, landmark_spacing=380.0)
        mix_kw = dict(
            n_robots=12, max_steps=5000, w_cov=0.8, w_goal=12.0, w_time=0.2,
            max_uncertainty=100.0, max_distance=2000.0,
            layout_mode="fixed", resample_seed=False,
            cluster_regions=mix_reg, landmark_list=mix_lms,
            **_curriculum_physics(),
        )
        spr_reg, spr_lms = make_spread_layout(
            np.random.default_rng(eval_seed + 3), n=12, landmark_spacing=340.0)
        spr_kw = dict(
            n_robots=12, max_steps=5000, w_cov=0.8, w_goal=12.0, w_time=0.2,
            max_uncertainty=100.0, max_distance=2000.0,
            layout_mode="fixed", resample_seed=False,
            cluster_regions=spr_reg, landmark_list=spr_lms,
            **_curriculum_physics(),
        )
        ev_m = task_eval(actor_net, mix_kw, eval_seed=eval_seed)
        ev_p = task_eval(actor_net, spr_kw, eval_seed=eval_seed + 3)
        sparse_kw = _make_pz_config(TWO_CLUSTER_SPARSE_ARENA_CONFIG, max_steps=5000)
        ev_s = task_eval(actor_net, {**sparse_kw, "layout_mode": "fixed",
                                     "resample_seed": False}, eval_seed=eval_seed + 7)
        return ev_m, ev_p, ev_s

    best_model_path = os.path.join(model_dir, "best_actor.pt")
    best_gen_score = -float("inf")
    total_steps = 0
    update_count = 0
    t_start = time.time()
    ent_coef_start, ent_coef_end = (0.015 if resume_path else 0.02), 0.0
    vf_coef = 0.25

    try:
        for stage_idx, stage in enumerate(CURRICULUM_STAGES):
            n_r = stage["n_robots"]
            budget = max(int(stage["frac"] * total_timesteps),
                         8 * n_steps * n_envs * n_r)
            stage_end = total_steps + budget
            print(f"\n>>> Stage {stage_idx}: {stage['name']}  N={n_r}  "
                  f"layout={stage['layout_mode']}  budget={budget:,} agent-steps",
                  flush=True)

            envs, obs_dicts = make_envs(stage, seed + 17 * stage_idx)
            current_ep_rewards = [0.0] * n_envs
            current_ep_lens = [0] * n_envs
            ep_rewards_buf, ep_lens_buf = [], []
            buf = RolloutBuffer()
            rew_part_acc, rew_part_n = {}, 0
            step_rew_acc, step_rew_n = 0.0, 0
            solo_n, act_n = 0, 0
            stage_updates = 0

            while total_steps < stage_end and total_steps < total_timesteps:
                finished_eps_this_update = []
                for _step in range(n_steps):
                    for env_idx, env in enumerate(envs):
                        agents = env.agents
                        if not agents:
                            obs_dicts[env_idx], _ = env.reset()
                            current_ep_rewards[env_idx] = 0.0
                            current_ep_lens[env_idx] = 0
                            continue
                        global_state = _pad_state(env, state_dim)
                        actions = {}
                        for agent in agents:
                            obs_arr = obs_dicts[env_idx][agent]
                            o_t = torch.tensor(obs_arr, dtype=torch.float32, device=device).unsqueeze(0)
                            with torch.no_grad():
                                dist = actor(o_t)
                                a = dist.sample()
                                lp = dist.log_prob(a)
                                val = critic(torch.tensor(global_state, device=device, dtype=torch.float32).unsqueeze(0))
                            ai = int(a.item())
                            actions[agent] = ai
                            if ai == 1:
                                solo_n += 1
                            act_n += 1
                            buf.add(obs_arr, global_state, ai,
                                    float(lp.item()), 0.0, False, float(val.item()))

                        next_obs, rewards, terms, truncs, infos = env.step(actions)
                        agent_list = list(agents)
                        for i_a, agent in enumerate(agent_list):
                            buf_idx = -(len(agent_list) - i_a)
                            buf.rewards[buf_idx] = rewards.get(agent, 0.0) * 0.02
                            buf.dones[buf_idx] = terms.get(agent, False) or truncs.get(agent, False)
                            current_ep_rewards[env_idx] += rewards.get(agent, 0.0)
                        current_ep_lens[env_idx] += 1

                        parts = getattr(env, "_last_reward_parts", None) or {}
                        if parts:
                            for k, v in parts.items():
                                if k == "raw_unclipped":
                                    continue
                                rew_part_acc[k] = rew_part_acc.get(k, 0.0) + float(v)
                            rew_part_n += 1
                        if rewards:
                            step_rew_acc += float(np.mean(list(rewards.values())))
                            step_rew_n += 1

                        obs_dicts[env_idx] = next_obs
                        total_steps += len(agents)
                        if not env.agents:
                            ep_rewards_buf.append(current_ep_rewards[env_idx])
                            ep_lens_buf.append(current_ep_lens[env_idx])
                            finished_eps_this_update.append(
                                (current_ep_rewards[env_idx], current_ep_lens[env_idx], total_steps))
                            current_ep_rewards[env_idx] = 0.0
                            current_ep_lens[env_idx] = 0
                            obs_dicts[env_idx], _ = env.reset()

                last_state = _pad_state(envs[0], state_dim) if envs[0].agents \
                    else np.zeros(state_dim, dtype=np.float32)
                with torch.no_grad():
                    last_val = float(critic(
                        torch.tensor(last_state, dtype=torch.float32, device=device).unsqueeze(0)
                    ).item())

                progress = min(total_steps / max(total_timesteps, 1), 1.0)
                ent_coef = ent_coef_start + (ent_coef_end - ent_coef_start) * progress
                stats = mappo_update(
                    actor, critic, actor_opt, critic_opt, buf, last_val,
                    n_epochs=n_epochs, batch_size=batch_size, device=device,
                    ent_coef=ent_coef, vf_coef=vf_coef,
                )
                buf.clear()
                update_count += 1
                stage_updates += 1
                new_lr = learning_rate * (1.0 - 0.9 * progress)
                for pg in actor_opt.param_groups + critic_opt.param_groups:
                    pg["lr"] = new_lr

                mean_rew = float(np.mean(ep_rewards_buf[-20:])) if ep_rewards_buf else float("nan")
                mean_ep_len = float(np.mean(ep_lens_buf[-20:])) if ep_lens_buf else float("nan")
                mean_rew_norm = float(np.mean([
                    r / max(l, 1) for r, l in zip(ep_rewards_buf[-20:], ep_lens_buf[-20:])
                ])) if ep_rewards_buf and ep_lens_buf else float("nan")
                sps = total_steps / max(time.time() - t_start, 1e-6)
                mean_step_rew = step_rew_acc / max(step_rew_n, 1)
                solo_frac = solo_n / max(act_n, 1)

                print(
                    f"[{datetime.now().strftime('%H:%M:%S')}] "
                    f"stg{stage_idx}:{stage['name']}  "
                    f"steps={total_steps:>8,}/{total_timesteps:,}  "
                    f"upd={update_count:>4d}  "
                    f"step_r={mean_step_rew:7.3f}  "
                    f"ep_r_norm={mean_rew_norm:7.3f}  "
                    f"actor={stats['actor_loss']:.4f}  "
                    f"critic={stats['critic_loss']:.3f}  "
                    f"solo={solo_frac:.2f}  sps={sps:.0f}",
                    flush=True,
                )
                torch.save(actor.state_dict(), os.path.join(model_dir, "latest_actor.pt"))

                do_eval = (stage_updates % 4 == 0) or (total_steps >= stage_end)
                if do_eval:
                    ev = task_eval(actor, stage, eval_seed=seed + stage_idx)
                    print(f"  [EVAL {stage['name']}] score={ev['score']:.1f}  "
                          f"finish={ev['finish_step']}  cov={ev['mean_cov']:.1f}  "
                          f"goals={ev['goals']}/{ev['n_robots']}  leaves={ev['leaves']}",
                          flush=True)
                    ev_m = ev_p = ev_s = None
                    if n_r >= 8 or (stage_updates % 8 == 0):
                        ev_m, ev_p, ev_s = gen_eval(actor)
                        gen_score = (0.45 * ev_m["score"] + 0.30 * ev_p["score"]
                                     + 0.25 * ev_s["score"])
                        print(f"  [GEN] mix score={ev_m['score']:.1f} "
                              f"g={ev_m['goals']}/{ev_m['n_robots']} cov={ev_m['mean_cov']:.1f} | "
                              f"spread score={ev_p['score']:.1f} "
                              f"g={ev_p['goals']}/{ev_p['n_robots']} cov={ev_p['mean_cov']:.1f} | "
                              f"sparse2cl score={ev_s['score']:.1f} "
                              f"g={ev_s['goals']}/{ev_s['n_robots']} cov={ev_s['mean_cov']:.1f}",
                              flush=True)
                        if gen_score > best_gen_score:
                            best_gen_score = gen_score
                            torch.save(actor.state_dict(), best_model_path)
                            print(f"  * new best gen_score={best_gen_score:.1f} -> {best_model_path}",
                                  flush=True)
                    if use_wandb:
                        import wandb
                        glog = {
                            "eval/score": ev["score"], "eval/finish_step": ev["finish_step"],
                            "eval/mean_cov": ev["mean_cov"], "eval/goals": ev["goals"],
                            "eval/leaves": ev["leaves"],
                            "curriculum/stage_idx": stage_idx,
                            "curriculum/stage_name": stage["name"],
                        }
                        if ev_m is not None:
                            glog.update({
                                "eval_gen/mix_score": ev_m["score"],
                                "eval_gen/mix_cov": ev_m["mean_cov"],
                                "eval_gen/mix_goals": ev_m["goals"],
                                "eval_gen/spread_score": ev_p["score"],
                                "eval_gen/spread_cov": ev_p["mean_cov"],
                                "eval_gen/spread_goals": ev_p["goals"],
                                "eval_gen/sparse_score": ev_s["score"],
                                "eval_gen/sparse_cov": ev_s["mean_cov"],
                                "eval_gen/sparse_goals": ev_s["goals"],
                                "eval_gen/combo": best_gen_score,
                            })
                        wandb.log(glog, step=total_steps)

                if use_wandb:
                    import wandb
                    for ep_rew, ep_len, ep_step in finished_eps_this_update:
                        wandb.log({
                            "train/mean_ep_reward": ep_rew,
                            "train/mean_ep_len": float(ep_len),
                            "train/mean_ep_reward_norm": ep_rew / max(ep_len, 1),
                        }, step=ep_step)
                    log = {
                        "train/timesteps": total_steps, "train/update": update_count,
                        "train/mean_step_reward": mean_step_rew,
                        "train/solo_action_frac": solo_frac,
                        "train/actor_loss": stats["actor_loss"],
                        "train/critic_loss": stats["critic_loss"],
                        "train/entropy": stats["entropy_loss"],
                        "train/entropy_coef": ent_coef, "train/learning_rate": new_lr,
                        "train/sps": sps, "curriculum/stage_idx": stage_idx,
                        "curriculum/n_robots": n_r,
                        "train/clip_fraction": stats.get("clip_fraction", 0.0),
                        "train/ratio_mean": stats.get("ratio_mean", 0.0),
                        "train/explained_var": stats.get("explained_var", 0.0),
                    }
                    if rew_part_n > 0:
                        for k, v in rew_part_acc.items():
                            log[f"reward/{k}"] = v / rew_part_n
                    wandb.log(log, step=total_steps)

                rew_part_acc, rew_part_n = {}, 0
                step_rew_acc, step_rew_n = 0.0, 0
                solo_n, act_n = 0, 0

            stage_path = os.path.join(model_dir, f"actor_stage{stage_idx:02d}_{stage['name']}.pt")
            torch.save(actor.state_dict(), stage_path)
            print(f"  >>> Stage {stage_idx} done. Checkpoint -> {stage_path}", flush=True)
            close_envs(envs)
            if total_steps >= total_timesteps:
                break

    except KeyboardInterrupt:
        print("\n[WARN] Training interrupted — saving current actor.", flush=True)

    final_path = os.path.join(model_dir, "final_actor.pt")
    torch.save(actor.state_dict(), final_path)
    print(f"\n[OK] Saved final actor -> {final_path}", flush=True)
    if not os.path.exists(best_model_path):
        torch.save(actor.state_dict(), best_model_path)

    if use_wandb:
        import wandb
        try:
            wandb.save(best_model_path)
        except Exception:
            pass
        wandb.finish()

    print(f"[OK] Best gen actor (score={best_gen_score:.1f}) -> {best_model_path}", flush=True)
    return best_model_path if os.path.exists(best_model_path) else final_path


# ──────────────────────────────────────────────────────────────────────────────
# Run Simulations
# ──────────────────────────────────────────────────────────────────────────────

def run_heuristic_sim(n_steps: int = 3000, seed: int = 43):
    """Run the heuristic (potential game) simulation and return the sim object."""
    from dynamic_swarm_rl import DynamicSwarmRL
    print(f"\n[HEURISTIC] Running {n_steps} steps (seed={seed}) ...")
    np.random.seed(seed)   # identical measurement-noise stream across all baselines
    cfg = {**BIG_ARENA_CONFIG, "seed": seed}
    sim = DynamicSwarmRL(**cfg)
    for step in range(n_steps):
        sim.step()
        if step % 500 == 0:
            n_reached = sum(sim.goal_reached)
            print(f"  step {step:>5d}: {n_reached}/{sim.N} goals reached, "
                  f"{len(sim.swarms)} active swarms")
        if all(sim.goal_reached):
            print(f"  All goals reached at step {step}!")
            break
    return sim


def run_rl_sim(model_path: str, n_steps: int = 3000, seed: int = 43,
               device: str = "cpu", ekf_sequential: bool = False):
    """Run simulation with MAPPO choosing solo-vs-swarm; motion uses heuristic controller."""
    import torch
    from train_mappo import Actor
    from swarm_pettingzoo_env import SwarmParallelEnv

    ekf_tag = "sequential" if ekf_sequential else "batch"
    print(f"\n[RL POLICY] Running {n_steps} steps with model: {model_path}  (EKF={ekf_tag})")
    np.random.seed(seed)   # identical measurement-noise stream across all baselines

    # Same conic physics as baselines; use n_steps (not training max_steps)
    # so the comparison mission length matches Heuristic / Centralized / Solo.
    env = SwarmParallelEnv(
        seed=seed,
        **{**PZ_ENV_CONFIG, "max_steps": n_steps, "ekf_sequential": bool(ekf_sequential)},
    )
    obs_dim = env.observation_space("robot_0").shape[0]
    act_dim = env.action_space("robot_0").n

    actor = Actor(obs_dim, act_dim, hidden=128).to(device)
    actor.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    actor.eval()

    obs_dict, _ = env.reset()

    for step in range(n_steps):
        if not env.agents:
            break
        with torch.no_grad():
            actions = {}
            for agent, obs in obs_dict.items():
                o_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                dist = actor(o_t)
                actions[agent] = int(dist.probs.argmax(-1).item())

        obs_dict, rewards, terms, truncs, infos = env.step(actions)

        if step % 500 == 0:
            sim = env.sim
            n_reached = sum(sim.goal_reached)
            print(f"  step {step:>5d}: {n_reached}/{sim.N} goals reached, "
                  f"{len(sim.swarms)} active swarms")

    sim = env.sim
    env.close()
    return sim


def run_centralized_sim(n_steps: int = 3000, seed: int = 43):
    """Centralized (share info, NO replan): robots form groups and share a
    cooperative EKF when close, but never replan a common path — each keeps
    chasing its own fanned goal, so groups drift apart and shed contact."""
    from dynamic_swarm_rl import DynamicSwarmRL
    print(f"\n[CENTRALIZED / NO-REPLAN] Running {n_steps} steps (seed={seed}) ...")
    np.random.seed(seed)
    cfg = {**BIG_ARENA_CONFIG, "seed": seed, "disable_replan": True}
    sim = DynamicSwarmRL(**cfg)
    for step in range(n_steps):
        sim.step()
        if step % 500 == 0:
            print(f"  step {step:>5d}: {sum(sim.goal_reached)}/{sim.N} goals reached, "
                  f"{len(sim.swarms)} active swarms")
        if all(sim.goal_reached):
            print(f"  All goals reached at step {step}!")
            break
    return sim


def run_solo_sim(n_steps: int = 3000, seed: int = 43):
    """No-swarm baseline: every robot forced solo (landmark-only EKF / DR)."""
    from dynamic_swarm_rl import DynamicSwarmRL
    print(f"\n[SOLO / NO-SWARM] Running {n_steps} steps (seed={seed}) ...")
    np.random.seed(seed)
    cfg = {**BIG_ARENA_CONFIG, "seed": seed, "verbose": False}
    sim = DynamicSwarmRL(**cfg)
    force_solo = [True] * sim.N
    for step in range(n_steps):
        sim.step_physics(force_solo_flags=force_solo)
        if step % 500 == 0:
            n_reached = sum(sim.goal_reached)
            print(f"  step {step:>5d}: {n_reached}/{sim.N} goals reached, "
                  f"{len(sim.swarms)} active swarms (should be 0)")
        if all(sim.goal_reached):
            print(f"  All goals reached at step {step}!")
            break
    return sim


# ──────────────────────────────────────────────────────────────────────────────
# Animation (replay from recorded sim history)
# ──────────────────────────────────────────────────────────────────────────────

_PALETTE = [
    "red", "blue", "green", "purple", "orange", "brown", "pink", "olive",
    "cyan", "magenta", "gold", "teal", "navy", "coral", "lime", "indigo",
]


def create_sim_animation(sim, output_path, title, max_frames=1500, interval=40):
    """Animate a single simulation from recorded history."""
    n_frames = len(sim.history["x"][0]) if sim.history["x"][0] else 0
    if n_frames == 0:
        print(f"[WARN] No history for {output_path}")
        return
    stride = max(1, n_frames // max_frames)
    frame_indices = list(range(0, n_frames, stride))

    all_x = ([lm[0] for lm in sim.landmarks] + [s[0] for s in sim.starts]
             + [g[0] for g in sim.final_goals])
    all_y = ([lm[1] for lm in sim.landmarks] + [s[1] for s in sim.starts]
             + [g[1] for g in sim.final_goals])
    pad = 80
    xlim = (min(all_x) - pad, max(all_x) + pad)
    ylim = (min(all_y) - pad, max(all_y) + pad)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_aspect("equal"); ax.set_title(title)
    ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]")
    ax.grid(True, alpha=0.3)

    for lm in sim.landmarks:
        ax.plot(lm[0], lm[1], "o", color="lightgray", ms=5, zorder=1)
    for g in sim.final_goals:
        ax.plot(g[0], g[1], "*", color="red", ms=10, zorder=2)

    trails, dots, ells = [], [], []
    for i in range(sim.N):
        c = _PALETTE[i % len(_PALETTE)]
        (tline,) = ax.plot([], [], "-", color=c, lw=0.8, alpha=0.5)
        (d,) = ax.plot([], [], "o", color=c, ms=5)
        trails.append(tline); dots.append(d)
        e = Ellipse((0, 0), 1, 1, angle=0, fill=False, ec=c, lw=0.7, alpha=0.6)
        ax.add_patch(e); ells.append(e)
    info = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=9,
                   bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.7))

    def update(fi):
        idx = frame_indices[fi]
        for i in range(sim.N):
            xs = sim.history["x"][i][: idx + 1]
            ys = sim.history["y"][i][: idx + 1]
            trails[i].set_data(xs, ys)
            if xs:
                dots[i].set_data([xs[-1]], [ys[-1]])
                # Approximate ellipse from cov_trace (isotropic)
                tr = sim.history["cov_trace"][i][idx] if idx < len(sim.history["cov_trace"][i]) else 1.0
                r = 2.0 * np.sqrt(max(tr / 2.0, 1e-6))
                ells[i].set_center((xs[-1], ys[-1]))
                ells[i].width = r; ells[i].height = r
        n_reached = sum(1 for i in range(sim.N)
                        if idx < len(sim.history["swarm_id"][i]) and False)
        # goals from history length proxy
        n_in = sum(1 for i in range(sim.N)
                   if idx < len(sim.history["swarm_id"][i])
                   and sim.history["swarm_id"][i][idx] is not None)
        mean_cov = float(np.mean([sim.history["cov_trace"][i][idx]
                                  for i in range(sim.N)
                                  if idx < len(sim.history["cov_trace"][i])]))
        info.set_text(f"Step: {idx}\nIn-swarm: {n_in}/{sim.N}\nMean cov: {mean_cov:.0f}")
        return trails + dots + ells + [info]

    anim = FuncAnimation(fig, update, frames=len(frame_indices), interval=interval, blit=False)
    print(f"  Saving GIF ({len(frame_indices)} frames) -> {output_path} ...")
    writer = PillowWriter(fps=max(1, 1000 // interval))
    anim.save(output_path, writer=writer, dpi=90)
    plt.close(fig)
    print(f"  Done -> {output_path}")


def create_three_way_animation(sim_h, sim_rl, sim_solo, output_path="comparison_three_way.gif",
                               max_frames=800, interval=50):
    """Side-by-side Heuristic | RL | Solo animation."""
    n_frames = min(
        len(sim_h.history["x"][0]) if sim_h.history["x"][0] else 0,
        len(sim_rl.history["x"][0]) if sim_rl.history["x"][0] else 0,
        len(sim_solo.history["x"][0]) if sim_solo.history["x"][0] else 0,
    )
    if n_frames == 0:
        print("[WARN] Empty history for three-way GIF")
        return
    stride = max(1, n_frames // max_frames)
    frame_indices = list(range(0, n_frames, stride))

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    panels = []
    for ax, sim, title in [
        (axes[0], sim_h, "Heuristic Swarm"),
        (axes[1], sim_rl, "MAPPO (RL)"),
        (axes[2], sim_solo, "Solo (no swarm)"),
    ]:
        all_x = ([lm[0] for lm in sim.landmarks] + [s[0] for s in sim.starts]
                 + [g[0] for g in sim.final_goals])
        all_y = ([lm[1] for lm in sim.landmarks] + [s[1] for s in sim.starts]
                 + [g[1] for g in sim.final_goals])
        pad = 80
        ax.set_xlim(min(all_x) - pad, max(all_x) + pad)
        ax.set_ylim(min(all_y) - pad, max(all_y) + pad)
        ax.set_aspect("equal"); ax.set_title(title); ax.grid(True, alpha=0.3)
        for lm in sim.landmarks:
            ax.plot(lm[0], lm[1], "o", color="lightgray", ms=3)
        for g in sim.final_goals:
            ax.plot(g[0], g[1], "*", color="red", ms=8)
        trails, dots = [], []
        for i in range(sim.N):
            c = _PALETTE[i % len(_PALETTE)]
            (tline,) = ax.plot([], [], "-", color=c, lw=0.7, alpha=0.5)
            (d,) = ax.plot([], [], "o", color=c, ms=4)
            trails.append(tline); dots.append(d)
        info = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=8,
                       bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.7))
        panels.append({"sim": sim, "trails": trails, "dots": dots, "info": info})

    def update(fi):
        idx = frame_indices[fi]
        artists = []
        for panel in panels:
            sim = panel["sim"]
            for i in range(sim.N):
                xs = sim.history["x"][i][: idx + 1]
                ys = sim.history["y"][i][: idx + 1]
                panel["trails"][i].set_data(xs, ys)
                if xs:
                    panel["dots"][i].set_data([xs[-1]], [ys[-1]])
            n_in = sum(1 for i in range(sim.N)
                       if idx < len(sim.history["swarm_id"][i])
                       and sim.history["swarm_id"][i][idx] is not None)
            mean_cov = float(np.mean([sim.history["cov_trace"][i][idx]
                                      for i in range(sim.N)
                                      if idx < len(sim.history["cov_trace"][i])]))
            panel["info"].set_text(f"Step: {idx}\nIn-swarm: {n_in}/{sim.N}\nMean cov: {mean_cov:.0f}")
            artists.extend(panel["trails"] + panel["dots"] + [panel["info"]])
        return artists

    anim = FuncAnimation(fig, update, frames=len(frame_indices), interval=interval, blit=False)
    print(f"  Saving GIF ({len(frame_indices)} frames) ...")
    writer = PillowWriter(fps=max(1, 1000 // interval))
    anim.save(output_path, writer=writer, dpi=90)
    plt.close(fig)
    print(f"  Done -> {output_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Static plots
# ──────────────────────────────────────────────────────────────────────────────

def save_trajectory_plot(sim, title, output_path):
    fig, ax = plt.subplots(figsize=(11, 8))
    lm_x = [lm[0] for lm in sim.landmarks]
    lm_y = [lm[1] for lm in sim.landmarks]
    ax.scatter(lm_x, lm_y, c="lightgray", s=18, label="Landmarks", zorder=1)
    for i in range(sim.N):
        c = _PALETTE[i % len(_PALETTE)]
        ax.plot(sim.history["x"][i], sim.history["y"][i], "-", color=c, lw=1.0, alpha=0.8,
                label=f"Robot {i}")
        ax.plot(sim.starts[i][0], sim.starts[i][1], "o", color="green", ms=6, zorder=3)
        ax.plot(sim.final_goals[i][0], sim.final_goals[i][1], "*", color="red", ms=10, zorder=3)
        if sim.history["x"][i]:
            ax.plot(sim.history["x"][i][-1], sim.history["y"][i][-1], "x", color="red", ms=7, zorder=3)
    ax.set_aspect("equal"); ax.set_title(title); ax.grid(True, alpha=0.3)
    ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]")
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {output_path}")


def save_covariance_comparison_plot(sim_heuristic, sim_rl, sim_solo=None,
                                    sim_cent=None, output_path="fig_covariance_three_way.png"):
    n = sim_heuristic.N
    cols = min(4, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.6 * rows), squeeze=False)
    fig.suptitle("Per-robot cov trace: Heuristic vs RL vs baselines", fontsize=13, y=1.01)
    for i in range(n):
        r, c = divmod(i, cols)
        ax = axes[r, c]
        entries = [
            (sim_solo, "Solo", ":", 0.9),
            (sim_cent, "Centralized", ":", 0.7),
            (sim_heuristic, "Heuristic", "-.", 0.85),
            (sim_rl, "RL", "-", 0.95),
        ]
        for sim, lab, ls, a in entries:
            if sim is None or not sim.history["cov_trace"][i]:
                continue
            ax.plot(sim.history["cov_trace"][i], ls=ls, lw=1.2, alpha=a, label=lab)
        ax.set_yscale("log"); ax.set_title(f"Robot {i}", fontsize=9)
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(fontsize=7)
    for j in range(n, rows * cols):
        r, c = divmod(j, cols)
        fig.delaxes(axes[r, c])
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {output_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Actual-error comparison (RL vs Heuristic vs Centralized vs Solo)
# ──────────────────────────────────────────────────────────────────────────────

def save_error_comparison(entries, err_thresh=5.0):
    """entries: list of (label, sims, color, linestyle) ordered worst→best,
    where `sims` is a single sim OR a list of sims (one per seed) to pool.

    Uses ACTUAL localization error ||x_true - x_hat|| (history['pos_err']),
    produces a headline bar chart + a timing-free error-vs-progress plot, and
    prints a summary. Lower = better everywhere.
    """
    def _as_list(s):
        return s if isinstance(s, (list, tuple)) else [s]

    def _pool_errs(sims):
        vals = []
        for sim in _as_list(sims):
            for i in range(sim.N):
                vals.append(np.asarray(sim.history['pos_err'][i]))
        return np.concatenate(vals) if vals else np.zeros(0)

    def _stats(f):
        if f.size == 0:
            return dict(mean=np.nan, p95=np.nan, mx=np.nan, med=np.nan, frac=np.nan)
        return dict(mean=float(np.mean(f)), p95=float(np.percentile(f, 95)),
                    mx=float(np.max(f)), med=float(np.median(f)),
                    frac=float(np.mean(f > err_thresh) * 100.0))

    stats = [(lab, _stats(_pool_errs(sims)), col) for lab, sims, col, _ in entries]

    # ── Bar chart (mean / p95 / median — max is too outlier-sensitive) ────
    fig, ax = plt.subplots(figsize=(10, 5.5))
    keys = ['mean', 'p95', 'med']
    klab = ['Mean', '95th pct', 'Median']
    xpos = np.arange(len(keys))
    m = len(stats)
    w = 0.8 / m
    for j, (lab, st, col) in enumerate(stats):
        vals = [st[k] for k in keys]
        rects = ax.bar(xpos + (j - (m - 1) / 2) * w, vals, w, label=lab, color=col, alpha=0.9)
        for rect, v in zip(rects, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.5, f"{v:.0f}",
                    ha='center', va='bottom', fontsize=8)
    ax.set_xticks(xpos)
    ax.set_xticklabels(klab)
    ax.set_ylabel('Localization error ||x_true - x_hat|| [m]')
    ax.set_title('Localization drift by policy (lower = better)')
    ax.grid(True, axis='y', alpha=0.3)
    ax.legend(loc='upper left', fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path("fig_error_bars_4way.png"), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"[OK] Saved {out_path('fig_error_bars_4way.png')}")

    # ── Error vs progress (timing-free, binned by x) ──────────────────────
    xbins = np.linspace(-560, 1080, 46)
    xc = 0.5 * (xbins[:-1] + xbins[1:])

    def _err_vs_x(sims):
        xs_all, es_all = [], []
        for sim in _as_list(sims):
            for i in range(sim.N):
                xs_all.append(np.asarray(sim.history['x'][i]))
                es_all.append(np.asarray(sim.history['pos_err'][i]))
        xs = np.concatenate(xs_all); es = np.concatenate(es_all)
        idx = np.digitize(xs, xbins)
        mean = np.full(len(xc), np.nan)
        for b in range(1, len(xbins)):
            v = es[idx == b]
            if v.size:
                mean[b - 1] = np.mean(v)
        return mean

    def _smooth(y, k=3):
        y = np.asarray(y, float); out = y.copy()
        for i in range(len(y)):
            wv = y[max(0, i - k):min(len(y), i + k + 1)]
            wv = wv[np.isfinite(wv)]
            if wv.size:
                out[i] = np.mean(wv)
        return out

    fig2, ax2 = plt.subplots(figsize=(11, 5.5))
    for lab, sims, col, ls in entries:
        ax2.plot(xc, _smooth(_err_vs_x(sims)), ls=ls, lw=2.4, color=col, label=lab)
    ax2.set_xlabel('Progress across arena  (x position) [m]')
    ax2.set_ylabel('Mean localization error [m]  (smoothed)')
    ax2.set_title('Localization error vs. progress — RL / Heuristic / Centralized / Solo')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper left')
    fig2.tight_layout()
    fig2.savefig(out_path("fig_error_vs_progress_4way.png"), dpi=200, bbox_inches='tight')
    plt.close(fig2)
    print(f"[OK] Saved {out_path('fig_error_vs_progress_4way.png')}")

    # ── Error vs time step ────────────────────────────────────────────────
    fig3, ax3 = plt.subplots(figsize=(11, 5.5))
    for lab, sims, col, ls in entries:
        all_errs = []
        for sim in _as_list(sims):
            # sim.history['pos_err'] is N x T
            # mean across robots for this seed
            errs = np.mean(sim.history['pos_err'], axis=0)
            all_errs.append(errs)
        # padding to max length to mean across seeds (if multiple)
        max_len = max(len(e) for e in all_errs)
        padded = np.full((len(all_errs), max_len), np.nan)
        for i, e in enumerate(all_errs):
            padded[i, :len(e)] = e
        mean_time_err = np.nanmean(padded, axis=0)
        ax3.plot(_smooth(mean_time_err, k=10), ls=ls, lw=2.4, color=col, label=lab)
    
    ax3.set_xlabel('Simulation Step')
    ax3.set_ylabel('Mean localization error [m] (smoothed)')
    ax3.set_title('Localization error vs. Time Step')
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc='upper left')
    fig3.tight_layout()
    fig3.savefig(out_path("fig_error_vs_time_4way.png"), dpi=200, bbox_inches='tight')
    plt.close(fig3)
    print(f"[OK] Saved {out_path('fig_error_vs_time_4way.png')}")

    # ── Printed summary ───────────────────────────────────────────────────
    print("\n" + "=" * 88)
    print("LOCALIZATION ERROR SUMMARY   ||x_true - x_hat||  (lower = better)")
    print("=" * 88)
    print(f"{'Policy':<34}{'mean[m]':>11}{'p95[m]':>11}{'median[m]':>11}{'max[m]':>11}{'%time>5m':>12}")
    print("-" * 88)
    for lab, st, _ in stats:
        print(f"{lab:<34}{st['mean']:>11.2f}{st['p95']:>11.2f}{st['med']:>11.2f}{st['mx']:>11.2f}{st['frac']:>12.1f}")
    print("=" * 88)


def log_comparison_to_wandb(sims: Dict[str, list], project: str, run_name: str,
                            model_path: str, extra_config: Optional[dict] = None,
                            artifacts: Optional[list] = None):
    """Log the multi-policy comparison (metrics + figures) as its own W&B run."""
    import wandb

    labels = {
        'solo': 'Solo (no swarm)',
        'cent': 'Centralized (no replan)',
        'heur': 'Heuristic swarm',
        'rl': 'RL (MAPPO)',
        'rl_zeroshot': 'RL (pre-transfer)',
    }

    run = wandb.init(
        project=project, name=run_name, job_type="eval",
        config={"scenario": SCENARIO, "model_path": model_path,
                "n_clusters": len(BIG_ARENA_CONFIG.get("cluster_regions") or [1]),
                **(extra_config or {})},
    )

    rows, summary = [], {}
    for key, sim_list in sims.items():
        if not sim_list:
            continue
        lab = labels.get(key, key)
        errs = np.concatenate([np.asarray(s.history['pos_err']).ravel() for s in sim_list])
        covs = [float(np.mean([np.trace(s.get_cov(i)) for i in range(s.N)])) for s in sim_list]
        goals = [int(sum(s.goal_reached)) for s in sim_list]
        m = dict(
            err_mean=float(np.mean(errs)), err_p95=float(np.percentile(errs, 95)),
            err_max=float(np.max(errs)), cov_mean=float(np.mean(covs)),
            goals_mean=float(np.mean(goals)),
            joins_mean=float(np.mean([s.join_events for s in sim_list])),
            leaves_mean=float(np.mean([s.leave_events for s in sim_list])),
        )
        summary.update({f"compare/{key}/{k}": v for k, v in m.items()})
        rows.append([lab, m['goals_mean'], m['joins_mean'], m['leaves_mean'],
                     m['cov_mean'], m['err_mean'], m['err_p95'], m['err_max']])

    run.log(summary)
    run.log({"comparison_table": wandb.Table(
        columns=["policy", "goals", "joins", "leaves",
                 "mean_cov_trace", "err_mean_m", "err_p95_m", "err_max_m"],
        data=rows)})

    for f in (artifacts or []):
        if os.path.exists(f):
            run.log({f"media/{os.path.splitext(os.path.basename(f))[0]}": wandb.Image(f)}
                    if f.endswith(".png") else
                    {f"media/{os.path.splitext(os.path.basename(f))[0]}": wandb.Video(f)})

    print(f"[OK] Comparison logged to W&B run '{run_name}'")
    run.finish()


# ──────────────────────────────────────────────────────────────────────────────
# EKF mode timing comparison (batch vs sequential)
# ──────────────────────────────────────────────────────────────────────────────

def compare_ekf_modes(n_steps: int = 100, n_envs: int = 4, seed: int = 43, n_trials: int = 3):
    """All-cooperate rollout timing: batch (centralized) vs sequential EKF."""
    from swarm_pettingzoo_env import SwarmParallelEnv

    def _run(sequential: bool):
        envs = [
            SwarmParallelEnv(
                seed=seed + i * 997,
                record_history=False,
                lite_info=True,
                ekf_sequential=sequential,
                **PZ_ENV_CONFIG,
            )
            for i in range(n_envs)
        ]
        obs_dicts = [e.reset()[0] for e in envs]
        for e in envs:
            for k in e._step_prof:
                e._step_prof[k] = 0.0
            for k in e._phys_prof_acc:
                e._phys_prof_acc[k] = 0.0
        t0 = time.perf_counter()
        for _ in range(n_steps):
            for ei, env in enumerate(envs):
                if not env.agents:
                    obs_dicts[ei], _ = env.reset()
                    continue
                acts = {a: 0 for a in env.agents}  # all cooperate → large swarm EKF
                obs_dicts[ei], _, _, _, _ = env.step(acts)
                if not env.agents:
                    obs_dicts[ei], _ = env.reset()
        wall = time.perf_counter() - t0
        step = sum(sum(e._step_prof.values()) for e in envs)
        phys = sum(sum(e._phys_prof_acc.values()) for e in envs)
        ekf = sum(e._phys_prof_acc.get("ekf_swarm", 0.0) for e in envs)
        for e in envs:
            e.close()
        return dict(wall=wall, env_step=step, physics=phys, ekf_swarm=ekf)

    print("=" * 70)
    print(f"EKF MODE COMPARE  n_steps={n_steps}  n_envs={n_envs}  trials={n_trials}")
    print("  (all-cooperate actions -> stresses swarm EKF)")
    print("=" * 70, flush=True)

    results = {}
    for label, seq in (("batch (centralized)", False), ("sequential", True)):
        trials = [_run(seq) for _ in range(n_trials)]
        mean = {k: float(np.mean([t[k] for t in trials])) for k in trials[0]}
        results[label] = mean
        print(
            f"  {label:22s}  wall={mean['wall']:6.2f}s  "
            f"env.step={mean['env_step']:6.2f}s  "
            f"physics={mean['physics']:6.2f}s  "
            f"ekf_swarm={mean['ekf_swarm']:6.2f}s",
            flush=True,
        )

    b = results["batch (centralized)"]
    s = results["sequential"]
    if b["ekf_swarm"] > 1e-9:
        speedup = b["ekf_swarm"] / max(s["ekf_swarm"], 1e-9)
        wall_speedup = b["wall"] / max(s["wall"], 1e-9)
        print("-" * 70, flush=True)
        print(
            f"  Speedup  ekf_swarm={speedup:.2f}x  wall={wall_speedup:.2f}x  "
            f"(sequential vs batch)",
            flush=True,
        )
        print(
            f"  Delta    ekf {b['ekf_swarm'] - s['ekf_swarm']:+.2f}s  "
            f"wall {b['wall'] - s['wall']:+.2f}s",
            flush=True,
        )
    print("=" * 70, flush=True)
    return results


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Train MAPPO on conic arena and compare Solo / Centralized / Heuristic / RL",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--skip-training", action="store_true",
                        help="Skip training, use existing model")
    parser.add_argument("--train-only", action="store_true",
                        help="Only train, don't generate comparison")
    parser.add_argument("--extensive", action="store_true",
                        help="(legacy) domain-randomized training flag")
    parser.add_argument("--model-path", type=str, default=None,
                        help="Path to pre-trained actor model")
    parser.add_argument("--model-dir", type=str, default=None,
                        help="Directory to save trained models")
    parser.add_argument("--timesteps", type=int, default=None,
                        help="Total training timesteps (default: 400k)")
    parser.add_argument("--n-envs", type=int, default=None,
                        help="Parallel envs (default: 4)")
    parser.add_argument("--n-steps", type=int, default=3000,
                        help="Rollout steps per env per update (default: 3000)")
    parser.add_argument("--sim-steps", type=int, default=8000,
                        help="Simulation steps for comparison")
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cuda", "cpu"])
    parser.add_argument("--output", type=str, default="comparison_three_way.gif",
                        help="Output three-way GIF path")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume actor weights from this .pt path")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--n-seeds", type=int, default=3,
                        help="Number of seeds to average the error comparison over")
    parser.add_argument("--mode", type=int, default=0, choices=[0, 1],
                        help="0: static plots only, 1: plots + GIF animations")
    parser.add_argument("--anim-frames", type=int, default=1500,
                        help="Max frames per animation GIF (mode 1)")
    parser.add_argument("--wandb", action="store_true",
                        help="Log training metrics / reward signal to Weights & Biases")
    parser.add_argument("--wandb-project", type=str, default="swarm-mappo",
                        help="W&B project name")
    parser.add_argument("--wandb-name", type=str, default=None,
                        help="W&B run name (auto if omitted)")
    parser.add_argument("--scenario", type=str, default="conic",
                        choices=sorted(SCENARIOS),
                        help="Arena scenario: single conic depot, or two clusters")
    parser.add_argument("--zeroshot-model", type=str, default=None,
                        help="Extra actor to evaluate un-finetuned (transfer baseline)")
    parser.add_argument("--curriculum", action="store_true",
                        help="Train a cluster-3/4 -> random start/goal curriculum for generalization")
    parser.add_argument("--ekf-sequential", action="store_true",
                        help="Use sequential (per-measurement) swarm EKF updates instead of joint batch")
    parser.add_argument("--compare-ekf", action="store_true",
                        help="Benchmark batch vs sequential EKF timing and exit")

    args = parser.parse_args()

    # Curriculum's held-out structured test is the sparse two-cluster arena
    # (unless the user picked a non-default scenario).
    if args.curriculum and args.scenario == "conic":
        args.scenario = "two_cluster_sparse"

    set_scenario(args.scenario)

    import torch
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    if args.compare_ekf:
        compare_ekf_modes(
            n_steps=args.n_steps if args.n_steps != 3000 else 100,
            n_envs=args.n_envs if args.n_envs is not None else 4,
            seed=args.seed,
        )
        return

    diverse = bool(args.extensive)
    timesteps = args.timesteps if args.timesteps is not None else (
        1_800_000 if args.curriculum else 1_200_000)
    n_envs = args.n_envs if args.n_envs is not None else 4
    n_steps = args.n_steps
    if args.curriculum and args.n_steps == 3000:
        n_steps = 500   # more PPO updates per stage (N varies 3→12)
    if args.curriculum:
        default_dir = "./models_curriculum_mix"
        if args.resume is None:
            for cand in ("./models_curriculum_ext/best_actor.pt",
                         "./models_curriculum/best_actor.pt",
                         "./models_two_cluster_sparse/best_actor.pt",
                         "./models_two_cluster/best_actor.pt",
                         "./models_conic_midpeel/best_actor.pt"):
                if os.path.exists(cand):
                    args.resume = cand
                    break
    else:
        default_dir = ("./models_conic_midpeel" if args.scenario == "conic"
                       else f"./models_{args.scenario}")
    model_dir = args.model_dir or default_dir

    # ── Step 1: Training ─────────────────────────────────────────────────
    model_path = args.model_path
    if not args.skip_training:
        train_kw = dict(
            total_timesteps=timesteps,
            n_envs=n_envs,
            n_steps=n_steps,
            seed=args.seed,
            device=device,
            model_dir=model_dir,
            resume_path=args.resume,
            learning_rate=1.5e-4 if args.resume else 3e-4,
            use_wandb=bool(args.wandb),
            wandb_project=args.wandb_project,
            wandb_run_name=args.wandb_name,
            ekf_sequential=bool(args.ekf_sequential),
        )
        if args.curriculum:
            model_path = train_mappo_curriculum(**train_kw)
        else:
            model_path = train_mappo_big_arena(**train_kw, diverse=diverse)

    if args.train_only:
        print("\n[DONE] Training complete.")
        return

    if model_path is None or not os.path.exists(model_path):
        print(f"\n[ERROR] No model found at {model_path}")
        print("  Run training first, or provide --model-path")
        sys.exit(1)

    # ── Step 2: Run four policies over several seeds (conic arena) ───────
    seeds = [args.seed + 7 * k for k in range(args.n_seeds)]
    print(f"\nEvaluating over seeds: {seeds}")
    zs_path = args.zeroshot_model
    sims = {'solo': [], 'cent': [], 'heur': [], 'rl': []}
    if zs_path:
        sims['rl_zeroshot'] = []
    for sd in seeds:
        sims['heur'].append(run_heuristic_sim(n_steps=args.sim_steps, seed=sd))
        sims['rl'].append(run_rl_sim(
            model_path, n_steps=args.sim_steps, seed=sd, device=device,
            ekf_sequential=bool(args.ekf_sequential)))
        if zs_path:
            sims['rl_zeroshot'].append(
                run_rl_sim(zs_path, n_steps=args.sim_steps, seed=sd, device=device,
                           ekf_sequential=bool(args.ekf_sequential)))
        sims['cent'].append(run_centralized_sim(n_steps=args.sim_steps, seed=sd))
        sims['solo'].append(run_solo_sim(n_steps=args.sim_steps, seed=sd))

    # Representative single-seed sims (first seed) for trajectory plots / GIFs
    sim_heuristic, sim_rl = sims['heur'][0], sims['rl'][0]
    sim_centralized, sim_solo = sims['cent'][0], sims['solo'][0]

    # ── 4-way actual-error comparison, pooled over seeds (headline) ──────
    entries = [
        ('Solo (no swarm)',                 sims['solo'], 'C3',   '--'),
        ('Centralized (share, no replan)',  sims['cent'], 'gray', ':'),
        ('Heuristic swarm',                 sims['heur'], 'C2',   '-.'),
        ('RL (MAPPO)',                       sims['rl'],   'C0',   '-'),
    ]
    if zs_path:
        entries.append(('RL (pre-transfer, zero-shot)', sims['rl_zeroshot'], 'C4', '-'))
    save_error_comparison(entries)

    # ── Step 3: Print summary stats ──────────────────────────────────────
    def _mean_cov(sim):
        return float(np.mean([np.trace(sim.get_cov(i)) for i in range(sim.N)]))

    print("\n" + "=" * 100)
    print("FOUR-WAY COMPARISON SUMMARY  (seed 0 representative)")
    print("=" * 100)
    print(f"{'Metric':<28} {'Solo':>12} {'Centralized':>12} {'Heuristic':>12} {'MAPPO (RL)':>12}")
    print("-" * 100)
    print(f"{'Goals reached':28s} {sum(sim_solo.goal_reached):>12d} "
          f"{sum(sim_centralized.goal_reached):>12d} "
          f"{sum(sim_heuristic.goal_reached):>12d} {sum(sim_rl.goal_reached):>12d}")
    print(f"{'Join events':28s} {sim_solo.join_events:>12d} "
          f"{sim_centralized.join_events:>12d} "
          f"{sim_heuristic.join_events:>12d} {sim_rl.join_events:>12d}")
    print(f"{'Leave events':28s} {sim_solo.leave_events:>12d} "
          f"{sim_centralized.leave_events:>12d} "
          f"{sim_heuristic.leave_events:>12d} {sim_rl.leave_events:>12d}")
    print(f"{'Mean cov trace (final)':28s} {_mean_cov(sim_solo):>12.2f} "
          f"{_mean_cov(sim_centralized):>12.2f} "
          f"{_mean_cov(sim_heuristic):>12.2f} {_mean_cov(sim_rl):>12.2f}")
    print("=" * 100)

    # ── Step 4: Animations (mode 1 only) ─────────────────────────────────
    tag = f" [{SCENARIO}]" if ARTIFACT_SUFFIX else ""
    if args.mode == 1:
        n = sim_heuristic.N
        create_sim_animation(
            sim_heuristic, out_path("animation_heuristic.gif"),
            f"Heuristic Swarm ({n} Drones){tag}", max_frames=args.anim_frames,
        )
        create_sim_animation(
            sim_rl, out_path("animation_rl.gif"),
            f"MAPPO Policy ({n} Drones){tag}", max_frames=args.anim_frames,
        )
        create_sim_animation(
            sim_solo, out_path("animation_solo.gif"),
            f"Solo / No Swarm ({n} Drones){tag}", max_frames=args.anim_frames,
        )
        create_three_way_animation(
            sim_heuristic, sim_rl, sim_solo,
            output_path=out_path(args.output), max_frames=args.anim_frames,
        )
    else:
        print("\n[mode 0] Skipping GIF animations (use --mode 1 to enable)")

    # ── Step 5: Static plots ─────────────────────────────────────────────
    n = sim_heuristic.N
    save_trajectory_plot(
        sim_heuristic,
        f"Heuristic Swarm ({n} robots){tag}\nJoins: {sim_heuristic.join_events}, Leaves: {sim_heuristic.leave_events}",
        out_path("fig_trajectories.png"),
    )
    save_trajectory_plot(
        sim_rl,
        f"RL Policy ({n} robots){tag}\nJoins: {sim_rl.join_events}, Leaves: {sim_rl.leave_events}",
        out_path("fig_trajectories_rl.png"),
    )
    save_trajectory_plot(
        sim_centralized,
        f"Centralized / no replan ({n} robots){tag}\nJoins: {sim_centralized.join_events}, Leaves: {sim_centralized.leave_events}",
        out_path("fig_trajectories_centralized.png"),
    )
    save_trajectory_plot(
        sim_solo,
        f"Solo / No Swarm ({n} robots){tag}\nJoins: {sim_solo.join_events}, Leaves: {sim_solo.leave_events}",
        out_path("fig_trajectories_solo.png"),
    )
    save_covariance_comparison_plot(
        sim_heuristic, sim_rl, sim_solo, sim_centralized,
        output_path=out_path("fig_covariance_four_way.png"),
    )

    # ── Step 6: Log the comparison to W&B ────────────────────────────────
    if args.wandb:
        media = [out_path(f) for f in (
            "fig_error_bars_4way.png", "fig_error_vs_progress_4way.png",
            "fig_error_vs_time_4way.png", "fig_covariance_four_way.png",
            "fig_trajectories.png", "fig_trajectories_rl.png",
        )]
        if args.mode == 1:
            media += [out_path("animation_rl.gif"), out_path("animation_heuristic.gif")]
        log_comparison_to_wandb(
            sims,
            project=args.wandb_project,
            run_name=f"{SCENARIO}_compare_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            model_path=model_path,
            extra_config=dict(seeds=seeds, sim_steps=args.sim_steps,
                              zeroshot_model=zs_path or "none"),
            artifacts=media,
        )


if __name__ == "__main__":
    main()
