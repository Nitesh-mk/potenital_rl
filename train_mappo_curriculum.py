"""
Curriculum MAPPO Training Script for PettingZoo Swarm Environment.

Key design decisions
--------------------
* 10 progressively‑harder stages, each with a FIXED environment layout.
  Every parallel worker keeps the same map for the entire stage so the
  centralized critic can converge (no per-episode re-randomization).

* Stage promotion: time-budget per stage (total_hours / n_stages).
  Plateau detection is used as an *early* promotion for stages where the
  policy has clearly learned everything it can.

* n_envs parallel workers per stage: each worker has its own fixed seed
  (= base_seed + worker_rank) giving mild diversity across workers while
  keeping each individual env constant.

Curriculum Stages (10 total, easy → hard)
------------------------------------------
  0: tiny_easy      - 4 robots, 20 lm, short distance        (hard_cap=12k)
  1: easy           - 4 robots, 15 lm, medium-short          (hard_cap=15k)
  2: medium_easy    - 5 robots, 15 lm, medium                (hard_cap=18k)
  3: medium         - 6 robots, 12 lm, medium                (hard_cap=20k)
  4: medium_sparse  - 6 robots, 10 lm, medium                (hard_cap=22k)
  5: sparse         - 6 robots,  8 lm, medium                (hard_cap=25k)
  6: sparse_more    - 7 robots,  8 lm, medium-long           (hard_cap=28k)
  7: sparse_long    - 7 robots,  7 lm, long                  (hard_cap=32k)
  8: hard           - 8 robots,  7 lm, long                  (hard_cap=36k)
  9: hardest        - 8 robots,  6 lm, very long             (hard_cap=40k)

Usage
-----
    python train_mappo_curriculum.py --hours 2 --wandb
    python train_mappo_curriculum.py --hours 0.1          # quick smoke test
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import csv
import time
import argparse
import numpy as np
from datetime import datetime
from typing import Optional, List, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from train_mappo import Actor, Critic, RolloutBuffer, compute_gae, mappo_update
from swarm_pettingzoo_env import SwarmParallelEnv


# ---------------------------------------------------------------------------
# Curriculum Stage Definitions  (FIXED per stage — no intra-stage randomisation)
# ---------------------------------------------------------------------------

CURRICULUM_STAGES = [
    {
        "name": "full_scale_5000m",
        "n_robots": 10,
        "hard_cap": 25000,
        "env_kwargs": {
            "num_landmarks": 30,
            "start_region":    ((-170, -150), (-200, 200)),
            "goal_region":     (( 5000,  5200), (-1600, 1600)),
            "landmark_bounds": ((-150,  5100), (-1850, 1850)),
        },
    },
]


# ---------------------------------------------------------------------------
# Environment factory  — FIXED layout per worker (no intra-stage randomisation)
# ---------------------------------------------------------------------------

def make_stage_env(stage: Dict, seed: int, rank: int) -> SwarmParallelEnv:
    """
    Create an env for *one* worker in a curriculum stage.

    seed + rank gives each worker its own fixed layout.
    The layout is IDENTICAL on every reset() call (no perturbation).
    """
    n   = stage["n_robots"]
    kw  = stage["env_kwargs"].copy()

    return SwarmParallelEnv(
        n_robots=n,
        max_steps=None,          # run until all goals reached
        hard_cap=stage["hard_cap"],
        seed=seed,        # locked identical across all workers to map exclusively to the monitor's exact layout
        w_cov=0.5,
        w_goal=20.0,
        w_switch=0.0,
        max_uncertainty=25.0,
        **kw,
    )


# ---------------------------------------------------------------------------
# Plateau detector
# ---------------------------------------------------------------------------

class PlateauDetector:
    """
    Returns True when the rolling linear slope of episode rewards is flat.
    Used as an *early* trigger to skip to the next stage.
    """
    def __init__(self, window: int = 20, threshold: float = 0.02, patience: int = 8):
        self.window    = window
        self.threshold = threshold
        self.patience  = patience
        self.rewards:  List[float] = []
        self._flat_count = 0
        self.last_slope  = float("nan")

    def push(self, reward: float) -> bool:
        # Only push non-nan rewards
        if np.isnan(reward):
            return False
        self.rewards.append(reward)
        if len(self.rewards) < self.window:
            return False

        recent = np.array(self.rewards[-self.window:], dtype=np.float64)
        # Guard: if all values identical (zero variance) polyfit is ill-conditioned
        if recent.std() < 1e-10:
            self._flat_count += 1
            self.last_slope = 0.0
            return self._flat_count >= self.patience

        x     = np.arange(len(recent), dtype=np.float64)
        slope = float(np.polyfit(x, recent, 1)[0])
        self.last_slope = slope

        std = float(recent.std()) + 1e-8
        if abs(slope) / std < self.threshold:
            self._flat_count += 1
        else:
            self._flat_count = 0

        return self._flat_count >= self.patience

    def reset(self):
        self.rewards.clear()
        self._flat_count = 0
        self.last_slope  = float("nan")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def padded_state(env: SwarmParallelEnv, max_dim: int) -> np.ndarray:
    """Return env.state() zero-padded to max_dim."""
    s = env.state()
    if len(s) < max_dim:
        s = np.concatenate([s, np.zeros(max_dim - len(s), dtype=np.float32)])
    return s


def build_envs(stage: Dict, seed: int, n_envs: int):
    """Spin up n_envs fixed-layout environments for the given stage."""
    envs      = [make_stage_env(stage, seed=seed, rank=i) for i in range(n_envs)]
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


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train_curriculum(
    hours:            float = 2.0,
    n_envs:           int   = 4,
    learning_rate:    float = 5e-4,
    n_steps:          int   = 1024,
    batch_size:       int   = 128,
    n_epochs:         int   = 10,
    gamma:            float = 0.99,
    gae_lambda:       float = 0.95,
    clip_range:       float = 0.2,
    entropy_coef:     float = 0.005,   # start low for binary action space (max H=0.693)
    vf_coef:          float = 0.5,
    seed:             int   = 42,
    log_dir:          str   = "./logs",
    model_dir:        str   = "./models",
    device:           str   = "cpu",
    use_wandb:        bool  = False,
    wandb_project:    str   = "swarm-mappo",
    # Stage time budget: equal slice of total hours per stage
    # Early promotion if plateau detected
    plateau_window:   int   = 20,
    plateau_threshold:float = 0.02,
    plateau_patience: int   = 8,
    **kwargs
):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name  = f"mappo_curriculum_{timestamp}"
    deadline  = time.time() + hours * 3600.0
    n_stages  = len(CURRICULUM_STAGES)
    # Each stage gets an equal slice of the training budget
    secs_per_stage = (hours * 3600.0) / n_stages

    os.makedirs(log_dir,   exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    run_log_dir   = os.path.join(log_dir,   run_name)
    run_model_dir = os.path.join(model_dir, run_name)
    for d in (run_log_dir, run_model_dir):
        os.makedirs(d, exist_ok=True)

    # ---- W&B -----------------------------------------------------------------
    if use_wandb:
        import wandb
        # The W&B API key comes from the WANDB_API_KEY environment variable (or from `wandb login`).
        # Never hard-code it: this file is in a public repository.
        if not os.environ.get("WANDB_API_KEY"):
            print("  W&B: WANDB_API_KEY is not set; using the key saved by `wandb login`, if any.")
        os.environ.pop("WANDB_MODE", None)
        wandb.init(
            project=wandb_project,
            name=run_name,
            config=dict(
                hours=hours, n_envs=n_envs, lr=learning_rate,
                n_steps=n_steps, batch_size=batch_size,
                entropy_coef=entropy_coef, n_stages=n_stages,
                secs_per_stage=secs_per_stage,
            ),
        )
        print(f"  W&B live: {wandb.run.url}")

    print("=" * 70)
    print("MAPPO Curriculum Training  (10 Fixed Stages)")
    print("=" * 70)
    print(f"  Training budget  : {hours:.1f} hours")
    print(f"  Stages           : {n_stages}  ({secs_per_stage/60:.1f} min each)")
    print(f"  Parallel envs    : {n_envs}  (fixed layout per worker)")
    print(f"  Device           : {device}")
    print(f"  Run              : {run_name}")
    print("=" * 70)

    # ---- Probe for network dimensions ----------------------------------------
    probe    = make_stage_env(CURRICULUM_STAGES[0], seed=seed, rank=9999)
    obs_dim  = probe.observation_space("robot_0").shape[0]
    act_dim  = probe.action_space("robot_0").n
    max_agents = max(s["n_robots"] for s in CURRICULUM_STAGES)
    state_dim  = max_agents * 6        # padded global state
    probe.close()
    print(f"\n  obs_dim={obs_dim}  act_dim={act_dim}  state_dim={state_dim}  max_agents={max_agents}\n")

    # ---- Networks (fixed size across all stages) ------------------------------
    actor  = Actor(obs_dim, act_dim).to(device)
    critic = Critic(state_dim).to(device)
    
    if kwargs.get("resume_latest"):
        import glob
        runs = sorted(glob.glob(os.path.join(model_dir, "mappo_curriculum_*")))
        if runs:
            latest_run_path = runs[-1]
            pts = glob.glob(os.path.join(latest_run_path, "*.pt"))
            if pts:
                latest_ckpt = max(pts, key=os.path.getmtime)
                try:
                    actor.load_state_dict(torch.load(latest_ckpt, map_location=device, weights_only=True))
                    print(f"  [RESUME] Successfully restored latest actor weights from: {latest_ckpt}")
                except Exception as e:
                    print(f"  [RESUME] Warn: failed to load latest actor weights: {e}")
                    
            # Check for final saved critic just in case
            final_critic = os.path.join(model_dir, f"{os.path.basename(latest_run_path)}_final_critic.pt")
            if os.path.exists(final_critic):
                try:
                    critic.load_state_dict(torch.load(final_critic, map_location=device, weights_only=True))
                    print(f"  [RESUME] Successfully restored latest critic weights from: {final_critic}")
                except Exception:
                    pass

    actor_opt  = torch.optim.Adam(actor.parameters(),  lr=learning_rate, eps=1e-5)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=learning_rate, eps=1e-5)

    # ---- CSV logging ---------------------------------------------------------
    csv_path = os.path.join(run_log_dir, "training_stats.csv")
    csv_f    = open(csv_path, "w", newline="")
    csv_w    = csv.writer(csv_f)
    csv_w.writerow([
        "wall_time", "total_steps", "stage_idx", "stage_name",
        "ep_reward_mean", "actor_loss", "critic_loss", "entropy_loss",
        "goals_reached_mean", "join_events_mean", "leave_events_mean",
        "reward_slope", "episodes_at_stage", "lr",
    ])
    csv_f.flush()

    # ---- Outer stage loop ----------------------------------------------------
    total_steps  = 0
    update_count = 0
    best_rew     = -float("inf")
    last_wandb_step = 0          # guard: log W&B only every 10k steps

    for stage_idx, stage in enumerate(CURRICULUM_STAGES):
        stage_deadline = min(time.time() + secs_per_stage, deadline)

        print(f"\n>>> Stage {stage_idx}: {stage['name']}  "
              f"({stage['n_robots']} robots, {stage['env_kwargs'].get('num_landmarks','?')} lm, "
              f"hard_cap={stage['hard_cap']:,})")

        # Build fresh fixed-layout envs for this stage
        envs, obs_dicts = build_envs(stage, seed=seed, n_envs=n_envs)
        current_ep_rewards = [0.0] * n_envs

        buf               = RolloutBuffer()
        plateau           = PlateauDetector(plateau_window, plateau_threshold, plateau_patience)
        episodes_at_stage = 0

        ep_rewards_buf  = []
        ep_goals_buf    = []
        ep_joins_buf    = []
        ep_leaves_buf   = []
        cov_norms_buf   = []   # true mean trace(P) per step
        max_cov_buf     = []   # true max  trace(P) per step
        cov_q_buf       = []   # mean cov_q multiplier per step


        # ---- Inner data-collection / update loop -----------------------------
        while time.time() < stage_deadline:
            # Collect n_steps across all envs
            for _step in range(n_steps):
                if time.time() >= stage_deadline:
                    break

                for env_idx, env in enumerate(envs):
                    agents = env.agents
                    if not agents:
                        # Episode ended — reset to SAME fixed layout (no seed arg)
                        obs_dicts[env_idx], _ = env.reset()
                        current_ep_rewards[env_idx] = 0.0
                        continue

                    global_state = padded_state(env, state_dim)

                    actions = {}
                    for agent in agents:
                        obs = obs_dicts[env_idx][agent]
                        o_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                        with torch.no_grad():
                            dist = actor(o_t)
                            a    = dist.sample()
                            lp   = dist.log_prob(a)
                            val  = critic(torch.tensor(global_state, device=device).unsqueeze(0))
                        actions[agent] = int(a.item())
                        buf.add(obs, global_state, int(a.item()),
                                float(lp.item()), 0.0, False, float(val.item()))

                    next_obs, rewards, terms, truncs, infos = env.step(actions)

                    # Collect TRUE (unclipped) trace(P) from info dict
                    if infos:
                        step_info = next((v for v in infos.values() if v), {})
                        cov_traces = step_info.get("cov_traces", [])
                        if cov_traces:
                            cov_norms_buf.append(float(np.mean(cov_traces)))
                            max_cov_buf.append(float(np.max(cov_traces)))
                        cov_qs = step_info.get("cov_qs", [])
                        if cov_qs:
                            cov_q_buf.append(float(np.mean(cov_qs)))

                    agent_list = list(agents)
                    for i_a, agent in enumerate(agent_list):
                        buf_idx = -(len(agent_list) - i_a)
                        buf.rewards[buf_idx] = rewards.get(agent, 0.0)
                        done_flag = terms.get(agent, False) or truncs.get(agent, False)
                        buf.dones[buf_idx]   = done_flag
                        current_ep_rewards[env_idx] += rewards.get(agent, 0.0)

                    obs_dicts[env_idx] = next_obs
                    total_steps += len(agents)

                    # Episode finished
                    if not env.agents:
                        ep_rew = current_ep_rewards[env_idx]
                        ep_rewards_buf.append(ep_rew)
                        current_ep_rewards[env_idx] = 0.0
                        episodes_at_stage += 1

                        if infos:
                            info = next((v for v in infos.values() if v), {})
                            ep_goals_buf.append(info.get("goals_reached", 0))
                            ep_joins_buf.append(info.get("join_events",   0))
                            ep_leaves_buf.append(info.get("leave_events", 0))

                        # Reset to SAME fixed env layout (no seed → uses construction seed)
                        obs_dicts[env_idx], _ = env.reset()
                        current_ep_rewards[env_idx] = 0.0

            # ---- PPO update --------------------------------------------------
            if buf.size() == 0:
                continue

            last_env   = envs[0]
            last_state = padded_state(last_env, state_dim) if last_env.agents else np.zeros(state_dim, dtype=np.float32)
            with torch.no_grad():
                last_val = float(critic(
                    torch.tensor(last_state, dtype=torch.float32, device=device).unsqueeze(0)
                ).item())

            stats = mappo_update(
                actor, critic, actor_opt, critic_opt, buf, last_val,
                gamma=gamma, gae_lambda=gae_lambda, clip_range=clip_range,
                vf_coef=vf_coef, ent_coef=locals().get("current_ent_coef", entropy_coef),
                n_epochs=n_epochs, batch_size=batch_size, device=device,
            )
            buf.clear()
            update_count += 1

            # LR annealing: gentle 0.5 decay over full training budget
            elapsed_frac = (time.time() - (deadline - hours * 3600.0)) / (hours * 3600.0)
            elapsed_frac = min(elapsed_frac, 1.0)
            new_lr = learning_rate * (1.0 - 0.5 * elapsed_frac)
            for pg in actor_opt.param_groups + critic_opt.param_groups:
                pg["lr"] = new_lr

            # Entropy annealing: 0.005 -> 0.001 linearly so policy commits over time
            current_ent_coef = entropy_coef * (1.0 - 0.8 * elapsed_frac)

            # ---- Logging -----------------------------------------------------
            mean_rew    = float(np.mean(ep_rewards_buf[-20:])) if ep_rewards_buf else float("nan")
            mean_goals  = float(np.mean(ep_goals_buf[-20:]))   if ep_goals_buf  else float("nan")
            mean_joins  = float(np.mean(ep_joins_buf[-20:]))   if ep_joins_buf  else float("nan")
            mean_leaves = float(np.mean(ep_leaves_buf[-20:]))  if ep_leaves_buf else float("nan")
            mean_cov    = float(np.mean(cov_norms_buf[-500:])) if cov_norms_buf else float("nan")
            max_cov     = float(np.max(max_cov_buf[-500:]))    if max_cov_buf   else float("nan")
            mean_cov_q  = float(np.mean(cov_q_buf[-500:]))     if cov_q_buf     else float("nan")
            cov_norms_buf.clear()
            max_cov_buf.clear()
            cov_q_buf.clear()

            elapsed_min = (time.time() - (deadline - hours * 3600.0)) / 60.0
            remain_min  = (deadline - time.time()) / 60.0
            stage_remain_min = (stage_deadline - time.time()) / 60.0
            print(f"  [{elapsed_min:6.1f}m | {remain_min:5.1f}m left | stg {stage_remain_min:.1f}m] "
                  f"Stage {stage_idx}({stage['name']}) | "
                  f"steps={total_steps:,} | "
                  f"rew={mean_rew:.2f} | slope={plateau.last_slope:.4f} | "
                  f"G={mean_goals:.1f} J={mean_joins:.0f} L={mean_leaves:.0f} | "
                  f"ent={stats['entropy_loss']:.3f}(coef={current_ent_coef:.4f}) "
                  f"actor={stats['actor_loss']:.4f} critic={stats['critic_loss']:.4f} | "
                  f"lr={new_lr:.2e}")

            wall_t = time.time() - (deadline - hours * 3600.0)
            csv_w.writerow([
                f"{wall_t:.1f}", total_steps, stage_idx, stage["name"],
                f"{mean_rew:.4f}", f"{stats['actor_loss']:.6f}",
                f"{stats['critic_loss']:.6f}", f"{stats['entropy_loss']:.6f}",
                f"{mean_goals:.3f}", f"{mean_joins:.3f}", f"{mean_leaves:.3f}",
                f"{plateau.last_slope:.6f}", episodes_at_stage, f"{new_lr:.6f}",
            ])
            csv_f.flush()

            # W&B — throttled to every 10k steps
            if use_wandb and (total_steps - last_wandb_step) >= 10_000:
                import wandb
                last_wandb_step = total_steps
                log_dict = {
                    "train/ep_reward_mean":   mean_rew,
                    "train/actor_loss":       stats["actor_loss"],
                    "train/critic_loss":      stats["critic_loss"],
                    "train/entropy_loss":     stats["entropy_loss"],
                    "train/goals_reached":    mean_goals,
                    "train/join_events":      mean_joins,
                    "train/leave_events":     mean_leaves,
                    "train/mean_cov_norm":    mean_cov,
                    "train/max_cov_trace":    max_cov,
                    "train/mean_cov_q":       mean_cov_q,
                    "curriculum/stage_idx":   stage_idx,
                    "curriculum/stage_name":  stage["name"],
                    "curriculum/reward_slope": plateau.last_slope,
                    "curriculum/episodes_at_stage": episodes_at_stage,
                    "train/lr":               new_lr,
                    "train/entropy_coef":     current_ent_coef,
                    "train/total_steps":      total_steps,
                }
                # Weight/grad histograms every 50k steps (less overhead)
                if (total_steps - last_wandb_step) < 1_000:   # just logged → check interval
                    pass
                if update_count % 30 == 0:
                    for name, param in actor.named_parameters():
                        if param.requires_grad:
                            log_dict[f"actor_weights/{name}"] = wandb.Histogram(param.data.cpu().numpy())
                            if param.grad is not None:
                                log_dict[f"actor_grads/{name}"] = wandb.Histogram(param.grad.cpu().numpy())
                    for name, param in critic.named_parameters():
                        if param.requires_grad:
                            log_dict[f"critic_weights/{name}"] = wandb.Histogram(param.data.cpu().numpy())
                wandb.log(log_dict, step=total_steps)

            # Save best checkpoint
            if mean_rew > best_rew:
                best_rew  = mean_rew
                best_path = os.path.join(run_model_dir, "best_actor.pt")
                torch.save(actor.state_dict(), best_path)

            # Periodic checkpoint
            if update_count % 50 == 0:
                ckpt = os.path.join(run_model_dir, f"actor_update{update_count:05d}.pt")
                torch.save(actor.state_dict(), ckpt)

            # Early stage promotion if plateau detected
            if plateau.push(mean_rew) and not np.isnan(mean_rew):
                print(f"\n  [Early promote] plateau at stage {stage_idx} "
                      f"(slope={plateau.last_slope:.4f}, {episodes_at_stage} eps)\n")
                break

        # End of stage — save stage checkpoint and move on
        stage_ckpt = os.path.join(run_model_dir, f"actor_stage{stage_idx:02d}.pt")
        torch.save(actor.state_dict(), stage_ckpt)
        print(f"\n  >>> Stage {stage_idx} done. Checkpoint -> {stage_ckpt}")
        close_envs(envs)

        if time.time() >= deadline:
            break

    # ---- Final save ----------------------------------------------------------
    final_actor_path  = os.path.join(model_dir, f"{run_name}_final_actor.pt")
    final_critic_path = os.path.join(model_dir, f"{run_name}_final_critic.pt")
    torch.save(actor.state_dict(),  final_actor_path)
    torch.save(critic.state_dict(), final_critic_path)
    print(f"\nSaved final actor  -> {final_actor_path}")
    print(f"Saved final critic -> {final_critic_path}")
    csv_f.close()

    if use_wandb:
        import wandb
        wandb.finish()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="MAPPO Curriculum Training (10 Fixed Stages)")
    parser.add_argument("--hours",        type=float, default=10.0,  help="Training budget in hours")
    parser.add_argument("--n-envs",       type=int,   default=4,     help="Parallel environments per stage")
    parser.add_argument("--lr",           type=float, default=5e-4,  help="Learning rate")
    parser.add_argument("--n-steps",      type=int,   default=1024,  help="Steps per PPO update")
    parser.add_argument("--batch-size",   type=int,   default=128,   help="Mini-batch size")
    parser.add_argument("--n-epochs",     type=int,   default=10,    help="PPO epochs per update")
    parser.add_argument("--entropy-coef", type=float, default=0.005, help="Entropy bonus coefficient (annealed to 20pct over training)")
    parser.add_argument("--seed",         type=int,   default=42,    help="Random seed")
    parser.add_argument("--log-dir",      type=str,   default="./logs",   help="Log directory")
    parser.add_argument("--model-dir",    type=str,   default="./models", help="Model directory")
    parser.add_argument("--wandb",        action="store_true",            help="Enable W&B logging")
    parser.add_argument("--resume",       action="store_true",            help="Resume starting from the latest trained weights array dynamically")
    parser.add_argument("--wandb-project",type=str,   default="swarm-mappo")
    parser.add_argument("--plateau-window",    type=int,   default=30)
    parser.add_argument("--plateau-patience",  type=int,   default=15)
    parser.add_argument("--plateau-threshold", type=float, default=0.02)
    args = parser.parse_args()

    train_curriculum(
        hours=args.hours,
        n_envs=args.n_envs,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        entropy_coef=args.entropy_coef,
        seed=args.seed,
        log_dir=args.log_dir,
        model_dir=args.model_dir,
        use_wandb=args.wandb,
        wandb_project=args.wandb_project,
        plateau_window=args.plateau_window,
        plateau_patience=args.plateau_patience,
        plateau_threshold=args.plateau_threshold,
        resume_latest=args.resume,
    )


if __name__ == "__main__":
    main()
