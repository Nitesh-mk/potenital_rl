"""
MAPPO Training Script for PettingZoo Swarm Environment.

Self-contained pure-PyTorch MAPPO implementation.
Works with SwarmParallelEnv (PettingZoo Parallel API).

The actor uses only local observations (8-dim, decentralized at execution).
The centralized critic uses env.state() -- the global N x 6 state vector.

Usage
-----
    python train_mappo.py --env default --timesteps 1000000 --n-envs 4
    python train_mappo.py --env domain_random --timesteps 2000000 --wandb
    python train_mappo.py --list-envs
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import csv
import argparse
import numpy as np
from datetime import datetime
from typing import Optional, List, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from pettingzoo_env_registry import make_pz_env, list_pz_envs, ALL_ENV_NAMES


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------

class Actor(nn.Module):
    """Local-observation policy: obs_dim -> hidden -> hidden -> act_dim logits."""
    def __init__(self, obs_dim: int = 8, act_dim: int = 2, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden),  nn.Tanh(),
            nn.Linear(hidden, act_dim),
        )

    def forward(self, obs: torch.Tensor):
        return Categorical(logits=self.net(obs))


class Critic(nn.Module):
    """Centralized value network: Permutation Invariant DeepSet."""
    def __init__(self, state_dim: int, hidden: int = 256):
        super().__init__()
        self.feat_dim = 10
        self.n_robots = state_dim // self.feat_dim
        
        # Applied to each robot independently
        self.phi = nn.Sequential(
            nn.Linear(self.feat_dim, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU()
        )
        
        # Applied to the aggregated set
        self.rho = nn.Sequential(
            nn.Linear(128, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        B = state.shape[0]
        # Reshape (B, 120) -> (B, 12, 10)
        x = state.view(B, self.n_robots, self.feat_dim)
        # Apply phi (B, 12, 128)
        x = self.phi(x)
        # Aggregate across robots (B, 128)
        x = x.mean(dim=1)
        # Output value (B,)
        return self.rho(x).squeeze(-1)


# ---------------------------------------------------------------------------
# Rollout Buffer
# ---------------------------------------------------------------------------

class RolloutBuffer:
    """Stores (obs, state, action, log_prob, reward, done, value) per step."""

    def __init__(self):
        self.obs:       List[np.ndarray] = []
        self.states:    List[np.ndarray] = []
        self.actions:   List[int]        = []
        self.log_probs: List[float]      = []
        self.rewards:   List[float]      = []
        self.dones:     List[bool]       = []
        self.values:    List[float]      = []

    def add(self, obs, state, action, log_prob, reward, done, value):
        self.obs.append(obs)
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.dones.append(done)
        self.values.append(value)

    def clear(self):
        self.__init__()

    def size(self) -> int:
        return len(self.rewards)


# ---------------------------------------------------------------------------
# GAE computation
# ---------------------------------------------------------------------------

def compute_gae(
    rewards: List[float],
    dones:   List[bool],
    values:  List[float],
    last_value: float,
    gamma: float,
    gae_lambda: float,
) -> np.ndarray:
    """Compute Generalized Advantage Estimates."""
    n = len(rewards)
    advantages = np.zeros(n, dtype=np.float32)
    gae = 0.0
    for t in reversed(range(n)):
        next_val = last_value if t == n - 1 else values[t + 1]
        next_done = float(dones[t])
        delta = rewards[t] + gamma * next_val * (1 - next_done) - values[t]
        gae = delta + gamma * gae_lambda * (1 - next_done) * gae
        advantages[t] = gae
    return advantages


# ---------------------------------------------------------------------------
# MAPPO update
# ---------------------------------------------------------------------------

def mappo_update(
    actor:        Actor,
    critic:       Critic,
    actor_optim:  torch.optim.Optimizer,
    critic_optim: torch.optim.Optimizer,
    buf:          RolloutBuffer,
    last_value:   float,
    gamma:        float = 0.99,
    gae_lambda:   float = 0.95,
    clip_range:   float = 0.2,
    vf_coef:      float = 0.5,
    ent_coef:     float = 0.01,
    n_epochs:     int   = 10,
    batch_size:   int   = 64,
    device:       str   = "cpu",
    max_grad_norm: float = 0.5,
) -> Dict[str, float]:
    """Run PPO-style update on the collected rollout buffer."""

    obs_arr    = np.array(buf.obs,       dtype=np.float32)
    state_arr  = np.array(buf.states,    dtype=np.float32)
    act_arr    = np.array(buf.actions,   dtype=np.int64)
    lp_arr     = np.array(buf.log_probs, dtype=np.float32)
    val_arr    = np.array(buf.values,    dtype=np.float32)

    # Clip rewards before GAE — stabilizes critic when dense penalties stack
    rew_arr = np.clip(np.asarray(buf.rewards, dtype=np.float32), -8.0, 25.0)
    adv_arr = compute_gae(rew_arr.tolist(), buf.dones, buf.values, last_value,
                           gamma, gae_lambda)
    ret_arr = adv_arr + val_arr

    # Normalise advantages
    adv_arr = (adv_arr - adv_arr.mean()) / (adv_arr.std() + 1e-8)

    obs_t   = torch.tensor(obs_arr,   device=device)
    state_t = torch.tensor(state_arr, device=device)
    act_t   = torch.tensor(act_arr,   device=device)
    old_lp  = torch.tensor(lp_arr,    device=device)
    adv_t   = torch.tensor(adv_arr,   device=device)
    ret_t   = torch.tensor(ret_arr,   device=device)

    n = len(obs_arr)
    actor_losses, critic_losses, ent_losses = [], [], []
    clip_fractions, ratios = [], []

    for _ in range(n_epochs):
        indices = np.random.permutation(n)
        for start in range(0, n, batch_size):
            idx = indices[start:start + batch_size]
            o_b  = obs_t[idx]
            s_b  = state_t[idx]
            a_b  = act_t[idx]
            ol_b = old_lp[idx]
            ad_b = adv_t[idx]
            re_b = ret_t[idx]

            # Actor loss (PPO clip)
            dist = actor(o_b)
            new_lp = dist.log_prob(a_b)
            ratio = torch.exp(new_lp - ol_b)
            clip1 = ratio * ad_b
            clip2 = torch.clamp(ratio, 1 - clip_range, 1 + clip_range) * ad_b
            actor_loss = -torch.min(clip1, clip2).mean()
            entropy    = dist.entropy().mean()

            with torch.no_grad():
                clip_frac = (torch.abs(ratio - 1.0) > clip_range).float().mean().item()

            # Critic loss (MSE on returns); huber-ish via clip of error
            values_pred = critic(s_b)
            critic_loss = F.smooth_l1_loss(values_pred, re_b)

            total_loss = actor_loss - ent_coef * entropy + vf_coef * critic_loss

            actor_optim.zero_grad()
            critic_optim.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(),  max_grad_norm)
            nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
            actor_optim.step()
            critic_optim.step()

            actor_losses.append(actor_loss.item())
            critic_losses.append(critic_loss.item())
            ent_losses.append(entropy.item())
            clip_fractions.append(clip_frac)
            ratios.append(ratio.mean().item())

    y_pred = val_arr
    y_true = ret_arr
    var_y = np.var(y_true)
    explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

    return {
        "actor_loss":   float(np.mean(actor_losses)),
        "critic_loss":  float(np.mean(critic_losses)),
        "entropy_loss": float(np.mean(ent_losses)),
        "clip_fraction":float(np.mean(clip_fractions)),
        "ratio_mean":   float(np.mean(ratios)),
        "explained_var":float(explained_var),
        "ret_mean":     float(ret_arr.mean()),
        "ret_std":      float(ret_arr.std() + 1e-8),
    }


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def evaluate(env_fn, actor: Actor, device: str, n_episodes: int = 5) -> float:
    """Run deterministic episodes and return mean episode reward."""
    actor.eval()
    rewards = []
    for _ in range(n_episodes):
        env = env_fn()
        obs_dict, _ = env.reset()
        total_r = 0.0
        while env.agents:
            with torch.no_grad():
                acts = {}
                for agent, obs in obs_dict.items():
                    o_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    dist = actor(o_t)
                    acts[agent] = int(dist.probs.argmax(-1).item())
            obs_dict, rew_dict, terms, truncs, _ = env.step(acts)
            total_r += sum(rew_dict.values())
        rewards.append(total_r)
        env.close()
    actor.train()
    return float(np.mean(rewards))


def train(
    env_name: str = "default",
    total_timesteps: int = 1_000_000,
    n_envs: int = 4,
    learning_rate: float = 3e-4,
    n_steps: int = 2048,
    batch_size: int = 64,
    n_epochs: int = 10,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_range: float = 0.2,
    entropy_coef: float = 0.01,
    vf_coef: float = 0.5,
    seed: int = 42,
    log_dir: str = "./logs",
    model_dir: str = "./models",
    device: str = "cpu",
    use_wandb: bool = False,
    wandb_project: str = "swarm-mappo",
    wandb_run_name: Optional[str] = None,
):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name  = wandb_run_name or f"mappo_{env_name}_{timestamp}"

    os.makedirs(log_dir,   exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    if use_wandb:
        import wandb
        # The W&B API key comes from the WANDB_API_KEY environment variable (or from `wandb login`).
        # Never hard-code it: this file is in a public repository.
        if not os.environ.get("WANDB_API_KEY"):
            print("  W&B: WANDB_API_KEY is not set; using the key saved by `wandb login`, if any.")
        wandb.init(project=wandb_project, name=run_name,
                   config=dict(env_name=env_name, total_timesteps=total_timesteps,
                                n_envs=n_envs, lr=learning_rate))
        print(f"  W&B: {wandb.run.get_url()}")

    print("=" * 70)
    print("MAPPO Swarm Training  (PettingZoo + Pure PyTorch)")
    print("=" * 70)
    print(f"  Env        : {env_name}")
    print(f"  Timesteps  : {total_timesteps:,}")
    print(f"  Parallel   : {n_envs}")
    print(f"  Device     : {device}")
    print(f"  Run        : {run_name}")
    print("=" * 70)

    # -- Probe env for dimensions --------------------------------------------
    probe = make_pz_env(env_name, seed=seed, rank=9999)()
    obs_dim   = probe.observation_space("robot_0").shape[0]   # 8
    act_dim   = probe.action_space("robot_0").n               # 2
    state_dim = probe.state_space.shape[0]                    # N*6
    n_agents  = len(probe.possible_agents)
    probe.close()
    print(f"\n  obs_dim={obs_dim}  act_dim={act_dim}  state_dim={state_dim}  n_agents={n_agents}\n")

    # -- Networks ------------------------------------------------------------
    actor  = Actor(obs_dim, act_dim).to(device)
    critic = Critic(state_dim).to(device)
    actor_opt  = torch.optim.Adam(actor.parameters(),  lr=learning_rate, eps=1e-5)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=learning_rate, eps=1e-5)

    # -- Log paths -----------------------------------------------------------
    run_log_dir   = os.path.join(log_dir,   run_name)
    run_model_dir = os.path.join(model_dir, run_name)
    ckpt_dir      = os.path.join(run_model_dir, "checkpoints")
    for d in (run_log_dir, run_model_dir, ckpt_dir):
        os.makedirs(d, exist_ok=True)

    csv_path = os.path.join(run_log_dir, "training_stats.csv")
    csv_f    = open(csv_path, "w", newline="")
    csv_w    = csv.writer(csv_f)
    csv_w.writerow(["timestep", "ep_reward_mean", "actor_loss", "critic_loss", "entropy_loss",
                    "goals_reached_mean", "join_events_mean", "leave_events_mean", "mean_covariance_norm"])
    csv_f.flush()

    # -- Training loop -------------------------------------------------------
    # We spin up n_envs environments, step them synchronously
    envs = [make_pz_env(env_name, seed=seed, rank=i)() for i in range(n_envs)]
    env_fns = [make_pz_env(env_name, seed=seed, rank=i) for i in range(n_envs)]

    obs_dicts  = []
    for env in envs:
        obs, _ = env.reset()
        obs_dicts.append(obs)

    buf = RolloutBuffer()
    total_steps = 0
    update_count = 0
    best_eval_rew = -float("inf")
    ep_rewards_buf = []
    current_ep_rewards = [0.0] * n_envs

    ep_goals_buf = []
    ep_joins_buf = []
    ep_leaves_buf = []
    cov_norms_buf = []

    print(f"CSV stats -> {csv_path}\n")

    try:
        while total_steps < total_timesteps:
            # -- Collect n_steps per env (across all envs synchronously) ----
            for _step in range(n_steps):
                for env_idx, env in enumerate(envs):
                    agents = env.agents
                    if not agents:
                        obs_dicts[env_idx], _ = env.reset()
                        current_ep_rewards[env_idx] = 0.0
                        continue

                    # Get global state for critic
                    global_state = env.state()  # (state_dim,)

                    # Act for each agent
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

                    # Track covariance
                    for agent_obs in next_obs.values():
                        cov_norms_buf.append(agent_obs[0])

                    # Assign rewards and dones to matching buffer positions
                    agent_list_ordered = list(agents)
                    for i_a, agent in enumerate(agent_list_ordered):
                        buf_idx = -(len(agent_list_ordered) - i_a)
                        buf.rewards[buf_idx] = rewards.get(agent, 0.0)
                        buf.dones[buf_idx]   = terms.get(agent, False) or truncs.get(agent, False)
                        current_ep_rewards[env_idx] += rewards.get(agent, 0.0)

                    obs_dicts[env_idx] = next_obs
                    total_steps += len(agents)

                    # If episode finished
                    if not env.agents:
                        ep_rewards_buf.append(current_ep_rewards[env_idx])
                        current_ep_rewards[env_idx] = 0.0
                        
                        # Grab final info from the first agent that terminated
                        if infos:
                            info = list(infos.values())[0]
                            ep_goals_buf.append(info.get("goals_reached", 0))
                            ep_joins_buf.append(info.get("join_events", 0))
                            ep_leaves_buf.append(info.get("leave_events", 0))
                            
                        obs_dicts[env_idx], _ = env.reset()

            # -- Compute bootstrap value for last state ----------------------
            # Use first env's last global state
            last_state = envs[0].state() if envs[0].agents else np.zeros(state_dim, dtype=np.float32)
            with torch.no_grad():
                last_val = float(critic(
                    torch.tensor(last_state, dtype=torch.float32, device=device).unsqueeze(0)
                ).item())

            # -- Update ------------------------------------------------------
            stats = mappo_update(
                actor, critic, actor_opt, critic_opt, buf, last_val,
                gamma=gamma, gae_lambda=gae_lambda, clip_range=clip_range,
                vf_coef=vf_coef, ent_coef=entropy_coef,
                n_epochs=n_epochs, batch_size=batch_size, device=device,
            )
            buf.clear()
            update_count += 1

            # LR annealing
            progress = min(total_steps / total_timesteps, 1.0)
            new_lr = learning_rate * (1.0 - 0.9 * progress)
            for pg in actor_opt.param_groups + critic_opt.param_groups:
                pg["lr"] = new_lr

            mean_rew = float(np.mean(ep_rewards_buf[-20:])) if ep_rewards_buf else float("nan")

            if ep_goals_buf:
                mean_goals = float(np.mean(ep_goals_buf[-20:]))
                mean_joins = float(np.mean(ep_joins_buf[-20:]))
                mean_leaves = float(np.mean(ep_leaves_buf[-20:]))
            else:
                mean_goals = mean_joins = mean_leaves = float("nan")

            if cov_norms_buf:
                mean_cov = float(np.mean(cov_norms_buf))
                cov_norms_buf.clear()
            else:
                mean_cov = float("nan")

            print(f"  step={total_steps:>8,}  ep_rew={mean_rew:>8.2f}  "
                  f"actor_loss={stats['actor_loss']:.4f}  "
                  f"critic_loss={stats['critic_loss']:.4f}  "
                  f"ent={stats['entropy_loss']:.4f}  lr={new_lr:.2e}")

            # CSV log
            csv_w.writerow([total_steps, mean_rew, stats["actor_loss"],
                            stats["critic_loss"], stats["entropy_loss"], 
                            mean_goals, mean_joins, mean_leaves, mean_cov])
            csv_f.flush()

            # W&B log
            if use_wandb:
                import wandb
                wandb.log({
                    "timestep": total_steps, 
                    "train/ep_reward_mean": mean_rew,
                    "train/goals_reached_mean": mean_goals,
                    "train/join_events_mean": mean_joins,
                    "train/leave_events_mean": mean_leaves,
                    "train/mean_covariance_norm": mean_cov,
                    "rollout/actor_loss": stats["actor_loss"],
                    "rollout/critic_loss": stats["critic_loss"],
                    "rollout/entropy_loss": stats["entropy_loss"]
                })

            # -- Eval + checkpoint-------------------------------------------
            if update_count % 10 == 0:
                eval_rew = evaluate(make_pz_env(env_name, seed=seed + 999, rank=0),
                                    actor, device, n_episodes=5)
                print(f"  [EVAL] mean_reward={eval_rew:.2f}")
                if eval_rew > best_eval_rew:
                    best_eval_rew = eval_rew
                    torch.save(actor.state_dict(),  os.path.join(run_model_dir, "best_actor.pt"))
                    torch.save(critic.state_dict(), os.path.join(run_model_dir, "best_critic.pt"))
                    print(f"  [CHECKPOINT] New best saved (rew={best_eval_rew:.2f})")

            if update_count % 50 == 0:
                tag = f"ckpt_{update_count:05d}"
                torch.save(actor.state_dict(),
                           os.path.join(ckpt_dir, f"{tag}_actor.pt"))

    except KeyboardInterrupt:
        print("\nInterrupted -- saving ...")

    # -- Final save ----------------------------------------------------------
    final_actor  = os.path.join(model_dir, f"{run_name}_final_actor.pt")
    final_critic = os.path.join(model_dir, f"{run_name}_final_critic.pt")
    torch.save(actor.state_dict(),  final_actor)
    torch.save(critic.state_dict(), final_critic)
    print(f"\nFinal actor  -> {final_actor}")
    print(f"Final critic -> {final_critic}")

    csv_f.close()

    for env in envs:
        env.close()

    if use_wandb:
        import wandb
        wandb.save(final_actor)
        wandb.finish()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Train MAPPO swarm (PettingZoo + Pure PyTorch)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--env", type=str, default="default", choices=ALL_ENV_NAMES)
    parser.add_argument("--list-envs", action="store_true")
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--n-envs",    type=int, default=4)
    parser.add_argument("--lr",        type=float, default=3e-4)
    parser.add_argument("--seed",      type=int,   default=42)
    parser.add_argument("--device",    type=str,   default="cpu",
                        choices=["auto", "cuda", "cpu"])
    parser.add_argument("--n-steps",   type=int, default=2048)
    parser.add_argument("--batch-size",type=int, default=64)
    parser.add_argument("--n-epochs",  type=int, default=10)
    parser.add_argument("--log-dir",   type=str, default="./logs")
    parser.add_argument("--model-dir", type=str, default="./models")
    parser.add_argument("--wandb",     action="store_true")
    parser.add_argument("--wandb-project", type=str, default="swarm-mappo")
    parser.add_argument("--wandb-name",    type=str, default=None)

    args = parser.parse_args()

    if args.list_envs:
        list_pz_envs()
        return

    import torch as _torch
    device = args.device
    if device == "auto":
        device = "cuda" if _torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    default_ts = {
        "default": 1_000_000, "sparse_long": 2_000_000,
        "sparse_wide": 3_000_000, "sparse_cluttered": 1_500_000,
        "domain_random": 2_000_000, "mixed": 2_000_000, "curriculum": 3_000_000,
    }
    total_ts = args.timesteps or default_ts.get(args.env, 1_000_000)

    train(
        env_name=args.env,
        total_timesteps=total_ts,
        n_envs=args.n_envs,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        seed=args.seed,
        device=device,
        log_dir=args.log_dir,
        model_dir=args.model_dir,
        use_wandb=args.wandb,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_name,
    )


if __name__ == "__main__":
    main()
