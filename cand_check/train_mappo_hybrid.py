"""Hybrid MAPPO: ego image + 6-D vector fused after the CNN.

Curriculum: single depot -> two depot -> fully random (spread) poses.
Default: heuristic behavior cloning, then PPO fine-tune (cov-first reward).

    python train_mappo_hybrid.py --plot-curriculum
    python train_mappo_hybrid.py --train --device cuda --wandb --wandb-name hybrid_bc_ppo
"""
from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from swarm_image_obs import ACTOR_CH, CRITIC_CH
from swarm_pettingzoo_env import SwarmParallelEnv
from train_mappo import compute_gae
from train_mappo_image import NatureEncoder, _ortho
from train_and_compare import (
    TWO_CLUSTER_SPARSE_ARENA_CONFIG,
    _curriculum_physics,
    _make_pz_config,
    _one_cluster_regions,
    _stage_env_kwargs,
    _two_cluster_regions,
)

VEC_ACTOR = 10   # enriched: +swarm_align, frames_in_swarm, n_neighbors, progress
VEC_CRITIC = 12 * 10  # pad to 12 robots

# depot1: tight start blob, goals fanned like the RL trajectory plot (~±550 m).
# depot2 / random: cap at 18 landmarks.
HYBRID_STAGES = [
    dict(name="depot1", n_robots=12, n_clusters=1, frac=0.25,
         layout_mode="fixed", resample_seed=True, cluster_jitter=0.0,
         regions=_one_cluster_regions(0.0, 50, 560), landmark_spacing=280.0,
         max_landmarks=None),
    dict(name="depot2", n_robots=12, n_clusters=2, frac=0.25,
         layout_mode="fixed", resample_seed=True, cluster_jitter=0.0,
         regions=_two_cluster_regions(280.0, 50, 220), landmark_spacing=400.0,
         max_landmarks=18),
    dict(name="random", n_robots=12, n_clusters=1, n_clusters_max=6, frac=0.50,
         layout_mode="spread", resample_seed=True, cluster_jitter=120.0,
         regions=None, landmark_spacing=380.0,
         max_landmarks=18),
]


def _hybrid_kw(base: dict, actor_size: int = 64, critic_size: int = 96) -> dict:
    kw = dict(base)
    kw["obs_kind"] = "hybrid"
    kw["img_actor_size"] = actor_size
    kw["img_critic_size"] = critic_size
    # Very low living cost — avoid racing / early peel for speed.
    kw["w_time"] = 0.01
    kw["w_cov"] = max(float(kw.get("w_cov", 0.8)), 1.0)
    return kw


def heuristic_teacher_action(env: SwarmParallelEnv, robot_idx: int) -> int:
    """Imitate heuristic join/leave: cooperate in swarm, solo on misalignment/near goal."""
    sim = env.sim
    if sim is None or sim.goal_reached[robot_idx]:
        return 1
    d_own = float(np.linalg.norm(sim.x_hat[robot_idx] - sim.final_goals[robot_idx]))
    if d_own < 30.0:
        return 1
    sid = sim.swarm_ids[robot_idx]
    if sid is not None:
        min_stay = int(getattr(sim, "min_frames_in_swarm", 100))
        if sim.frames_in_swarm[robot_idx] >= min_stay:
            mean_dir = sim.get_swarm_mean_dir(sid, exclude_robot=robot_idx)
            my_dir = sim.get_final_dir(robot_idx)
            if float(np.dot(my_dir, mean_dir)) < float(sim.stay_threshold):
                return 1
        return 0
    # Outside a swarm: cooperate so proximity join can fire; solo only late/alone.
    for j in range(sim.N):
        if j == robot_idx or sim.goal_reached[j]:
            continue
        if np.linalg.norm(sim.x_true[robot_idx] - sim.x_true[j]) <= sim.sense_radius:
            return 0
    init_d = max(env._initial_dist[robot_idx], 1.0)
    prog = float(np.clip(1.0 - d_own / init_d, 0.0, 1.0))
    return 1 if prog >= 0.55 else 0


def behavior_clone_hybrid(
    actor: HybridActor,
    stages: list,
    device: str = "cpu",
    episodes_per_stage: int = 8,
    max_steps: int = 4500,
    lr: float = 3e-4,
    seed: int = 43,
):
    """Cross-entropy clone of heuristic cooperate/solo labels into the hybrid actor."""
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    actor.train()
    total_n, total_correct, total_loss = 0, 0, 0.0
    print("\n[BC] Heuristic behavior cloning ...", flush=True)
    for si, stage in enumerate(stages):
        for ep in range(episodes_per_stage):
            ep_seed = seed + 1000 * si + ep
            kw = _hybrid_stage_kw(stage, ep_seed)
            kw["resample_seed"] = False
            kw["layout_mode"] = "fixed" if stage["layout_mode"] != "spread" else stage["layout_mode"]
            if stage["layout_mode"] == "spread":
                kw["layout_mode"] = "spread"
                kw["resample_seed"] = False
            kw["max_steps"] = max_steps
            env = SwarmParallelEnv(seed=ep_seed, **kw)
            obs, _ = env.reset(seed=ep_seed)
            for _t in range(max_steps):
                if not env.agents:
                    break
                agents = list(env.agents)
                imgs, vecs, labels = [], [], []
                actions = {}
                for ag in agents:
                    i = int(ag.split("_")[1])
                    lab = heuristic_teacher_action(env, i)
                    labels.append(lab)
                    imgs.append(obs[ag]["image"])
                    vecs.append(obs[ag]["vec"])
                    actions[ag] = lab
                img_t = torch.as_tensor(np.stack(imgs), device=device)
                vec_t = torch.as_tensor(np.stack(vecs), dtype=torch.float32, device=device)
                y = torch.as_tensor(labels, dtype=torch.int64, device=device)
                dist = actor(img_t, vec_t)
                loss = F.cross_entropy(dist.logits, y)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                opt.step()
                pred = dist.probs.argmax(-1)
                total_correct += int((pred == y).sum().item())
                total_n += len(labels)
                total_loss += float(loss.item()) * len(labels)
                obs, _, _, _, _ = env.step(actions)
                if all(env.sim.goal_reached):
                    break
            env.close()
            if (ep + 1) % max(1, episodes_per_stage // 2) == 0 or ep == 0:
                acc = total_correct / max(total_n, 1)
                print("  [BC] stage=%s ep=%d/%d  acc=%.3f  loss=%.4f  n=%d" % (
                    stage["name"], ep + 1, episodes_per_stage, acc,
                    total_loss / max(total_n, 1), total_n), flush=True)
    acc = total_correct / max(total_n, 1)
    print("[BC] done. accuracy=%.3f over %d labeled actions" % (acc, total_n), flush=True)
    actor.eval()
    return acc


def _hybrid_stage_kw(stage: dict, seed: int) -> dict:
    from swarm_pettingzoo_env import thin_landmarks
    kw = _stage_env_kwargs(stage, seed)
    n = stage.get("max_landmarks")
    if n:
        rng = np.random.default_rng(seed)
        kw["landmark_list"] = thin_landmarks(kw.get("landmark_list") or [], n, rng)
        kw["max_landmarks"] = int(n)
    else:
        kw.pop("max_landmarks", None)
    return _hybrid_kw(kw)


def _pad_vec(v, dim: int = VEC_CRITIC) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).ravel()
    if v.size < dim:
        v = np.concatenate([v, np.zeros(dim - v.size, dtype=np.float32)])
    return v[:dim]


def _img_t(arr, device):
    t = torch.as_tensor(arr, device=device)
    if t.ndim == 3:
        t = t.unsqueeze(0)
    return t


def _vec_t(arr, device):
    t = torch.as_tensor(np.asarray(arr, dtype=np.float32), device=device)
    if t.ndim == 1:
        t = t.unsqueeze(0)
    return t


class HybridActor(nn.Module):
    def __init__(self, img_ch: int = ACTOR_CH, vec_dim: int = VEC_ACTOR, act_dim: int = 2):
        super().__init__()
        self.enc = NatureEncoder(img_ch, 256)
        self.vec = nn.Sequential(
            nn.Linear(vec_dim, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
        )
        self.pi = nn.Linear(256 + 64, act_dim)
        self.vec.apply(lambda m: _ortho(m, gain=np.sqrt(2)))
        _ortho(self.pi, gain=0.01)
        with torch.no_grad():
            self.pi.bias.copy_(torch.tensor([0.35, 0.05]))

    def forward(self, img: torch.Tensor, vec: torch.Tensor) -> Categorical:
        h = torch.cat([self.enc(img), self.vec(vec)], dim=-1)
        return Categorical(logits=self.pi(h))


class HybridCritic(nn.Module):
    def __init__(self, img_ch: int = CRITIC_CH, vec_dim: int = VEC_CRITIC):
        super().__init__()
        self.enc = NatureEncoder(img_ch, 256)
        self.vec = nn.Sequential(
            nn.Linear(vec_dim, 128), nn.Tanh(),
            nn.Linear(128, 64), nn.Tanh(),
        )
        self.v = nn.Linear(256 + 64, 1)
        self.vec.apply(lambda m: _ortho(m, gain=np.sqrt(2)))
        _ortho(self.v, gain=1.0)

    def forward(self, img: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.enc(img), self.vec(vec)], dim=-1)
        return self.v(h).squeeze(-1)


class HybridBuffer:
    def __init__(self):
        self.obs_img, self.obs_vec = [], []
        self.st_img, self.st_vec = [], []
        self.actions, self.log_probs = [], []
        self.rewards, self.dones, self.values = [], [], []

    def add(self, obs_img, obs_vec, st_img, st_vec, action, log_prob, reward, done, value):
        self.obs_img.append(obs_img)
        self.obs_vec.append(obs_vec)
        self.st_img.append(st_img)
        self.st_vec.append(st_vec)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.dones.append(done)
        self.values.append(value)

    def clear(self):
        self.__init__()

    def size(self):
        return len(self.rewards)


def mappo_update_hybrid(
    actor, critic, actor_optim, critic_optim, buf, last_value,
    gamma=0.99, gae_lambda=0.95, clip_range=0.2, vf_coef=0.5,
    ent_coef=0.01, n_epochs=4, batch_size=32, device="cpu", max_grad_norm=0.5,
    bc_actor=None, bc_coef: float = 0.0,
):
    obs_img = np.stack(buf.obs_img, axis=0)
    obs_vec = np.stack(buf.obs_vec, axis=0)
    st_img = np.stack(buf.st_img, axis=0)
    st_vec = np.stack(buf.st_vec, axis=0)
    act_arr = np.array(buf.actions, dtype=np.int64)
    lp_arr = np.array(buf.log_probs, dtype=np.float32)
    val_arr = np.array(buf.values, dtype=np.float32)
    rew_arr = np.clip(np.asarray(buf.rewards, dtype=np.float32), -8.0, 25.0)
    adv_arr = compute_gae(rew_arr.tolist(), buf.dones, buf.values, last_value,
                          gamma, gae_lambda)
    ret_arr = adv_arr + val_arr
    adv_arr = (adv_arr - adv_arr.mean()) / (adv_arr.std() + 1e-8)

    act_t = torch.as_tensor(act_arr, device=device)
    old_lp = torch.as_tensor(lp_arr, device=device)
    adv_t = torch.as_tensor(adv_arr, device=device)
    ret_t = torch.as_tensor(ret_arr, device=device)

    n = len(obs_img)
    actor_losses, critic_losses, ent_losses, bc_losses = [], [], [], []
    approx_kls, clip_fracs, ratios = [], [], []
    a_gnorms, c_gnorms = [], []
    for _ in range(n_epochs):
        indices = np.random.permutation(n)
        for start in range(0, n, batch_size):
            idx = indices[start:start + batch_size]
            img_b = torch.as_tensor(obs_img[idx], device=device)
            vec_b = torch.as_tensor(obs_vec[idx], device=device)
            dist = actor(img_b, vec_b)
            a_b = act_t[idx]
            new_lp = dist.log_prob(a_b)
            ratio = torch.exp(new_lp - old_lp[idx])
            ad_b = adv_t[idx]
            clip1 = ratio * ad_b
            clip2 = torch.clamp(ratio, 1 - clip_range, 1 + clip_range) * ad_b
            actor_loss = -torch.min(clip1, clip2).mean()
            entropy = dist.entropy().mean()
            values_pred = critic(torch.as_tensor(st_img[idx], device=device),
                                 torch.as_tensor(st_vec[idx], device=device))
            critic_loss = F.smooth_l1_loss(values_pred, ret_t[idx])
            bc_loss = torch.zeros((), device=device)
            if bc_actor is not None and bc_coef > 0.0:
                with torch.no_grad():
                    dist_bc = bc_actor(img_b, vec_b)
                # Soft residual: stay near BC prior (no forced coop reward).
                bc_loss = F.kl_div(
                    F.log_softmax(dist.logits, dim=-1),
                    dist_bc.probs.detach(),
                    reduction="batchmean",
                )
            total = (actor_loss - ent_coef * entropy + vf_coef * critic_loss
                     + bc_coef * bc_loss)
            actor_optim.zero_grad()
            critic_optim.zero_grad()
            total.backward()
            a_gn = nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
            c_gn = nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
            actor_optim.step()
            critic_optim.step()
            with torch.no_grad():
                log_ratio = new_lp - old_lp[idx]
                approx_kls.append(float(
                    ((ratio - 1.0) - log_ratio).mean().item()))
                clip_fracs.append(float(
                    ((ratio - 1.0).abs() > clip_range).float().mean().item()))
                ratios.append(float(ratio.mean().item()))
            a_gnorms.append(float(a_gn))
            c_gnorms.append(float(c_gn))
            actor_losses.append(float(actor_loss.item()))
            critic_losses.append(float(critic_loss.item()))
            ent_losses.append(float(entropy.item()))
            bc_losses.append(float(bc_loss.item()))

    # Explained variance of the pre-update value predictions against the GAE
    # returns. 0 means the critic is no better than predicting the mean.
    var_y = float(np.var(ret_arr))
    ev = float("nan") if var_y < 1e-12 else 1.0 - float(np.var(ret_arr - val_arr)) / var_y
    return dict(
        actor_loss=float(np.mean(actor_losses)),
        critic_loss=float(np.mean(critic_losses)),
        entropy_loss=float(np.mean(ent_losses)),
        bc_loss=float(np.mean(bc_losses)) if bc_losses else 0.0,
        explained_var=ev,
        approx_kl=float(np.mean(approx_kls)),
        clip_frac=float(np.mean(clip_fracs)),
        ratio_mean=float(np.mean(ratios)),
        actor_grad_norm=float(np.mean(a_gnorms)),
        critic_grad_norm=float(np.mean(c_gnorms)),
        value_mean=float(val_arr.mean()),
        value_std=float(val_arr.std()),
        return_mean=float(ret_arr.mean()),
        return_std=float(ret_arr.std()),
        adv_std_raw=float(np.std(ret_arr - val_arr)),
        reward_mean=float(rew_arr.mean()),
    )


def plot_curriculum(out_dir: str = "./hybrid_curriculum_layouts", seed: int = 43):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.2), sharex=True, sharey=True)
    summary = []
    for ax, stage in zip(axes, HYBRID_STAGES):
        kw = _hybrid_stage_kw(stage, seed)
        env = SwarmParallelEnv(seed=seed, **{**kw, "resample_seed": False, "max_steps": 5})
        env.reset(seed=seed)
        sim = env.sim
        n_lm = len(sim.landmarks)
        ax.scatter([lm[0] for lm in sim.landmarks], [lm[1] for lm in sim.landmarks],
                   c="0.65", s=18, zorder=1, label="Landmarks (%d)" % n_lm)
        for i in range(sim.N):
            ax.plot(sim.starts[i][0], sim.starts[i][1], "o", color="green", ms=6, zorder=3)
            ax.plot(sim.final_goals[i][0], sim.final_goals[i][1], "*", color="red", ms=10, zorder=3)
            ax.plot([sim.starts[i][0], sim.final_goals[i][0]],
                    [sim.starts[i][1], sim.final_goals[i][1]],
                    color="0.75", lw=0.5, zorder=0)
        ax.plot([], [], "o", color="green", label="Starts")
        ax.plot([], [], "*", color="red", label="Goals")
        ax.set_aspect("equal")
        ax.set_title("%s   N=%d  layout=%s\n%d landmarks  spacing=%.0f m" % (
            stage["name"], stage["n_robots"], stage["layout_mode"],
            n_lm, stage["landmark_spacing"]))
        ax.set_xlabel("X [m]")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)
        summary.append((stage["name"], n_lm, stage["landmark_spacing"], stage["layout_mode"]))
        one = os.path.join(out_dir, "layout_%s.png" % stage["name"])
        fig_i, ax_i = plt.subplots(figsize=(8, 6))
        ax_i.scatter([lm[0] for lm in sim.landmarks], [lm[1] for lm in sim.landmarks],
                     c="0.65", s=22, zorder=1, label="Landmarks (%d)" % n_lm)
        for i in range(sim.N):
            ax_i.plot(sim.starts[i][0], sim.starts[i][1], "o", color="green", ms=7, zorder=3)
            ax_i.plot(sim.final_goals[i][0], sim.final_goals[i][1], "*", color="red", ms=11, zorder=3)
            ax_i.plot([sim.starts[i][0], sim.final_goals[i][0]],
                      [sim.starts[i][1], sim.final_goals[i][1]],
                      color="0.75", lw=0.55, zorder=0)
        ax_i.set_aspect("equal")
        ax_i.set_title("Hybrid curriculum — %s (%d landmarks)" % (stage["name"], n_lm))
        ax_i.set_xlabel("X [m]")
        ax_i.set_ylabel("Y [m]")
        ax_i.grid(True, alpha=0.3)
        ax_i.legend(loc="upper left")
        fig_i.tight_layout()
        fig_i.savefig(one, dpi=160, bbox_inches="tight")
        plt.close(fig_i)
        print("[OK]", one, "landmarks=%d" % n_lm)
        env.close()
    axes[0].set_ylabel("Y [m]")
    fig.suptitle("Hybrid curriculum layouts  (seed=%d, slightly denser landmarks)" % seed, y=1.02)
    fig.tight_layout()
    grid = os.path.join(out_dir, "layout_all_stages.png")
    fig.savefig(grid, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("[OK]", os.path.abspath(grid))
    print("Stage landmark counts:", summary)
    return summary


def train_hybrid(
    total_timesteps: int = 1_200_000,
    n_envs: int = 2,
    n_steps: int = 128,
    batch_size: int = 32,
    n_epochs: int = 4,
    learning_rate: float = 5e-5,
    seed: int = 42,
    model_dir: str = "./models_curriculum_hybrid_bc",
    device: str = "cpu",
    use_wandb: bool = False,
    wandb_project: str = "swarm-mappo",
    wandb_run_name: str = None,
    bc_episodes: int = 10,
    resume_path: str = None,
    bc_coef: float = 0.15,
    start_stage: int = 0,
    ent_coef_start: float = 0.008,
    equal_stages: bool = False,
    mixed_training: bool = False,
):
    os.makedirs(model_dir, exist_ok=True)
    run_name = wandb_run_name or f"hybrid_bc_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    print("=" * 70)
    print("MAPPO Hybrid  (ego image + 6-D vector)  BC -> PPO")
    print("=" * 70)
    active_stages = HYBRID_STAGES[start_stage:]
    if not active_stages:
        raise ValueError("start_stage=%d leaves no curriculum stages" % start_stage)
    stage_fracs = [1.0] * len(active_stages) if equal_stages else [
        float(st["frac"]) for st in active_stages]
    active_frac = sum(stage_fracs)
    print("  Timesteps  : {:,} agent-steps".format(total_timesteps))
    print("  Stages     : %d active (from stage %d)%s" % (
        len(active_stages), start_stage,
        "  [equal budget]" if equal_stages else ""))
    for i, (st, frac) in enumerate(zip(active_stages, stage_fracs), start=start_stage):
        share = frac / max(active_frac, 1e-9)
        print("    %d: %-10s N=%-2d %-7s spacing=%.0f  budget=%.0f%%" % (
            i, st["name"], st["n_robots"], st["layout_mode"],
            st["landmark_spacing"], 100.0 * share))
    print("  Device     : %s" % device)
    print("  Model dir  : %s" % model_dir)
    print("  BC eps/stg : %d" % bc_episodes)
    print("  BC residual: coef=%.3f" % bc_coef)
    print("  Ent start  : %.4f" % ent_coef_start)
    print("  Mixed      : %s" % ("YES — all layouts every update" if mixed_training else "no (sequential)"))
    print("  LR         : %g" % learning_rate)
    print("  w_time     : 0.01 (low)")
    print("  Resume     : %s" % (resume_path or "(BC then PPO from scratch nets)"))
    if device == "cpu":
        print("  NOTE: hybrid CNNs on CPU are slow; --device cuda preferred.")
    print("=" * 70, flush=True)

    wb = None
    if use_wandb:
        import wandb
        wb = wandb.init(
            project=wandb_project, name=run_name,
            config=dict(
                total_timesteps=total_timesteps, n_envs=n_envs, n_steps=n_steps,
                learning_rate=learning_rate, seed=seed, device=device,
                model_dir=model_dir, obs_kind="hybrid", from_scratch=True,
                bc_episodes=bc_episodes, resume_path=resume_path or "",
                bc_coef=bc_coef, w_time=0.01, start_stage=start_stage,
                ent_coef_start=ent_coef_start, equal_stages=equal_stages,
                mixed_training=mixed_training,
                stages=[s["name"] for s in active_stages],
                landmark_spacing=[s["landmark_spacing"] for s in active_stages],
            ),
        )
        print("  W&B run:", wb.url, flush=True)

    actor = HybridActor().to(device)
    critic = HybridCritic().to(device)
    if resume_path and os.path.exists(resume_path):
        actor.load_state_dict(torch.load(resume_path, map_location=device, weights_only=True))
        print("  Loaded actor from", resume_path, flush=True)
    elif bc_episodes > 0:
        behavior_clone_hybrid(
            actor, HYBRID_STAGES, device=device,
            episodes_per_stage=bc_episodes, seed=seed,
        )
        bc_path = os.path.join(model_dir, "bc_actor.pt")
        torch.save(actor.state_dict(), bc_path)
        print("  [OK] Saved BC actor ->", bc_path, flush=True)
    else:
        with torch.no_grad():
            actor.pi.bias.copy_(torch.tensor([0.55, -0.15], device=device))

    # Frozen BC prior for soft residual during PPO (keeps peel timing near teacher).
    bc_actor = None
    if bc_coef > 0.0:
        bc_actor = HybridActor().to(device)
        bc_actor.load_state_dict(actor.state_dict())
        bc_actor.eval()
        for p in bc_actor.parameters():
            p.requires_grad = False
        print("  [OK] Frozen BC residual actor (coef=%.3f)" % bc_coef, flush=True)

    actor_opt = torch.optim.Adam(actor.parameters(), lr=learning_rate, eps=1e-5)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=learning_rate, eps=1e-5)
    zero_img = np.zeros((CRITIC_CH, 96, 96), dtype=np.uint8)
    zero_vec = np.zeros((VEC_CRITIC,), dtype=np.float32)

    def make_envs(stage, base_seed):
        kw = _hybrid_stage_kw(stage, base_seed)
        envs = [SwarmParallelEnv(seed=base_seed + r * 997, **kw) for r in range(n_envs)]
        obs_dicts = [env.reset()[0] for env in envs]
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
            **_hybrid_kw({**kw, "max_steps": max_eval_steps, "resample_seed": False}),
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
                    o = obs_e[ag]
                    dist = actor_net(_img_t(o["image"], device), _vec_t(o["vec"], device))
                    acts[ag] = int(torch.argmax(dist.probs, dim=-1).item())
            obs_e, _, _, _, _ = eval_env.step(acts)
            if all(eval_env.sim.goal_reached):
                finish_step = t + 1
                break
        sim = eval_env.sim
        mean_cov = float(np.mean([np.trace(sim.get_cov(i)) for i in range(sim.N)]))
        n_goals = int(sum(sim.goal_reached))
        leaves = int(sim.leave_events)
        leave_term = 0.25 * min(leaves, 18) - 1.0 * max(0, leaves - 20)
        # Cov-weighted score (finish time secondary) so checkpoints match heuristic goal
        score = 100.0 * n_goals - 2.4 * mean_cov - 0.004 * finish_step + leave_term
        eval_env.close()
        return dict(score=score, finish_step=finish_step, mean_cov=mean_cov,
                    goals=n_goals, leaves=leaves, n_robots=sim.N)

    def gen_eval(actor_net, eval_seed=99):
        from swarm_pettingzoo_env import make_mix_layout, make_spread_layout
        rng = np.random.default_rng(eval_seed)
        mix_reg, mix_lms = make_mix_layout(rng, n=12, landmark_spacing=320.0)
        mix_kw = dict(
            n_robots=12, max_steps=5000, w_cov=0.8, w_goal=12.0, w_time=0.2,
            max_uncertainty=100.0, max_distance=2000.0,
            layout_mode="fixed", resample_seed=False,
            cluster_regions=mix_reg, landmark_list=mix_lms, **_curriculum_physics())
        spr_reg, spr_lms = make_spread_layout(
            np.random.default_rng(eval_seed + 3), n=12, landmark_spacing=300.0)
        spr_kw = dict(
            n_robots=12, max_steps=5000, w_cov=0.8, w_goal=12.0, w_time=0.2,
            max_uncertainty=100.0, max_distance=2000.0,
            layout_mode="fixed", resample_seed=False,
            cluster_regions=spr_reg, landmark_list=spr_lms, **_curriculum_physics())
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
    ent_coef_end = 0.0
    vf_coef = 0.25

    try:
      if mixed_training:
        # ---- MIXED TRAINING: one env per layout, round-robin every step ----
        print("\n>>> Mixed training: all %d layouts every rollout" % len(active_stages),
              flush=True)
        all_envs = []       # list of (stage, env)
        all_obs = []        # obs dict per env
        all_ep_rew = []
        all_ep_len = []
        for si, stage in enumerate(active_stages):
            e, o = make_envs(stage, seed + 17 * si)
            # use one env per layout to keep memory reasonable
            all_envs.append((stage, e[0]))
            all_obs.append(o[0])
            all_ep_rew.append(0.0)
            all_ep_len.append(0)
            if len(e) > 1:
                close_envs(e[1:])
        n_layouts = len(all_envs)
        ep_rewards_buf, ep_lens_buf = [], []
        buf = HybridBuffer()
        rew_part_acc, rew_part_n = {}, 0
        step_rew_acc, step_rew_n = 0.0, 0
        solo_n, act_n = 0, 0

        while total_steps < total_timesteps:
            for _step in range(n_steps):
                layout_idx = _step % n_layouts
                stage, env = all_envs[layout_idx]
                agents = env.agents
                if not agents:
                    all_obs[layout_idx], _ = env.reset()
                    all_ep_rew[layout_idx] = 0.0
                    all_ep_len[layout_idx] = 0
                    continue
                st = env.state()
                st_img, st_vec = st["image"], _pad_vec(st["vec"])
                actions = {}
                for agent in agents:
                    o = all_obs[layout_idx][agent]
                    with torch.no_grad():
                        dist = actor(_img_t(o["image"], device), _vec_t(o["vec"], device))
                        a = dist.sample()
                        lp = dist.log_prob(a)
                        val = critic(_img_t(st_img, device), _vec_t(st_vec, device))
                    ai = int(a.item())
                    actions[agent] = ai
                    if ai == 1:
                        solo_n += 1
                    act_n += 1
                    buf.add(o["image"], o["vec"], st_img, st_vec, ai,
                            float(lp.item()), 0.0, False, float(val.item()))
                next_obs, rewards, terms, truncs, infos = env.step(actions)
                agent_list = list(agents)
                for i_a, agent in enumerate(agent_list):
                    buf_idx = -(len(agent_list) - i_a)
                    buf.rewards[buf_idx] = rewards.get(agent, 0.0)
                    buf.dones[buf_idx] = terms.get(agent, False) or truncs.get(agent, False)
                    all_ep_rew[layout_idx] += rewards.get(agent, 0.0)
                all_ep_len[layout_idx] += 1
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
                all_obs[layout_idx] = next_obs
                total_steps += len(agents)
                if not env.agents:
                    ep_rewards_buf.append(all_ep_rew[layout_idx])
                    ep_lens_buf.append(all_ep_len[layout_idx])
                    all_ep_rew[layout_idx] = 0.0
                    all_ep_len[layout_idx] = 0
                    all_obs[layout_idx], _ = env.reset()

            # bootstrap value from first layout env for GAE
            ref_stage, ref_env = all_envs[0]
            if ref_env.agents:
                st = ref_env.state()
                last_img, last_vec = st["image"], _pad_vec(st["vec"])
            else:
                last_img, last_vec = zero_img, zero_vec
            with torch.no_grad():
                last_val = float(critic(_img_t(last_img, device),
                                        _vec_t(last_vec, device)).item())
            progress = min(total_steps / max(total_timesteps, 1), 1.0)
            ent_coef = ent_coef_start + (ent_coef_end - ent_coef_start) * progress
            cur_bc = float(bc_coef) * (1.0 - 0.7 * progress)
            stats = mappo_update_hybrid(
                actor, critic, actor_opt, critic_opt, buf, last_val,
                n_epochs=n_epochs, batch_size=batch_size, device=device,
                ent_coef=ent_coef, vf_coef=vf_coef,
                bc_actor=bc_actor, bc_coef=cur_bc)
            buf.clear()
            update_count += 1
            new_lr = learning_rate * (1.0 - 0.85 * progress)
            for pg in actor_opt.param_groups + critic_opt.param_groups:
                pg["lr"] = new_lr
            mean_rew_norm = float(np.mean([
                r / max(l, 1) for r, l in zip(ep_rewards_buf[-20:], ep_lens_buf[-20:])
            ])) if ep_rewards_buf and ep_lens_buf else float("nan")
            sps = total_steps / max(time.time() - t_start, 1e-6)
            mean_step_rew = step_rew_acc / max(step_rew_n, 1)
            solo_frac = solo_n / max(act_n, 1)
            print("[%s] mixed  steps=%8s/%s  upd=%4d  step_r=%7.3f  "
                  "ep_r_norm=%7.3f  actor=%.4f  critic=%.3f  solo=%.2f  "
                  "bc=%.3f  sps=%.0f" % (
                      datetime.now().strftime("%H:%M:%S"),
                      format(total_steps, ","), format(total_timesteps, ","),
                      update_count, mean_step_rew, mean_rew_norm,
                      stats["actor_loss"], stats["critic_loss"], solo_frac,
                      stats.get("bc_loss", 0.0), sps),
                  flush=True)
            if wb is not None:
                log = {
                    "train/timesteps": total_steps, "train/update": update_count,
                    "train/actor_loss": stats["actor_loss"],
                    "train/critic_loss": stats["critic_loss"],
                    "train/entropy": stats["entropy_loss"],
                    "train/bc_loss": stats.get("bc_loss", 0.0),
                    "train/bc_coef": cur_bc,
                    "train/entropy_coef": ent_coef, "train/learning_rate": new_lr,
                    "train/mean_step_reward": mean_step_rew,
                    "train/mean_ep_reward_norm": mean_rew_norm,
                    "train/solo_action_frac": solo_frac, "train/sps": sps,
                    "curriculum/stage_name": "mixed",
                }
                if rew_part_n:
                    for k, v in rew_part_acc.items():
                        log["reward/%s" % k] = v / rew_part_n
                wb.log(log, step=total_steps)

            do_eval = (update_count % 24 == 0)
            if do_eval:
                # eval on each layout
                for si, stage in enumerate(active_stages):
                    ev = task_eval(actor, stage, eval_seed=43 + si)
                    print("  [EVAL %s] score=%.1f  finish=%s  cov=%.1f  goals=%d/%d  leaves=%d" % (
                        stage["name"], ev["score"], ev["finish_step"], ev["mean_cov"],
                        ev["goals"], ev["n_robots"], ev["leaves"]), flush=True)
                ev_m, ev_p, ev_s = gen_eval(actor, eval_seed=99 + update_count)
                combo = (0.30 * ev_m["score"] + 0.35 * ev_p["score"]
                         + 0.35 * ev_s["score"])
                print("  [GEN] mix score=%.1f g=%d/12 cov=%.1f | spread score=%.1f "
                      "g=%d/12 cov=%.1f | sparse2cl score=%.1f g=%d/12 cov=%.1f" % (
                          ev_m["score"], ev_m["goals"], ev_m["mean_cov"],
                          ev_p["score"], ev_p["goals"], ev_p["mean_cov"],
                          ev_s["score"], ev_s["goals"], ev_s["mean_cov"]), flush=True)
                if combo > best_gen_score:
                    best_gen_score = combo
                    torch.save(actor.state_dict(), best_model_path)
                    print("  * new best gen_score=%.1f -> %s" % (combo, best_model_path),
                          flush=True)
                if wb is not None:
                    wb.log({
                        "eval_gen/combo": combo,
                        "eval_gen/mix_score": ev_m["score"], "eval_gen/mix_cov": ev_m["mean_cov"],
                        "eval_gen/spread_score": ev_p["score"], "eval_gen/spread_cov": ev_p["mean_cov"],
                        "eval_gen/sparse_score": ev_s["score"], "eval_gen/sparse_cov": ev_s["mean_cov"],
                    }, step=total_steps)
            torch.save(actor.state_dict(), os.path.join(model_dir, "latest_actor.pt"))
        # cleanup mixed envs
        for _, env in all_envs:
            try:
                env.close()
            except Exception:
                pass

      else:
        # ---- SEQUENTIAL CURRICULUM (original) ----
        for rel_idx, stage in enumerate(active_stages):
            stage_idx = start_stage + rel_idx
            n_r = stage["n_robots"]
            budget = max(int(stage_fracs[rel_idx] / active_frac * total_timesteps),
                         8 * n_steps * n_envs * n_r)
            stage_end = total_steps + budget
            print("\n>>> Stage %d: %s  N=%d  layout=%s  budget=%s agent-steps" % (
                stage_idx, stage["name"], n_r, stage["layout_mode"], format(budget, ",")),
                  flush=True)
            envs, obs_dicts = make_envs(stage, seed + 17 * stage_idx)
            current_ep_rewards = [0.0] * n_envs
            current_ep_lens = [0] * n_envs
            ep_rewards_buf, ep_lens_buf = [], []
            buf = HybridBuffer()
            rew_part_acc, rew_part_n = {}, 0
            step_rew_acc, step_rew_n = 0.0, 0
            solo_n, act_n = 0, 0

            while total_steps < stage_end and total_steps < total_timesteps:
                for _step in range(n_steps):
                    for env_idx, env in enumerate(envs):
                        agents = env.agents
                        if not agents:
                            obs_dicts[env_idx], _ = env.reset()
                            current_ep_rewards[env_idx] = 0.0
                            current_ep_lens[env_idx] = 0
                            continue
                        st = env.state()
                        st_img, st_vec = st["image"], _pad_vec(st["vec"])
                        actions = {}
                        for agent in agents:
                            o = obs_dicts[env_idx][agent]
                            with torch.no_grad():
                                dist = actor(_img_t(o["image"], device), _vec_t(o["vec"], device))
                                a = dist.sample()
                                lp = dist.log_prob(a)
                                val = critic(_img_t(st_img, device), _vec_t(st_vec, device))
                            ai = int(a.item())
                            actions[agent] = ai
                            if ai == 1:
                                solo_n += 1
                            act_n += 1
                            buf.add(o["image"], o["vec"], st_img, st_vec, ai,
                                    float(lp.item()), 0.0, False, float(val.item()))
                        next_obs, rewards, terms, truncs, infos = env.step(actions)
                        agent_list = list(agents)
                        for i_a, agent in enumerate(agent_list):
                            buf_idx = -(len(agent_list) - i_a)
                            buf.rewards[buf_idx] = rewards.get(agent, 0.0)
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
                            current_ep_rewards[env_idx] = 0.0
                            current_ep_lens[env_idx] = 0
                            obs_dicts[env_idx], _ = env.reset()

                if envs[0].agents:
                    st = envs[0].state()
                    last_img, last_vec = st["image"], _pad_vec(st["vec"])
                else:
                    last_img, last_vec = zero_img, zero_vec
                with torch.no_grad():
                    last_val = float(critic(_img_t(last_img, device),
                                            _vec_t(last_vec, device)).item())
                progress = min(total_steps / max(total_timesteps, 1), 1.0)
                ent_coef = ent_coef_start + (ent_coef_end - ent_coef_start) * progress
                # Anneal BC residual so PPO can refine late, without early erase.
                cur_bc = float(bc_coef) * (1.0 - 0.7 * progress)
                stats = mappo_update_hybrid(
                    actor, critic, actor_opt, critic_opt, buf, last_val,
                    n_epochs=n_epochs, batch_size=batch_size, device=device,
                    ent_coef=ent_coef, vf_coef=vf_coef,
                    bc_actor=bc_actor, bc_coef=cur_bc)
                buf.clear()
                update_count += 1
                new_lr = learning_rate * (1.0 - 0.85 * progress)
                for pg in actor_opt.param_groups + critic_opt.param_groups:
                    pg["lr"] = new_lr
                mean_rew_norm = float(np.mean([
                    r / max(l, 1) for r, l in zip(ep_rewards_buf[-20:], ep_lens_buf[-20:])
                ])) if ep_rewards_buf and ep_lens_buf else float("nan")
                sps = total_steps / max(time.time() - t_start, 1e-6)
                mean_step_rew = step_rew_acc / max(step_rew_n, 1)
                solo_frac = solo_n / max(act_n, 1)
                print("[%s] stg%d:%s  steps=%8s/%s  upd=%4d  step_r=%7.3f  "
                      "ep_r_norm=%7.3f  actor=%.4f  critic=%.3f  solo=%.2f  "
                      "bc=%.3f  sps=%.0f" % (
                          datetime.now().strftime("%H:%M:%S"), stage_idx, stage["name"],
                          format(total_steps, ","), format(total_timesteps, ","),
                          update_count, mean_step_rew, mean_rew_norm,
                          stats["actor_loss"], stats["critic_loss"], solo_frac,
                          stats.get("bc_loss", 0.0), sps),
                      flush=True)
                if wb is not None:
                    log = {
                        "train/timesteps": total_steps, "train/update": update_count,
                        "train/actor_loss": stats["actor_loss"],
                        "train/critic_loss": stats["critic_loss"],
                        "train/entropy": stats["entropy_loss"],
                        "train/bc_loss": stats.get("bc_loss", 0.0),
                        "train/bc_coef": cur_bc,
                        "train/entropy_coef": ent_coef, "train/learning_rate": new_lr,
                        "train/mean_step_reward": mean_step_rew,
                        "train/mean_ep_reward_norm": mean_rew_norm,
                        "train/solo_action_frac": solo_frac, "train/sps": sps,
                        "curriculum/stage_idx": stage_idx,
                        "curriculum/stage_name": stage["name"],
                        "curriculum/n_robots": n_r,
                    }
                    if rew_part_n:
                        for k, v in rew_part_acc.items():
                            log["reward/%s" % k] = v / rew_part_n
                    wb.log(log, step=total_steps)

                do_eval = (update_count % 8 == 0) or (total_steps >= stage_end)
                if do_eval:
                    ev = task_eval(actor, stage, eval_seed=43 + stage_idx)
                    print("  [EVAL %s] score=%.1f  finish=%s  cov=%.1f  goals=%d/%d  leaves=%d" % (
                        stage["name"], ev["score"], ev["finish_step"], ev["mean_cov"],
                        ev["goals"], ev["n_robots"], ev["leaves"]), flush=True)
                    ev_m, ev_p, ev_s = gen_eval(actor, eval_seed=99 + update_count)
                    # Prefer low-cov generalization; also fold in current-stage cov
                    combo = (0.30 * ev_m["score"] + 0.25 * ev_p["score"]
                             + 0.20 * ev_s["score"] + 0.25 * ev["score"])
                    print("  [GEN] mix score=%.1f g=%d/12 cov=%.1f | spread score=%.1f "
                          "g=%d/12 cov=%.1f | sparse2cl score=%.1f g=%d/12 cov=%.1f" % (
                              ev_m["score"], ev_m["goals"], ev_m["mean_cov"],
                              ev_p["score"], ev_p["goals"], ev_p["mean_cov"],
                              ev_s["score"], ev_s["goals"], ev_s["mean_cov"]), flush=True)
                    if combo > best_gen_score:
                        best_gen_score = combo
                        torch.save(actor.state_dict(), best_model_path)
                        print("  * new best gen_score=%.1f -> %s" % (combo, best_model_path),
                              flush=True)
                    if wb is not None:
                        wb.log({
                            "eval/score": ev["score"], "eval/mean_cov": ev["mean_cov"],
                            "eval/goals": ev["goals"], "eval/leaves": ev["leaves"],
                            "eval/finish_step": ev["finish_step"],
                            "eval_gen/combo": combo,
                            "eval_gen/mix_score": ev_m["score"], "eval_gen/mix_cov": ev_m["mean_cov"],
                            "eval_gen/spread_score": ev_p["score"], "eval_gen/spread_cov": ev_p["mean_cov"],
                            "eval_gen/sparse_score": ev_s["score"], "eval_gen/sparse_cov": ev_s["mean_cov"],
                        }, step=total_steps)
                torch.save(actor.state_dict(), os.path.join(model_dir, "latest_actor.pt"))

            ckpt = os.path.join(model_dir, "actor_stage%02d_%s.pt" % (stage_idx, stage["name"]))
            torch.save(actor.state_dict(), ckpt)
            print("  >>> Stage %d done. Checkpoint -> %s" % (stage_idx, ckpt), flush=True)
            close_envs(envs)

        final_path = os.path.join(model_dir, "final_actor.pt")
        torch.save(actor.state_dict(), final_path)
        print("\n[OK] Saved final actor ->", final_path, flush=True)
        print("[OK] Best gen actor (score=%.1f) -> %s" % (best_gen_score, best_model_path),
              flush=True)
        print("\n[DONE] Hybrid training complete.", flush=True)
        return best_model_path if os.path.exists(best_model_path) else final_path
    finally:
        if wb is not None:
            try:
                import wandb
                wandb.finish()
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser(description="Hybrid image+vector MAPPO")
    parser.add_argument("--plot-curriculum", action="store_true",
                        help="Plot one layout per curriculum stage and exit")
    parser.add_argument("--plot-dir", type=str, default="./hybrid_curriculum_layouts")
    parser.add_argument("--train", action="store_true",
                        help="Start training (BC then PPO) after you approve layouts")
    parser.add_argument("--timesteps", type=int, default=1200000)
    parser.add_argument("--n-envs", type=int, default=2)
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--model-dir", type=str, default="./models_curriculum_hybrid_bc")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="swarm-mappo")
    parser.add_argument("--wandb-name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--bc-episodes", type=int, default=3,
                        help="Heuristic BC episodes per curriculum stage before PPO")
    parser.add_argument("--resume", type=str, default=None,
                        help="Skip BC and load this actor.pt before PPO")
    parser.add_argument("--lr", type=float, default=5e-5,
                        help="PPO learning rate (lower keeps BC prior)")
    parser.add_argument("--bc-coef", type=float, default=0.15,
                        help="KL residual toward frozen BC actor during PPO")
    parser.add_argument("--start-stage", type=int, default=0,
                        help="Skip earlier curriculum stages (2 = random-only)")
    parser.add_argument("--ent-start", type=float, default=0.008,
                        help="Initial PPO entropy coefficient")
    parser.add_argument("--equal-stages", action="store_true",
                        help="Split timesteps evenly across active stages")
    parser.add_argument("--mixed", action="store_true",
                        help="Train on all layouts simultaneously (no forgetting)")
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.plot_curriculum or not args.train:
        plot_curriculum(args.plot_dir, seed=args.seed)
        if not args.train:
            print("\nLayouts written. Re-run with --train after you approve.")
            return

    train_hybrid(
        total_timesteps=args.timesteps, n_envs=args.n_envs, n_steps=args.n_steps,
        batch_size=args.batch_size, seed=args.seed, model_dir=args.model_dir,
        device=device, use_wandb=bool(args.wandb),
        wandb_project=args.wandb_project, wandb_run_name=args.wandb_name,
        bc_episodes=args.bc_episodes, resume_path=args.resume,
        learning_rate=args.lr, bc_coef=args.bc_coef,
        start_stage=args.start_stage, ent_coef_start=args.ent_start,
        equal_stages=bool(args.equal_stages),
        mixed_training=bool(args.mixed),
    )


if __name__ == "__main__":
    main()
