"""Image-MAPPO: ego sensing-disk actor + full-arena critic with robot→goal rays.

This is a separate trainer from train_and_compare.py (6-D vector MAPPO).
The policy still only chooses cooperate vs solo; motion is the heuristic
potential-game controller.

Usage
-----
    python train_mappo_image.py --preview
    python train_mappo_image.py --device cpu --timesteps 400000 --n-envs 2 --wandb --wandb-name image_mix
"""
from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import time
from datetime import datetime
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from swarm_image_obs import ACTOR_CH, CRITIC_CH, image_to_rgb
from swarm_pettingzoo_env import SwarmParallelEnv
from train_mappo import RolloutBuffer, compute_gae
from train_and_compare import (
    CURRICULUM_STAGES,
    TWO_CLUSTER_SPARSE_ARENA_CONFIG,
    _curriculum_physics,
    _make_pz_config,
    _stage_env_kwargs,
)


def _ortho(module: nn.Module, gain: float = 1.0):
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class NatureEncoder(nn.Module):
    """Small CNN; AdaptiveAvgPool so actor (64) and critic (96) can share the body."""

    def __init__(self, in_ch: int, out_dim: int = 256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, 8, stride=4), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, out_dim),
            nn.ReLU(inplace=True),
        )
        self.apply(lambda m: _ortho(m, gain=np.sqrt(2)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != torch.float32:
            x = x.float()
        if x.max() > 1.5:
            x = x / 255.0
        return self.fc(self.conv(x))


class ImageActor(nn.Module):
    def __init__(self, in_ch: int = ACTOR_CH, act_dim: int = 2, hidden: int = 256):
        super().__init__()
        self.enc = NatureEncoder(in_ch, hidden)
        self.pi = nn.Linear(hidden, act_dim)
        _ortho(self.pi, gain=0.01)
        with torch.no_grad():
            self.pi.bias.copy_(torch.tensor([0.35, 0.05]))

    def forward(self, obs: torch.Tensor) -> Categorical:
        return Categorical(logits=self.pi(self.enc(obs)))


class ImageCritic(nn.Module):
    def __init__(self, in_ch: int = CRITIC_CH, hidden: int = 256):
        super().__init__()
        self.enc = NatureEncoder(in_ch, hidden)
        self.v = nn.Linear(hidden, 1)
        _ortho(self.v, gain=1.0)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.v(self.enc(state)).squeeze(-1)


def mappo_update_image(
    actor, critic, actor_optim, critic_optim, buf, last_value,
    gamma=0.99, gae_lambda=0.95, clip_range=0.2, vf_coef=0.5,
    ent_coef=0.01, n_epochs=4, batch_size=32, device="cpu",
    max_grad_norm=0.5,
) -> Dict[str, float]:
    obs_arr = np.stack(buf.obs, axis=0)
    state_arr = np.stack(buf.states, axis=0)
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

    n = len(obs_arr)
    actor_losses, critic_losses, ent_losses = [], [], []
    approx_kls, clip_fracs = [], []
    for _ in range(n_epochs):
        indices = np.random.permutation(n)
        for start in range(0, n, batch_size):
            idx = indices[start:start + batch_size]
            o_b = torch.as_tensor(obs_arr[idx], device=device)
            s_b = torch.as_tensor(state_arr[idx], device=device)
            a_b = act_t[idx]
            ol_b = old_lp[idx]
            ad_b = adv_t[idx]
            re_b = ret_t[idx]

            dist = actor(o_b)
            new_lp = dist.log_prob(a_b)
            ratio = torch.exp(new_lp - ol_b)
            clip1 = ratio * ad_b
            clip2 = torch.clamp(ratio, 1 - clip_range, 1 + clip_range) * ad_b
            actor_loss = -torch.min(clip1, clip2).mean()
            entropy = dist.entropy().mean()
            values_pred = critic(s_b)
            critic_loss = F.smooth_l1_loss(values_pred, re_b)
            total_loss = actor_loss - ent_coef * entropy + vf_coef * critic_loss

            with torch.no_grad():
                log_ratio = new_lp - ol_b
                approx_kl = ((torch.exp(log_ratio) - 1) - log_ratio).mean()
                clip_frac = ((ratio - 1.0).abs() > clip_range).float().mean()

            actor_optim.zero_grad()
            critic_optim.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
            nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
            actor_optim.step()
            critic_optim.step()
            actor_losses.append(float(actor_loss.item()))
            critic_losses.append(float(critic_loss.item()))
            ent_losses.append(float(entropy.item()))
            approx_kls.append(float(approx_kl.item()))
            clip_fracs.append(float(clip_frac.item()))

    y_true = ret_arr
    y_pred = val_arr
    var_y = np.var(y_true)
    explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

    return dict(
        actor_loss=float(np.mean(actor_losses)),
        critic_loss=float(np.mean(critic_losses)),
        entropy_loss=float(np.mean(ent_losses)),
        approx_kl=float(np.mean(approx_kls)),
        clip_frac=float(np.mean(clip_fracs)),
        explained_var=float(explained_var),
    )


def _image_env_kw(base: dict, actor_size: int, critic_size: int) -> dict:
    kw = dict(base)
    kw["obs_kind"] = "image"
    kw["img_actor_size"] = actor_size
    kw["img_critic_size"] = critic_size
    return kw


def _as_nchw(arr, device):
    t = torch.as_tensor(arr, device=device)
    if t.ndim == 3:
        t = t.unsqueeze(0)
    return t


def dump_preview(out_dir: str, seed: int = 43, actor_size: int = 64, critic_size: int = 96):
    """Save RGB previews of critic + a few actor views, then exit."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from swarm_pettingzoo_env import make_mix_layout

    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    regions, lms = make_mix_layout(rng, n=12, landmark_spacing=380.0)
    kw = _image_env_kw(dict(
        n_robots=12, max_steps=50, w_cov=0.8, w_goal=12.0, w_time=0.2,
        max_uncertainty=100.0, max_distance=2000.0,
        layout_mode="fixed", resample_seed=False,
        cluster_regions=regions, landmark_list=lms,
        **_curriculum_physics(),
    ), actor_size, critic_size)
    env = SwarmParallelEnv(seed=seed, **kw)
    obs, _ = env.reset(seed=seed)
    critic_img = env.state()
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(image_to_rgb(critic_img), origin="upper")
    ax.set_title("Critic (red=robots, green=landmarks, blue=goal rays)")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "critic_global.png"), dpi=140)
    plt.close(fig)
    for i in range(min(4, env.n_robots)):
        rgb = image_to_rgb(obs[f"robot_{i}"])
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(rgb, origin="upper")
        ax.set_title("Actor robot_%d (ego, heading up, ring=sense)" % i)
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "actor_robot_%d.png" % i), dpi=140)
        plt.close(fig)
    print("[OK] Wrote previews ->", os.path.abspath(out_dir))
    print("  actor obs", obs["robot_0"].shape, obs["robot_0"].dtype,
          "critic", critic_img.shape, critic_img.dtype)
    env.close()


def train_image_mappo(
    total_timesteps: int = 400_000,
    n_envs: int = 2,
    n_steps: int = 128,
    batch_size: int = 32,
    n_epochs: int = 4,
    learning_rate: float = 2.5e-4,
    seed: int = 42,
    model_dir: str = "./models_curriculum_image",
    device: str = "cpu",
    use_wandb: bool = False,
    wandb_project: str = "swarm-mappo",
    wandb_run_name: str = None,
    actor_size: int = 64,
    critic_size: int = 96,
    resume: str = None,
):
    os.makedirs(model_dir, exist_ok=True)
    run_name = wandb_run_name or f"image_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    print("=" * 70)
    print("MAPPO Image  (ego sensing-disk actor + global critic w/ goal rays)")
    print("=" * 70)
    print(f"  Timesteps  : {total_timesteps:,} agent-steps")
    print(f"  Stages     : {len(CURRICULUM_STAGES)}")
    for i, st in enumerate(CURRICULUM_STAGES):
        print(f"    {i}: {st['name']:<16} N={st['n_robots']:<2} "
              f"{st['layout_mode']:<6}  frac={st['frac']:.2f}")
    print(f"  Parallel   : {n_envs}   n_steps={n_steps}")
    print(f"  Images     : actor {ACTOR_CH}x{actor_size}x{actor_size}  "
          f"critic {CRITIC_CH}x{critic_size}x{critic_size}")
    print(f"  Device     : {device}")
    print(f"  Model dir  : {model_dir}")
    if device == "cpu":
        print("  NOTE: CNNs on CPU are slow; --device cuda is strongly preferred.")
    print("=" * 70, flush=True)

    wb = None
    if use_wandb:
        import wandb
        wb = wandb.init(
            project=wandb_project, name=run_name,
            config=dict(
                total_timesteps=total_timesteps, n_envs=n_envs, n_steps=n_steps,
                learning_rate=learning_rate, seed=seed, device=device,
                model_dir=model_dir, obs_kind="image",
                actor_size=actor_size, critic_size=critic_size,
                stages=[s["name"] for s in CURRICULUM_STAGES],
            ),
        )
        print(f"  W&B run: {wb.url}", flush=True)

    actor = ImageActor(act_dim=2).to(device)
    critic = ImageCritic().to(device)
    if resume and os.path.exists(resume):
        actor.load_state_dict(torch.load(resume, map_location=device, weights_only=True))
        print(f"  [OK] Resumed actor from {resume}")
        critic_path = resume.replace("actor", "critic")
        if os.path.exists(critic_path):
            critic.load_state_dict(torch.load(critic_path, map_location=device, weights_only=True))
            print(f"  [OK] Resumed critic from {critic_path}")

    actor_opt = torch.optim.Adam(actor.parameters(), lr=learning_rate, eps=1e-5)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=learning_rate, eps=1e-5)
    zero_critic = np.zeros((CRITIC_CH, critic_size, critic_size), dtype=np.uint8)

    def make_envs(stage, base_seed):
        kw = _image_env_kw(_stage_env_kwargs(stage, base_seed), actor_size, critic_size)
        envs = [SwarmParallelEnv(seed=base_seed + r * 997, **kw) for r in range(n_envs)]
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
            **_image_env_kw({**kw, "max_steps": max_eval_steps, "resample_seed": False},
                            actor_size, critic_size),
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
                    dist = actor_net(_as_nchw(obs_e[ag], device))
                    acts[ag] = int(torch.argmax(dist.probs, dim=-1).item())
            obs_e, _, _, _, _ = eval_env.step(acts)
            if all(eval_env.sim.goal_reached):
                finish_step = t + 1
                break
        sim = eval_env.sim
        mean_cov = float(np.mean([np.trace(sim.get_cov(i)) for i in range(sim.N)]))
        n_goals = int(sum(sim.goal_reached))
        leaves = int(sim.leave_events)
        leave_term = 0.35 * min(leaves, 22) - 0.8 * max(0, leaves - 24)
        score = 100.0 * n_goals - 0.015 * finish_step - 1.2 * mean_cov + leave_term
        eval_env.close()
        return dict(score=score, finish_step=finish_step, mean_cov=mean_cov,
                    goals=n_goals, leaves=leaves, n_robots=sim.N)

    def gen_eval(actor_net, eval_seed=99):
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
    ent_coef_start, ent_coef_end = 0.02, 0.0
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

            while total_steps < stage_end and total_steps < total_timesteps:
                for _step in range(n_steps):
                    for env_idx, env in enumerate(envs):
                        agents = env.agents
                        if not agents:
                            obs_dicts[env_idx], _ = env.reset()
                            current_ep_rewards[env_idx] = 0.0
                            current_ep_lens[env_idx] = 0
                            continue
                        global_state = env.state()
                        actions = {}
                        for agent in agents:
                            obs_arr = obs_dicts[env_idx][agent]
                            with torch.no_grad():
                                dist = actor(_as_nchw(obs_arr, device))
                                a = dist.sample()
                                lp = dist.log_prob(a)
                                val = critic(_as_nchw(global_state, device))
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

                last_state = envs[0].state() if envs[0].agents else zero_critic
                with torch.no_grad():
                    last_val = float(critic(_as_nchw(last_state, device)).item())

                progress = min(total_steps / max(total_timesteps, 1), 1.0)
                ent_coef = ent_coef_start + (ent_coef_end - ent_coef_start) * progress
                stats = mappo_update_image(
                    actor, critic, actor_opt, critic_opt, buf, last_val,
                    n_epochs=n_epochs, batch_size=batch_size, device=device,
                    ent_coef=ent_coef, vf_coef=vf_coef,
                )
                buf.clear()
                update_count += 1
                new_lr = learning_rate * (1.0 - 0.9 * progress)
                for pg in actor_opt.param_groups + critic_opt.param_groups:
                    pg["lr"] = new_lr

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

                if wb is not None:
                    log = {
                        "train/timesteps": total_steps,
                        "train/update": update_count,
                        "train/actor_loss": stats["actor_loss"],
                        "train/critic_loss": stats["critic_loss"],
                        "train/entropy": stats["entropy_loss"],
                        "train/approx_kl": stats.get("approx_kl", 0.0),
                        "train/clip_fraction": stats.get("clip_frac", 0.0),
                        "train/explained_variance": stats.get("explained_var", 0.0),
                        "train/entropy_coef": ent_coef,
                        "train/learning_rate": new_lr,
                        "train/mean_step_reward": mean_step_rew,
                        "train/mean_ep_reward_norm": mean_rew_norm,
                        "train/solo_action_frac": solo_frac,
                        "train/sps": sps,
                        "curriculum/stage_idx": stage_idx,
                        "curriculum/stage_name": stage["name"],
                        "curriculum/n_robots": n_r,
                    }
                    if rew_part_n:
                        for k, v in rew_part_acc.items():
                            log[f"reward/{k}"] = v / rew_part_n
                    wb.log(log, step=total_steps)

                do_eval = (update_count % 8 == 0) or (total_steps >= stage_end)
                if do_eval:
                    ev = task_eval(actor, stage, eval_seed=43 + stage_idx)
                    print(
                        f"  [EVAL {stage['name']}] score={ev['score']:.1f}  "
                        f"finish={ev['finish_step']}  cov={ev['mean_cov']:.1f}  "
                        f"goals={ev['goals']}/{ev['n_robots']}  leaves={ev['leaves']}",
                        flush=True,
                    )
                    ev_m, ev_p, ev_s = gen_eval(actor, eval_seed=99 + update_count)
                    combo = (0.45 * ev_m["score"] + 0.30 * ev_p["score"]
                             + 0.25 * ev_s["score"])
                    print(
                        f"  [GEN] mix score={ev_m['score']:.1f} g={ev_m['goals']}/12 "
                        f"cov={ev_m['mean_cov']:.1f} | spread score={ev_p['score']:.1f} "
                        f"g={ev_p['goals']}/12 cov={ev_p['mean_cov']:.1f} | "
                        f"sparse2cl score={ev_s['score']:.1f} g={ev_s['goals']}/12 "
                        f"cov={ev_s['mean_cov']:.1f}",
                        flush=True,
                    )
                    if combo > best_gen_score:
                        best_gen_score = combo
                        torch.save(actor.state_dict(), best_model_path)
                        print(f"  * new best gen_score={combo:.1f} -> {best_model_path}",
                              flush=True)
                    if wb is not None:
                        wb.log({
                            "eval/score": ev["score"],
                            "eval/mean_cov": ev["mean_cov"],
                            "eval/goals": ev["goals"],
                            "eval/leaves": ev["leaves"],
                            "eval/finish_step": ev["finish_step"],
                            "eval_gen/combo": combo,
                            "eval_gen/mix_score": ev_m["score"],
                            "eval_gen/mix_cov": ev_m["mean_cov"],
                            "eval_gen/spread_score": ev_p["score"],
                            "eval_gen/spread_cov": ev_p["mean_cov"],
                            "eval_gen/sparse_score": ev_s["score"],
                            "eval_gen/sparse_cov": ev_s["mean_cov"],
                        }, step=total_steps)

                latest = os.path.join(model_dir, "latest_actor.pt")
                torch.save(actor.state_dict(), latest)

            ckpt = os.path.join(model_dir, f"actor_stage{stage_idx:02d}_{stage['name']}.pt")
            torch.save(actor.state_dict(), ckpt)
            print(f"  >>> Stage {stage_idx} done. Checkpoint -> {ckpt}", flush=True)
            close_envs(envs)

        final_path = os.path.join(model_dir, "final_actor.pt")
        torch.save(actor.state_dict(), final_path)
        print(f"\n[OK] Saved final actor -> {final_path}", flush=True)
        print(f"[OK] Best gen actor (score={best_gen_score:.1f}) -> {best_model_path}",
              flush=True)
        print("\n[DONE] Image training complete.", flush=True)
        return best_model_path if os.path.exists(best_model_path) else final_path
    finally:
        if wb is not None:
            try:
                import wandb
                wandb.finish()
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser(description="Image-MAPPO swarm trainer")
    parser.add_argument("--preview", action="store_true",
                        help="Dump critic/actor RGB images and exit")
    parser.add_argument("--preview-dir", type=str, default="./image_obs_preview")
    parser.add_argument("--timesteps", type=int, default=400000)
    parser.add_argument("--n-envs", type=int, default=2)
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--model-dir", type=str, default="./models_curriculum_image")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="swarm-mappo")
    parser.add_argument("--wandb-name", type=str, default=None)
    parser.add_argument("--actor-size", type=int, default=64)
    parser.add_argument("--critic-size", type=int, default=96)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.preview:
        dump_preview(args.preview_dir, seed=args.seed,
                     actor_size=args.actor_size, critic_size=args.critic_size)
        return

    train_image_mappo(
        total_timesteps=args.timesteps,
        n_envs=args.n_envs,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        learning_rate=args.lr,
        seed=args.seed,
        model_dir=args.model_dir,
        device=device,
        use_wandb=bool(args.wandb),
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_name,
        actor_size=args.actor_size,
        critic_size=args.critic_size,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
