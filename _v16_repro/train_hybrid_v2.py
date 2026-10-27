"""Single-depot hybrid MAPPO with the v2 two-stream observation.

Built to answer one question: does the critic actually learn a value function?

Three things differ from train_mappo_hybrid.py / train_and_compare.py:

1. Per-agent GAE. The old rollout pushed one shared `env.state()` into the
   buffer once per agent and then ran compute_gae over the flat interleaved
   list. That gave the critic 12 byte-identical inputs with 12 different
   return targets (unexplainable variance by construction), and compounded
   gamma 24x per real timestep. Here each (env, agent) keeps its own
   trajectory and GAE runs along it.

2. Agent-conditioned critic. The 12x10 global vector is rolled so the queried
   agent's own block comes first, so V(s, i) can differ per agent and match
   that agent's reward. The critic image stays global.

3. The v2 observation (obs_kind="hybrid2"): the critic finally sees the
   landmark field, which _get_vec_state() never contained even though it is
   re-randomized every episode and drives the covariance reward term.

    python train_hybrid_v2.py --train --device cuda --wandb --wandb-name depot1_v2
"""
from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import json
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.distributions import Categorical

from swarm_image_obs_v2 import (
    ACTOR_CH_V2, CRITIC_CH_V2, VEC_ACTOR_V2, ACTOR_VEC_NAMES_V2)
from swarm_pettingzoo_env import SwarmParallelEnv
from train_mappo_hybrid import HybridActor, HybridCritic, _img_t, _vec_t
from train_mappo_image import _ortho
from train_and_compare import _one_cluster_regions, _stage_env_kwargs

N_ROBOTS = 12
FEAT_PER_ROBOT = 12   # pos_x, pos_y, unc, goal_dist, goal_align, mode,
                       # swarm_align, frames_norm, n_nbrs_norm, progress,
                       # t_norm, arrived
VEC_CRITIC_V2 = N_ROBOTS * FEAT_PER_ROBOT


# ---------------------------------------------------------------------------
# MLP-only actor / critic  (no images, 88 % fewer parameters)
# ---------------------------------------------------------------------------
class MLPActor(nn.Module):
    def __init__(self, vec_dim: int = 10, hidden: int = 128, act_dim: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vec_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.pi = nn.Linear(hidden, act_dim)
        self.net.apply(lambda m: _ortho(m, gain=np.sqrt(2)))
        _ortho(self.pi, gain=0.01)
        with torch.no_grad():
            self.pi.bias.copy_(torch.tensor([0.35, 0.05]))

    def forward(self, vec: torch.Tensor) -> Categorical:
        return Categorical(logits=self.pi(self.net(vec)))


class MLPCritic(nn.Module):
    def __init__(self, vec_dim: int = 120, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vec_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.v = nn.Linear(hidden, 1)
        self.net.apply(lambda m: _ortho(m, gain=np.sqrt(2)))
        _ortho(self.v, gain=1.0)

    def forward(self, vec: torch.Tensor) -> torch.Tensor:
        return self.v(self.net(vec)).squeeze(-1)

# Time-averaged mean cov trace of an always-solo policy at dt=1, sense 250
# (measured by probe_arrival_cov.py). The eval-score yardstick.
COV_REF = 420.0

# Single depot: tight start blob, goals fanned out ~+-560 m.
DEPOT1_STAGE = dict(
    name="depot1", n_robots=N_ROBOTS, n_clusters=1, frac=1.0,
    layout_mode="fixed", resample_seed=True, cluster_jitter=0.0,
    regions=_one_cluster_regions(0.0, 50, 560), landmark_spacing=280.0,
)

# The interactive dashboard's defaults, so training and the sim are the same
# experiment. Gains marked (module) are globals inside the controller -- the
# PG law ignores the sim's self.w_info etc. -- so they go through
# interactive_pg_controller.configure(), not the env kwargs.
INTERACTIVE_PG_ENV = dict(
    controller_mode="interactive_pg",
    pg_substeps=10,          # the JS law was tuned for dt~0.1; dt=1 needs substeps
    v_cmd=5.0,
    landmark_sense=60.0,
    join_threshold=0.95,
    stay_threshold=0.70,
)
INTERACTIVE_PG_GAINS = dict(   # module globals
    w_goal=2.5, w_info=0.3, w_coll=1.0, w_threat=5.0,
    r_star=27.0, d_min=10.0,
    eta=0.5, w_max=float(np.radians(25.0)),
    gamma_join=0.95, gamma_stay=0.70,
)


def depot1_kwargs(seed: int, dt: float, sense_radius: float,
                  actor_size: int, critic_size: int, max_steps: int,
                  max_uncertainty: float, w_cov: float,
                  layout_mode: str = "fixed", cluster_jitter: float = 0.0,
                  cov_cost_mode: str = "log",
                  cov_team_frac: float = 0.0,
                  fixed_horizon: bool = False,
                  reward_mode: str = "shaped",
                  controller_mode: str = "legacy",
                  action_hold: str = "adaptive",
                  landmark_spacing: float | None = None,
                  progress_coef: float = 0.05,
                  switch_penalty: float = 0.12,
                  cov_credit: str = "team",
                  switch_on_real_change: bool = False,
                  actor_vec: str = "v2",
                  cov_reward_scale: float = 1.0,
                  goal_bonus: float = 100.0,
                  time_penalty: float = 0.15,
                  stop_cov_at_arrival: bool = False) -> dict:
    stage = dict(DEPOT1_STAGE)
    if landmark_spacing is not None:
        stage["landmark_spacing"] = float(landmark_spacing)
    stage["layout_mode"] = str(layout_mode)
    stage["cluster_jitter"] = float(cluster_jitter)
    kw = _stage_env_kwargs(stage, seed)
    # layout_mode="jitter" makes reset() resample the depot/goal corridors and
    # regenerate the landmark field every episode. Every run so far was
    # "fixed", i.e. one frozen landmark layout, so the critic image had no
    # variation to explain and the landmark hypothesis went untested.
    kw["layout_mode"] = str(layout_mode)
    kw["cluster_jitter"] = float(cluster_jitter)
    kw["cov_cost_mode"] = str(cov_cost_mode)
    kw["cov_team_frac"] = float(cov_team_frac)
    kw["fixed_horizon"] = bool(fixed_horizon)
    kw["reward_mode"] = str(reward_mode)
    kw["cov_ref"] = float(COV_REF)
    kw["obs_kind"] = "hybrid2"
    kw["img_actor_size"] = int(actor_size)
    kw["img_critic_size"] = int(critic_size)
    kw["dt"] = float(dt)
    kw["sense_radius"] = float(sense_radius)
    kw["max_steps"] = int(max_steps)
    kw["action_hold"] = str(action_hold)
    kw["progress_coef"] = float(progress_coef)
    kw["switch_penalty"] = float(switch_penalty)
    kw["cov_credit"] = str(cov_credit)
    kw["switch_on_real_change"] = bool(switch_on_real_change)
    kw["actor_vec"] = str(actor_vec)
    kw["cov_reward_scale"] = float(cov_reward_scale)
    kw["goal_bonus"] = float(goal_bonus)
    kw["time_penalty"] = float(time_penalty)
    kw["stop_cov_at_arrival"] = bool(stop_cov_at_arrival)
    if controller_mode == "interactive_pg":
        kw.update(INTERACTIVE_PG_ENV)
        kw["pg_dt"] = float(dt)
        kw["pg_v_cmd"] = float(INTERACTIVE_PG_ENV["v_cmd"])
        kw["pg_sense_radius"] = float(sense_radius)
        # eta/max_turn are legacy-controller knobs; the PG law reads its own
        # module globals, so setting them here would only be misleading.
        kw.pop("eta", None)
        kw.pop("max_turn", None)
    else:
        # dt=1 motion: user-tuned (max_turn restored to 15 deg/s; eta = 2x the
        # previous 0.0875 retune).
        kw["eta"] = 0.175
        kw["max_turn"] = float(np.deg2rad(15.0))
    # dt=1.0 grows covariance ~10x faster than the dt=0.1 config, so the
    # normalizer has to move with it or cov_norm clips at 1.0 and the reward
    # stops responding to localization quality entirely.
    kw["max_uncertainty"] = float(max_uncertainty)
    # r_cov = -0.22 * w_cov * log1p(trace) / 5. The log1p crushes the dynamic
    # range, so at the stock w_cov=0.8 a 2x covariance improvement is worth
    # ~0.03/step against an r_progress of ~2.8 -- the policy correctly ignores
    # it and races to the goal solo.
    kw["w_cov"] = float(w_cov)
    return kw


def roll_state(vec: np.ndarray, agent_i: int) -> np.ndarray:
    """Put agent_i's own feature block first so V can be agent-specific."""
    n_feat = vec.shape[0] // N_ROBOTS
    return np.roll(vec.reshape(N_ROBOTS, n_feat), -agent_i, axis=0).ravel()


class V2Buffer:
    """Stores critic images once per env-step and indexes into them, so 12
    agents sharing a state cost one image instead of twelve.

    When *mlp_only* is True the image lists are unused and skipped entirely,
    saving memory and the image-stacking cost in the update.
    """

    def __init__(self, mlp_only: bool = False):
        self.mlp_only = mlp_only
        self.obs_img, self.obs_vec = [], []
        self.st_img = []          # unique critic images, one per env-step
        self.st_idx, self.st_vec = [], []
        self.actions, self.logp = [], []
        self.rew, self.done, self.val = [], [], []
        self.dec_mask = []        # True if this sample's action was live
        self.traj = {}            # (env_idx, agent_i) -> [sample indices]

    def push_state(self, img=None) -> int:
        if self.mlp_only:
            return -1
        self.st_img.append(img)
        return len(self.st_img) - 1

    def add(self, key, obs_img, obs_vec, st_idx, st_vec, action, logp, value,
            decision=True):
        i = len(self.rew)
        if not self.mlp_only:
            self.obs_img.append(obs_img)
            self.st_idx.append(st_idx)
        self.obs_vec.append(obs_vec)
        self.st_vec.append(st_vec)
        self.actions.append(action)
        self.logp.append(logp)
        self.val.append(value)
        self.rew.append(0.0)
        self.done.append(False)
        self.dec_mask.append(bool(decision))
        self.traj.setdefault(key, []).append(i)
        return i

    def size(self):
        return len(self.rew)


def gae_per_agent(buf: V2Buffer, last_vals: dict, gamma: float, lam: float):
    """GAE walked along each agent's own trajectory, not the interleaved list."""
    n = buf.size()
    adv = np.zeros(n, dtype=np.float32)
    for key, idxs in buf.traj.items():
        g = 0.0
        lv = float(last_vals.get(key, 0.0))
        for k in reversed(range(len(idxs))):
            t = idxs[k]
            nxt = lv if k == len(idxs) - 1 else buf.val[idxs[k + 1]]
            d = 1.0 if buf.done[t] else 0.0
            delta = buf.rew[t] + gamma * nxt * (1.0 - d) - buf.val[t]
            g = delta + gamma * lam * (1.0 - d) * g
            adv[t] = g
    return adv


def within_step_target_std(buf: V2Buffer, ret: np.ndarray) -> float:
    """Mean std of returns among agents sharing one critic state. This is the
    part of the target the centralized critic could never explain before the
    state was made agent-specific; it should now be small relative to the
    overall return std."""
    groups = {}
    for i, s in enumerate(buf.st_idx):
        groups.setdefault(s, []).append(ret[i])
    stds = [float(np.std(v)) for v in groups.values() if len(v) > 1]
    return float(np.mean(stds)) if stds else 0.0


def mappo_update_v2(actor, critic, a_opt, c_opt, buf, last_vals,
                    gamma=0.99, lam=0.95, clip_range=0.2, vf_coef=0.5,
                    ent_coef=0.01, n_epochs=4, batch_size=256,
                    device="cpu", max_grad_norm=0.5, mlp_only=False):
    mlp_only = mlp_only or buf.mlp_only
    obs_vec = np.stack(buf.obs_vec, 0).astype(np.float32)
    st_vec = np.stack(buf.st_vec, 0).astype(np.float32)
    act = np.asarray(buf.actions, dtype=np.int64)
    old_lp = np.asarray(buf.logp, dtype=np.float32)
    val = np.asarray(buf.val, dtype=np.float32)
    dec_mask = np.asarray(buf.dec_mask, dtype=np.float32)
    if not mlp_only:
        obs_img = np.stack(buf.obs_img, 0)
        st_img_all = np.stack(buf.st_img, 0)
        st_idx = np.asarray(buf.st_idx, dtype=np.int64)

    adv = gae_per_agent(buf, last_vals, gamma, lam)
    ret = adv + val
    adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)

    act_t = torch.as_tensor(act, device=device)
    olp_t = torch.as_tensor(old_lp, device=device)
    adv_t = torch.as_tensor(adv_n, device=device)
    ret_t = torch.as_tensor(ret, device=device)
    mask_t = torch.as_tensor(dec_mask, device=device)

    n = len(act)
    n_live = max(int(dec_mask.sum()), 1)
    a_losses, c_losses, ents, kls, cfs, rats, agn, cgn = [], [], [], [], [], [], [], []
    for _ in range(n_epochs):
        for start in range(0, n, batch_size):
            idx = np.random.permutation(n)[start:start + batch_size]
            if len(idx) < 2:
                continue
            vec_b = torch.as_tensor(obs_vec[idx], device=device)
            if mlp_only:
                dist = actor(vec_b)
            else:
                img_b = torch.as_tensor(obs_img[idx], device=device)
                dist = actor(img_b, vec_b)
            new_lp = dist.log_prob(act_t[idx])
            ratio = torch.exp(new_lp - olp_t[idx])
            ad = adv_t[idx]
            m = mask_t[idx]
            # Actor loss: only decision-steps carry gradient. Non-decision
            # steps (where the cooldown held the previous choice and the
            # actor's output was discarded) are zeroed so they do not push
            # the policy toward noise.
            surr = -torch.min(
                ratio * ad,
                torch.clamp(ratio, 1 - clip_range, 1 + clip_range) * ad)
            a_loss = (surr * m).sum() / m.sum().clamp(min=1)
            ent = dist.entropy().mean()

            # Critic loss: train on ALL steps (the value function must
            # predict returns regardless of whether the action mattered).
            sv_b = torch.as_tensor(st_vec[idx], device=device)
            if mlp_only:
                v_pred = critic(sv_b)
            else:
                v_pred = critic(
                    torch.as_tensor(st_img_all[st_idx[idx]], device=device),
                    sv_b)
            c_loss = F.smooth_l1_loss(v_pred, ret_t[idx])

            total = a_loss - ent_coef * ent + vf_coef * c_loss
            a_opt.zero_grad()
            c_opt.zero_grad()
            total.backward()
            agn.append(float(nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)))
            cgn.append(float(nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)))
            a_opt.step()
            c_opt.step()
            with torch.no_grad():
                lr_ = new_lp - olp_t[idx]
                kls.append(float(((ratio - 1.0) - lr_).mean().item()))
                cfs.append(float(((ratio - 1.0).abs() > clip_range).float().mean().item()))
                rats.append(float(ratio.mean().item()))
            a_losses.append(float(a_loss.item()))
            c_losses.append(float(c_loss.item()))
            ents.append(float(ent.item()))

    var_y = float(np.var(ret))
    ev = float("nan") if var_y < 1e-12 else 1.0 - float(np.var(ret - val)) / var_y
    return dict(
        actor_loss=float(np.mean(a_losses)), critic_loss=float(np.mean(c_losses)),
        entropy=float(np.mean(ents)), explained_var=ev,
        approx_kl=float(np.mean(kls)), clip_frac=float(np.mean(cfs)),
        ratio_mean=float(np.mean(rats)),
        actor_grad_norm=float(np.mean(agn)), critic_grad_norm=float(np.mean(cgn)),
        value_mean=float(val.mean()), value_std=float(val.std()),
        return_mean=float(ret.mean()), return_std=float(ret.std()),
        adv_mean_raw=float(adv.mean()), adv_std_raw=float(adv.std()),
        reward_mean=float(np.mean(buf.rew)),
        within_step_target_std=within_step_target_std(buf, ret),
        decision_frac=float(dec_mask.mean()),
    )


class _ConstantActor:
    """Quacks like HybridActor / MLPActor so task_eval's argmax picks `action`.

    Accepts both (img, vec) and (vec,) calling conventions.
    """

    def __init__(self, action):
        self.action = int(action)

    def __call__(self, *args):
        vec = args[-1]
        p = torch.zeros(vec.shape[0], 2)
        p[:, self.action] = 1.0
        return torch.distributions.Categorical(probs=p)


def _pinned_layout_kw(kw: dict) -> dict:
    """Eval overrides that pin the map without changing its family.

    Forcing layout_mode="fixed" would score a cone-trained policy on the
    cluster-corridor field it never saw. For "conic" the mode is kept and only
    resample_seed is dropped, which makes _sample_layout deterministic in
    eval_seed -- same cone every eval, still a cone.
    """
    if kw.get("layout_mode") == "conic":
        return {"resample_seed": False}
    return {"resample_seed": False, "layout_mode": "fixed", "cluster_jitter": 0.0}


def _eval_maps(eval_seed, map_seeds):
    """Map seeds to average an eval over.

    A single pinned map is a sample of size one from the training
    distribution, and measurement showed the spread across maps (sd ~140
    score) swamps the differences we are trying to resolve -- and that map 43
    in particular flatters the learned policy by ~137 points.
    """
    if not map_seeds:
        return (int(eval_seed),)
    return tuple(int(s) for s in map_seeds)


def heuristic_eval(kw, device, eval_seed=43, max_eval_steps=2000,
                   n_noise_seeds=3, map_seeds=None):
    """The potential-game controller with no RL gating, scored identically.

    step() (rather than step_physics(force_solo_flags=...)) lets the
    heuristic make its own join/leave calls.
    """
    runs = [_heuristic_eval_once(kw, ms, max_eval_steps, ms + 101 * k)
            for ms in _eval_maps(eval_seed, map_seeds)
            for k in range(max(1, int(n_noise_seeds)))]
    return {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}


def _heuristic_eval_once(kw, map_seed, max_eval_steps, noise_seed):
    from dynamic_swarm_rl import DynamicSwarmRL
    env = SwarmParallelEnv(seed=map_seed,
                           **{**kw, "max_steps": max_eval_steps,
                              **_pinned_layout_kw(kw)})
    env.reset(seed=map_seed)
    sk = dict(env._sim_kwargs)
    env.close()
    np.random.seed(int(noise_seed))
    sim = DynamicSwarmRL(seed=map_seed, **sk)
    finish = max_eval_steps
    cov_sum, n_acc = 0.0, 0
    fixed = bool(kw.get("fixed_horizon", False))
    pre_sum = np.zeros(sim.N); pre_n = np.zeros(sim.N)
    for t in range(max_eval_steps):
        _was = np.array(sim.goal_reached, dtype=bool)
        sim.step()
        _tr = np.array([np.trace(sim.get_cov(i)) for i in range(sim.N)])
        cov_sum += float(np.mean(_tr))
        pre_sum[~_was] += _tr[~_was]; pre_n[~_was] += 1
        n_acc += 1
        if all(sim.goal_reached):
            finish = min(finish, t + 1)
            if not fixed:
                break
    out = _score_sim(sim, finish, cov_sum / max(n_acc, 1))
    out["mean_cov_pre_arrival"] = _pre_arrival(pre_sum, pre_n)
    return out


def _pre_arrival(pre_sum, pre_n):
    """Mean over robots of each robot's time-averaged cov trace up to and
    including its arrival step (robots that never arrive: whole episode)."""
    m = pre_n > 0
    return float(np.mean(pre_sum[m] / pre_n[m])) if m.any() else 0.0


def _score_sim(sim, finish, mean_cov):
    final_cov = float(np.mean([np.trace(sim.get_cov(i)) for i in range(sim.N)]))
    goals = int(sum(sim.goal_reached))
    # leaves is reported but not scored: it was a proxy for thrash back when
    # the RL path had its own hysteresis, and rewarding a leave count pushes
    # the policy toward a number rather than toward low covariance.
    leaves = int(sim.leave_events)
    score = 100.0 * goals - 600.0 * (mean_cov / COV_REF) - 0.15 * finish
    return dict(score=score, finish_step=finish, mean_cov=mean_cov,
                final_cov=final_cov, goals=float(goals), leaves=float(leaves))


def _bc_vec_obs(sim, i, t, max_steps, initial_dist, arrived,
                max_unc=800.0, max_dist=2000.0, arrive_r=40.0):
    """Replicate env._get_vec_obs for robot i from raw sim state."""
    pos = sim.get_pos(true=False)
    p_i = pos[i]
    theta_i = sim.get_heading(true=False)[i]
    hvec = np.array([np.cos(theta_i), np.sin(theta_i)])

    unc = np.clip(np.trace(sim.get_cov(i)) / max_unc, 0, 1)
    goal = sim.final_goals[i]
    d_goal = float(np.linalg.norm(goal - p_i))
    goal_dist = np.clip(d_goal / max_dist, 0, 1)
    gd = goal - p_i
    gdn = np.linalg.norm(gd)
    goal_align = float(np.dot(hvec, gd / gdn)) if gdn > 1e-6 else 1.0

    best_j, best_d = None, float('inf')
    for j in range(sim.N):
        if j == i or sim.goal_reached[j]:
            continue
        d = float(np.linalg.norm(sim.x_true[i] - sim.x_true[j]))
        if d <= sim.sense_radius and d < best_d:
            best_j, best_d = j, d
    if best_j is not None:
        r_dir = pos[best_j] - p_i
        rdn = np.linalg.norm(r_dir)
        nbr_align = float(np.dot(hvec, r_dir / rdn)) if rdn > 1e-6 else 0.0
        my_gd = sim.final_goals[i] - p_i
        nb_gd = sim.final_goals[best_j] - pos[best_j]
        mn, nn = np.linalg.norm(my_gd) + 1e-9, np.linalg.norm(nb_gd) + 1e-9
        goal_vs_nbr = float(np.dot(my_gd / mn, nb_gd / nn))
    else:
        nbr_align, goal_vs_nbr = 0.0, 0.0

    in_swarm = 1.0 if sim.swarm_ids[i] is not None else 0.0
    sid = sim.swarm_ids[i]
    if sid is not None and len(sim.swarms.get(sid, {}).get('members', [])) > 1:
        swarm_mean_align = float(np.dot(
            sim.get_final_dir(i),
            sim.get_swarm_mean_dir(sid, exclude_robot=i)))
    else:
        swarm_mean_align = 0.0
    min_stay = float(getattr(sim, "min_frames_in_swarm", 80))
    frames_norm = float(np.clip(sim.frames_in_swarm[i] / max(min_stay, 1), 0, 2))
    n_nbrs = sum(1 for j in range(sim.N)
                 if j != i and not sim.goal_reached[j]
                 and np.linalg.norm(sim.x_true[i] - sim.x_true[j]) <= sim.sense_radius)
    n_nbrs_norm = float(n_nbrs) / max(sim.N - 1, 1)
    progress = float(np.clip(1 - d_goal / max(initial_dist, 1), 0, 1))
    t_norm = float(t / max(max_steps, 1))
    arr = 1.0 if arrived else 0.0
    return np.array([unc, goal_dist, goal_align, nbr_align, goal_vs_nbr,
                     in_swarm, swarm_mean_align, frames_norm, n_nbrs_norm,
                     progress, t_norm, arr], dtype=np.float32)


def collect_bc_data(kw, n_episodes=50, max_steps=600, mlp_only=True):
    """Run the *heuristic* sim (sim.step, rl=False) and collect
    (12-D obs, membership_label) pairs.

    Label 0 = robot in swarm (cooperate), 1 = robot solo.
    Observations are computed identically to env._get_vec_obs.
    """
    from dynamic_swarm_rl import DynamicSwarmRL
    all_obs, all_acts = [], []
    arrive_r = 40.0

    for ep in range(n_episodes):
        seed = 43 + ep * 7
        env_kw = {**kw, "max_steps": max_steps}
        if mlp_only:
            env_kw["obs_kind"] = "vector"
        env = SwarmParallelEnv(seed=seed, **env_kw)
        env.reset(seed=seed)
        sk = dict(env._sim_kwargs)
        max_unc = env.max_uncertainty
        max_dist = env.max_distance
        env.close()

        np.random.seed(seed + 1000)
        sim = DynamicSwarmRL(seed=seed, **sk)
        N = sim.N
        initial_dist = [max(float(np.linalg.norm(
            sim.final_goals[i] - sim.get_pos(true=False)[i])), 1.0)
            for i in range(N)]
        arrived = [False] * N

        for t in range(max_steps):
            for i in range(N):
                obs = _bc_vec_obs(sim, i, t, max_steps, initial_dist[i],
                                  arrived[i], max_unc, max_dist, arrive_r)
                all_obs.append(obs)

            sim.step()

            for i in range(N):
                label = 0 if sim.swarm_ids[i] is not None else 1
                all_acts.append(label)
                if sim.goal_reached[i] and not arrived[i]:
                    arrived[i] = True

        if (ep + 1) % 10 == 0:
            print("  BC: collected %d/%d episodes" % (ep + 1, n_episodes),
                  flush=True)

    return np.array(all_obs, dtype=np.float32), np.array(all_acts, dtype=np.int64)


def pretrain_bc(actor, obs, acts, lr=1e-3, epochs=30, batch_size=512, device="cpu"):
    """Behavior cloning: supervised cross-entropy on heuristic decisions."""
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    n = len(obs)
    obs_t = torch.as_tensor(obs, device=device)
    act_t = torch.as_tensor(acts, device=device)

    for epoch in range(epochs):
        perm = torch.randperm(n)
        total_loss, correct = 0.0, 0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            dist = actor(obs_t[idx])
            loss = F.cross_entropy(dist.logits, act_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(idx)
            correct += int((dist.logits.argmax(-1) == act_t[idx]).sum().item())

        acc = correct / n
        avg_loss = total_loss / n
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print("  BC epoch %d/%d  loss=%.4f  acc=%.1f%%" %
                  (epoch + 1, epochs, avg_loss, 100 * acc), flush=True)

    return actor


def reference_baselines(kw, device, eval_seed=43, max_eval_steps=2000,
                        n_noise_seeds=3, map_seeds=None, mlp_only=False):
    """Policy-independent reference points, so eval/score has a scale.

    Computed once per run: none of these depend on the actor.
    """
    out = {}
    for name, a in (("solo", _ConstantActor(1)), ("coop", _ConstantActor(0))):
        ev = task_eval(a, kw, device, eval_seed, max_eval_steps,
                       n_noise_seeds, map_seeds, mlp_only=mlp_only)
        out[name] = {k: v for k, v in ev.items() if k != "n_robots"}
    out["heuristic"] = heuristic_eval(kw, device, eval_seed, max_eval_steps,
                                      n_noise_seeds, map_seeds)
    return out


def task_eval(actor, kw, device, eval_seed=43, max_eval_steps=2000,
              n_noise_seeds=3, map_seeds=None, mlp_only=False,
              train_reward_eval=False):
    """Deterministic eval, averaged over fixed maps x noise realizations.

    dynamic_swarm_rl draws all EKF process/measurement noise from the GLOBAL
    numpy RNG, so without reseeding here every eval would land on a different
    noise stream and the score would be dominated by that draw rather than by
    the policy.
    """
    runs = [_task_eval_once(actor, kw, device, ms, max_eval_steps,
                            noise_seed=ms + 101 * k, mlp_only=mlp_only,
                            train_reward_eval=train_reward_eval)
            for ms in _eval_maps(eval_seed, map_seeds)
            for k in range(max(1, int(n_noise_seeds)))]
    out = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]
           if k != "n_robots"}
    out["n_robots"] = runs[0]["n_robots"]
    out["score_std"] = float(np.std([r["score"] for r in runs]))
    return out


def _task_eval_once(actor, kw, device, eval_seed, max_eval_steps, noise_seed,
                    mlp_only=False, train_reward_eval=False):
    np.random.seed(int(noise_seed))
    # Pin the layout even when training randomizes it, otherwise every eval
    # lands on a different landmark field and the curve measures the draw.
    eval_kw = {**kw, "max_steps": max_eval_steps, **_pinned_layout_kw(kw)}
    # Eval is unchanged by stop_cov_at_arrival: keep every robot alive so the
    # fixed-horizon time-averaged cov / score are computed exactly as before.
    # v15 (--eval-train-reward): keep the training stop_cov_at_arrival setting
    # and score with the training reward instead.
    if not train_reward_eval:
        eval_kw["stop_cov_at_arrival"] = False
    if mlp_only:
        eval_kw["obs_kind"] = "vector"
    env = SwarmParallelEnv(seed=eval_seed, **eval_kw)
    obs, _ = env.reset(seed=eval_seed)
    finish = max_eval_steps
    cov_sum, n_acc = 0.0, 0
    pre_sum = np.zeros(env.sim.N); pre_n = np.zeros(env.sim.N)
    ep_rew = {a: 0.0 for a in env.possible_agents}
    arr_step = np.full(env.sim.N, float(max_eval_steps))
    for t in range(max_eval_steps):
        if not env.agents:
            finish = min(finish, t)
            break
        acts = {}
        with torch.no_grad():
            ags = list(env.agents)
            if mlp_only:
                vecs = np.stack([obs[a] for a in ags]).astype(np.float32)
                probs = actor(_vec_t(vecs, device)).probs
            else:
                imgs = np.stack([obs[a]["image"] for a in ags])
                vecs = np.stack([obs[a]["vec"] for a in ags])
                probs = actor(torch.as_tensor(imgs, device=device),
                              _vec_t(vecs, device)).probs
            am = torch.argmax(probs, dim=-1).cpu().numpy()
        for a, v in zip(ags, am):
            acts[a] = int(v)
        _was = np.array(env.sim.goal_reached, dtype=bool)
        obs, _rews, _, _, _ = env.step(acts)
        for _a, _r in _rews.items():
            ep_rew[_a] += float(_r)
        _now = np.array(env.sim.goal_reached, dtype=bool)
        arr_step[_now & ~_was] = t + 1
        _tr = np.array([np.trace(env.sim.get_cov(i)) for i in range(env.sim.N)])
        cov_sum += float(np.mean(_tr))
        pre_sum[~_was] += _tr[~_was]; pre_n[~_was] += 1
        n_acc += 1
        if all(env.sim.goal_reached):
            finish = min(finish, t + 1)
            if not env.fixed_horizon:
                break
    sim = env.sim
    # Time-averaged, not terminal. Terminal cov is a snapshot taken after the
    # final solo leg, and every policy ends with a solo leg of similar length,
    # so it lands in the same band regardless of how well the swarm was
    # localized in transit -- always-solo wins it by construction.
    mean_cov = cov_sum / max(n_acc, 1)
    final_cov = float(np.mean([np.trace(sim.get_cov(i)) for i in range(sim.N)]))
    goals = int(sum(sim.goal_reached))
    leaves = int(sim.leave_events)   # diagnostic only, not part of the score
    score = 100.0 * goals - 600.0 * (mean_cov / COV_REF) - 0.15 * finish
    env.close()
    out = dict(score=score, finish_step=finish, mean_cov=mean_cov,
               mean_cov_pre_arrival=_pre_arrival(pre_sum, pre_n),
               final_cov=final_cov, goals=goals, leaves=leaves,
               n_robots=sim.N)
    if train_reward_eval:
        out["score_evalmatch"] = score
        out["score"] = float(np.mean(list(ep_rew.values())))
        out["mean_arrival_step"] = float(np.mean(arr_step))
    return out


def train(total_timesteps=800_000, n_envs=2, n_steps=96, batch_size=256,
          n_epochs=4, lr=2.5e-4, seed=43, device="cpu",
          model_dir="./models_depot1_v2", use_wandb=False,
          wandb_project="swarm-mappo", wandb_name=None,
          dt=1.0, sense_radius=50.0, actor_size=64, critic_size=96,
          max_steps=1500, gamma=0.99, lam=0.95, ent_start=0.01,
          eval_every=10, vf_coef=0.5, max_uncertainty=1000.0,
          lr_decay=0.85, w_cov=0.8, layout_mode="fixed", cluster_jitter=0.0,
          cov_cost_mode="log", eval_steps=2000, eval_noise_seeds=3,
          cov_team_frac=0.0, ent_end=0.0, log_baselines=True,
          fixed_horizon=False, reward_mode="shaped",
          controller_mode="legacy", action_hold="adaptive",
          landmark_spacing=None, pg_gains=None,
          progress_coef=0.05, switch_penalty=0.12, eval_map_seeds=(43,),
          cov_credit="team", switch_on_real_change=False, actor_vec="v2",
          cov_reward_scale=1.0, goal_bonus=100.0, time_penalty=0.15,
          mlp_only=False,
          clip_range=0.2, resume_dir=None, bc_pretrain=0,
          stop_cov_at_arrival=False, eval_train_reward=False):
    os.makedirs(model_dir, exist_ok=True)
    from swarm_image_obs_v2 import actor_vec_idx, ALL_VEC_NAMES
    if mlp_only:
        n_vec = len(ALL_VEC_NAMES)
        vec_idx = tuple(range(n_vec))
        vec_actor_dim = n_vec
        vec_actor_names = ALL_VEC_NAMES
        actor_vec = "full"
    else:
        vec_idx = actor_vec_idx(actor_vec)
        vec_actor_dim = len(vec_idx)
        vec_actor_names = tuple(ALL_VEC_NAMES[i] for i in vec_idx)
    # Everything the dashboard needs to rebuild the exact observation this
    # actor was trained on. Saved next to the checkpoints.
    with open(os.path.join(model_dir, "obs_config.json"), "w") as f:
        json.dump(dict(actor_vec=actor_vec, vec_actor_dim=vec_actor_dim,
                       max_uncertainty=float(max_uncertainty),
                       action_hold=action_hold, sense_radius=float(sense_radius),
                       controller_mode=controller_mode,
                       cov_credit=cov_credit,
                       switch_on_real_change=bool(switch_on_real_change),
                       stop_cov_at_arrival=bool(stop_cov_at_arrival),
                       progress_coef=float(progress_coef),
                       switch_penalty=float(switch_penalty),
                       cov_reward_scale=float(cov_reward_scale),
                       goal_bonus=float(goal_bonus),
                       time_penalty=float(time_penalty),
                       mlp_only=bool(mlp_only)), f, indent=2)

    gains = {}
    if controller_mode == "interactive_pg":
        import interactive_pg_controller as ipg
        gains = dict(INTERACTIVE_PG_GAINS)
        gains.update(pg_gains or {})
        ipg.configure(**gains)
    run_name = wandb_name or f"depot1_v2_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    print("=" * 72)
    mode_str = "MLP-only (no images)" if mlp_only else "v2 two-stream obs"
    print(f"Single-depot hybrid MAPPO  ({mode_str}, per-agent GAE)")
    print("=" * 72)
    print(f"  timesteps    : {total_timesteps:,} agent-steps")
    print(f"  dt           : {dt}")
    print(f"  sense_radius : {sense_radius} m")
    print(f"  max_uncert.  : {max_uncertainty}")
    print(f"  w_cov        : {w_cov}  ({cov_cost_mode}, team_frac={cov_team_frac})")
    print(f"  entropy      : {ent_start} -> {ent_end}")
    print(f"  reward_mode  : {reward_mode}   fixed_horizon: {fixed_horizon}")
    print(f"  eval cov     : time-averaged, COV_REF={COV_REF}")
    print(f"  layout       : {layout_mode}  jitter={cluster_jitter} m"
          f"  spacing={landmark_spacing}")
    print(f"  controller   : {controller_mode}   action_hold: {action_hold}")
    if gains:
        print("  pg gains     : " + "  ".join(f"{k}={v:g}" for k, v in gains.items()))
    if mlp_only:
        print(f"  actor        : MLP  {vec_actor_dim}-D {vec_actor_names}")
        print(f"  critic       : MLP  {VEC_CRITIC_V2}-D agent-rolled")
    else:
        print(f"  actor img    : ({ACTOR_CH_V2}, {actor_size}, {actor_size})  + {vec_actor_dim}-D {vec_actor_names}")
        print(f"  critic img   : ({CRITIC_CH_V2}, {critic_size}, {critic_size}) + {VEC_CRITIC_V2}-D agent-rolled")
    print(f"  reward       : cov_credit={cov_credit}  cov_reward_scale={cov_reward_scale}"
          f"  goal_bonus={goal_bonus}  time_penalty={time_penalty}"
          f"  switch_on_real_change={switch_on_real_change}"
          f"  progress_coef={progress_coef}  switch_penalty={switch_penalty}"
          f"  stop_cov_at_arrival={stop_cov_at_arrival}")
    print(f"  n_envs       : {n_envs}   n_steps: {n_steps}   batch: {batch_size}")
    print(f"  gamma/lam    : {gamma}/{lam}   lr: {lr} -> {lr * (1 - lr_decay):.2e}   vf_coef: {vf_coef}")
    print(f"  device       : {device}")
    print(f"  model_dir    : {model_dir}")
    print("=" * 72, flush=True)

    wb = None
    if use_wandb:
        import wandb
        wb = wandb.init(project=wandb_project, name=run_name, config=dict(
            total_timesteps=total_timesteps, n_envs=n_envs, n_steps=n_steps,
            batch_size=batch_size, n_epochs=n_epochs, lr=lr, seed=seed,
            device=device, dt=dt, sense_radius=sense_radius,
            actor_size=actor_size, critic_size=critic_size, max_steps=max_steps,
            eval_train_reward=eval_train_reward, gamma=gamma, gae_lambda=lam, ent_start=ent_start, vf_coef=vf_coef,
            max_uncertainty=max_uncertainty, lr_decay=lr_decay, w_cov=w_cov,
            layout_mode=layout_mode, cluster_jitter=cluster_jitter,
            cov_cost_mode=cov_cost_mode, cov_team_frac=cov_team_frac,
            ent_end=ent_end, fixed_horizon=fixed_horizon,
            reward_mode=reward_mode, cov_ref=COV_REF,
            obs_kind="mlp" if mlp_only else "hybrid2",
            mlp_only=mlp_only,
            vec_actor=vec_actor_dim, actor_vec=actor_vec, vec_critic=VEC_CRITIC_V2,
            scenario="single_depot", per_agent_gae=True,
            agent_conditioned_critic=True,
            controller_mode=controller_mode, action_hold=action_hold,
            landmark_spacing=landmark_spacing,
            cov_credit=cov_credit, switch_on_real_change=switch_on_real_change,
            progress_coef=progress_coef, switch_penalty=switch_penalty,
            cov_reward_scale=cov_reward_scale,
            goal_bonus=goal_bonus,
            time_penalty=time_penalty,
            stop_cov_at_arrival=bool(stop_cov_at_arrival),
            **{f"pg_{k}": v for k, v in gains.items()},
        ))
        print("  W&B run:", wb.url, flush=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    if mlp_only:
        actor = MLPActor(vec_dim=vec_actor_dim).to(device)
        critic = MLPCritic(vec_dim=VEC_CRITIC_V2).to(device)
    else:
        actor = HybridActor(img_ch=ACTOR_CH_V2, vec_dim=vec_actor_dim).to(device)
        critic = HybridCritic(img_ch=CRITIC_CH_V2, vec_dim=VEC_CRITIC_V2).to(device)
    n_actor_p = sum(p.numel() for p in actor.parameters())
    n_critic_p = sum(p.numel() for p in critic.parameters())
    print(f"  params       : actor {n_actor_p:,}  critic {n_critic_p:,}  "
          f"total {n_actor_p + n_critic_p:,}", flush=True)

    if resume_dir:
        a_path = os.path.join(resume_dir, "best_actor.pt")
        c_path = os.path.join(resume_dir, "best_critic.pt")
        actor.load_state_dict(torch.load(a_path, map_location=device, weights_only=True))
        critic.load_state_dict(torch.load(c_path, map_location=device, weights_only=True))
        print(f"  resumed from : {resume_dir} (best checkpoint)", flush=True)

    a_opt = torch.optim.Adam(actor.parameters(), lr=lr, eps=1e-5)
    c_opt = torch.optim.Adam(critic.parameters(), lr=lr, eps=1e-5)

    base_kw = depot1_kwargs(seed, dt, sense_radius, actor_size, critic_size,
                            max_steps, max_uncertainty, w_cov,
                            layout_mode=layout_mode,
                            cluster_jitter=cluster_jitter,
                            cov_cost_mode=cov_cost_mode,
                            cov_team_frac=cov_team_frac,
                            fixed_horizon=fixed_horizon,
                            reward_mode=reward_mode,
                            controller_mode=controller_mode,
                            action_hold=action_hold,
                            landmark_spacing=landmark_spacing,
                            progress_coef=progress_coef,
                            switch_penalty=switch_penalty,
                            cov_credit=cov_credit,
                            switch_on_real_change=switch_on_real_change,
                            actor_vec=actor_vec,
                            cov_reward_scale=cov_reward_scale,
                            goal_bonus=goal_bonus,
                            time_penalty=time_penalty,
                            stop_cov_at_arrival=stop_cov_at_arrival)
    if mlp_only:
        base_kw["obs_kind"] = "vector"

    if bc_pretrain > 0 and resume_dir is None:
        print(f"  BC pretraining ({bc_pretrain} episodes) ...", flush=True)
        bc_obs, bc_acts = collect_bc_data(base_kw, n_episodes=bc_pretrain,
                                          max_steps=max_steps, mlp_only=mlp_only)
        n_coop = int(np.sum(bc_acts == 0))
        n_solo = int(np.sum(bc_acts == 1))
        print("  collected %d samples (%d coop %.0f%%, %d solo %.0f%%)" %
              (len(bc_obs), n_coop, 100 * n_coop / len(bc_obs),
               n_solo, 100 * n_solo / len(bc_obs)), flush=True)
        actor = pretrain_bc(actor, bc_obs, bc_acts, device=device)
        bc_ev = task_eval(actor, base_kw, device, eval_seed=43,
                          max_eval_steps=eval_steps,
                          n_noise_seeds=eval_noise_seeds,
                          map_seeds=eval_map_seeds, mlp_only=mlp_only)
        print("  BC eval: score=%.1f  goals=%d/%d  cov=%.1f  finish=%d  leaves=%d"
              % (bc_ev["score"], bc_ev["goals"], bc_ev["n_robots"],
                 bc_ev["mean_cov"], bc_ev["finish_step"], bc_ev["leaves"]),
              flush=True)
        torch.save(actor.state_dict(),
                   os.path.join(model_dir, "bc_actor.pt"))

    refs = {}
    if log_baselines:
        print("  computing reference baselines (once) ...", flush=True)
        refs = reference_baselines(base_kw, device, eval_seed=43,
                                   max_eval_steps=eval_steps,
                                   n_noise_seeds=eval_noise_seeds,
                                   map_seeds=eval_map_seeds,
                                   mlp_only=mlp_only)
        for nm, r in refs.items():
            print("    %-10s score=%8.1f  goals=%4.1f  cov=%7.1f  finish=%5.0f"
                  % (nm, r["score"], r["goals"], r["mean_cov"],
                     r["finish_step"]), flush=True)

    envs = [SwarmParallelEnv(seed=seed + 997 * r, **base_kw) for r in range(n_envs)]
    obs_d = [e.reset()[0] for e in envs]

    # Stagger the episode phase across envs. Under a fixed horizon every
    # episode is exactly max_steps long, so envs created together stay in
    # lockstep forever and every batch is drawn from one phase of the
    # mission -- reward, advantage and value targets all swing as one, and
    # the critic sees a sawtooth instead of a stationary target.
    if fixed_horizon and n_envs > 1:
        rng = np.random.default_rng(seed)
        for r in range(1, n_envs):
            for _ in range(int(r * max_steps / n_envs)):
                e = envs[r]
                if not e.agents:
                    obs_d[r] = e.reset()[0]
                    continue
                acts = {a: int(rng.integers(0, 2)) for a in e.agents}
                obs_d[r] = e.step(acts)[0]
        print("  staggered env phases by %s steps"
              % [int(r * max_steps / n_envs) for r in range(n_envs)],
              flush=True)
    ep_rew = [0.0] * n_envs
    ep_len = [0] * n_envs
    ep_rew_hist, ep_len_hist = [], []

    total_steps, update_count = 0, 0
    best_score = -float("inf")
    t0 = time.time()

    try:
        while total_steps < total_timesteps:
            buf = V2Buffer(mlp_only=mlp_only)
            rew_parts, rew_parts_n = {}, 0
            solo_n, act_n = 0, 0
            step_rew_sum, step_rew_n = 0.0, 0
            swarm_sz_sum, in_swarm_sum, swarm_n = 0.0, 0.0, 0
            n_lm_sum = 0.0

            for _ in range(n_steps):
                for ei, env in enumerate(envs):
                    ags = list(env.agents)
                    if not ags:
                        obs_d[ei], _ = env.reset()
                        ep_rew_hist.append(ep_rew[ei])
                        ep_len_hist.append(ep_len[ei])
                        ep_rew[ei], ep_len[ei] = 0.0, 0
                        continue

                    if mlp_only:
                        gvec = env.state()
                        s_idx = -1
                    else:
                        st = env.state()
                        s_idx = buf.push_state(st["image"])
                        gvec = st["vec"]
                    idx_of = [int(a.split("_")[1]) for a in ags]
                    rolled = np.stack([roll_state(gvec, i) for i in idx_of])

                    if mlp_only:
                        vecs = np.stack([obs_d[ei][a] for a in ags]).astype(np.float32)
                        with torch.no_grad():
                            dist = actor(torch.as_tensor(vecs, device=device))
                            acts_t = dist.sample()
                            lps = dist.log_prob(acts_t).cpu().numpy()
                            vals = critic(
                                torch.as_tensor(rolled, dtype=torch.float32,
                                                device=device),
                            ).cpu().numpy()
                    else:
                        imgs = np.stack([obs_d[ei][a]["image"] for a in ags])
                        vecs = np.stack([obs_d[ei][a]["vec"] for a in ags]).astype(np.float32)
                        with torch.no_grad():
                            dist = actor(torch.as_tensor(imgs, device=device),
                                         torch.as_tensor(vecs, device=device))
                            acts_t = dist.sample()
                            lps = dist.log_prob(acts_t).cpu().numpy()
                            vals = critic(
                                torch.as_tensor(np.repeat(st["image"][None], len(ags), 0),
                                                device=device),
                                torch.as_tensor(rolled, dtype=torch.float32, device=device),
                            ).cpu().numpy()
                    acts_np = acts_t.cpu().numpy()

                    dmask = env.decision_mask()
                    actions, sample_ids = {}, []
                    for k, a in enumerate(ags):
                        ai = int(acts_np[k])
                        actions[a] = ai
                        solo_n += int(ai == 1)
                        act_n += 1
                        sid = buf.add((ei, idx_of[k]),
                                      None if mlp_only else imgs[k],
                                      vecs[k], s_idx,
                                      rolled[k], ai, float(lps[k]), float(vals[k]),
                                      decision=dmask[idx_of[k]])
                        sample_ids.append(sid)

                    nobs, rewards, terms, truncs, _ = env.step(actions)
                    for k, a in enumerate(ags):
                        r = float(rewards.get(a, 0.0))
                        buf.rew[sample_ids[k]] = r
                        buf.done[sample_ids[k]] = bool(
                            terms.get(a, False) or truncs.get(a, False))
                        ep_rew[ei] += r
                    ep_len[ei] += 1
                    if rewards:
                        step_rew_sum += float(np.mean(list(rewards.values())))
                        step_rew_n += 1
                    parts = getattr(env, "_last_reward_parts", None) or {}
                    if parts:
                        for k_, v_ in parts.items():
                            if k_ == "raw_unclipped":
                                continue
                            rew_parts[k_] = rew_parts.get(k_, 0.0) + float(v_)
                        rew_parts_n += 1

                    sim_ = env.sim
                    sizes = [len(v["members"]) for v in sim_.swarms.values()]
                    swarm_sz_sum += float(np.mean(sizes)) if sizes else 1.0
                    in_swarm_sum += float(np.mean(
                        [s is not None for s in sim_.swarm_ids]))
                    n_lm_sum += float(len(sim_.landmarks))
                    swarm_n += 1

                    obs_d[ei] = nobs
                    total_steps += len(ags)
                    if not env.agents:
                        ep_rew_hist.append(ep_rew[ei])
                        ep_len_hist.append(ep_len[ei])
                        ep_rew[ei], ep_len[ei] = 0.0, 0
                        obs_d[ei], _ = env.reset()

            # bootstrap value at the tail of each agent's trajectory
            last_vals = {}
            for ei, env in enumerate(envs):
                ags = list(env.agents)
                if not ags:
                    continue
                if mlp_only:
                    gvec = env.state()
                else:
                    st = env.state()
                    gvec = st["vec"]
                idx_of = [int(a.split("_")[1]) for a in ags]
                rolled = np.stack([roll_state(gvec, i) for i in idx_of])
                with torch.no_grad():
                    if mlp_only:
                        v = critic(
                            torch.as_tensor(rolled, dtype=torch.float32,
                                            device=device),
                        ).cpu().numpy()
                    else:
                        v = critic(
                            torch.as_tensor(np.repeat(st["image"][None], len(ags), 0),
                                            device=device),
                            torch.as_tensor(rolled, dtype=torch.float32, device=device),
                        ).cpu().numpy()
                for k, i in enumerate(idx_of):
                    last_vals[(ei, i)] = float(v[k])

            progress = min(total_steps / max(total_timesteps, 1), 1.0)
            # Anneal toward ent_end, not to zero. The 2M sr250 run froze at
            # ~500k with bit-identical evals for the rest of the run.
            ent_coef = ent_end + (ent_start - ent_end) * (1.0 - progress)
            new_lr = lr * (1.0 - lr_decay * progress)
            for pg in a_opt.param_groups + c_opt.param_groups:
                pg["lr"] = new_lr

            stats = mappo_update_v2(
                actor, critic, a_opt, c_opt, buf, last_vals,
                gamma=gamma, lam=lam, clip_range=clip_range,
                vf_coef=vf_coef, ent_coef=ent_coef,
                n_epochs=n_epochs, batch_size=batch_size, device=device,
                mlp_only=mlp_only)
            update_count += 1

            sps = total_steps / max(time.time() - t0, 1e-6)
            mean_ep_r = float(np.mean(ep_rew_hist[-20:])) if ep_rew_hist else float("nan")
            mean_ep_l = float(np.mean(ep_len_hist[-20:])) if ep_len_hist else float("nan")
            mean_step_r = step_rew_sum / max(step_rew_n, 1)
            solo_frac = solo_n / max(act_n, 1)

            print("[%s] steps=%8s/%s upd=%4d  ev=%+.3f  kl=%.4f  clip=%.3f  "
                  "critic=%.4f  actor=%+.4f  ep_r=%8.1f  ep_len=%6.0f  "
                  "solo=%.2f  sps=%.0f" % (
                      datetime.now().strftime("%H:%M:%S"),
                      format(total_steps, ","), format(total_timesteps, ","),
                      update_count, stats["explained_var"], stats["approx_kl"],
                      stats["clip_frac"], stats["critic_loss"], stats["actor_loss"],
                      mean_ep_r, mean_ep_l, solo_frac, sps), flush=True)

            if wb is not None:
                log = {f"train/{k}": v for k, v in stats.items()}
                log.update({
                    "train/timesteps": total_steps, "train/update": update_count,
                    "train/learning_rate": new_lr, "train/entropy_coef": ent_coef,
                    "train/mean_ep_reward": mean_ep_r, "train/mean_ep_len": mean_ep_l,
                    "train/mean_step_reward": mean_step_r,
                    "train/solo_action_frac": solo_frac, "train/sps": sps,
                    "train/buffer_size": buf.size(),
                    "train/n_unique_states": 0 if mlp_only else len(buf.st_img),
                    "train/decision_frac": stats.get("decision_frac", 1.0),
                    "swarm/mean_swarm_size": swarm_sz_sum / max(swarm_n, 1),
                    "swarm/frac_in_swarm": in_swarm_sum / max(swarm_n, 1),
                    "layout/n_landmarks": n_lm_sum / max(swarm_n, 1),
                })
                if rew_parts_n:
                    for k_, v_ in rew_parts.items():
                        log[f"reward/{k_}"] = v_ / rew_parts_n
                wb.log(log, step=total_steps)

            if update_count % eval_every == 0:
                ev = task_eval(actor, base_kw, device, eval_seed=43,
                               max_eval_steps=eval_steps,
                               n_noise_seeds=eval_noise_seeds,
                               map_seeds=eval_map_seeds,
                               mlp_only=mlp_only,
                               train_reward_eval=eval_train_reward)
                print("  [EVAL] score=%.1f  goals=%d/%d  cov=%.1f  finish=%d  leaves=%d"
                      % (ev["score"], ev["goals"], ev["n_robots"], ev["mean_cov"],
                         ev["finish_step"], ev["leaves"]), flush=True)
                if eval_train_reward:
                    print("  [EVAL-v15] train_reward_score=%.3f  evalmatch_score=%.1f  "
                          "cov_pre_arrival=%.1f  mean_arrival_step=%.1f"
                          % (ev["score"], ev["score_evalmatch"],
                             ev["mean_cov_pre_arrival"], ev["mean_arrival_step"]),
                          flush=True)
                if wb is not None:
                    log_ev = {f"eval/{k}": v for k, v in ev.items()
                              if k != "n_robots"}
                    # Re-log the constants every eval so W&B draws them as
                    # flat reference lines next to the learning curve.
                    for nm, r in refs.items():
                        for k, v in r.items():
                            log_ev[f"ref_{nm}/{k}"] = v
                    wb.log(log_ev, step=total_steps)
                if ev["score"] > best_score:
                    best_score = ev["score"]
                    torch.save(actor.state_dict(),
                               os.path.join(model_dir, "best_actor.pt"))
                    torch.save(critic.state_dict(),
                               os.path.join(model_dir, "best_critic.pt"))
                    print("  * new best score=%.1f" % best_score, flush=True)

            torch.save(actor.state_dict(), os.path.join(model_dir, "latest_actor.pt"))
            torch.save(critic.state_dict(), os.path.join(model_dir, "latest_critic.pt"))

        torch.save(actor.state_dict(), os.path.join(model_dir, "final_actor.pt"))
        print("\n[DONE] best eval score=%.1f  dir=%s" % (best_score, model_dir), flush=True)
    finally:
        for e in envs:
            try:
                e.close()
            except Exception:
                pass
        if wb is not None:
            try:
                import wandb
                wandb.finish()
            except Exception:
                pass


def main():
    p = argparse.ArgumentParser(description="Single-depot hybrid MAPPO (v2 obs)")
    p.add_argument("--train", action="store_true")
    p.add_argument("--timesteps", type=int, default=800000)
    p.add_argument("--n-envs", type=int, default=2)
    p.add_argument("--n-steps", type=int, default=96)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--n-epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--model-dir", type=str, default="./models_depot1_v2")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb-project", type=str, default="swarm-mappo")
    p.add_argument("--wandb-name", type=str, default=None)
    p.add_argument("--dt", type=float, default=1.0)
    p.add_argument("--sense-radius", type=float, default=50.0)
    p.add_argument("--actor-size", type=int, default=64)
    p.add_argument("--critic-size", type=int, default=96)
    p.add_argument("--max-steps", type=int, default=1500)
    p.add_argument("--gamma", type=float, default=0.99)
    # GAE horizon is 1/(1-gamma*lam): 0.95 gives ~17 steps, far shorter than
    # the few hundred over which a join/leave degrades covariance, so the
    # policy could not see the cost of thrashing. 0.99 gives ~50.
    p.add_argument("--lam", type=float, default=0.99)
    p.add_argument("--cov-reward-scale", type=float, default=1.0,
                   help="Multiplier on evalmatch r_cov only. The logged eval "
                        "score is unscaled. 2 is the largest scale at which "
                        "missing the goals still loses to arriving")
    p.add_argument("--goal-bonus", type=float, default=100.0,
                   help="One-time reward when a robot first reaches its goal. "
                        "40 is the minimum that keeps always-cooperate from "
                        "being optimal under 2x cov scale")
    p.add_argument("--time-penalty", type=float, default=0.15,
                   help="Evalmatch per-step team time cost until all robots "
                        "arrive. Eval score still uses 0.15; raise this to "
                        "push earlier peels (0.25 is a 67%% increase)")
    p.add_argument("--progress-coef", type=float, default=0.05,
                   help="evalmatch distance-shaping weight. Absent from the "
                        "score, so at 0.05 (~0.25/step) it outweighed r_cov "
                        "(~0.06/step) 4:1; 0.01 puts them on par")
    p.add_argument("--switch-penalty", type=float, default=0.12,
                   help="Per join/leave cost. Measured marginal covariance "
                        "damage of one extra leave is ~2.9 score points")
    p.add_argument("--eval-map-seeds", type=int, nargs="+", default=[43],
                   help="Map seeds the eval averages over. One map is a "
                        "sample of size one: across maps the score sd is "
                        "~140 and seed 43 flatters the policy by ~137")
    p.add_argument("--ent-start", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--max-uncertainty", type=float, default=1000.0,
                   help="Covariance normalizer; must track dt (dt=0.1 -> 100, dt=1.0 -> ~1000)")
    p.add_argument("--lr-decay", type=float, default=0.85,
                   help="Fraction of lr removed by the end (0.85 -> ends at 15%% of lr)")
    p.add_argument("--w-cov", type=float, default=0.8,
                   help="Covariance penalty weight; 0.8 makes cov ~1%% as "
                        "influential as goal progress, ~12 makes it competitive")
    p.add_argument("--cov-cost-mode", type=str, default="log",
                   choices=["log", "linear", "delta"],
                   help="'linear' keeps r_cov proportional to cov_norm; "
                        "'delta' charges the change so the episode total "
                        "telescopes to terminal cov and is length-independent")
    p.add_argument("--cov-team-frac", type=float, default=0.0,
                   help="Fraction of the cov cost taken from the team mean "
                        "instead of the agent's own covariance")
    p.add_argument("--ent-end", type=float, default=0.0,
                   help="Entropy coef floor; 0 lets the policy freeze early")
    p.add_argument("--no-baselines", action="store_true",
                   help="Skip the one-off solo/coop/heuristic reference run")
    p.add_argument("--fixed-horizon", action="store_true",
                   help="Run every episode to max_steps instead of retiring "
                        "agents at their goal")
    p.add_argument("--reward-mode", type=str, default="shaped",
                   choices=["shaped", "evalmatch"],
                   help="'evalmatch' is the eval score as per-step increments")
    p.add_argument("--layout-mode", type=str, default="fixed",
                   choices=["fixed", "jitter", "random", "conic"],
                   help="'jitter' resamples depot/goal corridors and the "
                        "landmark field every episode; 'conic' resamples the "
                        "cone (count/spacing/opening), the single depot's Y "
                        "position and the goal-fan width")
    p.add_argument("--controller", type=str, default="legacy",
                   choices=["legacy", "cartesian_pg", "interactive_pg"])
    p.add_argument("--action-hold", type=str, default="adaptive",
                   choices=["adaptive", "none", "cooldown"],
                   help="'none' lets the swarm manager's cooldown be the only "
                        "hysteresis, matching the heuristic dashboard tab; "
                        "'cooldown' commits each action change for the "
                        "manager's cooldown length so one decision can "
                        "actually produce a join")
    p.add_argument("--cov-credit", type=str, default="team",
                   choices=["team", "own"],
                   help="'own' charges each robot its own covariance instead "
                        "of 1/N of the team mean; same episode total, 12x "
                        "sharper credit for the robot's own join/leave")
    p.add_argument("--switch-on-real-change", action="store_true",
                   help="Charge switch_penalty on actual join/leave events "
                        "rather than on the action bit flipping")
    p.add_argument("--stop-cov-at-arrival", action="store_true",
                   help="v14: after a robot arrives its per-robot reward is 0 "
                        "and its trajectory terminates (eval unchanged)")
    p.add_argument("--actor-vec", type=str, default="v2",
                   choices=["v2", "v2unc", "full"],
                   help="Scalars the actor sees next to its image: 'v2' the "
                        "5 non-pixel ones, 'v2unc' adds own covariance, "
                        "'full' all 10 incl. the heuristic's alignments")
    p.add_argument("--mlp-only", action="store_true",
                   help="Drop the CNN image streams entirely and use MLP-only "
                        "actor/critic on the vector observations (88%% fewer "
                        "params, ~10x faster forward/backward)")
    p.add_argument("--clip-range", type=float, default=0.2,
                   help="PPO clipping range. 0.1 for fine-tuning, 0.2 default")
    p.add_argument("--resume-dir", type=str, default=None,
                   help="Load best_actor.pt/best_critic.pt from this dir "
                        "before training starts (for fine-tuning)")
    p.add_argument("--bc-pretrain", type=int, default=0,
                   help="Number of heuristic episodes for behavior cloning "
                        "pretraining (0 to skip, 50 recommended)")
    p.add_argument("--landmark-spacing", type=float, default=None,
                   help="Base cone spacing; --layout-mode conic varies it "
                        "0.78-1.25x per episode")
    p.add_argument("--w-info", type=float, default=None,
                   help="Override the interactive-PG formation weight")
    p.add_argument("--cluster-jitter", type=float, default=0.0,
                   help="Metres of depot/goal jitter when --layout-mode jitter")
    p.add_argument("--eval-steps", type=int, default=2000)
    p.add_argument("--eval-noise-seeds", type=int, default=3,
                   help="Eval cost is eval_steps * this, charged every "
                        "--eval-every updates; at large sense_radius episodes "
                        "never finish early so it is the full product")
    p.add_argument("--eval-train-reward", action="store_true",
                   help="v15: eval with stop_cov_at_arrival as in training and "
                        "select best model by mean per-robot cumulative "
                        "training reward (old evalmatch score logged as "
                        "eval/score_evalmatch)")
    a = p.parse_args()

    device = a.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    train(total_timesteps=a.timesteps, n_envs=a.n_envs, n_steps=a.n_steps,
          batch_size=a.batch_size, n_epochs=a.n_epochs, lr=a.lr, seed=a.seed,
          device=device, model_dir=a.model_dir, use_wandb=bool(a.wandb),
          wandb_project=a.wandb_project, wandb_name=a.wandb_name,
          dt=a.dt, sense_radius=a.sense_radius, actor_size=a.actor_size,
          critic_size=a.critic_size, max_steps=a.max_steps, gamma=a.gamma,
          lam=a.lam, ent_start=a.ent_start, vf_coef=a.vf_coef,
          eval_every=a.eval_every, max_uncertainty=a.max_uncertainty,
          lr_decay=a.lr_decay, w_cov=a.w_cov,
          layout_mode=a.layout_mode, cluster_jitter=a.cluster_jitter,
          cov_cost_mode=a.cov_cost_mode, eval_steps=a.eval_steps,
          eval_noise_seeds=a.eval_noise_seeds,
          cov_team_frac=a.cov_team_frac, ent_end=a.ent_end,
          log_baselines=not a.no_baselines,
          fixed_horizon=bool(a.fixed_horizon), reward_mode=a.reward_mode,
          controller_mode=a.controller, action_hold=a.action_hold,
          landmark_spacing=a.landmark_spacing,
          progress_coef=a.progress_coef, switch_penalty=a.switch_penalty,
          eval_map_seeds=tuple(a.eval_map_seeds),
          cov_credit=a.cov_credit,
          switch_on_real_change=bool(a.switch_on_real_change),
          actor_vec=a.actor_vec,
          cov_reward_scale=a.cov_reward_scale,
          goal_bonus=a.goal_bonus,
          time_penalty=a.time_penalty,
          mlp_only=bool(a.mlp_only),
          clip_range=a.clip_range,
          resume_dir=a.resume_dir,
          bc_pretrain=a.bc_pretrain,
          stop_cov_at_arrival=bool(a.stop_cov_at_arrival),
          eval_train_reward=bool(a.eval_train_reward),
          pg_gains=({"w_info": a.w_info} if a.w_info is not None else None))


if __name__ == "__main__":
    main()
