"""Per-robot comparison of solo / coop / heuristic / RL (v16) on the v16 eval setup.

For every robot we log, at every step: true position, estimated position,
trace of its 2x2 position covariance, swarm membership and arrival.
Settings mirror the v16 run (conic layout, interactive_pg controller, dt=1,
sense 50 m, 600-step horizon) and its eval maps 43/77/101/202.

    python per_robot_compare_v16.py --maps 43 77 101 202 --noise 5 --out per_robot_v16.npz
    python per_robot_v16_compare/plot_per_robot_v16.py per_robot_v16.npz per_robot_v16_compare

Run from the potential_game_RL folder (it imports the sim from there).
"""
import os, sys, json, argparse
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# v16 was trained before the 2026-10-19 conic goal-spread change. The committed
# (pre-change) env is kept in _v16_repro/; put it first so the maps match v16.
_REPRO = os.path.join(HERE, "_v16_repro")
if os.path.isdir(_REPRO) and "--current-env" not in sys.argv:
    sys.path.insert(0, _REPRO)
sys.argv = [a for a in sys.argv if a != "--current-env"]
os.chdir(HERE)
import train_hybrid_v2 as T
from swarm_pettingzoo_env import SwarmParallelEnv
from dynamic_swarm_rl import DynamicSwarmRL
import interactive_pg_controller as ipg

MD = "models_ipg_conic_v16"
EVAL_STEPS = 600


def build_kw(cfg):
    ipg.configure(**T.INTERACTIVE_PG_GAINS)          # w_info=0.3 is already the default
    kw = T.depot1_kwargs(
        43, 1.0, cfg["sense_radius"], 64, 96, 600, cfg["max_uncertainty"], 0.8,
        layout_mode="conic", cluster_jitter=0.0, cov_cost_mode="log",
        cov_team_frac=0.0, fixed_horizon=True, reward_mode="evalmatch",
        controller_mode="interactive_pg", action_hold=cfg["action_hold"],
        landmark_spacing=320.0, progress_coef=cfg["progress_coef"],
        switch_penalty=cfg["switch_penalty"], cov_credit=cfg["cov_credit"],
        switch_on_real_change=cfg["switch_on_real_change"],
        actor_vec=cfg["actor_vec"], cov_reward_scale=cfg["cov_reward_scale"],
        goal_bonus=cfg["goal_bonus"], time_penalty=cfg["time_penalty"],
        stop_cov_at_arrival=True)                    # v16 training/eval setting
    kw["obs_kind"] = "vector"
    return kw


def _snap(sim):
    N = sim.N
    return dict(
        xt=sim.get_pos(true=True).copy(),
        xh=sim.get_pos(true=False).copy(),
        tr=np.array([np.trace(sim.get_cov(i)) for i in range(N)]),
        sw=np.array([s is not None for s in sim.swarm_ids], dtype=bool),
        gr=np.array(sim.goal_reached, dtype=bool),
    )


def run(method, kw, actor, map_seed, noise_seed, steps=EVAL_STEPS):
    eval_kw = {**kw, "max_steps": steps, **T._pinned_layout_kw(kw)}
    if method == "heuristic":
        env = SwarmParallelEnv(seed=map_seed, **eval_kw)
        env.reset(seed=map_seed)
        sk = dict(env._sim_kwargs)
        env.close()
        np.random.seed(int(noise_seed))
        sim = DynamicSwarmRL(seed=map_seed, **sk)
        env = None
    else:
        np.random.seed(int(noise_seed))
        env = SwarmParallelEnv(seed=map_seed, **eval_kw)
        obs, _ = env.reset(seed=map_seed)
        sim = env.sim

    N = sim.N
    goals = np.array(sim.final_goals, dtype=float).copy()
    rec = [_snap(sim)]
    for t in range(steps):
        if method == "heuristic":
            sim.step()
        else:
            if not env.agents:          # all retired (arrived)
                break
            ags = list(env.agents)
            if method == "solo":
                acts = {a: 1 for a in ags}
            elif method == "coop":
                acts = {a: 0 for a in ags}
            else:
                vecs = np.stack([obs[a] for a in ags]).astype(np.float32)
                with torch.no_grad():
                    am = actor(torch.as_tensor(vecs)).probs.argmax(-1).numpy()
                acts = {a: int(v) for a, v in zip(ags, am)}
            obs, *_ = env.step(acts)
            sim = env.sim
        rec.append(_snap(sim))
        if all(sim.goal_reached) and method == "heuristic":
            break
    if env is not None:
        env.close()
    out = {k: np.stack([r[k] for r in rec]) for k in rec[0]}
    out["goals"] = goals
    out["leaves"] = int(sim.leave_events)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--maps", type=int, nargs="+", default=[43, 77, 101, 202])
    p.add_argument("--noise", type=int, default=3)
    p.add_argument("--methods", nargs="+", default=["solo", "coop", "heuristic", "rl"])
    p.add_argument("--out", default="per_robot_v16.npz")
    a = p.parse_args()

    cfg = json.load(open(os.path.join(MD, "obs_config.json")))
    kw = build_kw(cfg)
    actor = T.MLPActor(vec_dim=cfg["vec_actor_dim"])
    actor.load_state_dict(torch.load(os.path.join(MD, "best_actor.pt"),
                                     map_location="cpu", weights_only=True))
    actor.eval()

    store = {}
    for m in a.methods:
        for ms in a.maps:
            for k in range(a.noise):
                ns = ms + 101 * k                      # same noise convention as task_eval
                r = run(m, kw, actor, ms, ns)
                arr = np.where(r["gr"].any(0), r["gr"].argmax(0), -1)
                print(f"{m:9s} map={ms:3d} noise={ns:4d} steps={len(r['tr'])-1:3d} "
                      f"goals={int(r['gr'][-1].sum()):2d}/12 leaves={r['leaves']:3d} "
                      f"arr_mean={arr[arr>0].mean() if (arr>0).any() else float('nan'):.0f}",
                      flush=True)
                key = f"{m}|{ms}|{ns}"
                for f in ("xt", "xh", "tr", "sw", "gr", "goals"):
                    store[f"{key}|{f}"] = r[f]
                store[f"{key}|leaves"] = np.array(r["leaves"])
    np.savez_compressed(a.out, **store)
    print("saved", a.out)


if __name__ == "__main__":
    main()
