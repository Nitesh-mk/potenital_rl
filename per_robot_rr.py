"""Per-robot rollouts on held-out random_encounter maps (fixed EKF, 12 robots).
Methods: solo, heur_default (0.95/0.70), heur_tuned (0.85/0.70), R3f (models_rrf_R3 best).
Writes an npz with keys "method|map|noise|field" (xt, xh, tr, sw, gr, goals, spacing).
    python per_robot_rr.py --maps 603 604 602 606 --noise 3 --methods solo heur_default --out per_robot_rr_a.npz
"""
import os, sys, json, argparse, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(HERE)
import centralized_ekf_gpt as C, train_hybrid_v2 as T, interactive_pg_controller as ipg
from swarm_pettingzoo_env import SwarmParallelEnv
from dynamic_swarm_rl import DynamicSwarmRL
C.CONSISTENT_EKF = True
RANGE = (320.0, 800.0)
RL = {"R3f": "models_rrf_R3", "R1f": "models_rrf_R1"}

def kw_for(actor_vec="full"):
    kw = T.depot1_kwargs(43, 1.0, 50, 64, 96, 600, 800, 0.8, layout_mode="random_encounter", fixed_horizon=True,
        reward_mode="evalmatch", controller_mode="interactive_pg", action_hold="none", landmark_spacing=320.0,
        progress_coef=0.0, switch_penalty=0.2, cov_credit="own", switch_on_real_change=True, actor_vec=actor_vec,
        cov_reward_scale=2.0, goal_bonus=0.0, time_penalty=4.8, stop_cov_at_arrival=True)
    kw["obs_kind"] = "vector"; kw["landmark_spacing_range"] = RANGE
    return {**kw, "max_steps": 600, **T._pinned_layout_kw(kw)}

def snap(sim):
    return dict(xt=sim.get_pos(true=True).copy(), xh=sim.get_pos(true=False).copy(),
                tr=np.array([np.trace(sim.get_cov(i)) for i in range(sim.N)]),
                sw=np.array([s is not None for s in sim.swarm_ids], bool),
                gr=np.array(sim.goal_reached, bool))

def run(method, ms, ns):
    gj = 0.85 if method == "heur_tuned" else 0.95
    ipg.configure(**{**T.INTERACTIVE_PG_GAINS, "gamma_join": gj, "gamma_stay": 0.70})
    actor = None
    if method in RL:
        cfg = json.load(open(os.path.join(RL[method], "obs_config.json")))
        actor = T.MLPActor(vec_dim=cfg["vec_actor_dim"])
        actor.load_state_dict(torch.load(os.path.join(RL[method], "best_actor.pt"), weights_only=True)); actor.eval()
        kw = kw_for(cfg["actor_vec"])
    else:
        kw = kw_for()
    if method.startswith("heur"):
        env = SwarmParallelEnv(seed=ms, **kw); env.reset(seed=ms); sk = dict(env._sim_kwargs)
        spc = env.episode_landmark_spacing; env.close()
        np.random.seed(ns); sim = DynamicSwarmRL(seed=ms, **sk); env = None
    else:
        np.random.seed(ns); env = SwarmParallelEnv(seed=ms, **kw); obs, _ = env.reset(seed=ms)
        sim = env.sim; spc = env.episode_landmark_spacing
    goals = np.array(sim.final_goals, float).copy()
    rec = [snap(sim)]
    for t in range(600):
        if env is None:
            sim.step()
        else:
            if not env.agents: break
            ags = list(env.agents)
            if method == "solo":
                acts = {a: 1 for a in ags}
            else:
                v = np.stack([obs[a] for a in ags]).astype(np.float32)
                with torch.no_grad():
                    am = actor(torch.as_tensor(v)).probs.argmax(-1).numpy()
                acts = {a: int(x) for a, x in zip(ags, am)}
            obs, *_ = env.step(acts); sim = env.sim
        rec.append(snap(sim))
        if all(sim.goal_reached): break
    if env is not None: env.close()
    out = {k: np.stack([r[k] for r in rec]) for k in rec[0]}
    out["goals"] = goals; out["spacing"] = np.array(spc)
    return out

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--maps", type=int, nargs="+", default=[603, 604, 602, 606])
    p.add_argument("--noise", type=int, default=3)
    p.add_argument("--methods", nargs="+", default=["solo", "heur_default", "heur_tuned", "R3f"])
    p.add_argument("--out", default="per_robot_rr.npz")
    a = p.parse_args()
    store = {}
    for m in a.methods:
        for ms in a.maps:
            for k in range(a.noise):
                ns = ms + 101 * k
                r = run(m, ms, ns)
                arr = np.where(r["gr"].any(0), r["gr"].argmax(0), -1)
                print(f"{m:13s} map={ms} sp={float(r['spacing']):.0f} noise={ns} steps={len(r['tr'])-1} goals={int(r['gr'][-1].sum())}/12 arr_mean={arr[arr>0].mean():.0f}", flush=True)
                for f in ("xt", "xh", "tr", "sw", "gr", "goals", "spacing"):
                    store[f"{m}|{ms}|{ns}|{f}"] = r[f]
    np.savez_compressed(a.out, **store); print("saved", a.out)
