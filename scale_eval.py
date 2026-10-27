"""Generalization test: RL (rrf_R3 best) vs heuristic default/tuned vs always-solo
across robot count, arena size, landmark density and layout. Fixed EKF.
    python scale_eval.py CONFIG [CONFIG ...] --out results.json
CONFIG names are keys of CONFIGS below."""
import os, sys, json, time, argparse, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(HERE)
import centralized_ekf_gpt as C, train_hybrid_v2 as T, interactive_pg_controller as ipg
from swarm_pettingzoo_env import SwarmParallelEnv
from dynamic_swarm_rl import DynamicSwarmRL
C.CONSISTENT_EKF = True
CONFIGS = {  # name: (layout, n_robots, arena_scale, landmark_spacing)
    "any_N50_S0.71_lm320":  ("random_100", 50, float(np.sqrt(0.5)), 320.0),
    "any_N100_S1_lm320":    ("random_100", 100, 1.0, 320.0),
    "any_N200_S1.41_lm320": ("random_100", 200, float(np.sqrt(2.0)), 320.0),
    "any_N200_S1_lm320_dense": ("random_100", 200, 1.0, 320.0),
    "any_N100_S1_lm640":    ("random_100", 100, 1.0, 640.0),
    "any_N100_S1_nolm":     ("random_100_nolm", 100, 1.0, 320.0),
    "conic_N50_lm320":      ("conic", 50, 1.0, 320.0),
}
MAPS = [700, 701]
POLICIES = ["R3f", "heur_tuned", "heur_default", "solo"]
ACTOR_DIR = "models_rrf_R3"

def kw_for(layout, n, S, sp, actor_vec="full"):
    max_steps = int(600 * S + 100)
    kw = T.depot1_kwargs(43, 1.0, 50, 64, 96, max_steps, 800, 0.8, layout_mode=layout, fixed_horizon=True,
        reward_mode="evalmatch", controller_mode="interactive_pg", action_hold="none", landmark_spacing=sp,
        progress_coef=0.0, switch_penalty=0.2, cov_credit="own", switch_on_real_change=True, actor_vec=actor_vec,
        cov_reward_scale=2.0, goal_bonus=0.0, time_penalty=4.8, stop_cov_at_arrival=True)
    kw.update(n_robots=n, obs_kind="vector", arena_scale=S)
    # Pin the map to the seed without changing the layout family (the shared
    # helper only knows a few layout names and falls back to "fixed").
    return {**kw, "max_steps": max_steps, "resample_seed": False, "layout_mode": layout}, max_steps

def episode(policy, cfg, ms, actor):
    layout, n, S, sp = cfg
    ipg.configure(**{**T.INTERACTIVE_PG_GAINS, "gamma_join": 0.85 if policy == "heur_tuned" else 0.95, "gamma_stay": 0.70})
    kw, H = kw_for(layout, n, S, sp, "v3" if policy == "R3f" else "full")
    t0 = time.time()
    if policy.startswith("heur"):
        env = SwarmParallelEnv(seed=ms, **kw); env.reset(seed=ms); sk = dict(env._sim_kwargs); env.close()
        np.random.seed(ms); sim = DynamicSwarmRL(seed=ms, **sk); env = None
    else:
        np.random.seed(ms); env = SwarmParallelEnv(seed=ms, **kw); obs, _ = env.reset(seed=ms); sim = env.sim
    N = sim.N; n_lm = len(sim.landmarks)
    tr_sum = np.zeros(N); e2_sum = np.zeros(N); cnt = np.zeros(N); insw = np.zeros(N)
    arr = np.full(N, float(H)); max_sw = 1; sw_size_sum = 0.0; sw_size_n = 0
    for t in range(H):
        was = np.array(sim.goal_reached, bool)
        if env is None:
            sim.step()
        else:
            if not env.agents: break
            ags = list(env.agents)
            if policy == "solo":
                acts = {a: 1 for a in ags}
            else:
                v = np.stack([obs[a] for a in ags]).astype(np.float32)
                with torch.no_grad():
                    am = actor(torch.as_tensor(v)).probs.argmax(-1).numpy()
                acts = {a: int(x) for a, x in zip(ags, am)}
            obs, *_ = env.step(acts); sim = env.sim
        now = np.array(sim.goal_reached, bool)
        tr = np.array([np.trace(sim.get_cov(i)) for i in range(N)])
        e2 = np.sum((sim.get_pos(true=False) - sim.x_true) ** 2, axis=1)
        sw = np.array([s is not None for s in sim.swarm_ids], bool)
        live = ~was
        tr_sum[live] += tr[live]; e2_sum[live] += e2[live]; cnt[live] += 1; insw[live] += sw[live]
        arr[now & ~was] = t + 1
        sizes = [len(v_["members"]) for v_ in sim.swarms.values()]
        if sizes:
            max_sw = max(max_sw, max(sizes)); sw_size_sum += np.mean(sizes); sw_size_n += 1
        if now.all(): break
    if env is not None: env.close()
    m = cnt > 0
    return dict(arrival=float(np.mean(arr)), goals_frac=float(np.mean(arr < H)),
                sigma=float(np.mean(np.sqrt(tr_sum[m] / cnt[m]))), rms_err=float(np.mean(np.sqrt(e2_sum[m] / cnt[m]))),
                phys_1x=float(-np.mean(0.4 * arr + tr_sum / 2520.0)), phys_4x=float(-np.mean(0.4 * arr + tr_sum / 630.0)),
                in_swarm=float(np.mean(insw[m] / cnt[m])), max_swarm=int(max_sw),
                mean_swarm=float(sw_size_sum / max(sw_size_n, 1)), n_landmarks=n_lm, wall_s=time.time() - t0,
                per_robot_arrival=arr.tolist(), per_robot_sigma=np.sqrt(tr_sum / np.maximum(cnt, 1)).tolist())

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("configs", nargs="+"); p.add_argument("--out", required=True)
    p.add_argument("--policies", nargs="+", default=POLICIES); a = p.parse_args()
    cfg_json = json.load(open(os.path.join(ACTOR_DIR, "obs_config.json")))
    actor = T.MLPActor(vec_dim=cfg_json["vec_actor_dim"])
    actor.load_state_dict(torch.load(os.path.join(ACTOR_DIR, "best_actor.pt"), weights_only=True)); actor.eval()
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for c in a.configs:
        for ms in MAPS:
            for pol in a.policies:
                key = f"{c}|{ms}|{pol}"
                if key in res: continue
                r = episode(pol, CONFIGS[c], ms, actor); res[key] = r
                json.dump(res, open(a.out, "w"))
                print(f"{c:26s} map {ms} {pol:12s} arr {r['arrival']:6.1f} goals {r['goals_frac']:.2f} sigma {r['sigma']:5.1f} "
                      f"rms {r['rms_err']:5.1f} phys4x {r['phys_4x']:7.1f} inSw {r['in_swarm']:.2f} maxSw {r['max_swarm']:3d} "
                      f"lm {r['n_landmarks']} ({r['wall_s']:.0f}s)", flush=True)
