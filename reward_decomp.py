"""Which reward term is carrying the ep_r rise? Accumulates the evalmatch
components over training-distribution episodes for two checkpoints."""
import sys, numpy as np, torch
torch.set_num_threads(1)
import train_hybrid_v2 as T
import interactive_pg_controller as ipg

ipg.configure(**T.INTERACTIVE_PG_GAINS)
MAPS = [11, 22, 33]

kw = T.depot1_kwargs(
    seed=43, dt=1.0, sense_radius=50.0, actor_size=64, critic_size=96,
    max_steps=600, max_uncertainty=2000.0, w_cov=0.8,
    layout_mode="conic", fixed_horizon=True, reward_mode="evalmatch",
    controller_mode="interactive_pg", action_hold="none",
    landmark_spacing=320.0, progress_coef=0.01, switch_penalty=0.2,
)

KEYS = ("r_goal", "r_progress", "r_cov", "r_time", "r_switch")


def run(actor, map_seed):
    np.random.seed(map_seed + 5)
    env = T.SwarmParallelEnv(seed=map_seed, **kw)
    obs, _ = env.reset(seed=map_seed)
    acc = {k: 0.0 for k in KEYS}
    cov_sum, n = 0.0, 0
    for t in range(600):
        if not env.agents:
            break
        ags = list(env.agents)
        with torch.no_grad():
            im = np.stack([obs[a]["image"] for a in ags])
            ve = np.stack([obs[a]["vec"] for a in ags])
            p = actor(torch.as_tensor(im), T._vec_t(ve, "cpu")).probs
            am = torch.argmax(p, dim=-1).numpy()
        obs, _, _, _, _ = env.step({a: int(v) for a, v in zip(ags, am)})
        parts = env._last_reward_parts or {}
        for k in KEYS:                     # parts are agent-averaged
            acc[k] += float(parts.get(k, 0.0)) * len(ags)
        cov_sum += float(np.mean([np.trace(env.sim.get_cov(i))
                                  for i in range(env.sim.N)]))
        n += 1
    sim = env.sim
    out = dict(acc)
    out["ep_r"] = sum(acc.values())
    out["mean_cov"] = cov_sum / max(n, 1)
    out["goals"] = int(sum(sim.goal_reached))
    out["leaves"] = int(sim.leave_events)
    env.close()
    return out


for tag, path in (("553k best", "./models_ipg_conic_v3/best_actor.pt"),
                  ("latest", "./models_ipg_conic_v3/latest_actor.pt")):
    a = T.HybridActor(img_ch=T.ACTOR_CH_V2, vec_dim=T.VEC_ACTOR_V2)
    a.load_state_dict(torch.load(path, map_location="cpu"))
    a.eval()
    rs = [run(a, m) for m in MAPS]
    m = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
    print("\n=== %s (%s) ===" % (tag, path))
    for ms, r in zip(MAPS, rs):
        print("   map %3d: ep_r %8.1f  cov %6.1f  leaves %3d  r_switch %8.1f"
              % (ms, r["ep_r"], r["mean_cov"], r["leaves"], r["r_switch"]))
    print("  MEAN ep_r %8.1f   cov %6.1f   goals %4.1f   leaves %4.1f"
          % (m["ep_r"], m["mean_cov"], m["goals"], m["leaves"]))
    for k in KEYS:
        print("    %-11s %9.1f" % (k, m[k]))
    print("    implied bit-flips/episode: %.0f  (actual leaves %.0f)"
          % (-m["r_switch"] / 0.2, m["leaves"]))
