"""Compare env reward (evalmatch) of RL v13 actor vs heuristic interactive-PG controller."""
import os, sys, json, time
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import train_hybrid_v2 as T
from swarm_pettingzoo_env import SwarmParallelEnv
from dynamic_swarm_rl import DynamicSwarmRL
import interactive_pg_controller as ipg

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
MD = "models_ipg_conic_v13"
cfg = json.load(open(os.path.join(MD, "obs_config.json")))
MAPS = [int(s) for s in sys.argv[1].split(",")] if len(sys.argv) > 1 else list(range(43, 53))
NNOISE = int(sys.argv[2]) if len(sys.argv) > 2 else 3
EVAL_STEPS = 2000
PARTS = ["r_cov", "r_time", "r_switch", "r_goal", "r_progress"]

ipg.configure(**T.INTERACTIVE_PG_GAINS)
kw = T.depot1_kwargs(43, 1.0, cfg["sense_radius"], 64, 96, 1500, cfg["max_uncertainty"], 0.8,
    layout_mode="conic", cluster_jitter=0.0, cov_cost_mode="log", cov_team_frac=0.0,
    fixed_horizon=True, reward_mode="evalmatch", controller_mode="interactive_pg",
    action_hold=cfg["action_hold"], landmark_spacing=320.0, progress_coef=cfg["progress_coef"],
    switch_penalty=cfg["switch_penalty"], cov_credit=cfg["cov_credit"],
    switch_on_real_change=cfg["switch_on_real_change"], actor_vec=cfg["actor_vec"],
    cov_reward_scale=cfg["cov_reward_scale"], goal_bonus=cfg["goal_bonus"], time_penalty=cfg["time_penalty"])
mlp_only = cfg["mlp_only"]
if mlp_only: kw["obs_kind"] = "vector"
actor = T.MLPActor(vec_dim=cfg["vec_actor_dim"]) if mlp_only else T.HybridActor(img_ch=T.ACTOR_CH_V2, vec_dim=cfg["vec_actor_dim"])
actor.load_state_dict(torch.load(os.path.join(MD, "best_actor.pt"), map_location="cpu", weights_only=True)); actor.eval()

def run(method, ms, noise):
    eval_kw = {**kw, "max_steps": EVAL_STEPS, **T._pinned_layout_kw(kw)}
    if method == "rl":
        np.random.seed(noise)                       # as _task_eval_once
        env = SwarmParallelEnv(seed=ms, **eval_kw); obs, _ = env.reset(seed=ms)
    else:
        env = SwarmParallelEnv(seed=ms, **eval_kw); obs, _ = env.reset(seed=ms)
        np.random.seed(noise)                       # as _heuristic_eval_once
        sim = DynamicSwarmRL(seed=ms, **env._sim_kwargs)
        env.sim = sim
        # heuristic makes its own join/leave decisions: env's physics call -> sim.step()
        _orig = sim.step_physics
        def _heur_step(force_solo_flags=None, **k):
            sim.step_physics = _orig          # sim.step() calls step_physics internally
            try: sim.step()
            finally: sim.step_physics = _heur_step
        sim.step_physics = _heur_step
        pos = sim.get_pos()
        for i in range(env.n_robots):
            d = float(np.linalg.norm(sim.final_goals[i] - pos[i]))
            env._initial_dist[i] = max(d, 1.0); env._prev_goal_dist[i] = d
            env._prev_cov_trace[i] = float(np.trace(sim.get_cov(i)))
        env._prev_swarm_ids = list(sim.swarm_ids) if False else [None]*env.n_robots
        env._team_cov_cache = (-1, 0.0)
    R = np.zeros(EVAL_STEPS); C = {p: np.zeros(EVAL_STEPS) for p in PARTS}
    cov_sum, n_acc, finish = 0.0, 0, EVAL_STEPS
    for t in range(EVAL_STEPS):
        if not env.agents: finish = min(finish, t); break
        ags = list(env.agents)
        if method == "rl":
            with torch.no_grad():
                vecs = np.stack([obs[a] for a in ags]).astype(np.float32) if mlp_only else None
                probs = actor(torch.as_tensor(vecs)).probs if mlp_only else actor(
                    torch.as_tensor(np.stack([obs[a]["image"] for a in ags])),
                    torch.as_tensor(np.stack([obs[a]["vec"] for a in ags]), dtype=torch.float32)).probs
            acts = {a: int(v) for a, v in zip(ags, probs.argmax(-1).numpy())}
        else:
            acts = {a: 0 for a in ags}  # ignored
        obs, rew, _, _, _ = env.step(acts)
        lp = env._last_reward_parts
        n_act = len(rew)
        # team mean over all 12 robots (inactive agents contribute 0) -> sum*N == episode team total
        R[t] = sum(rew.values()) / env.n_robots
        for p in PARTS: C[p][t] = lp.get(p, 0.0) * n_act / env.n_robots
        cov_sum += float(np.mean([np.trace(env.sim.get_cov(i)) for i in range(env.sim.N)])); n_acc += 1
        if all(env.sim.goal_reached): finish = min(finish, t + 1)
    s = env.sim; mc = cov_sum / max(n_acc, 1)
    score = 100.0 * sum(s.goal_reached) - 600.0 * mc / T.COV_REF - 0.15 * finish
    env.close()
    return dict(R=R, C=C, score=float(score), goals=int(sum(s.goal_reached)), finish=finish, mean_cov=mc, leaves=int(s.leave_events))

res = {"rl": [], "heuristic": []}
t0 = time.time()
for ms in MAPS:
    for k in range(NNOISE):
        for m in res:
            r = run(m, ms, ms + 101 * k); r["map"] = ms; r["noise"] = ms + 101 * k; res[m].append(r)
            print(f"[{time.time()-t0:6.0f}s] {m:9s} map={ms} noise={ms+101*k} score={r['score']:7.1f} goals={r['goals']} finish={r['finish']} cov={r['mean_cov']:.1f} ep_reward(team-sum)={r['R'].sum()*12:8.1f}", flush=True)

# --- summary
lines = []
def summ(rs, label):
    tot = np.array([r["R"].sum() * 12 for r in rs]); sc = np.array([r["score"] for r in rs])
    comp = {p: np.array([r["C"][p].sum() * 12 for r in rs]) for p in PARTS}
    lines.append(f"{label:24s} n={len(rs):2d}  ep_reward={tot.mean():8.1f} +- {tot.std():6.1f}  score={sc.mean():7.1f} +- {sc.std():6.1f}  "
                 + "  ".join(f"{p}={comp[p].mean():7.1f}" for p in PARTS))
    return tot, comp
for m in res:
    summ([r for r in res[m] if r["map"] == 43], f"{m} map43")
    summ(res[m], f"{m} all maps")
txt = "\n".join(lines); print(txt); open("reward_rl_vs_heuristic_summary.txt", "w").write(txt + "\n")
np.savez("reward_rl_vs_heuristic_data.npz", **{f"{m}_R": np.stack([r["R"] for r in res[m]]) for m in res},
         **{f"{m}_{p}": np.stack([r["C"][p] for r in res[m]]) for m in res for p in PARTS})

# --- plot
def smooth(x, w=15): return np.convolve(x, np.ones(w) / w, mode="same")
col = {"rl": "tab:blue", "heuristic": "tab:orange"}; lab = {"rl": "RL (v13 best_actor)", "heuristic": "Heuristic PG"}
fig, ax = plt.subplots(1, 3, figsize=(19, 5.5)); x = np.arange(1, EVAL_STEPS + 1)
for m in res:
    A = np.stack([r["R"] for r in res[m]]) * 12  # team total per step
    mu, sd = smooth(A.mean(0)), smooth(A.std(0))
    # clip y for readability: goal spikes are large
    ax[0].plot(x, mu, c=col[m], label=lab[m]); ax[0].fill_between(x, mu - sd, mu + sd, color=col[m], alpha=.2)
    Cu = np.cumsum(A, 1); ax[1].plot(x, Cu.mean(0), c=col[m], label=lab[m])
    ax[1].fill_between(x, Cu.mean(0) - Cu.std(0), Cu.mean(0) + Cu.std(0), color=col[m], alpha=.2)
ax[0].set(title="Per-step team reward (sum over 12 robots, 15-step smoothing)", xlabel="step", ylabel="reward / step"); ax[0].set_xlim(0, 700)
ax[1].set(title="Cumulative team reward", xlabel="step", ylabel="cumulative reward")
w = 0.38
for j, m in enumerate(res):
    v = np.array([[r["C"][p].sum() * 12 for p in PARTS] + [r["R"].sum() * 12] for r in res[m]])
    ax[2].bar(np.arange(len(PARTS) + 1) + (j - .5) * w, v.mean(0), w, yerr=v.std(0), color=col[m], label=lab[m], capsize=3)
ax[2].set_xticks(range(len(PARTS) + 1)); ax[2].set_xticklabels(PARTS + ["total"]); ax[2].axhline(0, c="k", lw=.6)
ax[2].set(title="Episode reward by component (team total)")
for a in ax: a.legend(); a.grid(alpha=.3)
fig.suptitle(f"Env reward (evalmatch, cov_scale={cfg['cov_reward_scale']}, goal_bonus={cfg['goal_bonus']}) - maps {MAPS[0]}-{MAPS[-1]} x {NNOISE} noise seeds, 2000 steps\n" + txt.replace("  r_", " r_"), fontsize=7.5)
fig.tight_layout(); fig.savefig("fig_reward_rl_vs_heuristic.png", dpi=130); print("saved")

