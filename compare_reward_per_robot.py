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
MAPS=[43]
NNOISE=1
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
        np.random.seed(noise)
        env = SwarmParallelEnv(seed=ms, **eval_kw); obs, _ = env.reset(seed=ms)
    else:
        env = SwarmParallelEnv(seed=ms, **eval_kw); obs, _ = env.reset(seed=ms)
        np.random.seed(noise)
        sim = DynamicSwarmRL(seed=ms, **env._sim_kwargs)
        env.sim = sim
        _orig = sim.step_physics
        def _heur_step(force_solo_flags=None, **k):
            sim.step_physics = _orig
            try: sim.step()
            finally: sim.step_physics = _heur_step
        sim.step_physics = _heur_step
        pos = sim.get_pos()
        for i in range(env.n_robots):
            d = float(np.linalg.norm(sim.final_goals[i] - pos[i]))
            env._initial_dist[i] = max(d, 1.0); env._prev_goal_dist[i] = d
            env._prev_cov_trace[i] = float(np.trace(sim.get_cov(i)))
        env._prev_swarm_ids = [None]*env.n_robots
        env._team_cov_cache = (-1, 0.0)
    N = env.n_robots; names = list(env.possible_agents)
    R = np.full((EVAL_STEPS, N), np.nan); SW = np.zeros((EVAL_STEPS, N), bool); SZ = np.zeros((EVAL_STEPS, N), int)
    arr = [None]*N; nsteps = EVAL_STEPS
    for t in range(EVAL_STEPS):
        if not env.agents: nsteps = t; break
        ags = list(env.agents)
        if method == "rl":
            with torch.no_grad():
                vecs = np.stack([obs[a] for a in ags]).astype(np.float32) if mlp_only else None
                probs = actor(torch.as_tensor(vecs)).probs if mlp_only else actor(
                    torch.as_tensor(np.stack([obs[a]["image"] for a in ags])),
                    torch.as_tensor(np.stack([obs[a]["vec"] for a in ags]), dtype=torch.float32)).probs
            acts = {a: int(v) for a, v in zip(ags, probs.argmax(-1).numpy())}
        else:
            acts = {a: 0 for a in ags}
        obs, rew, _, _, _ = env.step(acts)
        for a, v in rew.items(): R[t, names.index(a)] = v
        sids = list(env.sim.swarm_ids)
        for i in range(N):
            SW[t, i] = sids[i] is not None
            SZ[t, i] = sum(1 for s in sids if s is not None and s == sids[i]) if sids[i] is not None else 1
            if arr[i] is None and env.sim.goal_reached[i]: arr[i] = t
    env.close()
    return dict(R=R, SW=SW, SZ=SZ, arr=arr, n=nsteps)

res = {m: run(m, 43, 43) for m in ["rl", "heuristic"]}
N = 12; x = np.arange(EVAL_STEPS)
def ev(sw):
    d = np.diff(np.r_[0, sw.astype(int)]); return np.where(d == 1)[0], np.where(d == -1)[0]
tab = []
for m, r in res.items():
    print(m, "team total", np.nansum(r["R"]))
for i in range(N):
    row = [i]
    for m in res:
        r = res[m]; j, l = ev(r["SW"][:, i]); row += [len(j), len(l), np.nansum(r["R"][:, i]), r["arr"][i]]
    tab.append(row)
print("robot | RL j l rew arr | H j l rew arr")
for row in tab: print("%2d | %d %d %8.1f %s | %d %d %8.1f %s" % tuple(row))
lastf = max([a for r in res.values() for a in r["arr"] if a is not None] + [0])
XL = min(max(lastf + 50, 700), EVAL_STEPS)
def lims(ax, y):
    ax.set_yscale("symlog", linthresh=1.0)
def per(m, xl, fn):
    r = res[m]; fig, axs = plt.subplots(4, 3, figsize=(18, 16), sharex=True)
    for i, ax in enumerate(axs.flat):
        y = r["R"][:, i]; ax.plot(x, y, lw=.8, c="tab:blue" if m == "rl" else "tab:orange", label="reward")
        sw = r["SW"][:, i]; j, l = ev(sw)
        d = np.diff(np.r_[0, sw.astype(int), 0]); st, en = np.where(d == 1)[0], np.where(d == -1)[0]
        for k, (a, b) in enumerate(zip(st, en)): ax.axvspan(a, b, color="lightgreen", alpha=.4, label="in swarm" if k == 0 else None)
        for k, a in enumerate(j): ax.axvline(a, c="g", ls="--", lw=.7); ax.plot(a, 0, "g^", ms=8, label="join" if k == 0 else None)
        for k, a in enumerate(l): ax.axvline(a, c="r", ls="--", lw=.7); ax.plot(a, 0, "rv", ms=8, label="leave" if k == 0 else None)
        if r["arr"][i] is not None:
            ax.plot(r["arr"][i], np.nan_to_num(y[r["arr"][i]]), "k*", ms=14, label="goal")
            ax.annotate(f"{np.nan_to_num(y[r['arr'][i]]):.0f}", (r["arr"][i], np.nan_to_num(y[r['arr'][i]])), fontsize=8)
        ax.set_yscale("symlog", linthresh=0.5); ax.set_xlim(0, xl); ax.grid(alpha=.3)
        ax.set_title(f"robot {i}: joins={len(j)} leaves={len(l)} R={np.nansum(y):.1f}", fontsize=10)
    h, lb = [], []
    for ax in axs.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lb: h.append(hh); lb.append(ll)
    fig.legend(h, lb, loc="upper right", ncol=5)
    fig.suptitle(f"{m.upper()} per-robot env reward (map 43, noise 43), symlog y; team total {np.nansum(r['R']):.1f}")
    fig.tight_layout(rect=[0, 0, 1, .96]); fig.savefig(fn, dpi=120); plt.close(fig)
per("rl", XL, "fig_reward_per_robot_rl.png"); per("heuristic", XL, "fig_reward_per_robot_heuristic.png")
per("rl", EVAL_STEPS, "fig_reward_per_robot_rl_full.png"); per("heuristic", EVAL_STEPS, "fig_reward_per_robot_heuristic_full.png")
fig, axs = plt.subplots(4, 3, figsize=(18, 16), sharex=True)
for i, ax in enumerate(axs.flat):
    for m, c in [("rl", "tab:blue"), ("heuristic", "tab:orange")]:
        r = res[m]; ax.plot(x, r["R"][:, i], c=c, lw=.8, label=m)
        if r["arr"][i] is not None: ax.plot(r["arr"][i], np.nan_to_num(r["R"][r["arr"][i], i]), "*", c=c, mec="k", ms=12)
    ax.set_yscale("symlog", linthresh=0.5); lo = ax.get_ylim()[0]
    tr = ax.get_xaxis_transform()
    ax.fill_between(x, -0.10, -0.06, where=res["rl"]["SW"][:, i], color="tab:blue", transform=tr, clip_on=False, step="post")
    ax.fill_between(x, -0.05, -0.01, where=res["heuristic"]["SW"][:, i], color="tab:orange", transform=tr, clip_on=False, step="post")
    jr, _ = ev(res["rl"]["SW"][:, i]); jh, _ = ev(res["heuristic"]["SW"][:, i])
    ax.set_title(f"robot {i}: RL R={np.nansum(res['rl']['R'][:, i]):.0f} j={len(jr)} | H R={np.nansum(res['heuristic']['R'][:, i]):.0f} j={len(jh)}", fontsize=10)
    ax.set_xlim(0, XL); ax.grid(alpha=.3)
axs.flat[0].legend()
fig.suptitle("Per-robot reward RL (blue) vs heuristic (orange); bars under panels = in swarm (blue RL, orange heuristic)")
fig.tight_layout(rect=[0, 0, 1, .96]); fig.subplots_adjust(hspace=.35); fig.savefig("fig_reward_per_robot_compare.png", dpi=120)
print("XL", XL, "saved")
