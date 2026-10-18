"""Compare env reward (evalmatch) of RL v14 actor vs heuristic interactive-PG controller."""
import os, sys, json, time
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import train_hybrid_v2 as T
from swarm_pettingzoo_env import SwarmParallelEnv
from dynamic_swarm_rl import DynamicSwarmRL
import interactive_pg_controller as ipg

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
MD = "models_ipg_conic_v14"
cfg = json.load(open(os.path.join(MD, "obs_config.json")))
MAPS=[43]
NNOISE=1
EVAL_STEPS = 2000
STOPCOV = "stopcov" in sys.argv
SUF = "_stopcov" if STOPCOV else ""
BRK_ROBOT = 7
BRK_STEPS = list(range(275, 286)) + list(range(328, 346)) + list(range(355, 361))
PARTS = ["r_cov", "r_time", "r_switch", "r_goal", "r_progress"]

ipg.configure(**T.INTERACTIVE_PG_GAINS)
kw = T.depot1_kwargs(43, 1.0, cfg["sense_radius"], 64, 96, 1500, cfg["max_uncertainty"], 0.8,
    layout_mode="conic", cluster_jitter=0.0, cov_cost_mode="log", cov_team_frac=0.0,
    fixed_horizon=True, reward_mode="evalmatch", controller_mode="interactive_pg",
    action_hold=cfg["action_hold"], landmark_spacing=320.0, progress_coef=cfg["progress_coef"],
    switch_penalty=cfg["switch_penalty"], cov_credit=cfg["cov_credit"],
    switch_on_real_change=cfg["switch_on_real_change"], actor_vec=cfg["actor_vec"],
    cov_reward_scale=cfg["cov_reward_scale"], goal_bonus=cfg["goal_bonus"], time_penalty=cfg["time_penalty"], stop_cov_at_arrival=STOPCOV)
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
    PT = {}
    _orig_rew = env._reward_evalmatch
    def _rec(ri, *a, **k):
        tot, parts = _orig_rew(ri, *a, **k)
        PT[(env.current_step - 1, ri)] = (tot, dict(parts))
        return tot, parts
    env._reward_evalmatch = _rec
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
    return dict(R=R, SW=SW, SZ=SZ, arr=arr, n=nsteps, PT=PT)

res = {m: run(m, 43, 43) for m in ["rl", "heuristic"]}
N = 12; x = np.arange(EVAL_STEPS)
def ev(sw):
    d = np.diff(np.r_[0, sw.astype(int)]); return np.where(d == 1)[0], np.where(d == -1)[0]
for m, r in res.items():
    R = np.nan_to_num(r["R"]); r["Rf"] = R.sum(0)
    r["Rt"] = np.array([R[:r["arr"][i]+1, i].sum() if r["arr"][i] is not None else R[:, i].sum() for i in range(N)])
    r["ev"] = [ev(r["SW"][:, i]) for i in range(N)]
    print(m, "team full %.1f trunc %.1f" % (r["Rf"].sum(), r["Rt"].sum()))
print("robot | RL joins leaves(steps) arr Rtrunc Rfull | H same")
for i in range(N):
    s = "%2d" % i
    for m in res:
        r = res[m]; j, l = r["ev"][i]
        s += " | %s %s arr=%s Rt=%.1f Rf=%.1f" % (list(j), list(l), r["arr"][i], r["Rt"][i], r["Rf"][i])
    print(s)
for m in res:
    r=res[m]; fl=[ (r["ev"][i][1][-1] if len(r["ev"][i][1]) else None) for i in range(N)]
    gap=[r["arr"][i]-fl[i] for i in range(N) if fl[i] is not None and r["arr"][i] is not None]
    pre=[r["SW"][:r["arr"][i]+1, i].mean() for i in range(N) if r["arr"][i] is not None]
    print(m, "arrival-lastleave gap", gap, "mean in-swarm frac before arrival %.3f" % np.mean(pre))
lastf = max([a for r in res.values() for a in r["arr"] if a is not None] + [0])
XL = min(lastf + 100, EVAL_STEPS)
COL = {"rl": "tab:blue", "heuristic": "tab:orange"}
def segplot(ax, y, sw, c, n):
    d = np.diff(np.r_[0, sw[:n].astype(int), 0]); 
    b = np.r_[0, np.where(np.diff(sw[:n].astype(int)) != 0)[0] + 1, n]
    for a, e in zip(b[:-1], b[1:]):
        e2 = min(e + 1, n)
        if sw[a]: ax.plot(x[a:e2], y[a:e2], c=c, lw=2.0, ls="-")
        else: ax.plot(x[a:e2], y[a:e2], c=c, lw=0.9, ls=":")
def fig(kind, fn):
    f, axs = plt.subplots(4, 3, figsize=(20, 16), sharex=True)
    for i, ax in enumerate(axs.flat):
        tl = []
        for m in ["rl", "heuristic"]:
            r = res[m]; c = COL[m]; R = np.nan_to_num(r["R"][:, i])
            y = np.cumsum(R) if kind == "cum" else R
            segplot(ax, y, r["SW"][:, i], c, EVAL_STEPS)
            j, l = r["ev"][i]
            ax.plot(j, y[j], "^", c=c, mec="k", ms=8); ax.plot(l, y[l], "v", c=c, mec="k", ms=8)
            a = r["arr"][i]
            if a is not None: ax.plot(a, y[a], "*", c=c, mec="k", ms=15)
            tl.append("%s j%d/l%d L@%s arr=%s R=%.0f" % ("RL" if m == "rl" else "H", len(j), len(l), ",".join(map(str, l)) or "-", a, r["Rt"][i]))
        if kind == "step": ax.set_yscale("symlog", linthresh=0.5)
        tr = ax.get_xaxis_transform()
        ax.fill_between(x, -0.10, -0.06, where=res["rl"]["SW"][:, i], color="tab:blue", transform=tr, clip_on=False, step="post")
        ax.fill_between(x, -0.05, -0.01, where=res["heuristic"]["SW"][:, i], color="tab:orange", transform=tr, clip_on=False, step="post")
        if kind == 'cum':
            ys = np.r_[[np.cumsum(np.nan_to_num(res[m]['R'][:XL, i])) for m in res]]; ax.set_ylim(ys.min() - 5, ys.max() + 8)
        ax.set_xlim(0, XL); ax.grid(alpha=.3)
        ax.set_title("robot %d\n%s\n%s" % (i, tl[0], tl[1]), fontsize=8.5)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], c="tab:blue", lw=2, label="RL v14 in swarm"), Line2D([], [], c="tab:blue", lw=.9, ls=":", label="RL solo"),
         Line2D([], [], c="tab:orange", lw=2, label="heuristic in swarm"), Line2D([], [], c="tab:orange", lw=.9, ls=":", label="heuristic solo"),
         Line2D([], [], marker="^", ls="", c="gray", mec="k", label="join"), Line2D([], [], marker="v", ls="", c="gray", mec="k", label="leave"),
         Line2D([], [], marker="*", ls="", c="gray", mec="k", ms=12, label="arrival")]
    f.legend(handles=h, loc="upper right", ncol=7)
    f.suptitle("%s reward per robot, map 43 noise 43, fixed 2000-step horizon (stop_cov_at_arrival=%s); %s\nR = reward summed to & incl. arrival (v14 training objective). Bars under panels: in swarm (blue RL / orange heur). RL team trunc=%.0f full=%.0f | H trunc=%.0f full=%.0f"
               % ("Per-step" if kind == "step" else "Cumulative", STOPCOV, "symlog y (linthresh 0.5)" if kind == "step" else "linear y",
                  res["rl"]["Rt"].sum(), res["rl"]["Rf"].sum(), res["heuristic"]["Rt"].sum(), res["heuristic"]["Rf"].sum()), fontsize=11)
    f.tight_layout(rect=[0, 0, 1, .94]); f.subplots_adjust(hspace=.5); f.savefig(fn, dpi=110); plt.close(f)
fig("step", "fig_v14_per_robot_step%s.png" % SUF); fig("cum", "fig_v14_per_robot_cumulative%s.png" % SUF)
for m in res:
    r = res[m]; print("BREAKDOWN robot %d %s (step t = loop index; sw = in swarm after step)" % (BRK_ROBOT, m))
    print("   t  sw  total    r_switch   r_cov     r_time   r_goal  r_progress  raw")
    for t in BRK_STEPS:
        if (t, BRK_ROBOT) not in r["PT"]: print("%4d  (no reward: robot retired)" % t); continue
        tot, P = r["PT"][(t, BRK_ROBOT)]
        print("%4d  %d  %8.4f  %8.4f  %8.4f  %8.4f  %6.1f  %8.4f  %8.4f" % (t, r["SW"][t, BRK_ROBOT], tot, P["r_switch"], P["r_cov"], P["r_time"], P["r_goal"], P["r_progress"], P.get("raw_unclipped", tot)))
    a = r["arr"]
    for i in range(N):
        post = np.nan_to_num(r["R"][a[i]+1:, i]) if a[i] is not None else np.array([])
        print("POSTARR %s robot %d arr=%s Rt=%.2f post-arrival sum=%.4f max|r|=%.4f" % (m, i, a[i], r["Rt"][i], post.sum(), np.abs(post).max() if post.size else 0))
print("XL", XL)
if "noagg" in sys.argv: sys.exit(0)
for name, maps in [("map43", [43]), ("4maps", [43, 77, 101, 202])]:
    a = T.task_eval(actor, kw, "cpu", 43, 600, n_noise_seeds=3, map_seeds=maps, mlp_only=mlp_only)
    h = T.heuristic_eval(kw, "cpu", 43, 600, n_noise_seeds=3, map_seeds=maps)
    for lab, d in [("RL v14", a), ("heuristic", h)]:
        print("AGG %s %-9s score=%.1f goals=%.2f mean_cov=%.1f finish=%.0f leaves=%.1f" % (name, lab, d["score"], d["goals"], d["mean_cov"], d["finish_step"], d["leaves"]), flush=True)

