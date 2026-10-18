"""Audit: are the covariance normalizers sane, can the networks see covariance,
and what is the critic's explained variance actually explaining?"""
import numpy as np, torch
torch.set_num_threads(1)
import train_hybrid_v2 as T
import interactive_pg_controller as ipg
from swarm_image_obs_v2 import _auto_mag, _cov_quadform, _EGO_TARGET_FRAC, _WORLD_TARGET_FRAC
from swarm_image_obs import DEFAULT_WORLD

ipg.configure(**T.INTERACTIVE_PG_GAINS)
MAX_UNC, COV_REF, N, H, GAMMA = 2000.0, 420.0, 12, 600, 0.999
MAPS = (11, 22, 33)
kw = T.depot1_kwargs(
    seed=43, dt=1.0, sense_radius=50.0, actor_size=64, critic_size=96,
    max_steps=H, max_uncertainty=MAX_UNC, w_cov=0.8,
    layout_mode="conic", fixed_horizon=True, reward_mode="evalmatch",
    controller_mode="interactive_pg", action_hold="none",
    landmark_spacing=320.0, progress_coef=0.01, switch_penalty=0.2)

actor = T.HybridActor(img_ch=T.ACTOR_CH_V2, vec_dim=T.VEC_ACTOR_V2)
actor.load_state_dict(torch.load("./models_ipg_conic_v3/best_actor.pt",
                                 map_location="cpu"))
actor.eval()

# ellipse pixel geometry, exactly as the renderers compute it
sense = 50.0
a_scale = (64 - 1) / (2 * sense)
a_mag = _auto_mag(MAX_UNC, _EGO_TARGET_FRAC * sense)
wx = DEFAULT_WORLD[1] - DEFAULT_WORLD[0]
c_scale = (96 - 1) / wx
c_mag = _auto_mag(MAX_UNC, _WORLD_TARGET_FRAC * wx)


def ellipse_px(P):
    _, sa = _cov_quadform(P, a_mag)
    _, sc = _cov_quadform(P, c_mag)
    return sa * a_scale, sc * c_scale


traces = {"RL": [], "heuristic": []}
apx, cpx, trace_for_px = [], [], []
G = {k: [] for k in ("total", "goal", "cov_team", "cov_own", "switch",
                     "progress", "time")}
feat_remaining, feat_arrived, own_swarm_future = [], [], []

for ms in MAPS:
    # ---- RL episode: per-agent reward components -------------------------
    np.random.seed(ms + 5)
    env = T.SwarmParallelEnv(seed=ms, **kw)
    obs, _ = env.reset(seed=ms)
    comp = {k: np.zeros((H, N)) for k in G}
    arrived_flag = np.zeros((H, N))
    in_swarm = np.zeros((H, N))
    prev_arr = np.zeros(N, bool)
    for t in range(H):
        ags = list(env.agents)
        with torch.no_grad():
            im = np.stack([obs[a]["image"] for a in ags])
            ve = np.stack([obs[a]["vec"] for a in ags])
            am = actor(torch.as_tensor(im), T._vec_t(ve, "cpu")).probs.argmax(-1).numpy()
        obs, rew, _, _, _ = env.step({a: int(v) for a, v in zip(ags, am)})
        sim = env.sim
        tr = np.array([np.trace(sim.get_cov(i)) for i in range(N)])
        traces["RL"].extend(tr.tolist())
        team = tr.mean()
        all_done = bool(np.all(sim.goal_reached))
        arr = np.array(env._arrived, bool)
        for i in range(N):
            r_tot = float(rew.get(f"robot_{i}", 0.0))
            r_goal = 100.0 if (arr[i] and not prev_arr[i]) else 0.0
            r_cov = -(600.0 / (COV_REF * N)) * team / H
            r_own = -(600.0 / (COV_REF * N)) * tr[i] / H
            r_time = 0.0 if all_done else -(0.15 / N)
            r_sw = -0.2 if env._switched_mode[i] else 0.0
            comp["total"][t, i] = r_tot
            comp["goal"][t, i] = r_goal
            comp["cov_team"][t, i] = r_cov
            comp["cov_own"][t, i] = r_own
            comp["time"][t, i] = r_time
            comp["switch"][t, i] = r_sw
            comp["progress"][t, i] = r_tot - r_goal - r_cov - r_time - r_sw
            in_swarm[t, i] = sim.swarm_ids[i] is not None
        arrived_flag[t] = arr
        prev_arr = arr.copy()
        if t % 25 == 0:
            for i in range(N):
                a_, c_ = ellipse_px(sim.get_cov(i))
                apx.append(a_); cpx.append(c_); trace_for_px.append(tr[i])
    env.close()

    # discounted returns-to-go per component
    for k in G:
        g = np.zeros((H, N)); run = np.zeros(N)
        for t in range(H - 1, -1, -1):
            run = comp[k][t] + GAMMA * run
            g[t] = run
        G[k].append(g.ravel())
    feat_remaining.append(np.repeat((H - np.arange(H))[:, None], N, 1).ravel())
    feat_arrived.append(arrived_flag.ravel())
    fut = np.zeros((H, N))
    for t in range(H):
        fut[t] = in_swarm[t:t + 167].mean(0)
    own_swarm_future.append(fut.ravel())

    # ---- heuristic episode, same map: covariance range only ---------------
    from dynamic_swarm_rl import DynamicSwarmRL
    e2 = T.SwarmParallelEnv(seed=ms, **kw); e2.reset(seed=ms)
    sk = dict(e2._sim_kwargs); e2.close()
    np.random.seed(ms + 5)
    hs = DynamicSwarmRL(seed=ms, **sk)
    for t in range(H):
        hs.step()
        traces["heuristic"].extend(
            [float(np.trace(hs.get_cov(i))) for i in range(N)])

print("=== 1. covariance range vs the normalizers ===")
print("  max_uncertainty=%.0f (obs clip / ellipse scale), COV_REF=%.0f (reward scale)"
      % (MAX_UNC, COV_REF))
for nm, v in traces.items():
    v = np.array(v)
    print("  %-9s p10 %6.0f  p50 %6.0f  p90 %6.0f  p99 %6.0f  max %6.0f  "
          "frac>max_unc %.3f" % (nm, *np.percentile(v, [10, 50, 90, 99]),
                                  v.max(), (v > MAX_UNC).mean()))
v = np.array(traces["RL"])
print("  critic vec unc_n = trace/%.0f -> p50 %.3f  p90 %.3f  (of a 0..1 range)"
      % (MAX_UNC, np.median(v) / MAX_UNC, np.percentile(v, 90) / MAX_UNC))

print("\n=== 2. how big the covariance ellipses are in pixels ===")
tp, ap, cp = map(np.array, (trace_for_px, apx, cpx))
for lo, hi in ((0, 120), (120, 250), (250, 450), (450, 900), (900, 1e9)):
    m = (tp >= lo) & (tp < hi)
    if m.sum():
        print("  trace %4.0f-%-5s actor ego semi-axis %4.1f px (of 32) | "
              "critic world semi-axis %4.1f px (of 48)   n=%d"
              % (lo, "inf" if hi > 1e8 else "%.0f" % hi, ap[m].mean(),
                 cp[m].mean(), m.sum()))

print("\n=== 3. what explains the critic's target (gamma=%.3f returns) ===" % GAMMA)
Gc = {k: np.concatenate(v) for k, v in G.items()}
tot = Gc["total"]; vt = tot.var()
for k in ("goal", "cov_team", "switch", "progress", "time"):
    share = np.cov(Gc[k], tot)[0, 1] / vt
    print("  %-9s share of Var(return) %6.1f%%   (sd %6.2f)"
          % (k, 100 * share, Gc[k].std()))
rem = np.concatenate(feat_remaining); arrf = np.concatenate(feat_arrived)
X = np.column_stack([np.ones_like(rem), rem, arrf, rem * arrf])
beta, *_ = np.linalg.lstsq(X, tot, rcond=None)
r2 = 1 - ((tot - X @ beta) ** 2).mean() / vt
print("  R^2 from ONLY [steps remaining, already arrived?]: %.3f" % r2)

print("\n=== 4. does an agent's own cooperation show up in its own return? ===")
fut = np.concatenate(own_swarm_future)
pre = arrf < 0.5
for k in ("cov_team", "cov_own"):
    c = np.corrcoef(fut[pre], Gc[k][pre])[0, 1]
    print("  corr(own future time-in-swarm, %-8s return) = %+.3f" % (k, c))
