"""True paths of the five-choice policy (check run, best checkpoint) on a fork map, same map and noise as trace.py."""
import sys, numpy as np
sys.path.insert(0, "/root/impl/lv5")
import ev_common as E
torch = E.torch
OUT = "/root/impl/fork"
for ms in [int(x) for x in sys.argv[2:]]:
    name = sys.argv[1]
    E.ipg.configure(**dict(E.T.INTERACTIVE_PG_GAINS))
    actor = E.load_actor(name); kw = dict(E.KW); kw["actor_vec"] = "v3lv5"
    np.random.seed(int(ms)); env = E.SwarmParallelEnv(seed=ms, **kw); obs, _ = env.reset(seed=ms); sim = env.sim
    X = [np.array(sim.x_true, float).copy()]; SW = []; GR = []; TR = []; LV = []
    for t in range(700):
        if not env.agents:
            break
        ags = list(env.agents); v = np.stack([obs[a] for a in ags]).astype(np.float32)
        with torch.no_grad():
            am = actor(torch.as_tensor(v)).probs.argmax(-1).numpy()
        lv = np.full(sim.N, -1)
        for a, x in zip(ags, am):
            lv[int(a.split("_")[1])] = int(x)
        obs, *_ = env.step({a: int(x) for a, x in zip(ags, am)}); sim = env.sim
        X.append(np.array(sim.x_true, float).copy()); SW.append([-1 if s is None else int(s) for s in sim.swarm_ids]); GR.append([bool(g) for g in sim.goal_reached])
        TR.append([float(np.trace(sim.get_cov(i))) for i in range(sim.N)]); LV.append(lv)
        if all(sim.goal_reached):
            break
    env.close()
    d = dict(X=np.array(X), SW=np.array(SW), GR=np.array(GR), TR=np.array(TR), LV=np.array(LV), starts=np.array(sim.starts, float), goals=np.array(sim.final_goals, float), lms=np.array(sim.landmarks, float).reshape(-1, 2))
    np.savez(f"{OUT}/trace_{ms}_{name}.npz", **d)
    n = d["X"].shape[1]; GRa, SWa = d["GR"], d["SW"]
    arr = np.array([(np.argmax(GRa[:, i]) + 1) if GRa[:, i].any() else 700 for i in range(n)])
    path = np.array([np.linalg.norm(np.diff(d["X"][: arr[i] + 1, i], axis=0), axis=1).sum() for i in range(n)])
    tr = np.array([d["TR"][: arr[i], i].sum() for i in range(n)]) / 630.0
    big = np.array([max([np.sum(SWa[t] == s) for s in set(SWa[t]) if s >= 0] or [0]) for t in range(len(SWa))])
    st, go = d["starts"], d["goals"]; c0 = st.mean(0); u = go.mean(0) - c0; u /= np.linalg.norm(u); side = ((go - c0) @ np.array([-u[1], u[0]])) > 0
    over = np.where(big > 12)[0]
    lvc = [int((d["LV"][:30] == k).sum()) for k in range(5)]
    print(f"map {ms} {name}: cost {np.mean(0.4 * arr + tr):.1f} = time {0.4 * arr.mean():.1f} + uncertainty {tr.mean():.1f} | arrival {arr.mean():.0f} s (groups {arr[side].mean():.0f} / {arr[~side].mean():.0f}) | path {path.mean():.0f} m"
          f" | largest swarm at 1,2,3,5,10,20,30,60,100 s: {[int(big[k]) for k in (0, 1, 2, 4, 9, 19, 29, 59, 99)]} | more than 12 together until {int(over[-1]) + 1 if len(over) else 0} s | choices in the first 30 s any/solo/46/30/18: {lvc}")
