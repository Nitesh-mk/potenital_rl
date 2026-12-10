"""Two tests on fork maps with the learned policy (seed 71), same map and noise:
1. everybody is forced solo for the first 30 s, then the policy decides (a coordinated early split);
2. one robot bound for the 'other' destination is forced solo for the whole trip (leaving alone)."""
import sys, numpy as np
sys.path.insert(0, "/root/impl/v3eval")
import ev_common as E
torch = E.torch
actor = {"mixA": E.load_actor("mixA"), "mixB": E.load_actor("mixB")}


def run(ms, pol, override=None, rule="rl"):
    E.ipg.configure(**dict(E.T.INTERACTIVE_PG_GAINS))
    if rule == "heur":
        env = E.SwarmParallelEnv(seed=ms, **E.KW); env.reset(seed=ms); sk = dict(env._sim_kwargs); env.close()
        np.random.seed(int(ms)); sim = E.DynamicSwarmRL(seed=ms, **sk); env = None
    else:
        np.random.seed(int(ms)); env = E.SwarmParallelEnv(seed=ms, **E.KW); obs, _ = env.reset(seed=ms); sim = env.sim
    n = sim.N; arr = np.full(n, 700.0); tr = np.zeros(n); path = np.zeros(n); big = []
    prev = np.array(sim.x_true, float).copy()
    for t in range(700):
        was = np.array(sim.goal_reached, bool)
        if env is None:
            sim.step()
        else:
            if not env.agents:
                break
            ags = list(env.agents); v = np.stack([obs[a] for a in ags]).astype(np.float32)
            with torch.no_grad():
                p = actor[pol](torch.as_tensor(v)).probs[:, 0].numpy()
            acts = {a: int(x) for a, x in zip(ags, (p < 0.5).astype(int))}
            if override is not None:
                for a in ags:
                    o = override(t, int(a.split("_")[1]))
                    if o is not None:
                        acts[a] = o
            obs, *_ = env.step(acts); sim = env.sim
        now = np.array(sim.goal_reached, bool); x = np.array(sim.x_true, float)
        lv = ~was
        tr[lv] += np.array([np.trace(sim.get_cov(i)) for i in range(n)])[lv]
        path[lv] += np.linalg.norm(x - prev, axis=1)[lv]; prev = x.copy()
        arr[now & ~was] = t + 1
        ids = [s for s in sim.swarm_ids if s is not None]
        big.append(max([ids.count(s) for s in set(ids)] or [0]))
        if now.all():
            break
    if env is not None:
        env.close()
    st, go = np.array(sim.starts, float), np.array(sim.final_goals, float)
    c0 = st.mean(0); u = go.mean(0) - c0; u /= np.linalg.norm(u); perp = np.array([-u[1], u[0]])
    side = ((go - c0) @ perp) > 0
    return dict(arr=arr, unc=tr / 630.0, cost=0.4 * arr + tr / 630.0, path=path, side=side, big=np.array(big))


for ms in [int(x) for x in sys.argv[1:]]:
    base = run(ms, "mixA"); heur = run(ms, None, rule="heur")
    far = base["side"] if base["arr"][base["side"]].mean() > base["arr"][~base["side"]].mean() else ~base["side"]      # the group that is carried the wrong way
    f = lambda d, m: f"cost {d['cost'][m].mean():6.1f} (time {0.4 * d['arr'][m].mean():5.1f} + uncertainty {d['unc'][m].mean():5.1f}), arrival {d['arr'][m].mean():4.0f} s"
    allm = np.ones(len(far), bool)
    print(f"=== fork map {ms}")
    print(f"  heuristic                         all: {f(heur, allm)}")
    print(f"  policy                            all: {f(base, allm)} | carried group: {f(base, far)} | other group: {f(base, ~far)}")
    for T0 in (15, 30, 60):
        d = run(ms, "mixA", override=lambda t, i, T0=T0: 1 if t < T0 else None)
        over = np.where(d["big"] > 12)[0]
        print(f"  all solo for the first {T0:2d} s, then policy   all: {f(d, allm)} | carried group: {f(d, far)} | other group: {f(d, ~far)} | largest swarm at 100 s: {d['big'][99]}, >12 until {int(over[-1]) + 1 if len(over) else 0} s")
    i0 = int(np.where(far)[0][0])
    d1 = run(ms, "mixA", override=lambda t, i: 1 if i == i0 else None)
    print(f"  robot {i0} (carried group) leaves alone for good: its cost {d1['cost'][i0]:6.1f} (time {0.4 * d1['arr'][i0]:5.1f} + uncertainty {d1['unc'][i0]:6.1f}), arrival {d1['arr'][i0]:.0f} s"
          f"   | staying with the swarm: {base['cost'][i0]:6.1f} (time {0.4 * base['arr'][i0]:5.1f} + uncertainty {base['unc'][i0]:5.1f}), arrival {base['arr'][i0]:.0f} s"
          f"   | in the heuristic's convoy: {heur['cost'][i0]:6.1f}, arrival {heur['arr'][i0]:.0f} s")
