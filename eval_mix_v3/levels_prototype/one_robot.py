"""One robot alone holds the 18-degree limit, the other 19 keep 'any'. Does the swarm of 20 sort itself by
destination, and what does that robot pay? (Compare: leaving alone costs it 552 on map 2141, 370 on 2027.)"""
import sys, json, numpy as np
sys.path.insert(0, "/root/impl/levels")
import ev_common as E
torch = E.torch
actor = E.load_actor(sys.argv[1]); R = int(sys.argv[3]) if len(sys.argv) > 3 else 10
for ms in [int(x) for x in sys.argv[2].split(",")]:
    for spec in ("open", f"o95r{R}"):
        E.ipg.configure(**dict(E.T.INTERACTIVE_PG_GAINS))
        np.random.seed(int(ms)); env = E.SwarmParallelEnv(seed=ms, **E.KW); obs, _ = env.reset(seed=ms); sim = env.sim
        n = sim.N; arr = np.full(n, 700.0); tr = np.zeros(n); big = []
        for t in range(700):
            if not env.agents:
                break
            was = np.array(sim.goal_reached, bool)
            ags = list(env.agents); v = np.stack([obs[a] for a in ags]).astype(np.float32)
            with torch.no_grad():
                p = actor(torch.as_tensor(v)).probs[:, 0].numpy()
            acts = {a: int(x) for a, x in zip(ags, (p < 0.5).astype(int))}
            sim.accept_limits = E.level_limits(sim, acts, spec)
            obs, *_ = env.step(acts); sim = env.sim
            now = np.array(sim.goal_reached, bool)
            tr[~was] += np.array([np.trace(sim.get_cov(i)) for i in range(n)])[~was]
            arr[now & ~was] = t + 1
            ids = [s for s in sim.swarm_ids if s is not None]; big.append(max([ids.count(s) for s in set(ids)] or [0]))
            if now.all():
                break
        env.close()
        cost = 0.4 * arr + tr / 630.0; big = np.array(big)
        over = np.where(big > 12)[0]
        print(f"map {ms} {sys.argv[1]} {spec:8s}: all robots cost {cost.mean():6.1f}, arrival {arr.mean():4.0f} s | robot {R}: cost {cost[R]:6.1f} (time {0.4 * arr[R]:5.1f} + uncertainty {tr[R] / 630:5.1f}), arrival {arr[R]:.0f} s"
              f" | largest swarm at 5/30/100 s: {big[4]}/{big[29]}/{big[99]}; more than 12 together until {int(over[-1]) + 1 if len(over) else 0} s", flush=True)
