"""Second-by-second trace of the groups on one map under a policy spec.  python trace_mv.py MAP SPEC T0 T1"""
import sys, numpy as np
import ev_move as M
E, EC, SMB, torch = M.E, M.EC, M.SMB, M.torch
ms, spec, t0, t1 = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
EC.set_gate(8, "block")
av, mode, host, fn = M.make_policy(spec)
kw = dict(E.KW); kw["actor_vec"] = av
SMB.MOVE_MODE = mode; SMB.MOVE_HOST = host
np.random.seed(ms); env = E.SwarmParallelEnv(seed=ms, **kw); obs, _ = env.reset(seed=ms); sim = env.sim
dest = M.clusters(sim.final_goals)
dn = {d: k for k, d in enumerate(sorted(set(dest)))}
print("destinations:", [dn[d] for d in dest])
for t in range(t1):
    if not env.agents: break
    ags = list(env.agents)
    v = torch.as_tensor(np.stack([obs[a] for a in ags]).astype(np.float32))
    prev = list(sim.swarm_ids)
    with torch.no_grad():
        acts = fn(env, ags, v, t)
    j0, l0 = sim.join_events, sim.leave_events
    obs, *_ = env.step({a: int(x) for a, x in zip(ags, acts)}); sim = env.sim
    if t >= t0:
        groups = sorted(([m for m in s["members"]] for s in sim.swarms.values()), key=lambda g: (-len(g), g))
        ch = [f"{i}:{prev[i]}>{sim.swarm_ids[i]}" for i in range(sim.N) if prev[i] != sim.swarm_ids[i]]
        pos = sim.get_pos(true=False)
        def gap(a, b):
            return min(float(np.linalg.norm(pos[i] - pos[j])) for i in a for j in b)
        gaps = [round(gap(groups[a], groups[b])) for a in range(len(groups)) for b in range(a + 1, len(groups))][:6]
        print(f"t={t:3d} j+{sim.join_events - j0} l+{sim.leave_events - l0} groups " + " ".join("[" + ",".join(f"{m}{'ab'[dn[dest[m]] % 2] if len(dn) == 2 else ''}" for m in g) + "]" for g in groups)
              + f" solo {[i for i in range(sim.N) if sim.swarm_ids[i] is None and not sim.goal_reached[i]]} gaps {gaps} chg {ch[:8]}")
