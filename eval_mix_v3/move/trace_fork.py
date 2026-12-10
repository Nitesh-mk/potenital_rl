"""True paths on one map under the heuristic ('heur') or a policy spec of ev_move.py, with the same map, noise and
settings as ev_move.run. Saves fork_fig/trace_<map>_<tag>.npz in the format of /root/impl/fork/trace.py, plus the
group of every robot each second.        python trace_fork.py MAP TAG SPEC"""
import sys, numpy as np
import ev_move as M
E, EC, SMB, torch, T = M.E, M.EC, M.SMB, M.torch, M.T
OUT = "/root/impl/move/fork_fig"


def trace(ms, spec):
    EC.set_gate(8, "block")
    E.ipg.configure(**dict(T.INTERACTIVE_PG_GAINS))
    if spec == "heur":
        env = E.SwarmParallelEnv(seed=ms, **E.KW); env.reset(seed=ms); sk = dict(env._sim_kwargs); env.close()
        np.random.seed(int(ms)); sim = E.DynamicSwarmRL(seed=ms, **sk); env = None; fn = None
    else:
        av, mode, host, fn = M.make_policy(spec)
        kw = dict(E.KW); kw["actor_vec"] = av
        SMB.MOVE_MODE = mode; SMB.MOVE_HOST = host; M.CUR["ms"] = int(ms)
        np.random.seed(int(ms)); env = E.SwarmParallelEnv(seed=ms, **kw); obs, _ = env.reset(seed=ms); sim = env.sim
    X = [np.array(sim.x_true, float).copy()]; SW = []; GR = []; TR = []
    for t in range(M.H):
        if env is None:
            sim.step()
        else:
            if not env.agents:
                break
            ags = list(env.agents)
            v = torch.as_tensor(np.stack([obs[a] for a in ags]).astype(np.float32))
            with torch.no_grad():
                acts = fn(env, ags, v, t)
            obs, *_ = env.step({a: int(x) for a, x in zip(ags, acts)}); sim = env.sim
        X.append(np.array(sim.x_true, float).copy()); SW.append([-1 if s is None else int(s) for s in sim.swarm_ids])
        GR.append([bool(g) for g in sim.goal_reached]); TR.append([float(np.trace(sim.get_cov(i))) for i in range(sim.N)])
        if all(sim.goal_reached):
            break
    if env is not None:
        env.close()
    SMB.MOVE_MODE = "group"; SMB.MOVE_HOST = "none"
    return dict(X=np.array(X), SW=np.array(SW), GR=np.array(GR), TR=np.array(TR), starts=np.array(sim.starts, float),
                goals=np.array(sim.final_goals, float), lms=np.array(sim.landmarks, float).reshape(-1, 2),
                dest=np.array(M.clusters(sim.final_goals)))


if __name__ == "__main__":
    ms, tag, spec = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    d = trace(ms, spec)
    np.savez(f"{OUT}/trace_{ms}_{tag}.npz", **d)
    X, SW, GR = d["X"], d["SW"], d["GR"]; n = X.shape[1]
    arr = np.array([(np.argmax(GR[:, i]) + 1) if GR[:, i].any() else M.H for i in range(n)])
    tr = np.array([d["TR"][: arr[i], i].sum() for i in range(n)]) / 630.0
    big = [max([int(np.sum(SW[t] == s)) for s in set(SW[t]) if s >= 0] or [0]) for t in range(len(SW))]
    dest = d["dest"]
    mixed = [any(len({dest[m] for m in np.where(SW[t] == s)[0]}) > 1 for s in set(SW[t]) if s >= 0) for t in range(len(SW))]
    last_mixed = max([t + 1 for t, x in enumerate(mixed) if x] or [0])
    print(f"map {ms} {tag:6s} {spec:32s} cost {np.mean(0.4 * arr + tr):6.1f} arrival {arr.mean():5.0f} s  largest swarm {max(big)}"
          f"  mixed-destination groups until {last_mixed} s  destinations {np.bincount([int(x) for x in dest]).tolist()}")
