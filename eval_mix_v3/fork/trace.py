"""Trajectories on fork maps: heuristic and the two mixed-map policies, same map, same noise."""
import sys, json, numpy as np
sys.path.insert(0, "/root/impl/v3eval")
import ev_common as E
torch = E.torch
OUT = "/root/impl/fork"


def trace(ms, rule, actor=None):
    E.ipg.configure(**dict(E.T.INTERACTIVE_PG_GAINS))
    if rule == "heur":
        env = E.SwarmParallelEnv(seed=ms, **E.KW); env.reset(seed=ms); sk = dict(env._sim_kwargs); env.close()
        np.random.seed(int(ms)); sim = E.DynamicSwarmRL(seed=ms, **sk); env = None
    else:
        np.random.seed(int(ms)); env = E.SwarmParallelEnv(seed=ms, **E.KW); obs, _ = env.reset(seed=ms); sim = env.sim
    X = [np.array(sim.x_true, float).copy()]; SW = []; GR = []; TR = []
    for t in range(700):
        if env is None:
            sim.step()
        else:
            if not env.agents:
                break
            ags = list(env.agents); v = np.stack([obs[a] for a in ags]).astype(np.float32)
            with torch.no_grad():
                p = actor(torch.as_tensor(v)).probs[:, 0].numpy()
            obs, *_ = env.step({a: int(x) for a, x in zip(ags, (p < 0.5).astype(int))}); sim = env.sim
        X.append(np.array(sim.x_true, float).copy()); SW.append([-1 if s is None else int(s) for s in sim.swarm_ids]); GR.append([bool(g) for g in sim.goal_reached])
        TR.append([float(np.trace(sim.get_cov(i))) for i in range(sim.N)])
        if all(sim.goal_reached):
            break
    if env is not None:
        env.close()
    return dict(X=np.array(X), SW=np.array(SW), GR=np.array(GR), TR=np.array(TR), starts=np.array(sim.starts, float), goals=np.array(sim.final_goals, float),
                lms=np.array(sim.landmarks, float).reshape(-1, 2))


def metrics(d):
    X, SW, GR = d["X"], d["SW"], d["GR"]
    n = X.shape[1]; T = len(SW)
    arr = np.array([(np.argmax(GR[:, i]) + 1) if GR[:, i].any() else 700 for i in range(n)])
    path = np.array([np.linalg.norm(np.diff(X[: arr[i] + 1, i], axis=0), axis=1).sum() for i in range(n)])
    straight = np.linalg.norm(d["goals"] - d["starts"], axis=1)
    big = np.array([max([np.sum(SW[t] == s) for s in set(SW[t]) if s >= 0] or [0]) for t in range(T)])
    trsum = np.array([d["TR"][: arr[i], i].sum() for i in range(n)])
    return dict(arrival=float(arr.mean()), path=float(path.mean()), straight=float(straight.mean()), detour=float((path / straight).mean()),
                speed=float((path / arr).mean()), cost=float(np.mean(0.4 * arr + trsum / 630.0)), big=big, arr=arr, pathv=path, straightv=straight)


if __name__ == "__main__":
    actors = {"mixA": E.load_actor("mixA"), "mixB": E.load_actor("mixB")}
    for ms in [int(x) for x in sys.argv[1:]]:
        for rule in ("heur", "mixA", "mixB"):
            d = trace(ms, rule, actors.get(rule))
            np.savez(f"{OUT}/trace_{ms}_{rule}.npz", **d)
            m = metrics(d)
            big = m["big"]
            first = lambda k: next((t + 1 for t in range(len(big)) if big[t] <= k), None)
            print(f"map {ms} {rule:5s} cost {m['cost']:6.1f} arrival {m['arrival']:5.0f} s  path {m['path']:6.0f} m (straight {m['straight']:6.0f} m, ratio {m['detour']:.3f})  speed {m['speed']:.2f} m/s  "
                  f"largest swarm: t=10 s {big[9]}, 60 s {big[59]}, 120 s {big[119]}, 180 s {big[179]}, 240 s {big[min(239, len(big)-1)]}; first time largest swarm <= 12: {first(12)} s")
