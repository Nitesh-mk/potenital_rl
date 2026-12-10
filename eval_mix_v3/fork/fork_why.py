"""What the swarm does on a fork, step by step (learned policy, same map and noise as the evaluation):
 A. the route the big swarm is given, and the policy's inputs for the robots that are carried the wrong way;
 B. all eight held-out fork maps: geometry, when the big swarm splits, arrival of each destination group."""
import sys, json, numpy as np
sys.path.insert(0, "/root/impl/v3eval"); sys.path.insert(0, "/root/impl/fork")
import ev_common as E
from trace import trace, metrics
torch = E.torch
OUT = "/root/impl/fork"
ACT = {"mixA": E.load_actor("mixA"), "mixB": E.load_actor("mixB")}
deg = lambda c: float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def frame(sim):
    st, go = np.array(sim.starts, float), np.array(sim.final_goals, float)
    c0 = st.mean(0); u = go.mean(0) - c0; u /= np.linalg.norm(u); perp = np.array([-u[1], u[0]])
    side = ((go - c0) @ perp) > 0
    pol = lambda p: (float(np.linalg.norm(np.asarray(p) - c0)), float(np.degrees(np.arctan2((np.asarray(p) - c0) @ perp, (np.asarray(p) - c0) @ u))))
    return c0, u, perp, side, pol


def part_a(ms, pol, show=(3, 50, 100, 150, 190, 200)):
    E.ipg.configure(**dict(E.T.INTERACTIVE_PG_GAINS))
    np.random.seed(int(ms)); env = E.SwarmParallelEnv(seed=ms, **E.KW); obs, _ = env.reset(seed=ms); sim = env.sim
    c0, u, perp, side, polar = frame(sim); n = sim.N
    go = np.array(sim.final_goals, float)
    print(f"=== map {ms} {pol}: max_hop {sim.max_hop:.0f} m, sense radius {sim.sense_radius:.0f} m, landmarks {len(sim.landmarks)}")
    for nm, m in (("side + ", side), ("side - ", ~side)):
        d, b = polar(go[m].mean(0)); print(f"  destination {nm}: {m.sum()} robots, {d:.0f} m from the depot, bearing {b:+.1f} deg from the middle line")
    d, b = polar(go.mean(0)); print(f"  mean of all goals: {d:.0f} m, bearing {b:+.1f}")
    lm = np.array(sim.landmarks, float).reshape(-1, 2)
    print("  landmarks (distance m, bearing deg):", " ".join(f"({polar(p)[0]:.0f},{polar(p)[1]:+.0f})" for p in lm[np.argsort([polar(p)[0] for p in lm])]))
    left = {}; rows = []; prev_big = None
    for t in range(700):
        if not env.agents:
            break
        ags = list(env.agents); v = np.stack([obs[a] for a in ags]).astype(np.float32)
        with torch.no_grad():
            p = ACT[pol](torch.as_tensor(v)).probs[:, 0].numpy()
        idx = [int(a.split("_")[1]) for a in ags]; pc = dict(zip(idx, p)); vv = dict(zip(idx, v))
        ids = list(sim.swarm_ids); cnt = {s: ids.count(s) for s in set(ids) if s is not None}
        bigsid = max(cnt, key=cnt.get) if cnt else None
        if bigsid is not None and (t in show or (prev_big is not None and cnt[bigsid] < prev_big - 0 and t > 30 and len(rows) < 14)):
            mem = [i for i in range(n) if ids[i] == bigsid]
            cen = np.array(sim.x_true, float)[mem].mean(0)
            path = sim.swarms[bigsid].get("path"); mg = sim.swarms[bigsid].get("mean_goal")
            wp = " -> ".join(f"({polar(q)[0]:.0f},{polar(q)[1]:+.0f})" for q in (path if path is not None else []))
            for nm, m in (("+", side), ("-", ~side)):
                g = [i for i in mem if m[i] and i in vv]
                if g:
                    a6 = np.mean([deg(vv[i][6]) for i in g]); a12 = np.mean([deg(vv[i][12]) for i in g]); pp = np.mean([pc[i] for i in g]); pmin = np.min([pc[i] for i in g])
                    rows.append(f"  t={t:3d} s  swarm of {len(mem):2d} at ({polar(cen)[0]:.0f} m,{polar(cen)[1]:+.1f})  side {nm} ({len(g):2d} in it): goal angle to the rest of the swarm {a6:5.1f} deg, to the swarm heading {a12:5.1f} deg, "
                                f"P(stay) mean {pp:.3f} min {pmin:.3f}" + (f"   route {wp}" if nm == "+" else ""))
        prev_big = cnt[bigsid] if bigsid is not None else None
        acts = {a: int(x) for a, x in zip(ags, (p < 0.5).astype(int))}
        # first time a robot leaves the big swarm after the start-up phase
        if t > 30 and bigsid is not None:
            for a in ags:
                i = int(a.split("_")[1])
                if ids[i] == bigsid and acts[a] == 1 and i not in left:
                    left[i] = (t, deg(vv[i][6]), deg(vv[i][12]), float(pc[i]), bool(side[i]), cnt[bigsid])
        obs, *_ = env.step(acts); sim = env.sim
    env.close()
    print("\n".join(rows))
    print("  robots choosing to leave the big swarm (after 30 s): time, side, swarm size then, goal angle to the rest, to the heading")
    for i, (t, a6, a12, pp, s, k) in sorted(left.items(), key=lambda kv: kv[1][0])[:22]:
        print(f"    robot {i:2d} side {'+' if s else '-'}  t={t:3d} s  swarm {k:2d}  angle to rest {a6:5.1f}  to heading {a12:5.1f}")


def part_b(maps):
    res = {}
    for ms in maps:
        row = {}
        for rule in ("heur", "mixA", "mixB"):
            d = trace(ms, rule, ACT.get(rule)); m = metrics(d)
            st, go = d["starts"], d["goals"]; c0 = st.mean(0); u = go.mean(0) - c0; u /= np.linalg.norm(u); perp = np.array([-u[1], u[0]])
            side = ((go - c0) @ perp) > 0
            g1, g2 = go[side].mean(0) - c0, go[~side].mean(0) - c0
            apart = deg(g1 @ g2 / np.linalg.norm(g1) / np.linalg.norm(g2))
            over = np.where(m["big"] > 12)[0]; split = int(over[-1]) + 1 if len(over) else 0
            arr = m["arr"]; a1, a2 = float(arr[side].mean()), float(arr[~side].mean())
            trs = np.array([d["TR"][: arr[i], i].sum() for i in range(len(arr))]) / 630.0
            row[rule] = dict(cost=m["cost"], time=float(0.4 * arr.mean()), unc=float(trs.mean()), arrival=m["arrival"], path=m["path"], straight=m["straight"], split=split,
                             arr_late=max(a1, a2), arr_early=min(a1, a2), big30=int(m["big"][29]), n1=int(side.sum()), n2=int((~side).sum()), apart=apart,
                             d1=float(np.linalg.norm(g1)), d2=float(np.linalg.norm(g2)))
        res[ms] = row
        h = row["heur"]
        print(f"map {ms}: {h['n1']}+{h['n2']} robots, destinations {h['apart']:.0f} deg apart at {h['d1']:.0f}/{h['d2']:.0f} m | heuristic cost {h['cost']:.1f} arrival {h['arrival']:.0f} s path {h['path']:.0f} m largest swarm at 30 s {h['big30']}", flush=True)
        for r in ("mixA", "mixB"):
            x = row[r]
            print(f"    {r}: cost {x['cost']:.1f} ({100 * (x['cost'] / h['cost'] - 1):+.1f}%) = time {x['time']:.1f} + unc {x['unc']:.1f} | one swarm >12 until {x['split']} s | arrivals {x['arr_early']:.0f} / {x['arr_late']:.0f} s | path {x['path']:.0f} m", flush=True)
    json.dump(res, open(f"{OUT}/fork_all.json", "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "a":
        for ms in [int(x) for x in sys.argv[3:]]:
            part_a(ms, sys.argv[2])
    else:
        part_b([int(x) for x in sys.argv[2:]])
