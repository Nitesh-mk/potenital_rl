"""How far does a swarm pull its members off course, per map type? Plain trained policy (seed 71), held-out maps.
For every robot-second spent in a swarm of 3 or more: (a) angle between the robot's goal direction and the
direction to its swarm's mean goal (the quantity the new limits are compared with), (b) angle between its goal
direction and the swarm's heading. Written per map to bend_SHARD.jsonl as histograms (1-degree bins)."""
import sys, json, numpy as np
sys.path.insert(0, "/root/impl/levels")
import ev_common as E
torch = E.torch
shard, nshard = int(sys.argv[1]), int(sys.argv[2])
actor = E.load_actor("mixA")
held = json.load(open(f"{E.OUT}/catalog.json"))["heldout"]
maps = [(c["ms"], k) for k, v in held.items() for c in v if k not in ("any",)]
unit = lambda v: v / max(float(np.linalg.norm(v)), 1e-9)
for k, (ms, cat) in enumerate(maps):
    if k % nshard != shard:
        continue
    E.ipg.configure(**dict(E.T.INTERACTIVE_PG_GAINS))
    np.random.seed(int(ms)); env = E.SwarmParallelEnv(seed=ms, **E.KW); obs, _ = env.reset(seed=ms); sim = env.sim
    hm = np.zeros(181, int); hh = np.zeros(181, int); hm_early = np.zeros(181, int)
    for t in range(700):
        if not env.agents:
            break
        ags = list(env.agents); v = np.stack([obs[a] for a in ags]).astype(np.float32)
        pos = sim.get_pos(true=False); goals = sim.final_goals
        for a, row in zip(ags, v):
            i = int(a.split("_")[1]); sid = sim.swarm_ids[i]
            if sid is None or len(sim.swarms[sid]["members"]) < 3:
                continue
            mg = np.mean([goals[m] for m in sim.swarms[sid]["members"]], axis=0)
            b = int(round(np.degrees(np.arccos(np.clip(unit(goals[i] - pos[i]) @ unit(mg - pos[i]), -1, 1)))))
            hm[b] += 1; hh[int(round(np.degrees(np.arccos(np.clip(row[12], -1, 1)))))] += 1
            if t < 150:
                hm_early[b] += 1
        with torch.no_grad():
            p = actor(torch.as_tensor(v)).probs[:, 0].numpy()
        obs, *_ = env.step({a: int(x) for a, x in zip(ags, (p < 0.5).astype(int))}); sim = env.sim
    env.close()
    with open(f"{E.OUT}/bend_{shard}.jsonl", "a") as fh:
        fh.write(json.dumps(dict(ms=ms, cat=cat, mean=hm.tolist(), head=hh.tolist(), mean_early=hm_early.tolist())) + "\n")
print("done", shard)
