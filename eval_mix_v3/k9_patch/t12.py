"""T1: the 16-input path is unchanged by the patch (existing checkpoint, same costs as before).
T2: the 9-input observation is exactly the 9 columns of the 16-input one, step by step, and the
    simulation is otherwise identical."""
import os, sys, json, glob
os.environ["PGRL_SRC"] = "/root/work/pgrl_k9"
sys.path.insert(0, "/root/impl/v3eval")
import numpy as np
import ev_common as E
torch, SPE = E.torch, E.SPE
assert SPE.__file__.startswith("/root/work/pgrl_k9"), SPE.__file__
print("V3K9_NAMES:", SPE.V3K9_NAMES); print("V3K9_IDX:", SPE.V3K9_IDX)
assert len(SPE.V3K9_IDX) == 9 and [SPE.V3_NAMES[i] for i in SPE.V3K9_IDX] == list(SPE.V3K9_NAMES)
removed = [n for n in SPE.V3_NAMES if n not in SPE.V3K9_NAMES]
print("removed:", removed)
assert removed == ["log_unc", "goal_dist_km", "goal_align", "frames_norm", "arrived", "swarm_size", "route_n_lm"]
# T1
old = {}
for f in glob.glob("/root/impl/v3eval/val_?.jsonl") + glob.glob("/root/impl/v3eval/held_?.jsonl"):
    for l in open(f):
        r = json.loads(l); old[(r["ms"], r["rule"])] = r
actors = {"mixA": E.load_actor("mixA")}
ok = True
for ms, rule in ((507, "rl:mixA"), (519, "rl:mixA"), (2003, "rl:mixA"), (519, "g:0.95/0.70"), (507, "solo")):
    r = E.run(ms, rule, actors); o = old[(ms, rule)]
    same = all(r[k] == o[k] for k in ("cost_tr", "cost_true", "arrival", "joins", "leaves"))
    ok &= same
    print(f"T1 map {ms} {rule:12s} cost {r['cost_tr']:7.2f} (before the patch {o['cost_tr']:7.2f})  {'same' if same else 'DIFFERENT'}")
print("T1", "PASS" if ok else "FAIL")
# T2
IDX = list(SPE.V3K9_IDX)
ok2 = True
for ms in (2010, 2003, 510):
    envs = []
    for av in ("v3", "v3k9"):
        np.random.seed(int(ms)); kw = dict(E.KW, actor_vec=av)
        env = E.SwarmParallelEnv(seed=ms, **kw); obs, _ = env.reset(seed=ms); envs.append([env, obs])
    assert envs[1][0].observation_space(envs[1][0].agents[0]).shape == (9,), envs[1][0].observation_space(envs[1][0].agents[0]).shape
    assert envs[0][0].observation_space(envs[0][0].agents[0]).shape == (16,)
    maxd = 0.0; steps = 0
    # the two environments share the global noise generator, so step them in lock-step from saved states
    st = [None, None]
    np.random.seed(int(ms)); st[0] = np.random.get_state(); st[1] = np.random.get_state()
    for t in range(700):
        if not envs[0][0].agents:
            break
        ags = list(envs[0][0].agents)
        assert ags == list(envs[1][0].agents)
        v16 = np.stack([envs[0][1][a] for a in ags]).astype(np.float32)
        v9 = np.stack([envs[1][1][a] for a in ags]).astype(np.float32)
        assert v9.shape[1] == 9
        maxd = max(maxd, float(np.abs(v16[:, IDX] - v9).max()))
        with torch.no_grad():
            p = actors["mixA"](torch.as_tensor(v16)).probs[:, 0].numpy()
        acts = {a: int(x) for a, x in zip(ags, (p < 0.5).astype(int))}
        for k in (0, 1):
            np.random.set_state(st[k])
            envs[k][1] = envs[k][0].step(dict(acts))[0]
            st[k] = np.random.get_state()
        steps += 1
    pos_d = float(np.abs(np.asarray(envs[0][0].sim.x_true) - np.asarray(envs[1][0].sim.x_true)).max())
    ok2 &= (maxd == 0.0 and pos_d == 0.0)
    print(f"T2 map {ms}: {steps} steps, max |obs9 - obs16[kept columns]| = {maxd:g}, max difference in true positions = {pos_d:g}")
    for e, _ in envs:
        e.close()
print("T2", "PASS" if ok2 else "FAIL")
