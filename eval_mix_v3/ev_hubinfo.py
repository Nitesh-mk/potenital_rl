"""For every held-out hub map: how many robots share their route (same start hub and same destination
hub) with another robot. With four hubs there are only 12 routes, so 'one robot per route' maps still
put two robots on 8 routes."""
import sys, json, collections, numpy as np
sys.path.insert(0, "/root/impl/v3eval")
import ev_common as E
DM, SPE = E.DM, E.SPE
held = json.load(open(f"{E.OUT}/catalog.json"))["heldout"]
out = {}
orig = DM.build_layout
for cat in ("hubs_single", "hubs_pair"):
    for c in held[cat]:
        info = {}

        def spy(rng, n, spec, landmarks="ends", rotate=True):
            cnt = collections.Counter()
            for d in spec:
                cnt[(tuple(np.round(d[0], 1)), tuple(np.round(d[1], 1)))] += d[2]
            info.update(k=len({tuple(np.round(d[0], 1)) for d in spec}), routes=len(cnt), per=int(max(d[2] for d in spec)),
                        n_shared=int(sum(v for v in cnt.values() if v >= 2)), lm=("ends" if landmarks == "ends" else "uniform"))
            return orig(rng, n, spec, landmarks=landmarks, rotate=rotate)

        DM.build_layout = spy
        env = E.SwarmParallelEnv(seed=c["ms"], **E.KW); env.reset(seed=c["ms"]); env.close()
        DM.build_layout = orig
        out[c["ms"]] = dict(info, cat0=cat, n_lm=c["n_lm"])
        print(c["ms"], cat, info)
json.dump(out, open(f"{E.OUT}/hubinfo.json", "w"), indent=0)
print("alone:", sum(1 for v in out.values() if v["n_shared"] == 0), " shared:", sum(1 for v in out.values() if v["n_shared"] > 0))
