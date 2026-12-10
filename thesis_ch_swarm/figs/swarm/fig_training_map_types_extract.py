"""Geometry of candidate example maps for the nine map types of mix v3: starts, goals, landmarks. No simulation.
Needs the evaluation setup (ev_common.py from eval_mix_v3 and the repo modules); the maps are test maps with seeds 2000 and up,
drawn by the same generator as the training maps."""
import sys, json, numpy as np
sys.path.insert(0, "/root/impl/v3eval")
import ev_common as E
from swarm_pettingzoo_env import SwarmParallelEnv
CANDS = {"hubs_own": [2010, 2013, 2031, 2014, 2011], "any": [2015, 2043, 2052, 2068, 2026], "hubs_shared": [2028, 2004, 2095, 2029, 2098],
         "ew": [2009, 2020, 2024, 2030, 2033], "conic": [2000, 2002, 2023, 2041, 2045], "fork": [2141, 2027, 2101, 2180, 2142],
         "merge": [2001, 2032, 2047, 2042, 2121], "cross": [2092, 2114, 2153, 2204, 2007], "shallow": [2008, 2016, 2036, 2158, 2324]}
cat = {c["ms"]: c for c in json.load(open("/root/impl/v3eval/catalog.json"))["catalog"]}
hub = json.load(open("/root/impl/v3eval/hubinfo.json"))
out = {}
for typ, seeds in CANDS.items():
    for ms in seeds:
        env = SwarmParallelEnv(seed=ms, **E.KW); env.reset(seed=ms); sim = env.sim
        g = dict(type=typ, ms=ms, cat=cat[ms]["cat"], det=cat[ms]["det"], spacing=cat[ms]["spacing"],
                 starts=np.asarray(sim.starts, float)[:, :2].round(1).tolist(), goals=np.asarray(sim.final_goals, float)[:, :2].round(1).tolist(),
                 landmarks=np.asarray(sim.landmarks, float)[:, :2].round(1).tolist(), hub=hub.get(str(ms)))
        env.close(); out[str(ms)] = g
        s, t = np.array(g["starts"]), np.array(g["goals"])
        print(typ, ms, cat[ms]["cat"], cat[ms]["det"], "n", len(s), "lm", len(g["landmarks"]), "trip", round(float(np.linalg.norm(t - s, axis=1).mean())), "hub", g["hub"], flush=True)
json.dump(out, open("/root/impl/slides/maps9/training_map_types_geom.json", "w"))
print("saved", len(out))
