"""T3: the saved 9-input checkpoint evaluates to the trainer's own logged number, through both
evaluation routes: (a) environment built with actor_vec "v3k9"; (b) the usual 16-input environment
with the 9 columns picked before the network (the route the comparison scripts will use)."""
import os, sys, json
os.environ["PGRL_SRC"] = "/root/work/pgrl_k9"
sys.path.insert(0, "/root/impl/v3eval")
import numpy as np
import ev_common as E
torch, SPE, T = E.torch, E.SPE, E.T
d = "/root/impl/k9/smoke/m"
cfg = json.load(open(f"{d}/obs_config.json"))
actor = T.MLPActor(vec_dim=cfg["vec_actor_dim"]); actor.load_state_dict(torch.load(f"{d}/best_actor.pt", map_location="cpu", weights_only=True)); actor.eval()
IDX = list(SPE.V3K9_IDX)


class Pick:                      # 16 inputs in, the 9 kept ones to the network
    def __init__(self, a): self.a = a
    def __call__(self, v): return self.a(v[:, IDX])


res = {}
for name, kw, pol in (("(a) 9-input environment", dict(E.KW, actor_vec="v3k9"), actor), ("(b) 16-input environment + pick", dict(E.KW), Pick(actor))):
    rows = [E.run(ms, "rl:x", {"x": pol}, kw=kw) for ms in (507, 519)]
    res[name] = rows
    print(f"{name:34s} cost {np.mean([r['cost_tr'] for r in rows]):7.2f}  arrival {np.mean([r['arrival'] for r in rows]):6.1f}  error {np.mean([r['rms_err'] for r in rows]):5.2f}   per map {[r['cost_tr'] for r in rows]}")
print("trainer's log at this checkpoint:    cost  551.0   arrival  680.8  error 12.8")
a, b = res["(a) 9-input environment"], res["(b) 16-input environment + pick"]
print("routes identical:", all(x["cost_tr"] == y["cost_tr"] and x["cost_true"] == y["cost_true"] for x, y in zip(a, b)))
print("matches the log:", abs(np.mean([r["cost_tr"] for r in a]) - 551.0) < 0.06 and abs(np.mean([r["arrival"] for r in a]) - 680.8) < 0.06)
