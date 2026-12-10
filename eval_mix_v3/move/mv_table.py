"""Test 1 table: per map type, cost against the heuristic for the individual-move rules, with the two-action
policy (old rule) and the scripted 30 degree gate (old rule) as references, and the paired difference to the
two-action policy.   python mv_table.py TAG[,TAG] [cost_tr|cost_true]"""
import json, glob, sys, collections, numpy as np
tags = (sys.argv[1] if len(sys.argv) > 1 else "t1").split(",")
key = sys.argv[2] if len(sys.argv) > 2 else "cost_tr"
W = {"hubs_alone": 0.20, "any": 0.20, "hubs_shared": 0.20, "ew": 0.15, "conic": 0.10, "fork": 0.045, "merge": 0.0375, "cross": 0.045, "shallow": 0.0225}
NAME = {"hubs_alone": "Hub maps, own route each", "any": "Any direction", "hubs_shared": "Hub maps, shared routes", "ew": "East-west lanes", "conic": "One depot",
        "fork": "Fork", "merge": "Merge", "cross": "Crossing depots", "shallow": "Shallow crossing"}
ref = collections.defaultdict(dict)
for f in glob.glob("/root/impl/v3eval/held_?.jsonl"):
    for l in open(f):
        r = json.loads(l); ref[r["rule"]][r["ms"]] = r
for f in glob.glob("/root/impl/cand/held_?.jsonl"):
    for l in open(f):
        r = json.loads(l); ref[r["rule"]][r["ms"]] = r
R = [json.loads(l) for t in tags for f in glob.glob(f"/root/impl/move/{t}_?.jsonl") for l in open(f)]
cat = {r["ms"]: r["cat"] for r in R}
by = collections.defaultdict(dict)
for r in R:
    by[r["rule"]][r["ms"]] = r
heur = ref["g:0.95/0.70"]; two = ref["rl:mixA"]
by["two actions"] = {m: two[m] for m in cat}
if key in next(iter(ref["gate:mixA:30"].values())):
    by["gate 30 (old rule)"] = {m: ref["gate:mixA:30"][m] for m in cat if m in ref["gate:mixA:30"]}
rules = [k for k in by if k not in ("two actions", "gate 30 (old rule)")] + [k for k in ("gate 30 (old rule)", "two actions") if k in by]
print(f"cost = {key};  n maps per rule: " + ", ".join(f"{k} {len(by[k])}" for k in rules))
print(f"{'map type':26s}" + "".join(f"{k[:22]:>24s}" for k in rules))
tot = {k: [0.0, 0.0] for k in rules}
out = {}
for c in W:
    line = f"{NAME[c]:26s}"
    for k in rules:
        ms = [m for m in by[k] if cat[m] == c]
        if not ms:
            line += f"{'':>24s}"; continue
        d = np.array([100 * (by[k][m][key] - heur[m][key]) / heur[m][key] for m in ms])
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
        line += f"   {d.mean():+6.1f}% ±{se:4.1f} (n{len(ms):2d}) "
        tot[k][0] += W[c] * np.mean([by[k][m][key] for m in ms]); tot[k][1] += W[c] * np.mean([heur[m][key] for m in ms])
        out.setdefault(k, {})[c] = dict(mean=round(float(d.mean()), 2), se=round(float(se), 2), n=len(ms))
    print(line)
print(f"{'Whole mix (weighted)':26s}" + "".join(f"   {100 * (a - b) / b:+6.1f}%{'':15s}" if b else f"{'':>24s}" for a, b in (tot[k] for k in rules)))
for k in rules:
    if tot[k][1]:
        out.setdefault(k, {})["whole"] = round(100 * (tot[k][0] - tot[k][1]) / tot[k][1], 2)
print("\npaired difference to the two-action policy, % of its cost (positive = worse), mean ± SE; * = worse by more than 2 SE")
print(f"{'map type':26s}" + "".join(f"{k[:22]:>24s}" for k in rules if k != "two actions"))
for c in W:
    line = f"{NAME[c]:26s}"
    for k in rules:
        if k == "two actions":
            continue
        ms = [m for m in by[k] if cat[m] == c]
        if not ms:
            line += f"{'':>24s}"; continue
        d = np.array([100 * (by[k][m][key] - two[m][key]) / two[m][key] for m in ms])
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
        line += f"   {d.mean():+6.1f}% ±{se:4.1f} {'*' if d.mean() > 2 * se else ' '}      "
        out[k][c].update(vs_two=round(float(d.mean()), 2), vs_two_se=round(float(se), 2))
    print(line)
print("\nextras (mean per episode): " )
for k in rules:
    rs = list(by[k].values())
    if "moves" in rs[0]:
        fk = [r for r in rs if cat[r["ms"]] == "fork"]
        print(f"  {k:24s} moves {np.mean([r['moves'] for r in rs]):6.1f}  joins {np.mean([r['joins'] for r in rs]):6.1f}  leaves {np.mean([r['leaves'] for r in rs]):6.1f}  "
              f"in swarm {np.mean([r['in_swarm'] for r in rs]):.2f}  arrive {min(r['goals_frac'] for r in rs):.2f}  "
              + (f"fork: largest swarm {sorted(r['max_swarm'] for r in fk)}  mixed {np.mean([r['mixed_frac'] for r in fk]):.2f}" if fk else ""))
json.dump(out, open(f"/root/impl/move/summary_{'_'.join(tags)}_{key}.json", "w"), indent=1)
