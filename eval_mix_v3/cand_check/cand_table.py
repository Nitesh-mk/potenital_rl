"""Per map type: cost against the heuristic for the per-candidate rules, with the two-action policy as reference."""
import json, glob, sys, collections, numpy as np
tag = sys.argv[1] if len(sys.argv) > 1 else "held"
W = {"hubs_alone": 0.20, "any": 0.20, "hubs_shared": 0.20, "ew": 0.15, "conic": 0.10, "fork": 0.045, "merge": 0.0375, "cross": 0.045, "shallow": 0.0225}
NAME = {"hubs_alone": "Hub maps, own route each", "any": "Any direction", "hubs_shared": "Hub maps, shared routes", "ew": "East-west lanes", "conic": "One depot",
        "fork": "Fork", "merge": "Merge", "cross": "Crossing depots", "shallow": "Shallow crossing"}
hub = json.load(open("/root/impl/v3eval/hubinfo.json"))
ref = collections.defaultdict(dict)
for f in glob.glob("/root/impl/v3eval/held_?.jsonl"):
    for l in open(f):
        r = json.loads(l); ref[r["rule"]][r["ms"]] = r
R = [json.loads(l) for f in glob.glob(f"/root/impl/cand/{tag}_?.jsonl") for l in open(f)]
cat = {r["ms"]: r["cat"] for r in R}
by = collections.defaultdict(dict)
for r in R: by[r["rule"]][r["ms"]] = r
by["two:mixA (earlier run)"] = {m: r for m, r in ref["rl:mixA"].items() if m in cat}
heur = ref["g:0.95/0.70"]
rules = sorted(by)
print(f"{'map type':26s} n  " + "  ".join(f"{k:>22s}" for k in rules))
tot = {k: [0.0, 0.0] for k in rules}
for c in W:
    line = f"{NAME[c]:26s}"; n = 0
    for k in rules:
        ms = [m for m in by[k] if cat[m] == c]; n = max(n, len(ms))
        if not ms: line += f"  {'':>22s}"; continue
        d = np.array([100 * (by[k][m]["cost_tr"] - heur[m]["cost_tr"]) / heur[m]["cost_tr"] for m in ms])
        line += f"  {d.mean():+7.1f}% ±{d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0:4.1f} (n{len(ms):2d})"
        tot[k][0] += W[c] * np.mean([by[k][m]["cost_tr"] for m in ms]); tot[k][1] += W[c] * np.mean([heur[m]["cost_tr"] for m in ms])
    print(line)
print(f"{'Whole mix (weighted)':26s}" + "".join(f"  {100 * (a - b) / b:+7.1f}%{'':13s}" if b else "" for a, b in tot.values()))
