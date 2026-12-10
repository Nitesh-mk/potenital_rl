"""Episode-level importance: change in cost when an input group (or a removal set) is hidden, against
the intact policy on the same map and seed. Per situation and overall (situations weighted like the
training mix). python ab_table.py [ablate|dropset] [cost_true|cost_tr]"""
import sys, json, glob, collections, numpy as np
sys.path.insert(0, "/root/impl/ablation_v3")
OUT = "/root/impl/ablation_v3"
MODE = sys.argv[1] if len(sys.argv) > 1 else "ablate"
KEY = sys.argv[2] if len(sys.argv) > 2 else "cost_true"
W = {"alone": 0.40, "lanes": 0.35, "convoy": 0.25}
rd = lambda pat: [json.loads(l) for f in sorted(glob.glob(f"{OUT}/{pat}_?.jsonl")) for l in open(f)]
base = {(r["tag"], r["ms"]): r for r in rd("record")}
rows = rd(MODE)
by = collections.defaultdict(dict)
for r in rows:
    by[r["hidden"]][(r["tag"], r["ms"])] = r
heur = {}
for f in glob.glob("/root/impl/v3eval/held_?.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if r["rule"] == "g:0.95/0.70":
            heur[r["ms"]] = r
summary = {}
print(f"{MODE}, cost = {KEY}; intact episodes {len(base)}, hidden episodes {len(rows)}")
for g, d in by.items():
    keys = sorted(k for k in d if k in base)
    s = {"n": len(keys)}
    pct = {k: 100.0 * (d[k][KEY] - base[k][KEY]) / base[k][KEY] for k in keys}
    for sc in ("alone", "lanes", "convoy"):
        ks = [k for k in keys if base[k]["grp"] == sc]
        if not ks:
            continue
        v = np.array([pct[k] for k in ks])
        s[sc] = dict(n=len(ks), mean=float(v.mean()), se=float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan"),
                     A=float(np.mean([pct[k] for k in ks if k[0] == "A"])) if any(k[0] == "A" for k in ks) else None,
                     B=float(np.mean([pct[k] for k in ks if k[0] == "B"])) if any(k[0] == "B" for k in ks) else None,
                     goals=float(np.mean([d[k]["goals_frac"] for k in ks])), arr=float(np.mean([d[k]["arrival"] - base[k]["arrival"] for k in ks])),
                     err=float(np.mean([d[k]["rms_err"] - base[k]["rms_err"] for k in ks])),
                     insw=float(np.mean([d[k]["in_swarm"] for k in ks])), insw0=float(np.mean([base[k]["in_swarm"] for k in ks])),
                     stints=float(np.mean([d[k]["stints"] for k in ks])), stints0=float(np.mean([base[k]["stints"] for k in ks])),
                     vs_heur=float(np.mean([100.0 * (d[k][KEY] - heur[k[1]][KEY]) / heur[k[1]][KEY] for k in ks])),
                     vs_heur0=float(np.mean([100.0 * (base[k][KEY] - heur[k[1]][KEY]) / heur[k[1]][KEY] for k in ks])))
    if all(sc in s and s[sc]["A"] is not None and s[sc]["B"] is not None for sc in W):
        s["all"] = dict(mean=sum(W[sc] * s[sc]["mean"] for sc in W), se=float(np.sqrt(sum((W[sc] * s[sc]["se"]) ** 2 for sc in W))),
                        A=sum(W[sc] * s[sc]["A"] for sc in W), B=sum(W[sc] * s[sc]["B"] for sc in W),
                        goals=sum(W[sc] * s[sc]["goals"] for sc in W), vs_heur=sum(W[sc] * s[sc]["vs_heur"] for sc in W),
                        vs_heur0=sum(W[sc] * s[sc]["vs_heur0"] for sc in W))
    summary[g] = s
    line = f"{g:16s} n={s['n']:3d}"
    for sc in ("all", "alone", "lanes", "convoy"):
        if sc in s:
            x = s[sc]
            fa = "  . " if x["A"] is None else f"{x['A']:+.1f}"; fb = "  . " if x["B"] is None else f"{x['B']:+.1f}"
            line += f" | {sc} {x['mean']:+6.1f}% ±{x['se']:4.1f} (A {fa} B {fb}) goals {x['goals']:.2f}"
    print(line)
json.dump(summary, open(f"{OUT}/summary_{MODE}_{KEY}.json", "w"), indent=1)
