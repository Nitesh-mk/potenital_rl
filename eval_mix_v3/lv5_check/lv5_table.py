"""Held-out comparison per map type for the 5-action check run. Paired by map (same maps and noise).
Reference: heuristic and the starting policy (rl:mixA, two actions) from the earlier evaluation."""
import sys, json, glob, collections, numpy as np
REF, OUT = "/root/impl/v3eval", "/root/impl/lv5"
KEY = sys.argv[1] if len(sys.argv) > 1 else "cost_tr"
HUB = {int(k): v for k, v in json.load(open(f"{REF}/hubinfo.json")).items()}
rows = [json.loads(l) for f in sorted(glob.glob(f"{REF}/held_?.jsonl")) for l in open(f)]
rows += [json.loads(l) for f in sorted(glob.glob(f"{OUT}/held5_*.jsonl")) for l in open(f)]
by = collections.defaultdict(dict)
for r in rows:
    c = r["cat"]
    if c in ("hubs_single", "hubs_pair"):
        c = "hubs_alone" if HUB[r["ms"]]["n_shared"] == 0 else "hubs_shared"
    by[(c, r["rule"])][r["ms"]] = r
CATS = ["hubs_alone", "any", "hubs_shared", "ew", "conic", "fork", "merge", "cross", "shallow"]
NAMES = {"hubs_alone": "Hub maps, own route each", "hubs_shared": "Hub maps, shared routes", "any": "Any direction", "ew": "East-west lanes",
         "conic": "One depot", "fork": "Fork", "merge": "Merge", "cross": "Crossing depots", "shallow": "Shallow crossing"}
W = {"hubs_alone": 0.20, "hubs_shared": 0.20, "any": 0.20, "ew": 0.15, "conic": 0.10, "fork": 0.045, "merge": 0.0375, "cross": 0.045, "shallow": 0.0225}
HEUR, PAR = "g:0.95/0.70", "rl:mixA"


def pct(a, b):
    d = 100.0 * (a - b) / b
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


S = {}
for NEW in ("rl:lv5", "rl:lv5final"):
    print(f"\n== {NEW}   ({KEY})")
    print(f"{'map type':26s}  n  heuristic | start policy vs heur | 5 actions    vs heur      | vs start policy  | better than start on | arrival h/start/new | in swarm start/new | choices any/solo/46/30/18 (%)")
    T = {}
    for c in CATS:
        maps = sorted(by[(c, HEUR)])
        if any(m not in by[(c, NEW)] for m in maps):
            print(f"{NAMES[c]:26s} not finished"); continue
        col = lambda ru, k=KEY: np.array([by[(c, ru)][m][k] for m in maps], float)
        h, p, n = col(HEUR), col(PAR), col(NEW)
        lv = np.sum([by[(c, NEW)][m]["levels"] for m in maps], axis=0).astype(float); lv = 100 * lv / max(lv.sum(), 1)
        s = dict(n=len(maps), heur=float(h.mean()), start=float(p.mean()), new=float(n.mean()), start_vs_heur=pct(p, h), new_vs_heur=pct(n, h), new_vs_start=pct(n, p),
                 wins=int((n < p).sum()), arr=[float(col(HEUR, "arrival").mean()), float(col(PAR, "arrival").mean()), float(col(NEW, "arrival").mean())],
                 insw=[float(col(PAR, "in_swarm").mean()), float(col(NEW, "in_swarm").mean())], levels=[round(float(x), 1) for x in lv],
                 leaves=[float(col(PAR, "leaves").mean()), float(col(NEW, "leaves").mean())], goals=float(col(NEW, "goals_frac").mean()))
        T[c] = s
        f = lambda v: f"{v[0]:+6.1f}% ±{v[1]:4.1f}"
        print(f"{NAMES[c]:26s} {s['n']:2d}  {s['heur']:7.1f}   | {s['start']:7.1f} {f(s['start_vs_heur'])} | {s['new']:7.1f}  {f(s['new_vs_heur'])} | {f(s['new_vs_start'])} | {s['wins']:2d} of {s['n']:2d}"
              f"            | {s['arr'][0]:.0f}/{s['arr'][1]:.0f}/{s['arr'][2]:.0f} s       | {100*s['insw'][0]:.0f}% / {100*s['insw'][1]:.0f}%        | " + " / ".join(f"{x:.0f}" for x in s["levels"]) + f"   leaves {s['leaves'][0]:.0f}/{s['leaves'][1]:.0f} goals {s['goals']:.3f}")
    if len(T) == len(CATS):
        w = lambda k: sum(W[c] * T[c][k] for c in CATS) / sum(W.values())
        h = w("heur")
        print(f"Whole v3 mix (weighted): heuristic {h:.1f} | start policy {w('start'):.1f} ({100*(w('start')/h-1):+.1f}%) | 5 actions {w('new'):.1f} ({100*(w('new')/h-1):+.1f}%)")
        T["_mix"] = dict(heur=h, start=w("start"), new=w("new"))
    S[NEW] = T
json.dump(S, open(f"{OUT}/summary_held5_{KEY}.json", "w"), indent=1)
