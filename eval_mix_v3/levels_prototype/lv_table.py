"""Held-out comparison per map type: heuristic, plain trained policy, and the same policy with a fixed rule
that uses the new limits (no training). Paired by map (same maps, same noise). Cost = training cost."""
import sys, json, glob, collections, numpy as np
REF, OUT = "/root/impl/v3eval", "/root/impl/levels"
TAG = sys.argv[1] if len(sys.argv) > 1 else "w95"; SPEC = sys.argv[2] if len(sys.argv) > 2 else "w95k3"
KEY = sys.argv[3] if len(sys.argv) > 3 else "cost_tr"
HUB = {int(k): v for k, v in json.load(open(f"{REF}/hubinfo.json")).items()}
rows = [json.loads(l) for f in sorted(glob.glob(f"{REF}/held_?.jsonl")) for l in open(f)]
rows += [json.loads(l) for f in sorted(glob.glob(f"{OUT}/{TAG}_*.jsonl")) for l in open(f)]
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
HEUR, PA, PB, NA, NB = "g:0.95/0.70", "rl:mixA", "rl:mixB", f"lv:mixA:{SPEC}", f"lv:mixB:{SPEC}"


def pct(a, b):
    d = 100.0 * (a - b) / b
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


S = {}
print(f"{'map type':26s}  n  heuristic | plain policy  vs heur      | with rule    vs heur      | rule vs plain    | rule better on | arrival h/plain/rule | time in swarm plain/rule | leaves plain/rule")
for c in CATS:
    maps = sorted(by[(c, HEUR)])
    miss = [m for m in maps if m not in by[(c, NA)] or m not in by[(c, NB)]]
    if miss:
        print(f"{NAMES[c]:26s} {len(maps):2d}  not finished ({len(miss)} maps missing)"); continue
    col = lambda ru, k=KEY: np.array([by[(c, ru)][m][k] for m in maps], float)
    h = col(HEUR); p = (col(PA) + col(PB)) / 2; n = (col(NA) + col(NB)) / 2
    s = dict(n=len(maps), heur=float(h.mean()), plain=float(p.mean()), rule=float(n.mean()), plainA=float(col(PA).mean()), plainB=float(col(PB).mean()),
             ruleA=float(col(NA).mean()), ruleB=float(col(NB).mean()), plain_vs_heur=pct(p, h), rule_vs_heur=pct(n, h), rule_vs_plain=pct(n, p),
             rule_wins=int((n < p).sum()), arr=[float(col(HEUR, "arrival").mean()), float((col(PA, "arrival") + col(PB, "arrival")).mean() / 2), float((col(NA, "arrival") + col(NB, "arrival")).mean() / 2)],
             insw=[float((col(PA, "in_swarm") + col(PB, "in_swarm")).mean() / 2), float((col(NA, "in_swarm") + col(NB, "in_swarm")).mean() / 2)],
             leaves=[float((col(PA, "leaves") + col(PB, "leaves")).mean() / 2), float((col(NA, "leaves") + col(NB, "leaves")).mean() / 2)],
             goals=[float((col(PA, "goals_frac") + col(PB, "goals_frac")).mean() / 2), float((col(NA, "goals_frac") + col(NB, "goals_frac")).mean() / 2)])
    S[c] = s
    f = lambda v: f"{v[0]:+6.1f}% ±{v[1]:4.1f}"
    print(f"{NAMES[c]:26s} {s['n']:2d}  {s['heur']:7.1f}   | {s['plain']:7.1f}  {f(s['plain_vs_heur'])} | {s['rule']:7.1f}  {f(s['rule_vs_heur'])} | {f(s['rule_vs_plain'])} | {s['rule_wins']:2d} of {s['n']:2d}       | {s['arr'][0]:.0f}/{s['arr'][1]:.0f}/{s['arr'][2]:.0f} s"
          f"        | {100 * s['insw'][0]:.0f}% / {100 * s['insw'][1]:.0f}%           | {s['leaves'][0]:.0f} / {s['leaves'][1]:.0f}   goals {s['goals'][0]:.3f}/{s['goals'][1]:.3f}")
if len(S) == len(CATS):
    w = lambda k: sum(W[c] * S[c][k] for c in CATS) / sum(W.values())
    best = sum(W[c] * min(S[c]["plain"], S[c]["rule"]) for c in CATS) / sum(W.values())
    h = w("heur")
    print(f"\nWhole training mix (weighted): heuristic {h:.1f} | plain policy {w('plain'):.1f} ({100 * (w('plain') / h - 1):+.1f}%; A {100 * (w('plainA') / h - 1):+.1f}, B {100 * (w('plainB') / h - 1):+.1f})"
          f" | with rule {w('rule'):.1f} ({100 * (w('rule') / h - 1):+.1f}%; A {100 * (w('ruleA') / h - 1):+.1f}, B {100 * (w('ruleB') / h - 1):+.1f})"
          f" | better of the two per map type {best:.1f} ({100 * (best / h - 1):+.1f}%)")
    S["_mix"] = dict(heur=h, plain=w("plain"), rule=w("rule"), best_per_type=best)
json.dump(S, open(f"{OUT}/summary_{TAG}_{KEY}.json", "w"), indent=1)
