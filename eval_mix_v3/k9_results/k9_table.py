"""9-input policies against the 16-input policies and the heuristic on the 98 held-out maps, paired by map."""
import sys, json, glob, collections, numpy as np
OUT = "/root/impl/v3eval"; KEY = sys.argv[1] if len(sys.argv) > 1 else "cost_tr"
HUB = {int(k): v for k, v in json.load(open(f"{OUT}/hubinfo.json")).items()}
rows = [json.loads(l) for f in sorted(glob.glob(f"{OUT}/held_?.jsonl")) + sorted(glob.glob(f"{OUT}/k9_?.jsonl")) for l in open(f)]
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
H = "g:0.95/0.70"


def pct(a, b):
    d = 100.0 * (a - b) / b
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


S = {}
print(f"{'map type':26s}  n  heuristic | 16 inputs  vs heur      | 9 inputs   vs heur      | 9 vs 16 inputs  | 9 better on")
for c in CATS:
    maps = sorted(by[(c, H)])
    if any(m not in by[(c, r)] for m in maps for r in ("rl:k9A", "rl:k9B")):
        print(NAMES[c], "not finished"); continue
    col = lambda ru: np.array([by[(c, ru)][m][KEY] for m in maps], float)
    h = col(H); a16 = (col("rl:mixA") + col("rl:mixB")) / 2; a9 = (col("rl:k9A") + col("rl:k9B")) / 2
    S[c] = dict(n=len(maps), heur=float(h.mean()), p16=float(a16.mean()), p9=float(a9.mean()), p16A=float(col("rl:mixA").mean()), p16B=float(col("rl:mixB").mean()),
                p9A=float(col("rl:k9A").mean()), p9B=float(col("rl:k9B").mean()), v16=pct(a16, h), v9=pct(a9, h), d=pct(a9, a16), wins=int((a9 < a16).sum()))
    s = S[c]; f = lambda v: f"{v[0]:+6.1f}% ±{v[1]:4.1f}"
    print(f"{NAMES[c]:26s} {s['n']:2d}  {s['heur']:7.1f}   | {s['p16']:7.1f} {f(s['v16'])} | {s['p9']:7.1f} {f(s['v9'])} | {f(s['d'])} | {s['wins']:2d} of {s['n']:2d}")
if len(S) == len(CATS):
    w = lambda k: sum(W[c] * S[c][k] for c in CATS) / sum(W.values()); h = w("heur")
    print(f"Whole mix (weighted): heuristic {h:.1f} | 16 inputs {w('p16'):.1f} ({100*(w('p16')/h-1):+.1f}%; A {100*(w('p16A')/h-1):+.1f}, B {100*(w('p16B')/h-1):+.1f})"
          f" | 9 inputs {w('p9'):.1f} ({100*(w('p9')/h-1):+.1f}%; A {100*(w('p9A')/h-1):+.1f}, B {100*(w('p9B')/h-1):+.1f})")
    allm = [(c, m) for c in CATS for m in sorted(by[(c, H)])]
    a9 = np.array([(by[(c, "rl:k9A")][m][KEY] + by[(c, "rl:k9B")][m][KEY]) / 2 for c, m in allm]); a16 = np.array([(by[(c, "rl:mixA")][m][KEY] + by[(c, "rl:mixB")][m][KEY]) / 2 for c, m in allm])
    hh = np.array([by[(c, H)][m][KEY] for c, m in allm])
    print(f"9 inputs better than the heuristic on {int((a9 < hh).sum())} of {len(allm)} maps (16 inputs: {int((a16 < hh).sum())}); 9 inputs better than 16 inputs on {int((a9 < a16).sum())}")
json.dump(S, open(f"{OUT}/summary_k9_{KEY}.json", "w"), indent=1)
