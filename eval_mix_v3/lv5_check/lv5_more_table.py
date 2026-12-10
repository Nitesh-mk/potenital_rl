"""Continued 5-action runs (normal mix) on the 98 held-out maps, against the heuristic, the two-action start
policy (rl:mixA) and the first check run (rl:lv5). Paired by map."""
import sys, json, glob, collections, numpy as np
REF, OUT = "/root/impl/v3eval", "/root/impl/lv5"
KEY = sys.argv[1] if len(sys.argv) > 1 else "cost_tr"
HUB = {int(k): v for k, v in json.load(open(f"{REF}/hubinfo.json")).items()}
rows = [json.loads(l) for f in sorted(glob.glob(f"{REF}/held_?.jsonl")) + sorted(glob.glob(f"{OUT}/held5_*.jsonl")) + sorted(glob.glob(f"{OUT}/more_*.jsonl")) for l in open(f)]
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
H, P, C1, A, B = "g:0.95/0.70", "rl:mixA", "rl:lv5", "rl:lv5mA", "rl:lv5mB"
pct = lambda a, b: (float((100.0 * (a - b) / b).mean()), float((100.0 * (a - b) / b).std(ddof=1) / np.sqrt(len(a))))
S = {}
print(f"{'map type':26s}  n | vs heuristic: start, first check, more A, more B, more mean | more mean vs start | better than start on | choices any/solo/46/30/18 (%)")
for c in CATS:
    maps = sorted(by[(c, H)])
    if any(m not in by[(c, r)] for m in maps for r in (A, B)):
        print(NAMES[c], "not finished"); continue
    col = lambda ru, k=KEY: np.array([by[(c, ru)][m][k] for m in maps], float)
    h, p, c1, a, b = col(H), col(P), col(C1), col(A), col(B); m = (a + b) / 2
    lv = np.sum([np.array(by[(c, A)][x]["levels"]) + np.array(by[(c, B)][x]["levels"]) for x in maps], axis=0).astype(float); lv = 100 * lv / lv.sum()
    S[c] = dict(n=len(maps), heur=float(h.mean()), start=float(p.mean()), check=float(c1.mean()), A=float(a.mean()), B=float(b.mean()), more=float(m.mean()),
                start_vs_heur=pct(p, h), check_vs_heur=pct(c1, h), A_vs_heur=pct(a, h), B_vs_heur=pct(b, h), more_vs_heur=pct(m, h), more_vs_start=pct(m, p),
                wins=int((m < p).sum()), levels=[round(float(x), 1) for x in lv], arr=[float(col(H, "arrival").mean()), float(col(P, "arrival").mean()), float((col(A, "arrival") + col(B, "arrival")).mean() / 2)])
    s = S[c]
    print(f"{NAMES[c]:26s} {s['n']:2d} | {s['start_vs_heur'][0]:+6.1f} {s['check_vs_heur'][0]:+6.1f} {s['A_vs_heur'][0]:+6.1f} {s['B_vs_heur'][0]:+6.1f} {s['more_vs_heur'][0]:+6.1f} ±{s['more_vs_heur'][1]:3.1f} | {s['more_vs_start'][0]:+5.1f} ±{s['more_vs_start'][1]:3.1f} | {s['wins']:2d} of {s['n']:2d} | " + " / ".join(f"{x:.0f}" for x in s["levels"]))
if len(S) == len(CATS):
    w = lambda k: sum(W[c] * S[c][k] for c in CATS) / sum(W.values()); h = w("heur")
    print(f"Whole mix (weighted): heuristic {h:.1f} | start {100*(w('start')/h-1):+.1f}% | first check {100*(w('check')/h-1):+.1f}% | more A {100*(w('A')/h-1):+.1f}% | more B {100*(w('B')/h-1):+.1f}% | more mean {100*(w('more')/h-1):+.1f}%")
    S["_mix"] = dict(heur=h, start=w("start"), check=w("check"), A=w("A"), B=w("B"), more=w("more"))
json.dump(S, open(f"{OUT}/summary_more_{KEY}.json", "w"), indent=1)
