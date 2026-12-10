"""Held-out comparison per map type. Paired by map: every rule runs on the same maps with the same noise."""
import sys, json, glob, collections, numpy as np
OUT = "/root/impl/v3eval"
TAG = sys.argv[1] if len(sys.argv) > 1 else "held"
KEY = sys.argv[2] if len(sys.argv) > 2 else "cost_tr"
R = [json.loads(l) for f in sorted(glob.glob(f"{OUT}/{TAG}_?.jsonl")) for l in open(f)]
HUB = {int(k): v for k, v in json.load(open(f"{OUT}/hubinfo.json")).items()}
by = collections.defaultdict(dict)          # (cat, rule) -> {ms: row}
for r in R:
    if r["cat"] in ("hubs_single", "hubs_pair"):     # split by whether robots share a route (see ev_hubinfo.py)
        r["cat"] = "hubs_alone" if HUB[r["ms"]]["n_shared"] == 0 else "hubs_shared"
    by[(r["cat"], r["rule"])][r["ms"]] = r
CATS = ["hubs_alone", "hubs_shared", "any", "ew", "conic", "fork", "merge", "cross", "shallow"]
NAMES = {"hubs_alone": "Hub maps, own route each", "hubs_shared": "Hub maps, shared routes", "any": "Any direction",
         "ew": "East-west lanes", "conic": "One depot", "fork": "Fork", "merge": "Merge", "cross": "Crossing depots", "shallow": "Shallow crossing"}
GATES = ["g:0.95/0.70", "g:0.70/0.50", "g:0.50/0.50", "g:0.00/0.00"]
HEUR = "g:0.95/0.70"


def col(cat, rule, maps, key=KEY):
    return np.array([by[(cat, rule)][m][key] for m in maps])


def pct(a, b):                               # paired % difference of a against b, mean and SE over maps
    d = 100.0 * (a - b) / b
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")


summary = {}
print(f"cost = {KEY}; episodes read: {len(R)}")
for cat in CATS:
    rules = [ru for (c, ru) in by if c == cat]
    if HEUR not in rules:
        continue
    maps_all = sorted(by[(cat, HEUR)])
    s = {"n": len(maps_all)}

    def have(*rs):
        return all(r in rules and set(maps_all) <= set(by[(cat, r)]) for r in rs)

    h = col(cat, HEUR, maps_all)
    s["heuristic"] = float(h.mean())
    if have("solo"):
        s["solo"] = float(col(cat, "solo", maps_all).mean())
    if have(*GATES):
        g = {ru: col(cat, ru, maps_all) for ru in GATES}
        best = min(GATES, key=lambda ru: g[ru].mean())
        s["best_gate"] = best[2:]; s["best_gate_cost"] = float(g[best].mean())
        s["best_gate_vs_heur"] = pct(g[best], h)
        s["gates"] = {ru[2:]: float(g[ru].mean()) for ru in GATES}
    for nm, (a, b) in (("mix", ("rl:mixA", "rl:mixB")), ("con", ("rl:conA", "rl:conB"))):
        if have(a, b):
            A, B = col(cat, a, maps_all), col(cat, b, maps_all)
            P = (A + B) / 2
            s[nm + "A"] = float(A.mean()); s[nm + "B"] = float(B.mean()); s[nm] = float(P.mean())
            s[nm + "_vs_heur"] = pct(P, h); s[nm + "A_vs_heur"] = pct(A, h); s[nm + "B_vs_heur"] = pct(B, h)
            s[nm + "_wins"] = int((P < h).sum())
            if "best_gate" in s:
                s[nm + "_vs_best"] = pct(P, g[best])
    if have("hs"):
        hs = col(cat, "hs", maps_all); s["hs"] = float(hs.mean()); s["hs_vs_heur"] = pct(hs, h)
        if "mix" in s:
            s["mix_vs_hs"] = pct((col(cat, "rl:mixA", maps_all) + col(cat, "rl:mixB", maps_all)) / 2, hs)
    for ru, nm in (("solo", "solo"), (HEUR, "heur"), ("rl:mixA", "mixA"), ("rl:mixB", "mixB"), ("rl:conA", "conA"), ("rl:conB", "conB"), ("hs", "hs")):
        if have(ru):
            s[nm + "_arr"] = float(col(cat, ru, maps_all, "arrival").mean()); s[nm + "_err"] = float(col(cat, ru, maps_all, "rms_err").mean())
            s[nm + "_insw"] = float(col(cat, ru, maps_all, "in_swarm").mean()); s[nm + "_stints"] = float(col(cat, ru, maps_all, "stints").mean())
            s[nm + "_short"] = float(col(cat, ru, maps_all, "short_frac").mean()); s[nm + "_goals"] = float(col(cat, ru, maps_all, "goals_frac").mean())
    summary[cat] = s
    f = lambda k: f"{s[k]:6.1f}" if k in s else "     ."
    p = lambda k: f"{s[k][0]:+6.1f}% ±{s[k][1]:4.1f}" if k in s else "            ."
    print(f"{NAMES[cat]:31s} n={s['n']:2d} solo {f('solo')} heur {f('heuristic')} best {s.get('best_gate', '    .'):>9s} {f('best_gate_cost')} | mix A {f('mixA')} B {f('mixB')} mean {f('mix')} "
          f"vs heur {p('mix_vs_heur')} (wins {s.get('mix_wins', '.')}/{s['n']}) vs best {p('mix_vs_best')} | conic-trained {f('con')} {p('con_vs_heur')} | hs {f('hs')} {p('hs_vs_heur')}")
json.dump(summary, open(f"{OUT}/summary_{TAG}_{KEY}.json", "w"), indent=1)

# type-level and overall numbers, weighted like the training mix
W_HUB = {"hubs_alone": 0.5, "hubs_shared": 0.5}
W_DEP = {"fork": 0.30, "merge": 0.25, "cross": 0.30, "shallow": 0.15}
W_ALL = {"hubs_alone": 0.40 * 0.5, "hubs_shared": 0.40 * 0.5, "any": 0.20, "ew": 0.15, "conic": 0.10,
         "fork": 0.15 * 0.30, "merge": 0.15 * 0.25, "cross": 0.15 * 0.30, "shallow": 0.15 * 0.15}


def wavg(W, k):
    if not all(c in summary and k in summary[c] for c in W):
        return None
    return sum(W[c] * summary[c][k] for c in W) / sum(W.values())


print()
for nm, W in (("Hub maps (half own route, half shared)", W_HUB), ("Convoy maps (fork/merge/cross/shallow)", W_DEP), ("Whole training mix", W_ALL)):
    v = {k: wavg(W, k) for k in ("solo", "heuristic", "best_gate_cost", "mixA", "mixB", "mix", "con", "hs")}
    g = None
    if all(c in summary and "gates" in summary[c] for c in W):
        g = {ga: sum(W[c] * summary[c]["gates"][ga] for c in W) / sum(W.values()) for ga in ("0.95/0.70", "0.70/0.50", "0.50/0.50", "0.00/0.00")}
    line = f"{nm:40s}" + "  ".join(f"{k} {x:6.1f}" for k, x in v.items() if x is not None)
    if v["mix"] is not None:
        line += f"   mix vs heur {100 * (v['mix'] / v['heuristic'] - 1):+.1f}%  (A {100 * (v['mixA'] / v['heuristic'] - 1):+.1f}%, B {100 * (v['mixB'] / v['heuristic'] - 1):+.1f}%)"
    if v["con"] is not None:
        line += f"   conic-trained vs heur {100 * (v['con'] / v['heuristic'] - 1):+.1f}%"
    print(line)
    if g:
        bg = min(g, key=g.get)
        print(f"{'':40s}one threshold pair for all: " + "  ".join(f"{k} {x:.1f}" for k, x in g.items()) + f"   best single pair {bg} {g[bg]:.1f} ({100 * (g[bg] / v['heuristic'] - 1):+.1f}% vs heur)"
              + (f"; mix vs it {100 * (v['mix'] / g[bg] - 1):+.1f}%" if v["mix"] is not None else ""))
