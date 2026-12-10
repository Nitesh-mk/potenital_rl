"""Independent recheck of the held-out table straight from the raw episode files (no shared code with
ev_table.py): completeness, per-type means, paired differences, and the weighted overall number."""
import json, glob, math
rows = []
for f in sorted(glob.glob("/root/impl/v3eval/held_?.jsonl")):
    rows += [json.loads(l) for l in open(f)]
hub = json.load(open("/root/impl/v3eval/hubinfo.json"))
cat_of = {}
for r in rows:
    c = r["cat"]
    if c in ("hubs_single", "hubs_pair"):
        c = "hubs_alone" if hub[str(r["ms"])]["n_shared"] == 0 else "hubs_shared"
    cat_of[r["ms"]] = c
rules = sorted({r["rule"] for r in rows})
maps = sorted(cat_of)
val = {(r["ms"], r["rule"]): r for r in rows}
print("maps:", len(maps), " rules:", rules)
missing = [(m, ru) for m in maps for ru in rules if (m, ru) not in val]
dup = len(rows) - len(val)
print("missing (map, rule) pairs:", len(missing), " duplicates:", dup)
print("goals not all reached:", sorted({(r["rule"], r["cat"]) for r in rows if r["goals_frac"] < 1.0 and r["rule"] != "solo"}) or "none (all rules except solo checked)")
W = {"hubs_alone": 0.20, "hubs_shared": 0.20, "any": 0.20, "ew": 0.15, "conic": 0.10, "fork": 0.045, "merge": 0.0375, "cross": 0.045, "shallow": 0.0225}
assert abs(sum(W.values()) - 1) < 1e-9
for key in ("cost_tr", "cost_true"):
    print(f"--- {key}")
    tot = {"h": 0.0, "p": 0.0, "a": 0.0, "b": 0.0}
    for c in W:
        ms = [m for m in maps if cat_of[m] == c and all((m, ru) in val for ru in ("g:0.95/0.70", "rl:mixA", "rl:mixB"))]
        h = [val[(m, "g:0.95/0.70")][key] for m in ms]
        a = [val[(m, "rl:mixA")][key] for m in ms]; b = [val[(m, "rl:mixB")][key] for m in ms]
        p = [(x + y) / 2 for x, y in zip(a, b)]
        d = [100 * (x - y) / y for x, y in zip(p, h)]
        mean = sum(d) / len(d); se = math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1) / len(d))
        H, P = sum(h) / len(h), sum(p) / len(p)
        tot["h"] += W[c] * H; tot["p"] += W[c] * P; tot["a"] += W[c] * sum(a) / len(a); tot["b"] += W[c] * sum(b) / len(b)
        print(f"{c:12s} n={len(ms):2d} heuristic {H:6.1f} policy {P:6.1f}  paired {mean:+6.1f}% +- {se:4.1f}  wins {sum(x < 0 for x in d)}/{len(d)}")
    print(f"weighted like training: heuristic {tot['h']:.1f} policy {tot['p']:.1f} ({100 * (tot['p'] / tot['h'] - 1):+.1f}%)  seed A {100 * (tot['a'] / tot['h'] - 1):+.1f}%  seed B {100 * (tot['b'] / tot['h'] - 1):+.1f}%")
