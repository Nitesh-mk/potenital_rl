"""One-robot test: change of a robot's own cost when that robot alone deviates from what everybody does.
Reads TAG_?.jsonl written by ev_move.py ... per_robot. Baseline = the spec without '+', deviations = spec+dev:R:...
python one_robot_table.py TAG [TAG ...]"""
import json, glob, sys, re, collections, numpy as np


def load(tag):
    rows = {}
    for f in glob.glob(f"/root/impl/move/{tag}_?.jsonl"):
        for l in open(f):
            r = json.loads(l); rows[(r["ms"], r["rule"])] = r
    return rows


def table(tag):
    rows = load(tag)
    base = {(ms, rule): r for (ms, rule), r in rows.items() if "+" not in rule}
    out = collections.defaultdict(list)
    for (ms, rule), r in rows.items():
        if "+" not in rule:
            continue
        b = base[(ms, rule.split("+")[0])]; dev = rule.split("+", 1)[1]
        m = re.match(r"(\w+):(\d+)(?::(.*))?", dev); kind, R, arg = m.group(1), int(m.group(2)), m.group(3) or ""
        same = r["own"] == b["own"]
        d_own = r["own"][R] - b["own"][R]
        others = [k for k in range(len(b["own"])) if k != R]
        d_oth = float(np.mean([r["own"][k] - b["own"][k] for k in others]))
        st = (r.get("dev") or {}).get("hop")
        acted = (st is not None and st.get("ok")) if kind == "hop" else (not same)
        out[(r["cat"], rule.split("+")[0], f"{kind}:{arg}")].append(
            dict(ms=ms, R=R, same=same, acted=bool(acted), d_own=d_own, d_oth=d_oth, own_b=b["own"][R], d_arr=r["arr"][R] - b["arr"][R],
                 d_fleet=r["cost_tr"] - b["cost_tr"]))
    print(f"== {tag}: change of the deviating robot's own cost (dev minus baseline; positive = worse for that robot)")
    print(f"{'maps':12s} {'everybody':18s} {'one robot':14s}  {'episodes':>8s} {'identical':>9s} {'acted':>6s}   {'own cost, all':>22s}   {'own cost, acted':>22s}   {'arrival, acted':>14s}   {'others, per robot':>18s}")
    res = {}
    for key in sorted(out):
        v = out[key]; a = [x for x in v if x["acted"]]
        f = lambda xs: (f"{np.mean(xs):+7.1f} ± {np.std(xs, ddof=1) / np.sqrt(len(xs)):4.1f}" if len(xs) > 1 else (f"{xs[0]:+7.1f}" if xs else "    -"))
        print(f"{key[0]:12s} {key[1]:18s} {key[2]:14s}  {len(v):8d} {sum(x['same'] for x in v):9d} {len(a):6d}   {f([x['d_own'] for x in v]):>22s}   "
              f"{f([x['d_own'] for x in a]):>22s}   {f([x['d_arr'] for x in a]):>14s}   {f([x['d_oth'] for x in a]):>18s}")
        res["|".join(key)] = dict(n=len(v), identical=sum(x["same"] for x in v), acted=len(a),
                                  d_own_all=round(float(np.mean([x["d_own"] for x in v])), 2),
                                  d_own_all_se=round(float(np.std([x["d_own"] for x in v], ddof=1) / np.sqrt(len(v))), 2) if len(v) > 1 else None,
                                  d_own_acted=round(float(np.mean([x["d_own"] for x in a])), 2) if a else None,
                                  d_own_acted_se=round(float(np.std([x["d_own"] for x in a], ddof=1) / np.sqrt(len(a))), 2) if len(a) > 1 else None,
                                  d_oth_acted=round(float(np.mean([x["d_oth"] for x in a])), 2) if a else None,
                                  worse_share_acted=round(float(np.mean([x["d_own"] > 0 for x in a])), 2) if a else None,
                                  maps=sorted({x["ms"] for x in v}), base_own=round(float(np.mean([x["own_b"] for x in v])), 1))
    json.dump(res, open(f"/root/impl/move/summary_{tag}.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    for t in sys.argv[1:]:
        table(t); print()
