"""python ab_run.py record|ablate|dropset SHARD NSHARD      or      python ab_run.py means
record : intact policies with recording (rec_TAG_MAP.npy) on the 36 study maps
means  : average value of every input over live, relevant decision moments (maps weighted like training)
ablate : one input group hidden (replaced by its average), full episodes
dropset: a whole candidate removal set hidden at once"""
import sys, os, json, glob, numpy as np
sys.path.insert(0, "/root/impl/ablation_v3")
import ab_common as A
E = A.E
mode = sys.argv[1]
MAPS = A.study_maps()


def done_keys(tag):
    d = set()
    for f in glob.glob(f"{A.OUT}/{tag}_?.jsonl"):
        for l in open(f):
            r = json.loads(l); d.add((r["tag"], r["ms"], r.get("hidden", "")))
    return d


if mode == "means":
    out = {}
    for tag in A.TAGS:
        num = np.zeros(16); den = 0.0
        for ms, cat, grp in MAPS:
            R = np.load(f"{A.OUT}/rec_{tag}_{ms}.npy")
            X = R[:, A.NCOL0:]
            keep = (R[:, 6] == 1) & (R[:, 7] == 1) & (X[:, A.IDX["arrived"]] == 0)
            w = A.GROUP_W[grp] / sum(1 for m in MAPS if m[2] == grp)
            num += w * X[keep].mean(0); den += w
        out[tag] = dict(zip(A.NAMES, (num / den).round(5).tolist()))
        print(tag, out[tag])
    json.dump(out, open(f"{A.OUT}/means.json", "w"), indent=1)
    sys.exit()

shard, nshard = int(sys.argv[2]), int(sys.argv[3])
actors = {tag: E.load_actor(nm) for tag, nm in A.TAGS.items()}
if mode == "record":
    jobs = [(tag, ms, cat, grp, "") for (ms, cat, grp) in MAPS for tag in A.TAGS]
else:
    means = json.load(open(f"{A.OUT}/means.json"))
    sets = A.GROUPS if mode == "ablate" else A.DROPSETS
    which = sys.argv[4].split(",") if len(sys.argv) > 4 else list(sets)        # optional: only these sets, in this order
    maps = [m for m in MAPS if m[0] in A.SUBSET] if (len(sys.argv) > 5 and sys.argv[5] == "sub") else MAPS
    jobs = [(tag, ms, cat, grp, g) for g in which for (ms, cat, grp) in maps for tag in A.TAGS]
done = done_keys(mode)
for k, (tag, ms, cat, grp, g) in enumerate(jobs):
    if k % nshard != shard or (tag, ms, g) in done:
        continue
    if mode == "record":
        out, rows = A.run_policy(ms, actors[tag], record=True)
        np.save(f"{A.OUT}/rec_{tag}_{ms}.npy", rows)
    else:
        names = sets[g]
        pol = A.Masked(actors[tag], [A.IDX[x] for x in names], [means[tag][x] for x in names])
        out, _ = A.run_policy(ms, pol)
    out.update(tag=tag, cat=cat, grp=grp, hidden=g)
    with open(f"{A.OUT}/{mode}_{shard}.jsonl", "a") as fh:
        fh.write(json.dumps(out) + "\n")
print(mode, "shard", shard, "done")
