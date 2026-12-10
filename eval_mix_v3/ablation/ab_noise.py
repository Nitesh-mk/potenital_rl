"""Extra noise realizations on the same maps (noise seed = map seed + 101 k, as the trainer does), for the
intact policies and for hidden-input variants.
    python ab_noise.py SHARD NSHARD SETS K1,K2,.. [SITUATIONS]      SETS: intact and/or group / removal-set names"""
import sys, json, glob, numpy as np
sys.path.insert(0, "/root/impl/ablation_v3")
import ab_common as A
E = A.E
shard, nshard = int(sys.argv[1]), int(sys.argv[2])
sets = sys.argv[3].split(",")
ks = [int(x) for x in sys.argv[4].split(",")]
grps = sys.argv[5].split(",") if len(sys.argv) > 5 else ["alone", "lanes", "convoy"]
MAPS = [m for m in A.study_maps() if m[2] in grps]
actors = {tag: E.load_actor(nm) for tag, nm in A.TAGS.items()}
means = json.load(open(f"{A.OUT}/means.json"))
ALL = dict(A.GROUPS, **A.DROPSETS)
done = set()
for f in glob.glob(f"{A.OUT}/noise_?.jsonl"):
    for l in open(f):
        r = json.loads(l); done.add((r["tag"], r["ms"], r["hidden"], r["k"]))
jobs = [(tag, ms, cat, grp, g, k) for g in sets for k in ks for (ms, cat, grp) in MAPS for tag in A.TAGS]
for i, (tag, ms, cat, grp, g, k) in enumerate(jobs):
    if i % nshard != shard or (tag, ms, g, k) in done:
        continue
    pol = actors[tag] if g == "intact" else A.Masked(actors[tag], [A.IDX[x] for x in ALL[g]], [means[tag][x] for x in ALL[g]])
    out, _ = A.run_policy(ms, pol, noise=k)
    out.update(tag=tag, cat=cat, grp=grp, hidden=g, k=k)
    with open(f"{A.OUT}/noise_{shard}.jsonl", "a") as fh:
        fh.write(json.dumps(out) + "\n")
print("noise shard", shard, "done")
