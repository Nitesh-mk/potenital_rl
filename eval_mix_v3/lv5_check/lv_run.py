"""python lv_run.py TAG SHARD NSHARD RULE[,RULE...] [heldout|fork|seed,seed,...]
Rules as in ev_common.run plus 'lv:POLICY:SPEC'. Results appended to OUT/TAG_SHARD.jsonl; finished pairs skipped."""
import sys, os, json, glob
sys.path.insert(0, "/root/impl/lv5")
import ev_common as E
tag, shard, nshard = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rules = sys.argv[4].split(",")
which = sys.argv[5] if len(sys.argv) > 5 else "heldout"
held = json.load(open(f"{E.OUT}/catalog.json"))["heldout"]
if which == "heldout":
    maps = [(c["ms"], k) for k, v in held.items() for c in v]
elif which in held:
    maps = [(c["ms"], which) for c in held[which]]
else:
    maps = [(int(x), "custom") for x in which.split(",")]
names = {r.split(":")[1] for r in rules if r.startswith(("rl:", "lv:", "rls:"))}
actors = {nm: E.load_actor(nm) for nm in names}
done = set()
for f in glob.glob(f"{E.OUT}/{tag}_*.jsonl"):
    for l in open(f):
        r = json.loads(l); done.add((r["ms"], r["rule"]))
jobs = [(ms, cat, rule) for rule in rules for (ms, cat) in maps]
for k, (ms, cat, rule) in enumerate(jobs):
    if k % nshard != shard or (ms, rule) in done:
        continue
    out = E.run(ms, rule, actors); out["cat"] = cat
    with open(f"{E.OUT}/{tag}_{shard}.jsonl", "a") as fh:
        fh.write(json.dumps(out) + "\n")
print("shard", shard, "done")
