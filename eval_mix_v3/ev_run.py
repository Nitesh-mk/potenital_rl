"""Run rules on v3 maps.   python ev_run.py TAG SHARD NSHARD RULE[,RULE...] [eval|heldout|seed,seed,...]
Results are appended to OUT/TAG_SHARD.jsonl; finished (map, rule) pairs are skipped on restart."""
import sys, os, json, glob
sys.path.insert(0, "/root/impl/v3eval")
import ev_common as E
tag, shard, nshard = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rules = sys.argv[4].split(",")
which = sys.argv[5] if len(sys.argv) > 5 else "heldout"
if which == "eval":
    maps = [(ms, "eval") for ms in E.EVAL_MAPS]
elif which == "heldout":
    held = json.load(open(f"{E.OUT}/catalog.json"))["heldout"]
    maps = [(c["ms"], k) for k, v in held.items() for c in v]
else:
    maps = [(int(x), "custom") for x in which.split(",")]
actors = {r[3:]: E.load_actor(r[3:]) for r in rules if r.startswith("rl:")}
done = set()
for f in glob.glob(f"{E.OUT}/{tag}_*.jsonl"):
    for l in open(f):
        r = json.loads(l); done.add((r["ms"], r["rule"]))
jobs = [(ms, cat, rule) for rule in rules for (ms, cat) in maps]       # rule by rule, so the core rules finish first
for k, (ms, cat, rule) in enumerate(jobs):
    if k % nshard != shard or (ms, rule) in done:
        continue
    out = E.run(ms, rule, actors)
    out["cat"] = cat
    with open(f"{E.OUT}/{tag}_{shard}.jsonl", "a") as fh:
        fh.write(json.dumps(out) + "\n")
print("shard", shard, "done")
