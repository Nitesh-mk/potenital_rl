"""Cross-platform parallel driver for info_rule_eval.py (Windows or Linux).

    python run_info_eval_parallel.py CONFIG [N_PROCESSES]

Runs stages A, B, C (tuning maps), select, then heldout, each stage split over
N processes by map, merging shard files into info_eval/CONFIG.json after every
stage. Safe to re-run: finished episodes are skipped (resume).
"""
import os, sys, json, glob, subprocess

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
c = sys.argv[1]
nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 4
py = sys.executable
O = os.path.join("info_eval", f"{c}.json")
TUNE = [800, 801, 802, 803]
HELD = list(range(810, 818))


def merge():
    m = json.load(open(O)) if os.path.exists(O) else {}
    for f in glob.glob(O + ".*"):
        if f.endswith("_selected.json"):
            continue
        try:
            for k, v in json.load(open(f)).items():
                m.setdefault(k, v)
        except Exception as e:
            print("skip unreadable shard", f, e, flush=True)
            continue
        os.remove(f)
    json.dump(m, open(O, "w"))


def stage(st, maps):
    groups = [g for g in (maps[i::nproc] for i in range(nproc)) if g]
    procs = []
    for k, g in enumerate(groups):
        cmd = [py, "info_rule_eval.py", c, "--stage", st, "--out", O,
               "--maps", *map(str, g), "--shard-out", f"{O}.p{k}"]
        procs.append(subprocess.Popen(cmd))
    rc = [p.wait() for p in procs]
    merge()
    if any(rc):
        sys.exit(f"stage {st} failed: return codes {rc}")


os.makedirs("info_eval", exist_ok=True)
merge()  # pick up shards from an interrupted run
for st in ("A", "B", "C"):
    print(f"=== stage {st}", flush=True)
    stage(st, TUNE)
r = subprocess.run([py, "info_rule_eval.py", c, "--stage", "select", "--out", O])
if r.returncode:
    sys.exit("select failed")
print("=== stage heldout", flush=True)
stage("heldout", HELD)
print("PIPELINE_DONE", flush=True)
