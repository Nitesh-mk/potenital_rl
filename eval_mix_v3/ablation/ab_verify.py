"""Independent recheck (no shared code with ab_table.py / ab_scramble.py):
1. hide effects recomputed straight from the episode files;
2. a few scramble numbers recomputed with a fresh shuffle and a separately loaded network."""
import json, glob, math, sys
import numpy as np
OUT = "/root/impl/ablation_v3"
base = {}
for f in glob.glob(f"{OUT}/record_?.jsonl"):
    for l in open(f):
        r = json.loads(l); base[(r["tag"], r["ms"])] = r
W = {"alone": 0.40, "lanes": 0.35, "convoy": 0.25}
for mode in ("ablate", "dropset"):
    rows = [json.loads(l) for f in glob.glob(f"{OUT}/{mode}_?.jsonl") for l in open(f)]
    names = sorted({r["hidden"] for r in rows})
    seen = set()
    for r in rows:
        k = (r["hidden"], r["tag"], r["ms"]); assert k not in seen, k; seen.add(k)
    for g in names:
        tot = 0.0; var = 0.0; parts = []; ok = True
        for sc in W:
            d = [100 * (r["cost_true"] - base[(r["tag"], r["ms"])]["cost_true"]) / base[(r["tag"], r["ms"])]["cost_true"] for r in rows if r["hidden"] == g and r["grp"] == sc]
            if len(d) < 2:
                ok = False; continue
            mu = sum(d) / len(d); se = math.sqrt(sum((x - mu) ** 2 for x in d) / (len(d) - 1) / len(d))
            tot += W[sc] * mu; var += (W[sc] * se) ** 2; parts.append(f"{sc} {mu:+.1f} ±{se:.1f} (n={len(d)})")
        print(f"{mode:8s}{g:16s} " + (f"all {tot:+6.1f} ±{math.sqrt(var):4.1f}" if ok else "all    (incomplete)") + " | " + " | ".join(parts))
if "--scramble" in sys.argv:
    sys.path.insert(0, OUT)
    import ab_common as A
    import torch
    S = json.load(open(f"{OUT}/scramble.json"))
    for tag, nm in A.TAGS.items():
        actor = A.E.load_actor(nm)
        R = np.concatenate([np.load(f"{OUT}/rec_{tag}_{ms}.npy") for ms, *_ in A.study_maps()])
        X = R[:, 8:].astype(np.float32)
        live = (R[:, 6] == 1) & (X[:, 10] == 0)
        f = lambda Z: actor(torch.as_tensor(Z)).probs[:, 0].detach().numpy() >= 0.5
        rng = np.random.default_rng(12345)
        for st, mask in (("join", live & (R[:, 2] < 0) & (X[:, 8] > 0)), ("stay", live & (R[:, 2] >= 0) & (R[:, 0] % 10 == 0))):
            Z = X[mask]; b = f(Z)
            for name in ("route_max_gap", "swarm_mean_align", "log_unc", "n_nbrs"):
                j = A.NAMES.index(name); fl = []
                for _ in range(20):
                    Zs = Z.copy(); Zs[:, j] = Z[rng.permutation(len(Z)), j]; fl.append((f(Zs) != b).mean())
                print(f"{tag} {st} {name:18s} recheck {100 * np.mean(fl):5.2f}%   scramble.json {100 * S[tag][st]['all']['flips'][name]:5.2f}%   n {len(Z)} (json {S[tag][st]['all']['n']})  coop rate {100 * b.mean():.1f}% (json {100 * S[tag][st]['all']['coop_rate']:.1f}%)")
