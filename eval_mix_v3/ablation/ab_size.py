"""Does the leave decision depend on swarm size? What-if on recorded in-swarm seconds: goal angle set to a
value, swarm size set to 2 or to 10+, everything else unchanged. Also the fork maps on their own."""
import sys, json, numpy as np
sys.path.insert(0, "/root/impl/ablation_v3")
import ab_common as A
torch, E, I = A.torch, A.E, A.IDX
MAPS = A.study_maps()
res = {}
for tag, nm in A.TAGS.items():
    actor = E.load_actor(nm)
    f = lambda Z: actor(torch.as_tensor(np.ascontiguousarray(Z, dtype=np.float32))).probs[:, 0].detach().numpy() < 0.5       # leave
    recs = [(ms, cat, grp, np.load(f"{A.OUT}/rec_{tag}_{ms}.npy")) for ms, cat, grp in MAPS]
    R = np.concatenate([r for *_, r in recs]); C = np.concatenate([[cat] * len(r) for _, cat, _, r in recs])
    X = R[:, A.NCOL0:].astype(np.float32)
    insw = (R[:, 6] == 1) & (X[:, I["arrived"]] == 0) & (R[:, 2] >= 0)
    Z = X[insw]; Cz = C[insw]
    out = {"n": int(len(Z)), "size_share": {"2": float((Z[:, I["swarm_size"]] <= 0.25).mean()), "3-5": float(((Z[:, I["swarm_size"]] > 0.25) & (Z[:, I["swarm_size"]] <= 0.55)).mean()),
                                            "6+": float((Z[:, I["swarm_size"]] > 0.55).mean())}, "whatif": {}, "by_size_actual": {}, "fork": {}}
    for a in (45, 60, 75, 90):
        row = {}
        for lab, sz in (("as recorded", None), ("size 2", 0.2), ("size 10+", 1.0)):
            Za = Z.copy(); Za[:, I["swarm_mean_align"]] = np.cos(np.radians(a))
            if sz is not None:
                Za[:, I["swarm_size"]] = sz
            row[lab] = float(f(Za).mean())
        out["whatif"][str(a)] = row
    ang = np.degrees(np.arccos(np.clip(Z[:, I["swarm_mean_align"]], -1, 1))); lv = f(Z)
    for lab, m in (("2", Z[:, I["swarm_size"]] <= 0.25), ("3-5", (Z[:, I["swarm_size"]] > 0.25) & (Z[:, I["swarm_size"]] <= 0.55)), ("6+", Z[:, I["swarm_size"]] > 0.55)):
        out["by_size_actual"][lab] = {f"{lo}-{hi}": (float(lv[m & (ang >= lo) & (ang < hi)].mean()) if (m & (ang >= lo) & (ang < hi)).sum() >= 30 else None,
                                                    int((m & (ang >= lo) & (ang < hi)).sum())) for lo, hi in ((0, 45), (45, 60), (60, 90), (90, 181))}
    fk = Cz == "fork"
    out["fork"] = dict(n=int(fk.sum()), angle_pct=[float(np.percentile(ang[fk], q)) for q in (10, 50, 90)], leave_rate=float(lv[fk].mean()),
                       share_below_45=float((ang[fk] < 45).mean()), share_45_60=float(((ang[fk] >= 45) & (ang[fk] < 60)).mean()), share_60_90=float(((ang[fk] >= 60) & (ang[fk] < 90)).mean()),
                       size_median=float(np.median(Z[fk, I["swarm_size"]]) * 10))
    res[tag] = out
    print("seed", tag, "in-swarm seconds", out["n"], "size shares", {k: round(v, 2) for k, v in out["size_share"].items()})
    for a, row in out["whatif"].items():
        print(f"   goal angle {a:>3s} deg -> leave share: " + ",  ".join(f"{k} {100 * v:.0f}%" for k, v in row.items()))
    print("   actual leave rate by swarm size and goal angle:", {k: {kk: (None if vv[0] is None else round(100 * vv[0], 1), vv[1]) for kk, vv in v.items()} for k, v in out["by_size_actual"].items()})
    print("   fork maps:", {k: (round(v, 2) if isinstance(v, float) else [round(x, 1) for x in v] if isinstance(v, list) else v) for k, v in out["fork"].items()})
json.dump(res, open(f"{A.OUT}/size_whatif.json", "w"), indent=1)
