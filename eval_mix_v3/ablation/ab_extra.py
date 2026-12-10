"""From the recordings: what a swarm stint looks like (length, goal angle to the partners), how often a
'cooperate' choice leads to a join, and which inputs are redundant with each other on these maps."""
import sys, json, collections, numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, "/root/impl/ablation_v3")
import ab_common as A
I = A.IDX
MAPS = A.study_maps()
res = {}
for tag in A.TAGS:
    st = collections.defaultdict(list)          # situation -> list of (length, first goal angle)
    nrob = collections.Counter(); coop_rows = collections.Counter(); coop_joined = collections.Counter()
    Xj, Xs = [], []
    for ms, cat, grp in MAPS:
        R = np.load(f"{A.OUT}/rec_{tag}_{ms}.npy")
        X = R[:, A.NCOL0:]
        live = (R[:, 6] == 1) & (X[:, I["arrived"]] == 0)
        solo = R[:, 2] < 0
        jm = live & solo & (X[:, I["n_nbrs"]] > 0)
        Xj.append(X[jm]); Xs.append(X[live & ~solo][::10])
        c = R[jm, 4] >= 0.5
        for sc in (grp, "all"):
            coop_rows[sc] += int(c.sum()); coop_joined[sc] += int((R[jm, 3][c] >= 0).sum())
        for rob in np.unique(R[:, 1]).astype(int):
            r = R[R[:, 1] == rob]
            r = r[np.argsort(r[:, 0])]
            insw = r[:, 3] >= 0                       # in a swarm after the step at time t
            ang = np.degrees(np.arccos(np.clip(r[:, A.NCOL0 + I["swarm_mean_align"]], -1, 1)))
            was = r[:, 2] >= 0                        # in a swarm when deciding at time t
            k = 0; n = len(r)
            for sc in (grp, "all"):
                nrob[sc] += 1
            while k < n:
                if insw[k]:
                    e = k
                    while e + 1 < n and insw[e + 1]:
                        e += 1
                    # first decision made inside the stint is at row k+1 (if the episode did not end)
                    a0 = float(ang[k + 1]) if (k + 1 < n and was[k + 1]) else float("nan")
                    for sc in (grp, "all"):
                        st[sc].append((e - k + 1, a0))
                    k = e + 1
                else:
                    k += 1
    out = {"stints": {}, "coop_leads_to_join": {}, "spearman": {}}
    for sc in ("all", "alone", "lanes", "convoy"):
        L = np.array([x[0] for x in st[sc]]); a0 = np.array([x[1] for x in st[sc]])
        short = L <= 2; long_ = L > 10; ok = ~np.isnan(a0)
        out["stints"][sc] = dict(per_robot=float(len(L) / nrob[sc]), share_1s=float((L == 1).mean()), share_le2=float(short.mean()), share_gt10=float(long_.mean()),
                                 median_len_long=float(np.median(L[long_])) if long_.any() else None,
                                 short_median_angle=float(np.nanmedian(a0[short & ok])) if (short & ok).any() else None,
                                 short_share_gt60=float((a0[short & ok] > 60).mean()) if (short & ok).any() else None,
                                 long_median_angle=float(np.nanmedian(a0[long_ & ok])) if (long_ & ok).any() else None,
                                 long_share_gt45=float((a0[long_ & ok] > 45).mean()) if (long_ & ok).any() else None,
                                 time_share_long=float(L[long_].sum() / L.sum()))
        out["coop_leads_to_join"][sc] = dict(coop=coop_rows[sc], joined=coop_joined[sc], share=coop_joined[sc] / max(coop_rows[sc], 1))
    XJ, XS = np.concatenate(Xj), np.concatenate(Xs)
    pairs = [("goal_dist_km", "progress"), ("goal_align", "swarm_head_vs_goal"), ("swarm_size", "n_nbrs"), ("route_max_gap", "goal_dist_km"),
             ("route_max_gap", "route_first_lm"), ("route_n_lm", "route_max_gap"), ("log_unc", "progress"), ("log_unc", "route_first_lm"), ("log_unc", "route_n_lm"),
             ("goal_vs_nbr", "swarm_mean_align"), ("nbr_align", "goal_align")]
    for a, b in pairs:
        rj = spearmanr(XJ[:, I[a]], XJ[:, I[b]]).statistic; rs = spearmanr(XS[:, I[a]], XS[:, I[b]]).statistic
        out["spearman"][f"{a}~{b}"] = dict(join=None if np.isnan(rj) else float(rj), stay=None if np.isnan(rs) else float(rs))
    out["ranges"] = {nme: dict(join=[float(np.percentile(XJ[:, I[nme]], q)) for q in (10, 50, 90)], stay=[float(np.percentile(XS[:, I[nme]], q)) for q in (10, 50, 90)]) for nme in A.NAMES}
    res[tag] = out
json.dump(res, open(f"{A.OUT}/extra.json", "w"), indent=1)
for tag in res:
    print("=== seed", tag)
    for sc in ("all", "alone", "lanes", "convoy"):
        s = res[tag]["stints"][sc]; c = res[tag]["coop_leads_to_join"][sc]
        print(f"  {sc:7s} stints/robot {s['per_robot']:5.1f}  1 s {100*s['share_1s']:3.0f}%  <=2 s {100*s['share_le2']:3.0f}%  >10 s {100*s['share_gt10']:3.0f}% (median {s['median_len_long']:.0f} s, {100*s['time_share_long']:.0f}% of swarm time)"
              f"  short: median angle {s['short_median_angle']:.0f} deg, {100*s['short_share_gt60']:.0f}% over 60 deg   long: median angle {s['long_median_angle']:.0f} deg, {100*s['long_share_gt45']:.0f}% over 45 deg"
              f"   'cooperate' leads to a join: {100*c['share']:.0f}% of {c['coop']}")
    print("  spearman (join / stay):", {k: (None if v['join'] is None else round(v['join'], 2), None if v['stay'] is None else round(v['stay'], 2)) for k, v in res[tag]["spearman"].items()})
