"""Decision-level importance from the recordings (no simulation). For each policy and each situation
(all maps pooled, robots alone, pairs and lanes, convoys):
  JOIN moments = solo, not arrived, live, another robot in range (all of them)
  STAY moments = in a swarm, live (thinned to one per robot every 10 s for the flip rates)
  flips     share of decisions that change when one input is shuffled within the set (50 shuffles)
  dir       change in P(cooperate) when the input goes from its 10th to its 90th percentile
  groups    the same with a whole input group shuffled together
  leave_cancel  share of 'leave' decisions cancelled when one input takes a random in-swarm value
  angle tables and what-ifs on the goal angle (in a swarm) and on the neighbour's goal (solo)."""
import sys, json, numpy as np
sys.path.insert(0, "/root/impl/ablation_v3")
import ab_common as A
torch, E = A.torch, A.E
MAPS = A.study_maps()
NSH = 50
I = A.IDX
SHOW = [n for n in A.NAMES if n not in ("in_swarm", "arrived")]
DGROUPS = {"landmarks": ["route_first_lm", "route_max_gap", "route_n_lm"], "neighbour": ["nbr_align", "goal_vs_nbr", "n_nbrs"],
           "trip": ["goal_dist_km", "goal_align", "progress"], "swarm": ["swarm_mean_align", "swarm_head_vs_goal", "frames_norm", "swarm_size"],
           "uncertainty": ["log_unc"]}
SCOPES = ("all", "alone", "lanes", "convoy")


def pcoop(actor, X):
    with torch.no_grad():
        return actor(torch.as_tensor(np.ascontiguousarray(X, dtype=np.float32))).probs[:, 0].numpy()


def analyse(actor, X, rng, nsh=NSH):
    base = pcoop(actor, X) >= 0.5
    out = {"n": int(len(X)), "coop_rate": float(base.mean()), "flips": {}, "dir": {}, "groups": {}}
    for name in SHOW:
        j = I[name]; f = 0.0
        for _ in range(nsh):
            Xs = X.copy(); Xs[:, j] = X[rng.permutation(len(X)), j]
            f += float(((pcoop(actor, Xs) >= 0.5) != base).mean())
        out["flips"][name] = f / nsh
        lo, hi = np.percentile(X[:, j], [10, 90])
        Xl = X.copy(); Xl[:, j] = lo; Xh = X.copy(); Xh[:, j] = hi
        out["dir"][name] = float((pcoop(actor, Xh) - pcoop(actor, Xl)).mean())
    for g, names in DGROUPS.items():
        js = [I[x] for x in names]; f = 0.0
        for _ in range(nsh):
            Xs = X.copy(); perm = rng.permutation(len(X)); Xs[:, js] = X[perm][:, js]
            f += float(((pcoop(actor, Xs) >= 0.5) != base).mean())
        out["groups"][g] = f / nsh
    tot = sum(out["groups"].values())
    out["group_share"] = {g: (v / tot if tot > 0 else 0.0) for g, v in out["groups"].items()}
    return out


res = {}
for tag, nm in A.TAGS.items():
    actor = E.load_actor(nm)
    rng = np.random.default_rng(7)
    recs = []
    for ms, cat, grp in MAPS:
        R = np.load(f"{A.OUT}/rec_{tag}_{ms}.npy")
        recs.append((ms, cat, grp, R))
    R = np.concatenate([r for *_, r in recs]); G = np.concatenate([[grp] * len(r) for _, _, grp, r in recs])
    X = R[:, A.NCOL0:].astype(np.float32)
    p = pcoop(actor, X)
    assert np.allclose(p, R[:, 4], atol=1e-5), float(np.abs(p - R[:, 4]).max())        # the recording is what the actor computes
    live = (R[:, 6] == 1) & (X[:, I["arrived"]] == 0)
    solo = R[:, 2] < 0
    join = live & solo & (X[:, I["n_nbrs"]] > 0)
    stay_all = live & ~solo
    stay = stay_all & (R[:, 0] % 10 == 0)
    out = {"rows": int(len(R)), "live_share": float((R[:, 6] == 1).mean()), "join": {}, "stay": {}, "leave_cancel": {}, "angle": {}, "whatif_stay": {},
           "nbr_goal": {}, "whatif_join": {}, "counts": {}}
    for sc in SCOPES:
        m = np.ones(len(R), bool) if sc == "all" else (G == sc)
        out["counts"][sc] = dict(join=int((join & m).sum()), stay_all=int((stay_all & m).sum()), stay_thin=int((stay & m).sum()),
                                 solo_live=int((live & solo & m).sum()))
        out["join"][sc] = analyse(actor, X[join & m], rng)
        out["stay"][sc] = analyse(actor, X[stay & m], rng)
        # leave decisions: what cancels them
        Xs_all = X[stay_all & m]; leave = pcoop(actor, Xs_all) < 0.5
        lc = {"n_leave": int(leave.sum()), "leave_rate": float(leave.mean()), "cancel": {}}
        XL = Xs_all[leave]
        if len(XL) >= 20:
            for name in SHOW:
                j = I[name]; c = 0.0
                for _ in range(20):
                    Xr = XL.copy(); Xr[:, j] = Xs_all[rng.integers(0, len(Xs_all), len(XL)), j]
                    c += float((pcoop(actor, Xr) >= 0.5).mean())
                lc["cancel"][name] = c / 20
        out["leave_cancel"][sc] = lc
        # goal angle in a swarm: where the seconds are and where the policy leaves
        ang = np.degrees(np.arccos(np.clip(Xs_all[:, I["swarm_mean_align"]], -1, 1)))
        bins = [0, 15, 30, 45, 60, 90, 180.01]
        out["angle"][sc] = [dict(lo=bins[k], hi=min(bins[k + 1], 180), share=float(((ang >= bins[k]) & (ang < bins[k + 1])).mean()),
                                 leave=float(leave[(ang >= bins[k]) & (ang < bins[k + 1])].mean()) if ((ang >= bins[k]) & (ang < bins[k + 1])).any() else None)
                            for k in range(len(bins) - 1)]
        wi = {}
        for a in (0, 30, 45, 60, 75, 90, 120, 180):
            Xa = Xs_all.copy(); Xa[:, I["swarm_mean_align"]] = np.cos(np.radians(a))
            Xb = Xa.copy(); Xb[:, I["swarm_head_vs_goal"]] = np.cos(np.radians(a))
            wi[str(a)] = dict(leave=float((pcoop(actor, Xa) < 0.5).mean()), leave_with_heading=float((pcoop(actor, Xb) < 0.5).mean()))
        out["whatif_stay"][sc] = wi
        # solo with someone in range: does the policy join robots heading elsewhere?
        Xj = X[join & m]; coop = pcoop(actor, Xj) >= 0.5
        na = np.degrees(np.arccos(np.clip(Xj[:, I["goal_vs_nbr"]], -1, 1)))
        out["nbr_goal"][sc] = [dict(lo=bins[k], hi=min(bins[k + 1], 180), share=float(((na >= bins[k]) & (na < bins[k + 1])).mean()),
                                    join=float(coop[(na >= bins[k]) & (na < bins[k + 1])].mean()) if ((na >= bins[k]) & (na < bins[k + 1])).any() else None)
                               for k in range(len(bins) - 1)]
        wj = {}
        for a in (0, 18, 45, 90, 135, 180):
            Xa = Xj.copy(); Xa[:, I["goal_vs_nbr"]] = np.cos(np.radians(a))
            wj[str(a)] = float((pcoop(actor, Xa) >= 0.5).mean())
        out["whatif_join"][sc] = wj
    res[tag] = out
    c = out["counts"]
    print(tag, "rows", out["rows"], "live", round(out["live_share"], 4), {sc: (c[sc]["join"], c[sc]["stay_all"]) for sc in SCOPES})
json.dump(res, open(f"{A.OUT}/scramble.json", "w"), indent=1)
print("saved scramble.json")
