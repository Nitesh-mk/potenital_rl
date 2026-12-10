"""Does extra information have value for the join/stay decision?

Rule-based headroom test (no learning). The heuristic's swarm manager is
re-implemented here with hooks, so a rule can use information the alignment
gates ignore:
  * own need: own position sigma, and the largest landmark gap left on the
    straight path to the goal (landmarks within landmark_sense of the path);
  * partner quality: best (lowest) sigma among the candidate group's members;
  * ride length: how far the group and I travel before either arrives;
  * partner choice: best-localized group instead of best-aligned group.
With every extra option off the rule is exactly the heuristic (checked by
--selftest). Everything else (arrival release, cooldowns, merges, steering,
EKF) is the unchanged simulator.

    python info_rule_eval.py CONFIG --stage A|B|C|heldout --out info_eval/CONFIG.json
"""
import os, sys, json, time, types, argparse, itertools
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(HERE)
import scale_eval as SE, train_hybrid_v2 as T, interactive_pg_controller as ipg
import swarm_membership as SMB
from swarm_pettingzoo_env import SwarmParallelEnv
from dynamic_swarm_rl import DynamicSwarmRL

CONFIGS = {  # name: (layout, n, arena_scale, landmark_spacing, max_steps)
    "re12_lm640":  ("random_encounter", 12, 1.0, 640.0, 700),
    "any50_lm640": ("random_100", 50, float(np.sqrt(0.5)), 640.0, 600),
    "flows60_lm500": ("flows", 60, 1.0, 500.0, 1500),
    # Big + sparse: 5.4 x 3.6 km, trips ~2.5-4.5 km, landmarks every ~1 km.
    "flows60_S1.5_lm1000": ("flows", 60, 1.5, 1000.0, 2500),
}
TUNE_MAPS = [(m, m) for m in (800, 801, 802, 803)]
HELD_MAPS = [(m, m + 101 * k) for m in range(810, 818) for k in range(2)]
_unit = SMB._unit


# --------------------------------------------------------------------------
# Rule
# --------------------------------------------------------------------------
def rule(gj, gs, s_need=None, G_need=None, leave_noneed=False, rho=None,
         Lmin=None, pick="align"):
    return dict(gj=gj, gs=gs, s_need=s_need, G_need=G_need,
                leave_noneed=leave_noneed, rho=rho, Lmin=Lmin, pick=pick)


def rule_name(r):
    s = f"g{r['gj']:.2f}/{r['gs']:.2f}"
    if r["s_need"] is not None: s += f" need_sig>={r['s_need']:g}"
    if r["G_need"] is not None: s += f" need_gap>={r['G_need']:g}"
    if r["leave_noneed"]: s += " leave_if_not_needed"
    if r["rho"] is not None: s += f" partner_sig<={r['rho']:g}x"
    if r["Lmin"] is not None: s += f" ride>={r['Lmin']:g}"
    if r["pick"] != "align": s += f" pick={r['pick']}"
    return s


def path_gap(p, goal, lms, half_w):
    """Largest landmark-free stretch on the straight path p->goal (m)."""
    d = goal - p; L = float(np.hypot(*d))
    if L < 1e-6: return 0.0
    if len(lms) == 0: return L
    u = d / L
    rel = lms - p
    t = rel @ u
    lat = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
    ts = np.sort(t[(lat <= half_w) & (t > 0) & (t < L)])
    return float(np.max(np.diff(np.concatenate([[0.0], ts, [L]]))))


def manage_info(positions, goals, swarm_ids, cooldowns, R_sense, R, ctx,
                cd_join=SMB.CD_JOIN, cd_leave=SMB.CD_LEAVE, cd_arrive=SMB.CD_ARRIVE,
                arrive_radius=SMB.ARRIVE_RADIUS):
    """swarm_membership.manage_swarms (heuristic branch) with decision hooks."""
    n = len(positions)
    final_goals = goals
    cooldowns = list(cooldowns)
    sig, gap = ctx["sig"], ctx["gap"]
    sid = [SMB._solo_label(i) if swarm_ids[i] is None else int(swarm_ids[i]) for i in range(n)]
    g = {}
    for i in range(n):
        g.setdefault(sid[i], []).append(i)
    mg = {s: np.mean([goals[m] for m in mem], axis=0) for s, mem in g.items()}

    def need(i):
        if R["s_need"] is None and R["G_need"] is None:
            return True
        return ((R["s_need"] is not None and sig[i] >= R["s_need"]) or
                (R["G_need"] is not None and gap[i] >= R["G_need"]))

    def detach(i):
        old = sid[i]
        g[old] = [m for m in g[old] if m != i]
        if g[old]:
            mg[old] = np.mean([goals[m] for m in g[old]], axis=0)
        lab = SMB._solo_label(i); sid[i] = lab; g[lab] = [i]; mg[lab] = goals[i].copy()

    for i in range(n):
        if cooldowns[i] > 0:
            cooldowns[i] -= 1
            continue
        members = g.get(sid[i], [i])
        in_swarm = len(members) > 1
        if in_swarm and float(np.linalg.norm(final_goals[i] - positions[i])) < arrive_radius:
            detach(i); cooldowns[i] = cd_arrive
            continue
        g_hat = _unit(goals[i] - positions[i])
        if in_swarm:
            if not any(float(np.linalg.norm(positions[i] - positions[m])) <= R_sense
                       for m in members if m != i):
                detach(i); cooldowns[i] = cd_leave
                continue
            leave = float(g_hat @ _unit(mg[sid[i]] - positions[i])) < R["gs"]
            if not leave and R["leave_noneed"] and not need(i):
                leave = True
            if leave:
                detach(i); cooldowns[i] = cd_leave
            continue
        # --- solo: consider joining ---
        if not need(i):
            continue
        cands = []
        for s, mem in g.items():
            if s == sid[i] or not mem:
                continue
            if not any(float(np.linalg.norm(positions[i] - positions[m])) <= R_sense for m in mem):
                continue
            align = float(g_hat @ _unit(mg[s] - positions[i]))
            if align <= R["gj"]:
                continue
            gsig = min(sig[m] for m in mem)
            if R["rho"] is not None and gsig > R["rho"] * sig[i]:
                continue
            if R["Lmin"] is not None:
                cen = np.mean([positions[m] for m in mem], axis=0)
                ride = min(float(np.linalg.norm(goals[i] - positions[i])),
                           float(np.linalg.norm(mg[s] - cen)))
                if ride < R["Lmin"]:
                    continue
            cands.append((align, gsig, s))
        if cands:
            if R["pick"] == "sigma":
                best = min(cands, key=lambda c: (c[1], -c[0]))[2]
            else:
                best = max(cands, key=lambda c: c[0])[2]
            g[sid[i]] = [m for m in g.get(sid[i], []) if m != i]
            sid[i] = best; g[best].append(i)
            mg[best] = np.mean([goals[m] for m in g[best]], axis=0)
            cooldowns[i] = cd_join
    while SMB._merge_once(g, mg, sid, positions, goals, cooldowns, R_sense,
                          R["gj"], None, cd_join):
        pass
    g = {}
    for i in range(n):
        g.setdefault(sid[i], []).append(i)
    new_ids = [None if len(g[sid[i]]) < 2 else int(sid[i]) for i in range(n)]
    return new_ids, cooldowns


def install(sim, R):
    lms = np.array(sim.landmarks, dtype=float).reshape(-1, 2)
    half_w = float(sim.landmark_sense)

    def _mm(self, force_solo=None):
        positions = [p.copy() for p in self.get_pos(true=False)]
        goals = [self.final_goals[i].copy() for i in range(self.N)]
        sig = np.array([np.sqrt(max(np.trace(self.get_cov(i)), 0.0)) for i in range(self.N)])
        gap = np.zeros(self.N)
        if R["G_need"] is not None:
            for i in range(self.N):
                gap[i] = path_gap(positions[i], goals[i], lms, half_w)
        new_ids, self.pg_cooldown = manage_info(
            positions, goals, self.swarm_ids, self.pg_cooldown,
            self.sense_radius, R, dict(sig=sig, gap=gap))
        for i in range(self.N):
            if self.goal_reached[i]:
                new_ids[i] = None
        self._sync_swarms_to_labels(new_ids)
    sim._manage_membership = types.MethodType(_mm, sim)


# --------------------------------------------------------------------------
# Episodes (metrics identical to scale_eval.episode)
# --------------------------------------------------------------------------
def make_kw(cfg, actor_vec="full"):
    layout, n, S, sp, H = cfg
    kw, _ = SE.kw_for(layout, n, S, sp, actor_vec)
    kw["max_steps"] = H
    return kw, H


def episode(cfg, ms, ns, R=None, actor=None, plain_heuristic=False):
    kw, H = make_kw(cfg, "v3" if actor is not None else "full")
    gj = R["gj"] if R else 0.95; gs = R["gs"] if R else 0.70
    ipg.configure(**{**T.INTERACTIVE_PG_GAINS, "gamma_join": gj, "gamma_stay": gs})
    t0 = time.time()
    if actor is None:
        env = SwarmParallelEnv(seed=ms, **kw); env.reset(seed=ms); sk = dict(env._sim_kwargs); env.close()
        np.random.seed(ns); sim = DynamicSwarmRL(seed=ms, **sk); env = None
        if not plain_heuristic:
            install(sim, R)
    else:
        np.random.seed(ns); env = SwarmParallelEnv(seed=ms, **kw); obs, _ = env.reset(seed=ms); sim = env.sim
    N = sim.N
    tr_sum = np.zeros(N); e2_sum = np.zeros(N); cnt = np.zeros(N); insw = np.zeros(N)
    arr = np.full(N, float(H))
    for t in range(H):
        was = np.array(sim.goal_reached, bool)
        if env is None:
            sim.step()
        else:
            if not env.agents: break
            ags = list(env.agents)
            v = np.stack([obs[a] for a in ags]).astype(np.float32)
            with torch.no_grad():
                am = actor(torch.as_tensor(v)).probs.argmax(-1).numpy()
            obs, *_ = env.step({a: int(x) for a, x in zip(ags, am)}); sim = env.sim
        now = np.array(sim.goal_reached, bool)
        tr = np.array([np.trace(sim.get_cov(i)) for i in range(N)])
        e2 = np.sum((sim.get_pos(true=False) - sim.x_true) ** 2, axis=1)
        sw = np.array([s is not None for s in sim.swarm_ids], bool)
        live = ~was
        tr_sum[live] += tr[live]; e2_sum[live] += e2[live]; cnt[live] += 1; insw[live] += sw[live]
        arr[now & ~was] = t + 1
        if now.all(): break
    if env is not None: env.close()
    m = cnt > 0
    return dict(arrival=float(np.mean(arr)), goals_frac=float(np.mean(arr < H)),
                rms_err=float(np.mean(np.sqrt(e2_sum[m] / cnt[m]))),
                sigma=float(np.mean(np.sqrt(tr_sum[m] / cnt[m]))),
                phys_1x=float(-np.mean(0.4 * arr + tr_sum / 2520.0)),
                phys_4x=float(-np.mean(0.4 * arr + tr_sum / 630.0)),
                in_swarm=float(np.mean(insw[m] / cnt[m])), joins=int(sim.join_events),
                wall_s=round(time.time() - t0, 1))


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------
def stage_rules(stage, res):
    def best(prefix_rules):
        names = [rule_name(r) for r in prefix_rules]
        sc = {nm: np.mean([res[f"{ms}|{ns}|{nm}"]["phys_4x"] for ms, ns in TUNE_MAPS])
              for nm in names if all(f"{ms}|{ns}|{nm}" in res for ms, ns in TUNE_MAPS)}
        nm = max(sc, key=sc.get)
        return prefix_rules[names.index(nm)], sc[nm]
    A = [rule(gj, gs) for gj in (0.95, 0.85, 0.70, 0.50, 0.30)
         for gs in (0.70, 0.50, 0.30) if gs <= max(gj, 0.30) + 1e-9]
    if stage == "A":
        return A
    b0, _ = best(A)
    base = {k: b0[k] for k in ("gj", "gs")}
    B = [rule(**base, s_need=s, leave_noneed=lv) for s in (8, 12, 16, 22) for lv in (False, True)]
    B += [rule(**base, G_need=G, leave_noneed=lv) for G in (250, 400, 600) for lv in (False, True)]
    B += [rule(**base, rho=r) for r in (1.0, 0.8, 0.6)]
    B += [rule(**base, Lmin=L) for L in (150, 300, 600)]
    B += [rule(**base, pick="sigma")]
    if stage == "B":
        return B
    # C: per family keep the best B setting, combine them, and let the
    # alignment gate open up (extra filters may make looser gates safe).
    fam = {"need_sig": [r for r in B if r["s_need"] is not None],
           "need_gap": [r for r in B if r["G_need"] is not None],
           "rho": [r for r in B if r["rho"] is not None],
           "ride": [r for r in B if r["Lmin"] is not None]}
    _, sA = best(A)
    good = {}
    for f, rs in fam.items():
        r, s = best(rs)
        if s > sA: good[f] = r
    combo = dict(base)
    for f, r in good.items():
        for k in ("s_need", "G_need", "leave_noneed", "rho", "Lmin"):
            if r[k] not in (None, False): combo[k] = r[k]
    C = []
    for gj, gs in ((base["gj"], base["gs"]), (0.50, 0.50), (0.30, 0.30), (0.0, 0.0), (-1.0, 0.0)):
        for pick in ("align", "sigma"):
            C.append(rule(**{**combo, "gj": gj, "gs": gs, "pick": pick}))
    return C


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config"); p.add_argument("--stage", required=True)
    p.add_argument("--out", required=True); p.add_argument("--selftest", action="store_true")
    p.add_argument("--only", choices=["RL", "rules"], default=None)
    p.add_argument("--shard-out", default=None)
    p.add_argument("--maps", type=int, nargs="+", default=None, help="restrict to these map seeds")
    a = p.parse_args()
    cfg = CONFIGS[a.config]
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    if a.selftest:
        for gj, gs in ((0.85, 0.70), (0.50, 0.50)):
            r1 = episode(cfg, 800, 800, rule(gj, gs), plain_heuristic=True)
            r2 = episode(cfg, 800, 800, rule(gj, gs))
            print("selftest", gj, gs, {k: (r1[k], r2[k]) for k in ("arrival", "rms_err", "phys_4x", "joins")})
        return
    if a.stage == "select":
        allr = {}
        for st in "ABC":
            for R in stage_rules(st, res):
                allr[rule_name(R)] = (st, R)
        sc = {nm: np.mean([res[f"{ms}|{ns}|{nm}"]["phys_4x"] for ms, ns in TUNE_MAPS])
              for nm in allr if all(f"{ms}|{ns}|{nm}" in res for ms, ns in TUNE_MAPS)}
        gates = {nm: v for nm, v in sc.items() if allr[nm][0] == "A"}
        info = {nm: v for nm, v in sc.items() if allr[nm][0] != "A"}
        bg = max(gates, key=gates.get); bi = max(info, key=info.get)
        sel = {"tuned " + rule_name(rule(0.85, 0.70)): rule(0.85, 0.70),
               "solo (never join)": rule(2.0, 2.0),
               "best gate: " + bg: allr[bg][1], "best info: " + bi: allr[bi][1]}
        json.dump(sel, open(a.out.replace(".json", "_selected.json"), "w"), indent=1)
        for nm, v in sorted(sc.items(), key=lambda x: -x[1]):
            print(f"  {allr[nm][0]}  {v:8.1f}  {nm}")
        print("selected:", list(sel))
        return
    if a.stage == "heldout":
        sel = json.load(open(a.out.replace(".json", "_selected.json")))
        jobs = [(nm, R) for nm, R in sel.items()]
        maps = HELD_MAPS
    else:
        jobs = [(rule_name(R), R) for R in stage_rules(a.stage, res)]
        maps = TUNE_MAPS
    actor = None
    if a.stage == "heldout":
        oc = json.load(open(os.path.join(SE.ACTOR_DIR, "obs_config.json")))
        actor = T.MLPActor(vec_dim=oc["vec_actor_dim"])
        actor.load_state_dict(torch.load(os.path.join(SE.ACTOR_DIR, "best_actor.pt"), weights_only=True)); actor.eval()
        jobs.append(("RL", None))
        if a.only == "RL": jobs = [j for j in jobs if j[0] == "RL"]
        if a.only == "rules": jobs = [j for j in jobs if j[0] != "RL"]
    if a.maps:
        maps = [mn for mn in maps if mn[0] in a.maps]
    out_path = a.shard_out or a.out
    if a.shard_out and os.path.exists(a.shard_out):
        res.update(json.load(open(a.shard_out)))
    for ms, ns in maps:
        for nm, R in jobs:
            key = f"{ms}|{ns}|{nm}"
            if key in res: continue
            r = episode(cfg, ms, ns, actor=actor) if nm == "RL" else episode(cfg, ms, ns, R)
            r["stage"] = a.stage; res[key] = r
            json.dump(res, open(out_path, "w"))
            print(f"[{a.config} {a.stage}] map {ms}/{ns} {nm:55s} arr {r['arrival']:6.1f} rms {r['rms_err']:5.1f} "
                  f"phys4x {r['phys_4x']:7.1f} phys1x {r['phys_1x']:7.1f} inSw {r['in_swarm']:.2f} ({r['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
