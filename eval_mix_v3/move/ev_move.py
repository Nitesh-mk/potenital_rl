"""Individual-move rule (swarm_membership.MOVE_MODE = 'individual'): tests without training.

Policies
  mv:NAME:RANK[:HOST]   new rule. The two-action policy NAME decides alone or cooperate. A solo robot that
                        cooperates accepts every group in range (the rule then takes the best-aligned one, as
                        before). A robot in a swarm that cooperates accepts the outside groups RANK allows:
        none      nothing (it never moves)
        align     a group that is better aligned by more than 0.05, or as well aligned (within 0.05) and bigger
        mixDD     a better aligned group (by more than 0.05), or a bigger one that is not worse aligned by
                  more than 0.DD
        bigger    any bigger group
        keepK_DD  any bigger group, except that a robot whose group has K or more robots refuses groups that
                  are worse aligned than its own by more than 0.DD; always a better aligned group
                        'bigger' compares start-of-step sizes, ties go to the lower label. Alignment = cosine
                        between the robot's goal direction and the mean goal direction of the group's (other)
                        members. HOST = none | single | local (swarm_membership.MOVE_HOST).
  mvm:NAME:RANK[:HOST]  as mv, but through the --actor-vec v3m environment (must give the same episodes as mv)
  mvs:NAME:EPS          the start-policy target (ranking keep3_30, refused groups accepted EPS * p), sampled
  mvnet:DIR[:WHICH]     a v3m actor (trained, or the fitted start), most likely answers; mvnets: sampled answers
  copy:NAME, gate:NAME:DEG, cand:DIR[:WHICH], two:NAME    the old rule, as in ev_cand.py (reference)

Deviations of one robot (test 2), appended to a policy with '+':
  +nogate:R:NAME    robot R answers as the plain two-action policy NAME (on top of gate:NAME:DEG: everybody
                    holds the gate except robot R, which says yes to everything it would cooperate with)
  +gate:R:DEG       robot R alone rejects every outside group that is more than DEG degrees off its own goal
                    direction (alignment with the members of that group)
  +rank:R:RANK      new rule: robot R alone follows the ranking RANK
  +hop:R:HOLD       new rule: at the first second (from 2 s) robot R is in a swarm of three or more and a swarm
                    heading elsewhere (alignment below its own by more than 0.2, two or more robots) is among its
                    candidates, it moves there, accepts nothing for HOLD seconds, then follows the policy again
"""
import os, sys, json, time, numpy as np
os.environ.setdefault("PGRL_SRC", "/root/work/pgrl_mv")
sys.path.insert(0, "/root/impl/cand"); sys.path.insert(0, "/root/impl/lv5")
import ev_cand as EC
E = EC.E
torch, SPE, SMB, T = E.torch, E.SPE, E.SMB, E.T
OUT = "/root/impl/move"
H = E.H
MARGIN = 0.05
CUR = {"ms": 0}        # map of the episode being run (seeds the sampled policies)


def _al(dirs, i, mem):
    if not mem:
        return 1.0
    md = np.mean([dirs[m] for m in mem], axis=0); n = float(np.linalg.norm(md))
    return float(np.dot(dirs[i], md / n)) if n > 1e-9 else 0.0


def make_policy(spec):
    """Returns (actor_vec, move_mode, host, fn) with fn(env, ags, v, t) -> list of actions."""
    base_spec, *devs = spec.split("+")
    kind, *rest = base_spec.split(":")
    if kind in ("mvnet", "mvnets"):
        # a per-candidate actor for individual moves (--actor-vec v3m, five numbers per slot), most likely answers
        # (mvnet) or sampled answers with a generator seeded per map (mvnets)
        act = T.CandActor(base_dim=SPE.V3_DIM, k1=SPE.CAND_K1, f=SPE.CANDM_F)
        act.load_state_dict(torch.load(f"{E.MODELS}/{rest[0]}/{rest[1] if len(rest) > 1 else 'best'}_actor.pt",
                                       map_location="cpu", weights_only=True))
        act.eval()
        gen = torch.Generator()

        def base(env, ags, v, t):
            if kind == "mvnets":
                if t == 0:
                    gen.manual_seed(int(CUR["ms"]))
                d = act(v)
                b = torch.multinomial(d.logits.softmax(-1).reshape(-1, 2), 1, generator=gen).reshape(d.mask.shape)
                return [int(x) for x in d._pack(b)]
            return [int(x) for x in act(v).mode_action()]
        av, mode, host = "v3m", "group", "none"           # the environment sets the move rule for v3m
    elif kind == "mvs":
        # mvs:NAME:EPS  the start-policy target of move_targets.py (ranking keep3_30, refused groups accepted with
        # probability EPS * p), sampled per slot with a generator seeded per map: what training would see from a
        # perfectly fitted start
        import move_targets as MT
        a = E.load_actor(rest[0]); eps = float(rest[1]); R = {}

        def base(env, ags, v, t):
            if t == 0:
                R["g"] = torch.Generator().manual_seed(int(CUR["ms"]))
            b, _, _ = MT.split_m(v, SPE)
            tg, _, mask = MT.targets(v, a(b).probs[:, 0], SPE, eps)
            rej = (torch.rand(tg.shape, generator=R["g"]) >= tg).long()
            w = (2 ** torch.arange(SPE.CAND_K1)).long()
            return [int(x) for x in (rej * (mask > 0.5).long() * w).sum(-1)]
        av, mode, host = "v3m", "group", "none"
    elif kind == "mv" or kind == "mvm":
        # mvm: the same scripted ranking, run through the v3m environment (the environment sets the move rule)
        name, rank = rest[0], rest[1]; host = rest[2] if len(rest) > 2 else "none"
        a = E.load_actor(name)
        # one robot may follow another ranking: deviation 'rank:R:RANK'
        other = {int(d.split(":")[1]): d.split(":")[2] for d in devs if d.startswith("rank:")}
        devs = [d for d in devs if not d.startswith("rank:")]

        def allowed(rk, ac, a0, bigger, n0):
            if rk == "none":
                return False
            if rk == "align":
                return ac > a0 + MARGIN or (ac >= a0 - MARGIN and bigger)
            if rk.startswith("mix"):
                return ac > a0 + MARGIN or (bigger and ac >= a0 - float("0." + rk[3:]))
            if rk == "bigger":
                return bigger
            if rk.startswith("keep"):
                # keepK_DD: a robot whose group has K or more robots refuses groups that are worse aligned than
                # its own by more than 0.DD; otherwise any bigger group (and always a better aligned one)
                kk, dd = rk[4:].split("_")
                return ac > a0 + MARGIN or (bigger and (n0 < int(kk) or ac >= a0 - float("0." + dd)))
            raise ValueError(rk)

        def base(env, ags, v, t):
            sim = env.sim; dirs = env._cand_dirs
            b, _, _ = EC.split(v)
            solo = (a(b).probs[:, 0] < 0.5).numpy()
            acts = []
            for k, ag in enumerate(ags):
                i = int(ag.split("_")[1]); cands = env._cand_lists[i]; insw = env._cand_in_swarm[i]
                allrej = sum(1 << (j + 1) for j in range(len(cands)))
                if solo[k]:
                    acts.append((1 if insw else 0) | allrej); continue
                if not insw:
                    acts.append(0); continue
                sid = sim.swarm_ids[i]; mem = sim.swarms[sid]["members"]
                a0 = _al(dirs, i, [m for m in mem if m != i]); n0 = len(mem)
                bits = 0; rk = other.get(i, rank)
                for j, (lab, cmem, _) in enumerate(cands):
                    ac = _al(dirs, i, cmem); bigger = (len(cmem), -lab) > (n0, -sid)
                    if not allowed(rk, ac, a0, bigger, n0):
                        bits |= 1 << (j + 1)
                acts.append(bits)
            return acts
        av, mode = ("v3m", "group") if kind == "mvm" else ("v3c", "individual")
    else:
        av, f = EC.make_policy(base_spec); host = "none"; mode = "group"
        base = lambda env, ags, v, t: [int(x) for x in f(v)]
    if not devs:
        return av, mode, host, base
    assert av in ("v3c", "v3m"), "deviations need the per-candidate environment"
    state = {}; dev_actor = {}

    def fn(env, ags, v, t):
        acts = base(env, ags, v, t)
        sim = env.sim; dirs = env._cand_dirs
        for d in devs:
            dk, r, *arg = d.split(":"); r = int(r); ag = f"robot_{r}"
            if ag not in ags:
                continue
            k = ags.index(ag); cands = env._cand_lists[r]; insw = env._cand_in_swarm[r]
            allrej = sum(1 << (j + 1) for j in range(len(cands)))
            if dk == "nogate":
                # robot R answers as the plain two-action policy NAME: no gate of its own
                aa = dev_actor.setdefault(arg[0], E.load_actor(arg[0]))
                b, _, _ = EC.split(v[k:k + 1])
                acts[k] = ((1 if insw else 0) | allrej) if bool(aa(b).probs[0, 0] < 0.5) else 0
            elif dk == "gate":
                # robot R alone refuses every group that is more than DEG degrees off its own goal direction
                cth = float(np.cos(np.radians(float(arg[0]))))
                solo_now = bool(acts[k] & 1) if insw else (bool(cands) and (acts[k] >> 1) == (allrej >> 1))
                if not solo_now:
                    for j, (lab, cmem, _) in enumerate(cands):
                        if _al(dirs, r, cmem) < cth:
                            if not (acts[k] >> (j + 1)) & 1:
                                state["gate_no"] = state.get("gate_no", 0) + 1
                            acts[k] |= 1 << (j + 1)
            elif dk == "hop":
                hold = int(arg[0]); st = state.setdefault("hop", dict(t0=None, ok=False, tries=0))
                if st["t0"] is not None and not st["ok"]:             # did the move of the last second happen?
                    sid = sim.swarm_ids[r]
                    if sid is not None and set(sim.swarms[sid]["members"]) & set(st["tgt"]):
                        st["ok"] = True
                    else:
                        st["t0"] = None
                if st["t0"] is None:
                    if insw and t >= 2:
                        sid = sim.swarm_ids[r]; mem = sim.swarms[sid]["members"]
                        a0 = _al(dirs, r, [m for m in mem if m != r])
                        opts = [(_al(dirs, r, cmem), j) for j, (lab, cmem, _) in enumerate(cands) if len(cmem) >= 2]
                        opts = [o for o in opts if o[0] < a0 - 0.2]
                        if opts and len(mem) >= 3:
                            ac, j = min(opts)
                            acts[k] = allrej & ~(1 << (j + 1))          # accept only that group, do not leave
                            st.update(t0=t, a0=round(a0, 3), ac=round(ac, 3), n0=len(mem), nc=len(cands[j][1]),
                                      tgt=[int(m) for m in cands[j][1]], tries=st["tries"] + 1)
                elif st["ok"] and t <= st["t0"] + hold:
                    acts[k] = allrej                                     # stay where it is, accept nothing
        return acts
    fn.state = state
    return av, mode, host, fn


def clusters(goals, thr=200.0):
    """Destination groups: goals closer than thr are one destination (single linkage)."""
    n = len(goals); lab = list(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            if np.linalg.norm(np.asarray(goals[i]) - np.asarray(goals[j])) < thr:
                a, b = lab[i], lab[j]
                if a != b:
                    lab = [a if x == b else x for x in lab]
    return lab


def run(ms, spec, pol=None, per_robot=False):
    t0 = time.time()
    av, mode, host, fn = pol if pol is not None else make_policy(spec)
    if hasattr(fn, "state"):
        fn.state.clear()
    E.ipg.configure(**dict(T.INTERACTIVE_PG_GAINS))
    kw = dict(E.KW); kw["actor_vec"] = av
    SMB.MOVE_MODE = mode; SMB.MOVE_HOST = host; CUR["ms"] = int(ms)
    np.random.seed(int(ms)); env = E.SwarmParallelEnv(seed=ms, **kw); obs, _ = env.reset(seed=ms); sim = env.sim
    n = sim.N
    dest = clusters(sim.final_goals)
    tr_sum = np.zeros(n); e2_sum = np.zeros(n); cnt = np.zeros(n); insw = np.zeros(n); arr = np.full(n, float(H))
    stints = 0; short = 0; cur = np.zeros(n, int); maxsw = 0; moves = 0; mixed = 0.0; sw30 = None
    for t in range(H):
        was = np.array(sim.goal_reached, bool)
        if not env.agents:
            break
        ags = list(env.agents)
        v = torch.as_tensor(np.stack([obs[a] for a in ags]).astype(np.float32))
        prev = list(sim.swarm_ids)
        with torch.no_grad():
            acts = fn(env, ags, v, t)
        obs, *_ = env.step({a: int(x) for a, x in zip(ags, acts)}); sim = env.sim
        now = np.array(sim.goal_reached, bool)
        tr = np.array([np.trace(sim.get_cov(i)) for i in range(n)])
        e2 = np.sum((sim.get_pos(true=False) - sim.x_true) ** 2, axis=1)
        sw = np.array([s is not None for s in sim.swarm_ids], bool)
        lv = ~was
        tr_sum[lv] += tr[lv]; e2_sum[lv] += e2[lv]; cnt[lv] += 1; insw[lv] += sw[lv]
        arr[now & ~was] = t + 1
        ended = (cur > 0) & ~sw
        stints += int(ended.sum()); short += int((ended & (cur == 1)).sum())
        cur = np.where(sw, cur + 1, 0)
        sizes = [len(s["members"]) for s in sim.swarms.values()]
        maxsw = max(maxsw, max(sizes or [0]))
        # a robot that is in a swarm before and after the step, with different company and not the same core
        for i in range(n):
            a_, b_ = prev[i], sim.swarm_ids[i]
            if a_ is not None and b_ is not None and a_ != b_:
                moves += 1
        for s in sim.swarms.values():
            if len({dest[m] for m in s["members"]}) > 1:
                mixed += len(s["members"])
        if t == 29:
            sw30 = sorted(sizes, reverse=True)
        if now.all():
            break
    stints += int((cur > 0).sum())
    env.close()
    SMB.MOVE_MODE = "group"; SMB.MOVE_HOST = "none"
    m = cnt > 0
    own = 0.4 * arr + tr_sum / 630.0
    r = dict(ms=int(ms), rule=spec, arrival=round(float(arr.mean()), 2), goals_frac=round(float(np.mean(arr < H)), 3),
             rms_err=round(float(np.mean(np.sqrt(e2_sum[m] / cnt[m]))), 3),
             cost_tr=round(float(np.mean(own)), 2), cost_true=round(float(np.mean(0.4 * arr + e2_sum / 630.0)), 2),
             time_term=round(float(np.mean(0.4 * arr)), 2), unc_term=round(float(np.mean(tr_sum / 630.0)), 2),
             in_swarm=round(float(np.mean(insw[m] / cnt[m])), 3), joins=int(sim.join_events), leaves=int(sim.leave_events),
             stints=round(stints / n, 2), short_frac=round(short / max(stints, 1), 3), max_swarm=int(maxsw),
             moves=int(moves), mixed_frac=round(float(mixed / max(cnt.sum(), 1)), 3), sw30=sw30, n_dest=len(set(dest)),
             wall_s=round(time.time() - t0, 1))
    if per_robot:
        r["own"] = [round(float(x), 2) for x in own]; r["arr"] = [float(x) for x in arr]; r["dest"] = dest
        r["dev"] = {str(k): v for k, v in getattr(fn, "state", {}).items()}
    return r


if __name__ == "__main__":
    # python ev_move.py SHARD NSHARD TAG "spec,spec" "map,map|held" [per_robot]
    shard, nshard, tag, specs, maps = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4].split(","), sys.argv[5]
    per = len(sys.argv) > 6 and sys.argv[6] == "per_robot"
    EC.set_gate(8, "block")
    cat = json.load(open("/root/impl/v3eval/catalog.json"))
    kind = {c["ms"]: c["cat"] for c in cat["catalog"]}
    ms_list = [c["ms"] for v in cat["heldout"].values() for c in v] if maps == "held" else [int(x) for x in maps.split(",")]
    hub = json.load(open("/root/impl/v3eval/hubinfo.json"))
    done = set()
    f = f"{OUT}/{tag}_{shard}.jsonl"
    if os.path.exists(f):
        done = {(r["ms"], r["rule"]) for r in map(json.loads, open(f))}
    pols = {s: make_policy(s) for s in specs}
    jobs = [(ms, s) for ms in ms_list for s in specs]
    for k, (ms, s) in enumerate(jobs):
        if k % nshard != shard or (ms, s) in done:
            continue
        r = run(ms, s, pols[s], per_robot=per); c = kind.get(ms, "?")
        if c.startswith("hubs"):
            c = "hubs_alone" if hub[str(ms)]["n_shared"] == 0 else "hubs_shared"
        r["cat"] = c
        open(f, "a").write(json.dumps(r) + "\n")
        print(f"{ms} {c:11s} {s:22s} cost {r['cost_tr']:7.2f} arr {r['arrival']:6.1f} insw {r['in_swarm']:.2f} max {r['max_swarm']:2d} "
              f"mv {r['moves']:4d} mixed {r['mixed_frac']:.2f} sw30 {r['sw30']} {r['wall_s']}s", flush=True)
