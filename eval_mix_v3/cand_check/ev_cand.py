"""Evaluation for the per-candidate action (--actor-vec v3c). Environment and seeding as ev_common of the earlier
studies (training's env kwargs, np.random.seed(map) before the env, env.reset(seed=map), most likely actions).
Policies:  two:NAME        the two-action policy NAME in the old environment (reference)
           copy:NAME       v3c environment, every slot gets NAME's cooperate/solo answer (must equal two:NAME when
                           nothing is capped and unseen groups are accepted)
           gate:NAME:DEG   as copy, but an outside group is rejected when the turn it asks for is above DEG degrees
           cand:DIR[:WHICH] a trained per-candidate actor (models folder DIR, best or final)
           warm:NAME       per-candidate actor made from NAME by the trainer's warm start (zero weights on new inputs)"""
import os, sys, json, time, numpy as np
os.environ.setdefault("PGRL_SRC", "/root/work/pgrl_cand")
sys.path.insert(0, "/root/impl/lv5")
import ev_common as E
torch, SPE, SMB, T = E.torch, E.SPE, E.SMB, E.T
OUT = "/root/impl/cand"
H = E.H


def set_gate(k=8, unseen="block"):
    SPE.CAND_K = int(k); SPE.CAND_K1 = int(k) + 1
    SPE.CAND_DIM = SPE.V3_DIM + SPE.CAND_K1 * SPE.CAND_F + SPE.CAND_K1
    SMB.GATE_UNSEEN = unseen


def split(v):
    bd, k1, f = SPE.V3_DIM, SPE.CAND_K1, SPE.CAND_F
    return v[:, :bd], v[:, bd:bd + k1 * f].reshape(-1, k1, f), v[:, bd + k1 * f:]


def make_policy(spec, models=E.MODELS):
    kind, *rest = spec.split(":")
    if kind == "two":
        a = E.load_actor(rest[0])
        return "v3", lambda v: (a(v).probs[:, 0] < 0.5).long().numpy()
    if kind in ("copy", "gate"):
        a = E.load_actor(rest[0]); cth = np.cos(np.radians(float(rest[1]))) if kind == "gate" else -2.0

        def pol(v):
            base, feats, mask = split(v)
            solo = (a(base).probs[:, 0] < 0.5)
            rej = solo[:, None] | ((feats[:, :, 2] > 0.5) & (feats[:, :, 0] < cth))
            w = (2 ** torch.arange(SPE.CAND_K1)).long()
            return [int(x) for x in (rej.long() * (mask > 0.5).long() * w).sum(-1)]
        return "v3c", pol
    if kind in ("cand", "warm"):
        act = T.CandActor(base_dim=SPE.V3_DIM, k1=SPE.CAND_K1, f=SPE.CAND_F)
        if kind == "warm":
            d, fn = E.POLICIES[rest[0]]
            sd = torch.load(f"{models}/{d}/{fn}", map_location="cpu", weights_only=True)
            w = sd["net.0.weight"]; sd["net.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], SPE.CAND_F)], dim=1)
        else:
            sd = torch.load(f"{models}/{rest[0]}/{rest[1] if len(rest) > 1 else 'best'}_actor.pt", map_location="cpu", weights_only=True)
        act.load_state_dict(sd); act.eval()
        return "v3c", lambda v: [int(x) for x in act(v).mode_action()]
    raise ValueError(spec)


def run(ms, spec, pol=None):
    """One episode on v3 map `ms`. Returns the same metrics as the earlier evaluations, plus how often an outside
    group was rejected by a robot that stayed cooperative (rej_out) and how many outside answers were given."""
    t0 = time.time()
    av, fn = pol if pol is not None else make_policy(spec)
    E.ipg.configure(**dict(T.INTERACTIVE_PG_GAINS))
    kw = dict(E.KW); kw["actor_vec"] = av
    np.random.seed(int(ms)); env = E.SwarmParallelEnv(seed=ms, **kw); obs, _ = env.reset(seed=ms); sim = env.sim
    n = sim.N
    tr_sum = np.zeros(n); e2_sum = np.zeros(n); cnt = np.zeros(n); insw = np.zeros(n); arr = np.full(n, float(H))
    stints = 0; short = 0; cur = np.zeros(n, int); n_out = 0; n_rej = 0; maxsw = 0
    for t in range(H):
        was = np.array(sim.goal_reached, bool)
        if not env.agents:
            break
        ags = list(env.agents)
        v = torch.as_tensor(np.stack([obs[a] for a in ags]).astype(np.float32))
        with torch.no_grad():
            acts = fn(v)
        if av == "v3c":
            _, _, mask = split(v)
            for k, a in enumerate(acts):
                m = mask[k, 1:].numpy() > 0.5
                bits = np.array([(int(a) >> (j + 1)) & 1 for j in range(SPE.CAND_K)], bool)
                n_out += int(m.sum()); n_rej += int((bits & m).sum())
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
        maxsw = max(maxsw, max([len(s["members"]) for s in sim.swarms.values()] or [0]))
        if now.all():
            break
    stints += int((cur > 0).sum())
    env.close()
    m = cnt > 0
    return dict(ms=int(ms), rule=spec, arrival=round(float(arr.mean()), 2), goals_frac=round(float(np.mean(arr < H)), 3),
                rms_err=round(float(np.mean(np.sqrt(e2_sum[m] / cnt[m]))), 3),
                cost_tr=round(float(np.mean(0.4 * arr + tr_sum / 630.0)), 2), cost_true=round(float(np.mean(0.4 * arr + e2_sum / 630.0)), 2),
                in_swarm=round(float(np.mean(insw[m] / cnt[m])), 3), joins=int(sim.join_events), leaves=int(sim.leave_events),
                stints=round(stints / n, 2), short_frac=round(short / max(stints, 1), 3), max_swarm=int(maxsw),
                out_answers=int(n_out), out_rejected=int(n_rej), wall_s=round(time.time() - t0, 1))


if __name__ == "__main__":
    # python ev_cand.py SHARD NSHARD TAG "spec,spec" "map,map|held"  [K] [unseen]
    shard, nshard, tag, specs, maps = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4].split(","), sys.argv[5]
    set_gate(int(sys.argv[6]) if len(sys.argv) > 6 else 8, sys.argv[7] if len(sys.argv) > 7 else "block")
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
        r = run(ms, s, pols[s]); c = kind.get(ms, "?")
        if c.startswith("hubs"):
            c = "hubs_alone" if hub[str(ms)]["n_shared"] == 0 else "hubs_shared"
        r["cat"] = c
        open(f, "a").write(json.dumps(r) + "\n")
        print(f"{ms} {c:11s} {s:16s} cost {r['cost_tr']:7.2f} arr {r['arrival']:6.1f} insw {r['in_swarm']:.2f} max {r['max_swarm']:2d} "
              f"rej {r['out_rejected']}/{r['out_answers']} {r['wall_s']}s", flush=True)
