"""Actor-input study for the mix-v3 policies (no hold, corrected filter): map set, recording runner,
input masking. Same method as the earlier studies (claude/actor_input_importance_nohold.md), on the
map types of the training mix. Environment and seeding come from ev_common (validated against the
training logs)."""
import sys, json, time, numpy as np
sys.path.insert(0, "/root/impl/v3eval")
import ev_common as E
torch, SPE = E.torch, E.SPE
OUT = "/root/impl/ablation_v3"
H = E.H
NAMES = tuple(SPE.V3_NAMES)
assert NAMES == ("log_unc", "goal_dist_km", "goal_align", "nbr_align", "goal_vs_nbr", "in_swarm",
                 "swarm_mean_align", "frames_norm", "n_nbrs", "progress", "arrived", "swarm_size",
                 "swarm_head_vs_goal", "route_first_lm", "route_max_gap", "route_n_lm"), NAMES
IDX = {n: i for i, n in enumerate(NAMES)}
NCOL0 = 8                 # leading columns of a recorded row: t, robot, swarm before, swarm after, P(coop), goal reached, live, relevant
GROUPS = {"swarm_alignment": ["swarm_mean_align", "swarm_head_vs_goal"],
          "neighbour": ["nbr_align", "goal_vs_nbr", "n_nbrs"],
          "route_landmarks": ["route_first_lm", "route_max_gap", "route_n_lm"],
          "goal_progress": ["goal_dist_km", "goal_align", "progress", "arrived"],
          "swarm_time_size": ["frames_norm", "swarm_size"],
          "in_swarm_flag": ["in_swarm"],
          "own_uncertainty": ["log_unc"]}
DROPSETS = {"drop6": ["frames_norm", "arrived", "goal_dist_km", "goal_align", "swarm_size", "log_unc"],
            "drop7": ["frames_norm", "arrived", "goal_dist_km", "goal_align", "swarm_size", "log_unc", "route_n_lm"]}
TAGS = {"A": "mixA", "B": "mixB"}
MAPGROUP = {"hubs_alone": "alone", "any": "alone", "hubs_shared": "lanes", "ew": "lanes",
            "conic": "convoy", "fork": "convoy", "merge": "convoy", "cross": "convoy", "shallow": "convoy"}
GROUP_W = {"alone": 0.40, "lanes": 0.35, "convoy": 0.25}       # shares of the training mix
# Hiding the swarm-alignment group makes robots stay in swarms to the end of the horizon (slow, and the
# effect is very large), so it runs on this subset: 6 maps alone, 4 pairs and lanes, 4 convoys.
SUBSET = (2010, 2011, 2012, 2013, 2015, 2017, 2005, 2004, 2009, 2020, 2000, 2002, 2003, 2001)


def study_maps():
    """36 held-out maps, 12 per situation, in the proportions of the training mix inside each situation."""
    held = json.load(open("/root/impl/v3eval/catalog.json"))["heldout"]
    hub = json.load(open("/root/impl/v3eval/hubinfo.json"))
    hubs = sorted(c["ms"] for k in ("hubs_single", "hubs_pair") for c in held[k])
    alone = [m for m in hubs if hub[str(m)]["n_shared"] == 0]
    four = [m for m in hubs if hub[str(m)]["n_shared"] > 0 and hub[str(m)]["per"] == 1]
    pairs = [m for m in hubs if hub[str(m)]["per"] == 2]
    pick = lambda k, n: [c["ms"] for c in held[k]][:n]
    sel = [("hubs_alone", alone[:6]), ("any", pick("any", 6)), ("hubs_shared", four[:4] + pairs[:3]), ("ew", pick("ew", 5)),
           ("conic", pick("conic", 5)), ("fork", pick("fork", 2)), ("merge", pick("merge", 2)), ("cross", pick("cross", 2)),
           ("shallow", pick("shallow", 1))]
    return [(int(ms), cat, MAPGROUP[cat]) for cat, L in sel for ms in L]


class Masked:
    """The policy, but some inputs are replaced by constants (their averages): the robot no longer
    sees that information."""
    def __init__(self, actor, idx, vals):
        self.actor, self.idx = actor, list(idx)
        self.vals = torch.as_tensor(np.asarray(vals, dtype=np.float32))

    def __call__(self, v):
        v = v.clone()
        v[:, self.idx] = self.vals
        return self.actor(v)


def run_policy(ms, policy, record=False, noise=0):
    """One episode on v3 map `ms` with `policy` (callable on an [n,16] tensor; argmax actions).
    Returns (metrics, rows or None). Row: t, robot, swarm before, swarm after, P(cooperate),
    goal reached after the step, live decision, action relevant, then the 16 inputs."""
    t0 = time.time()
    E.ipg.configure(**dict(E.T.INTERACTIVE_PG_GAINS))
    # the simulator's step noise comes from the global numpy generator; the trainer's k-th noise seed on a
    # map is map seed + 101 k (k = 0 is the standard run), the map itself depends only on the map seed
    np.random.seed(int(ms) + 101 * int(noise)); env = E.SwarmParallelEnv(seed=ms, **E.KW); obs, _ = env.reset(seed=ms); sim = env.sim
    n = sim.N
    tr_sum = np.zeros(n); e2_sum = np.zeros(n); cnt = np.zeros(n); insw = np.zeros(n); arr = np.full(n, float(H))
    stints = 0; short = 0; cur = np.zeros(n, int)
    rows = [] if record else None
    for t in range(H):
        was = np.array(sim.goal_reached, bool)
        if not env.agents:
            break
        ags = list(env.agents)
        ids = [int(a.split("_")[1]) for a in ags]
        v = np.stack([obs[a] for a in ags]).astype(np.float32)
        with torch.no_grad():
            p = policy(torch.as_tensor(v)).probs[:, 0].numpy()
        acts = {a: int(x) for a, x in zip(ags, (p < 0.5).astype(int))}          # 0 = cooperate, 1 = solo
        if record:
            live = env.decision_mask(); rel = env.action_relevance()
            sid0 = [sim.swarm_ids[i] for i in ids]
        obs, *_ = env.step(acts); sim = env.sim
        if record:
            for j, i in enumerate(ids):
                s1 = sim.swarm_ids[i]
                rows.append([t, i, -1 if sid0[j] is None else sid0[j], -1 if s1 is None else s1, float(p[j]),
                             int(sim.goal_reached[i]), int(live[i]), int(rel[i])] + v[j].tolist())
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
        if now.all():
            break
    stints += int((cur > 0).sum())
    env.close()
    m = cnt > 0
    out = dict(ms=int(ms), arrival=round(float(arr.mean()), 2), goals_frac=round(float(np.mean(arr < H)), 3),
               rms_err=round(float(np.mean(np.sqrt(e2_sum[m] / cnt[m]))), 3),
               cost_tr=round(float(np.mean(0.4 * arr + tr_sum / 630.0)), 2),
               cost_true=round(float(np.mean(0.4 * arr + e2_sum / 630.0)), 2),
               in_swarm=round(float(np.mean(insw[m] / cnt[m])), 3), joins=int(sim.join_events), leaves=int(sim.leave_events),
               stints=round(stints / n, 2), short_frac=round(short / max(stints, 1), 3), wall_s=round(time.time() - t0, 1))
    return out, (np.array(rows, dtype=np.float64) if record else None)
