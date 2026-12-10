"""Evaluation setup for the mixed-map (v3) no-hold policies. Rebuilt from the project note
claude/eval_scripts_nohold.md (nh_common.py + nh_scan.py + v3_eval_ref.py merged).

Environment as in training: patched repo, consistent EKF + cross-covariance tracking, no 30 s hold,
fixed swarm labels, the training's env kwargs, the training eval's seeding (np.random.seed(map)
before the env, env.reset(seed=map), argmax actions). Maps of the v3 mix are drawn by map seed
exactly as the trainer draws them (layout_mode "mixed", MIX_NAME "v3")."""
import os, sys, json, time, numpy as np
SRC = os.environ.get("PGRL_SRC", "/root/work/pgrl_lv5")
sys.path.insert(0, SRC)
os.chdir(SRC)
import torch
torch.set_num_threads(1)
import train_hybrid_v2 as T
import centralized_ekf_gpt as C
import swarm_membership as SMB
import interactive_pg_controller as ipg
import swarm_pettingzoo_env as SPE
import pose_ekf as PE
import designed_maps as DM
from swarm_pettingzoo_env import SwarmParallelEnv
from dynamic_swarm_rl import DynamicSwarmRL

C.CONSISTENT_EKF = True
C.XCOV_EKF = True
SMB.NO_HOLD = True
SMB.FIX_LABELS = True
SPE.MIX_NAME = os.environ.get("PGRL_MIX", "v3")
PE.POSE_EKF = False
ipg.configure(**dict(T.INTERACTIVE_PG_GAINS))

OUT = "/root/impl/lv5"
MODELS = "/root/work/models"
H = 700
EVAL_MAPS = (507, 512, 509, 501, 506, 508, 513, 510, 500, 519)      # the training's evaluation maps
POLICIES = {"mixA": ("models_mix_v3_A", "best_actor.pt"), "mixB": ("models_mix_v3_B", "best_actor.pt"),
            "mixAfinal": ("models_mix_v3_A", "final_actor.pt"), "mixBfinal": ("models_mix_v3_B", "final_actor.pt"),
            "conA": ("models_conic_nohold_A", "best_actor.pt"), "conB": ("models_conic_nohold_B", "best_actor.pt"),
            # 9-input actors (--actor-vec v3k9, 2026-11-18)
            "k9A": ("models_mix_v3_k9_A", "best_actor.pt"), "k9B": ("models_mix_v3_k9_B", "best_actor.pt"),
            # 5-valued action, quick check (2026-11-19)
            "lv5": ("models_lv5_check_A", "best_actor.pt"), "lv5final": ("models_lv5_check_A", "final_actor.pt"),
            # continued on the normal mix v3 (2026-11-19): A from the check run's latest checkpoint, B from its best
            "lv5mA": ("models_lv5_more_A", "best_actor.pt"), "lv5mB": ("models_lv5_more_B", "best_actor.pt")}
K9_NAMES = ("nbr_align", "goal_vs_nbr", "in_swarm", "swarm_mean_align", "n_nbrs", "progress",
            "swarm_head_vs_goal", "route_first_lm", "route_max_gap")


class Pick:
    """A policy trained on a subset of the 16 inputs, fed from the usual 16-input environment: the kept
    columns are picked before the network. Identical to running the environment with that subset
    (checked on a 9-input checkpoint against the trainer's own evaluation)."""
    def __init__(self, actor, idx):
        self.actor, self.idx = actor, list(idx)

    def __call__(self, v):
        return self.actor(v[:, self.idx])


def base_kw():
    """The kwargs validated against the trainer's own baselines on the v3 evaluation maps."""
    kw = T.depot1_kwargs(61, 1.0, 50.0, 64, 96, H, 800.0, 0.8,
                         layout_mode="conic", cluster_jitter=0.0, cov_cost_mode="log",
                         cov_team_frac=0.0, fixed_horizon=True, reward_mode="phys",
                         controller_mode="interactive_pg", action_hold="none",
                         landmark_spacing=320.0, progress_coef=0.0, switch_penalty=0.2,
                         cov_credit="own", switch_on_real_change=True, actor_vec="v3",
                         cov_reward_scale=2.0, goal_bonus=0.0, time_penalty=4.8,
                         stop_cov_at_arrival=True, critic_kind="set",
                         c_time=0.4, c_cov=0.0015873, c_switch=0.2)
    kw["obs_kind"] = "vector"
    kw["n_robots"] = 20
    kw["landmark_spacing_range"] = (320.0, 1000.0)
    kw = {**kw, "max_steps": H, **T._pinned_layout_kw(kw)}
    kw.pop("landmark_spacing_range", None)
    kw.update(layout_mode="mixed", n_robots=20)
    return kw


KW = base_kw()


def load_actor(name):
    d, f = POLICIES[name]
    cfg = json.load(open(f"{MODELS}/{d}/obs_config.json"))
    assert cfg["no_hold"] and cfg["fix_swarm_labels"] and cfg["xcov_ekf"], cfg
    a = T.MLPActor(vec_dim=cfg["vec_actor_dim"], act_dim=int(cfg.get("n_actions", 2)))
    a.load_state_dict(torch.load(f"{MODELS}/{d}/{f}", map_location="cpu", weights_only=True))
    a.eval()
    if cfg.get("actor_vec") == "v3k9":
        assert cfg["vec_actor_dim"] == len(K9_NAMES)
        return Pick(a, [list(SPE.V3_NAMES).index(n) for n in K9_NAMES])
    return a


def map_info(ms):
    """Type and sub-type of the v3 map with this seed (no simulation)."""
    info = {}
    orig = DM.build_layout

    def spy(rng, n, spec, landmarks="ends", rotate=True):
        st = np.array([d[0] for d in spec], float); tg = np.array([d[1] for d in spec], float)
        u = (tg - st) / np.linalg.norm(tg - st, axis=1, keepdims=True)
        info.update(n_spec=len(spec), starts=len({tuple(np.round(s, 1)) for s in st}),
                    targets=len({tuple(np.round(t, 1)) for t in tg}), per=int(max(d[2] for d in spec)),
                    lm=("ends" if landmarks == "ends" else "uniform"), dot=float(u[0] @ u[1]) if len(spec) > 1 else 1.0)
        return orig(rng, n, spec, landmarks=landmarks, rotate=rotate)

    DM.build_layout = spy
    try:
        mp = SPE.mixed_episode_params(ms)
        env = SwarmParallelEnv(seed=ms, **KW); env.reset(seed=ms); sim = env.sim
        n_lm = len(sim.landmarks)
        trip = float(np.mean([np.linalg.norm(np.asarray(g) - np.asarray(s)) for s, g in zip(sim.starts, sim.final_goals)]))
        env.close()
    finally:
        DM.build_layout = orig
    sub = mp["sub"]
    if sub == "hubs":
        cat = "hubs_single" if info["per"] == 1 else "hubs_pair"
        det = f"{info['starts']} hubs, lm {info['lm']}"
    elif sub == "depots":
        if info["starts"] == 1:
            cat = "fork"
        elif info["targets"] == 1:
            cat = "merge"
        elif info["n_spec"] == 2 and info["dot"] > 0:
            cat = "shallow"
        else:
            cat = "cross"
        det = f"{info['n_spec']} depots, lm {info['lm']}"
    else:
        cat = {"random_100": "any", "random_encounter": "ew", "conic": "conic"}[sub]
        det = ""
    return dict(ms=int(ms), sub=sub, cat=cat, det=det, spacing=round(float(mp["landmark_spacing"]), 1), n_lm=n_lm, trip_km=round(trip / 1000, 3))


def level_limits(sim, acts, spec):
    """Limits for the fixed test rules (no training). spec 'open': nobody has a limit (must equal the plain
    policy). spec 'wGGkK': a cooperating robot that is in a swarm of K or more robots accepts a course
    change down to cosine 0.GG; everybody else has no limit."""
    lim = [SMB.OPEN] * sim.N
    if spec == "open":
        return lim
    g = float("0." + spec[1:3]); k = int(spec[4:])
    if spec[0] == "o":                              # 'oGGrI': only robot I holds the limit 0.GG, everybody else is open
        if acts.get(f"robot_{k}", 1) == 0:
            lim[k] = g
        return lim
    for a, x in acts.items():
        i = int(a.split("_")[1])
        if x == 1:
            continue
        sid = sim.swarm_ids[i]
        if (len(sim.swarms[sid]["members"]) if sid is not None else 1) >= k:
            lim[i] = g
    return lim


LEVEL_COUNT = [0, 0, 0, 0, 0]     # how often each of the five choices was taken (5-valued policies)


def run(ms, rule, actors=None, kw=None):
    """One episode on v3 map `ms`. rule: 'solo', 'g:JOIN/STAY' (alignment thresholds; 0.95/0.70 is the
    heuristic), 'rl:NAME' (actors[NAME]), 'hs' (scripted: heuristic gates plus a one-second exchange
    with every robot not met before)."""
    kw = dict(KW if kw is None else kw)
    t0 = time.time()
    LEVEL_COUNT[:] = [0, 0, 0, 0, 0]
    sampled = rule.startswith("rls:")
    gen = torch.Generator().manual_seed(int(ms))
    gains = dict(T.INTERACTIVE_PG_GAINS)
    actor = None
    if rule.startswith("g:"):
        gj, gs = map(float, rule[2:].split("/"))
        ipg.configure(**{**gains, "gamma_join": gj, "gamma_stay": gs})
        env = SwarmParallelEnv(seed=ms, **kw); env.reset(seed=ms); sk = dict(env._sim_kwargs); env.close()
        np.random.seed(int(ms)); sim = DynamicSwarmRL(seed=ms, **sk); env = None
    else:
        ipg.configure(**gains)
        lvspec = None
        if rule.startswith("rl:") or sampled:
            actor = actors[rule.split(":")[1]]
        if rule.startswith("lv:"):                      # trained policy + fixed rule on the new limits
            actor = actors[rule.split(":")[1]]; lvspec = rule.split(":")[2]
        if actor is not None and getattr(getattr(actor, "pi", None), "out_features", 2) == 5:
            kw["actor_vec"] = "v3lv5"                  # 5-valued action: the environment turns 2..4 into limits
        np.random.seed(int(ms)); env = SwarmParallelEnv(seed=ms, **kw); obs, _ = env.reset(seed=ms); sim = env.sim
    n = sim.N
    tr_sum = np.zeros(n); e2_sum = np.zeros(n); cnt = np.zeros(n); insw = np.zeros(n); arr = np.full(n, float(H))
    met = [set() for _ in range(n)]
    unit = lambda v: v / max(float(np.linalg.norm(v)), 1e-9)
    stints = 0; short = 0; cur = np.zeros(n, int)       # swarm stints per robot and how many last one second
    for t in range(H):
        was = np.array(sim.goal_reached, bool)
        if env is None:
            sim.step()
        else:
            if not env.agents:
                break
            ags = list(env.agents)
            if rule.startswith("hs"):
                pos = sim.get_pos(true=False); goals = sim.final_goals
                acts = {}
                for a in ags:
                    i = int(a.split("_")[1]); sid_i = sim.swarm_ids[i]
                    gh = unit(goals[i] - pos[i])
                    if sid_i is None:
                        coop = False
                        for j in range(n):
                            if j == i or sim.goal_reached[j] or np.linalg.norm(pos[i] - pos[j]) > sim.sense_radius:
                                continue
                            sj = sim.swarm_ids[j]
                            grp = sim.swarms[sj]["members"] if sj is not None else [j]
                            mgj = np.mean([goals[m] for m in grp], axis=0)
                            if j not in met[i] or float(gh @ unit(mgj - pos[i])) > 0.95:
                                coop = True; break
                        acts[a] = 0 if coop else 1
                    else:
                        mem = sim.swarms[sid_i]["members"]
                        mg = np.mean([goals[m] for m in mem], axis=0)
                        acts[a] = 0 if float(gh @ unit(mg - pos[i])) >= 0.70 else 1
            elif actor is None:
                acts = {a: 1 for a in ags}
            else:
                v = np.stack([obs[a] for a in ags]).astype(np.float32)
                with torch.no_grad():
                    p = actor(torch.as_tensor(v)).probs[:, 0].numpy()
                acts = {a: int(x) for a, x in zip(ags, (p < 0.5).astype(int))}      # 0 = cooperate, 1 = solo
                if sampled and kw.get("actor_vec") != "v3lv5":          # two-action policy, sampled
                    with torch.no_grad():
                        sm = torch.multinomial(actor(torch.as_tensor(v)).probs, 1, generator=gen)[:, 0].numpy()
                    acts = {a: int(x) for a, x in zip(ags, sm)}
                if kw.get("actor_vec") == "v3lv5":
                    with torch.no_grad():
                        pr = actor(torch.as_tensor(v)).probs
                        am = (torch.multinomial(pr, 1, generator=gen)[:, 0] if sampled else pr.argmax(-1)).numpy()
                    acts = {a: int(x) for a, x in zip(ags, am)}
                    for x in am:
                        LEVEL_COUNT[int(x)] += 1
                if lvspec is not None:
                    sim.accept_limits = level_limits(sim, acts, lvspec)
            obs, *_ = env.step(acts); sim = env.sim
            if rule.startswith("hs"):
                for sw in sim.swarms.values():
                    for m in sw["members"]:
                        met[m].update(x for x in sw["members"] if x != m)
        now = np.array(sim.goal_reached, bool)
        tr = np.array([np.trace(sim.get_cov(i)) for i in range(n)])
        e2 = np.sum((sim.get_pos(true=False) - sim.x_true) ** 2, axis=1)
        sw = np.array([s is not None for s in sim.swarm_ids], bool)
        lv = ~was
        tr_sum[lv] += tr[lv]; e2_sum[lv] += e2[lv]; cnt[lv] += 1; insw[lv] += sw[lv]
        arr[now & ~was] = t + 1
        ended = (cur > 0) & ~sw                          # a stint just ended
        stints += int(ended.sum()); short += int((ended & (cur == 1)).sum())
        cur = np.where(sw, cur + 1, 0)
        if now.all():
            break
    stints += int((cur > 0).sum())
    if env is not None:
        env.close()
    ipg.configure(**gains)
    m = cnt > 0
    return dict(ms=int(ms), rule=rule, n_lm=len(sim.landmarks),
                arrival=round(float(arr.mean()), 2), goals_frac=round(float(np.mean(arr < H)), 3),
                rms_err=round(float(np.mean(np.sqrt(e2_sum[m] / cnt[m]))), 3),
                sigma=round(float(np.mean(np.sqrt(tr_sum[m] / cnt[m]))), 3),
                cost_tr=round(float(np.mean(0.4 * arr + tr_sum / 630.0)), 2),
                cost_true=round(float(np.mean(0.4 * arr + e2_sum / 630.0)), 2),
                in_swarm=round(float(np.mean(insw[m] / cnt[m])), 3), joins=int(sim.join_events),
                leaves=int(sim.leave_events), stints=round(stints / n, 2), short_frac=round(short / max(stints, 1), 3),
                wall_s=round(time.time() - t0, 1), levels=list(LEVEL_COUNT))
