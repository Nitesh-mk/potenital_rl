"""Held-out comparison on random_encounter (12 robots, fixed EKF).
Maps 600-611 (never used in training or training evals), landmark spacing per
map from U(320, 800) m, 2 noise seeds each -> 24 episodes per policy."""
import sys, os, json, numpy as np, torch
HERE = sys.argv[3] if len(sys.argv) > 3 else os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); os.chdir(HERE)
import centralized_ekf_gpt as C, train_hybrid_v2 as T, interactive_pg_controller as ipg
C.CONSISTENT_EKF = True
MAPS = list(range(600, 612)); NNOISE = 2; RANGE = (320.0, 800.0)
KEYS = ["mean_arrival_step", "rms_err_pre_arrival", "err_at_arrival_median", "phys_score_1x",
        "phys_score_4x", "mean_cov_pre_arrival", "goals", "leaves"]
def spacing(ms): return float(np.random.default_rng(int(ms) + 7919).uniform(*RANGE))
def kw_for(actor_vec="full"):
    kw = T.depot1_kwargs(43, 1.0, 50, 64, 96, 600, 800, 0.8, layout_mode="random_encounter", fixed_horizon=True,
        reward_mode="evalmatch", controller_mode="interactive_pg", action_hold="none", landmark_spacing=320.0,
        progress_coef=0.0, switch_penalty=0.2, cov_credit="own", switch_on_real_change=True, actor_vec=actor_vec,
        cov_reward_scale=2.0, goal_bonus=0.0, time_penalty=4.8, stop_cov_at_arrival=True)
    kw["obs_kind"] = "vector"; kw["landmark_spacing_range"] = RANGE; return kw
def run(name):
    gj, gs = (0.85, 0.70) if name == "heur_tuned" else (0.95, 0.70)
    ipg.configure(**{**T.INTERACTIVE_PG_GAINS, "gamma_join": gj, "gamma_stay": gs})
    R = []
    for ms in MAPS:
        for k in range(NNOISE):
            ns = ms + 101 * k
            if name.startswith("heur"):
                kw = kw_for(); kw["fixed_horizon"] = False; r = T._heuristic_eval_once(kw, ms, 600, ns)
            elif name == "solo":
                r = T._task_eval_once(T._ConstantActor(1), kw_for(), "cpu", ms, 600, ns, mlp_only=True, train_reward_eval=True)
            else:
                d, ck = name.split(":")
                cfg = json.load(open(os.path.join(d, "obs_config.json")))
                a = T.MLPActor(vec_dim=cfg["vec_actor_dim"]); a.load_state_dict(torch.load(os.path.join(d, f"{ck}_actor.pt"), weights_only=True)); a.eval()
                r = T._task_eval_once(a, kw_for(cfg["actor_vec"]), "cpu", ms, 600, ns, mlp_only=True, train_reward_eval=True)
            R.append([ms, ns, spacing(ms)] + [float(r[k_]) for k_ in KEYS])
    return np.array(R)
out = {}
for name in sys.argv[1].split(","):
    R = run(name); out[name] = R.tolist()
    m = R[:, 3:].mean(0); se = R[:, 3:].std(0) / np.sqrt(len(R)); sp = R[:, 2] >= 560
    print(f"{name:22s} arrival {m[0]:6.1f}  rms {m[1]:5.1f}  phys1x {m[3]:7.1f}±{se[3]:.1f}  phys4x {m[4]:7.1f}±{se[4]:.1f}"
          f"  | sparse(>=560m) phys4x {R[sp,7].mean():7.1f}  dense phys4x {R[~sp,7].mean():7.1f}  goals {m[6]:4.1f} leaves {m[7]:4.1f}", flush=True)
json.dump(out, open(sys.argv[2], "w"))
