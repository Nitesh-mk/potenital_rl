"""Heuristic headroom on random_encounter (12 robots, fixed EKF).
    python headroom_random_encounter.py base 640    # solo / coop / run A / default heuristic
    python headroom_random_encounter.py sweep 640   # gamma_join x gamma_stay sweep
"""
import sys, os, json, itertools, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(HERE)
import centralized_ekf_gpt as C, train_hybrid_v2 as T, interactive_pg_controller as ipg
C.CONSISTENT_EKF = True
MAPS = list(range(500, 508))
KEYS = ["mean_arrival_step", "rms_err_pre_arrival", "phys_score_1x", "phys_score_4x", "mean_cov_pre_arrival", "goals", "leaves"]
def kw_for(sp, actor_vec="full"):
    kw = T.depot1_kwargs(43, 1.0, 50, 64, 96, 600, 800, 0.8, layout_mode="random_encounter", fixed_horizon=True,
        reward_mode="evalmatch", controller_mode="interactive_pg", action_hold="none", landmark_spacing=sp,
        progress_coef=0.0, switch_penalty=0.2, cov_credit="own", switch_on_real_change=True, actor_vec=actor_vec,
        cov_reward_scale=2.0, goal_bonus=0.0, time_penalty=4.8, stop_cov_at_arrival=True)
    kw["obs_kind"] = "vector"; return kw
def run(name, sp, gj=0.95, gs=0.70):
    ipg.configure(**{**T.INTERACTIVE_PG_GAINS, "gamma_join": gj, "gamma_stay": gs})
    R = []
    for ms in MAPS:
        if name == "heuristic":
            kw = kw_for(sp); kw["fixed_horizon"] = False; r = T._heuristic_eval_once(kw, ms, 600, ms)
        elif name in ("solo", "coop"):
            r = T._task_eval_once(T._ConstantActor(1 if name == "solo" else 0), kw_for(sp), "cpu", ms, 600, ms, mlp_only=True, train_reward_eval=True)
        else:
            a = T.MLPActor(vec_dim=12); a.load_state_dict(torch.load("models_abl_A/latest_actor.pt", weights_only=True)); a.eval()
            r = T._task_eval_once(a, kw_for(sp), "cpu", ms, 600, ms, mlp_only=True, train_reward_eval=True)
        R.append([float(r[k]) for k in KEYS])
    R = np.array(R); m = R.mean(0); se = R.std(0) / np.sqrt(len(R))
    tag = name if name != "heuristic" else f"heur gj={gj:.2f} gs={gs:.2f}"
    print(f"sp={sp:4.0f} {tag:24s} arrival {m[0]:6.1f}  rms {m[1]:5.1f}  phys1x {m[2]:7.1f}±{se[2]:.1f}  phys4x {m[3]:7.1f}±{se[3]:.1f}  trP {m[4]:6.1f}  goals {m[5]:4.1f}  leaves {m[6]:4.1f}", flush=True)
    return R
job = sys.argv[1]; sp = float(sys.argv[2])
if job == "base":
    for n in ["solo", "coop", "A"]: run(n, sp)
    run("heuristic", sp)
else:
    for gj, gs in itertools.product([0.85, 0.95, 0.99], [0.5, 0.7, 0.9]):
        if (gj, gs) == (0.95, 0.70): continue
        run("heuristic", sp, gj, gs)
