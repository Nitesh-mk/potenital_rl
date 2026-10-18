"""Ad-hoc check: is the trained policy actually better than the heuristic,
and is the single pinned eval map representative? Sweeps map seeds."""
import sys, numpy as np, torch
torch.set_num_threads(1)

import train_hybrid_v2 as T
import interactive_pg_controller as ipg

MAP_SEEDS = [43, 77, 101, 202, 303, 404, 505, 606]
NOISE = 2
CKPT = sys.argv[1] if len(sys.argv) > 1 else "./models_ipg_conic/best_actor.pt"

ipg.configure(**T.INTERACTIVE_PG_GAINS)

kw = T.depot1_kwargs(
    seed=43, dt=1.0, sense_radius=50.0, actor_size=64, critic_size=96,
    max_steps=600, max_uncertainty=2000.0, w_cov=0.8,
    layout_mode="conic", cluster_jitter=0.0, cov_cost_mode="log",
    fixed_horizon=True, reward_mode="evalmatch",
    controller_mode="interactive_pg", action_hold="none",
    landmark_spacing=320.0,
)

actor = T.HybridActor(img_ch=T.ACTOR_CH_V2, vec_dim=T.VEC_ACTOR_V2)
actor.load_state_dict(torch.load(CKPT, map_location="cpu"))
actor.eval()

print(f"ckpt={CKPT}")
print("%6s | %8s %6s %8s %7s %7s | %8s %6s %8s %7s %7s"
      % ("map", "RL_scor", "goals", "cov", "finish", "leaves",
         "HEU_scor", "goals", "cov", "finish", "leaves"))
rl, heu = [], []
for ms in MAP_SEEDS:
    r = T.task_eval(actor, kw, "cpu", eval_seed=ms,
                    max_eval_steps=600, n_noise_seeds=NOISE)
    h = T.heuristic_eval(kw, "cpu", eval_seed=ms,
                         max_eval_steps=600, n_noise_seeds=NOISE)
    rl.append(r); heu.append(h)
    print("%6d | %8.1f %6.1f %8.1f %7.0f %7.0f | %8.1f %6.1f %8.1f %7.0f %7.0f"
          % (ms, r["score"], r["goals"], r["mean_cov"], r["finish_step"],
             r["leaves"], h["score"], h["goals"], h["mean_cov"],
             h["finish_step"], h["leaves"]), flush=True)

rs = np.array([x["score"] for x in rl])
hs = np.array([x["score"] for x in heu])
d = rs - hs
print("\nRL   score  mean=%.1f  sd=%.1f  (across maps)" % (rs.mean(), rs.std(ddof=1)))
print("HEU  score  mean=%.1f  sd=%.1f" % (hs.mean(), hs.std(ddof=1)))
print("diff RL-HEU mean=%+.1f  sd=%.1f  se=%.1f  t=%+.2f"
      % (d.mean(), d.std(ddof=1), d.std(ddof=1) / np.sqrt(len(d)),
         d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))))
for nm in ("mean_cov", "goals", "finish_step", "leaves"):
    print("  %-11s RL %8.1f   HEU %8.1f"
          % (nm, np.mean([x[nm] for x in rl]), np.mean([x[nm] for x in heu])))
