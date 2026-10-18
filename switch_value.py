"""Is flipping the action bit worth its -switch_penalty? Measures the flip
rate, how deterministic the policy is, and what a swarm actually buys in
covariance terms."""
import numpy as np, torch
torch.set_num_threads(1)
import train_hybrid_v2 as T
import interactive_pg_controller as ipg

ipg.configure(**T.INTERACTIVE_PG_GAINS)
kw = T.depot1_kwargs(
    seed=43, dt=1.0, sense_radius=50.0, actor_size=64, critic_size=96,
    max_steps=600, max_uncertainty=2000.0, w_cov=0.8,
    layout_mode="conic", fixed_horizon=True, reward_mode="evalmatch",
    controller_mode="interactive_pg", action_hold="none",
    landmark_spacing=320.0, progress_coef=0.01, switch_penalty=0.2,
)
actor = T.HybridActor(img_ch=T.ACTOR_CH_V2, vec_dim=T.VEC_ACTOR_V2)
actor.load_state_dict(torch.load("./models_ipg_conic_v3/latest_actor.pt",
                                 map_location="cpu"))
actor.eval()

N = 12
flips = holds = 0
ent_sum = pmax_sum = np_ = 0.0
cov_in, cov_solo = [], []      # per-agent cov trace, split by membership
real_join = real_leave = 0

for ms in (11, 22):
    np.random.seed(ms + 5)
    env = T.SwarmParallelEnv(seed=ms, **kw)
    obs, _ = env.reset(seed=ms)
    prev_bit = np.zeros(N, dtype=int)
    prev_sid = [None] * N
    for t in range(600):
        if not env.agents:
            break
        ags = list(env.agents)
        idx = [int(a.split("_")[1]) for a in ags]
        with torch.no_grad():
            im = np.stack([obs[a]["image"] for a in ags])
            ve = np.stack([obs[a]["vec"] for a in ags])
            pr = actor(torch.as_tensor(im), T._vec_t(ve, "cpu")).probs.numpy()
        am = pr.argmax(-1)
        ent_sum += float(-(pr * np.log(pr + 1e-9)).sum(-1).sum())
        pmax_sum += float(pr.max(-1).sum())
        np_ += len(ags)
        for k, i in enumerate(idx):
            if t > 0:
                if am[k] != prev_bit[i]:
                    flips += 1
                else:
                    holds += 1
            prev_bit[i] = am[k]
        obs, _, _, _, _ = env.step({a: int(v) for a, v in zip(ags, am)})
        sim = env.sim
        for i in range(N):
            tr = float(np.trace(sim.get_cov(i)))
            (cov_in if sim.swarm_ids[i] is not None else cov_solo).append(tr)
            if sim.swarm_ids[i] != prev_sid[i]:
                if sim.swarm_ids[i] is None:
                    real_leave += 1
                elif prev_sid[i] is None:
                    real_join += 1
            prev_sid[i] = sim.swarm_ids[i]
    env.close()

tot = flips + holds
print("policy stochasticity (argmax actions used, probs inspected)")
print("  mean entropy      %.4f  (0.693 = coin flip, 0 = deterministic)"
      % (ent_sum / np_))
print("  mean max-prob     %.4f  (0.5 = undecided, 1.0 = certain)"
      % (pmax_sum / np_))
print("\naction bit")
print("  flips %5d / %5d agent-steps = %.1f%%" % (flips, tot, 100 * flips / tot))
print("  real membership changes: %d joins + %d leaves = %d"
      % (real_join, real_leave, real_join + real_leave))
print("  flips that changed nothing: %.1f%%"
      % (100 * (1 - (real_join + real_leave) / max(flips, 1))))

ci, cs = np.mean(cov_in), np.mean(cov_solo)
print("\nwhat a swarm buys")
print("  mean cov trace IN swarm  %7.1f   (n=%d)" % (ci, len(cov_in)))
print("  mean cov trace SOLO      %7.1f   (n=%d)" % (cs, len(cov_solo)))
print("  difference               %7.1f" % (cs - ci))

# reward arithmetic
pen = 0.2
per_step_team = (600.0 / (420.0 * N)) * N / 600.0   # d(team reward)/d(team cov)
print("\nreward arithmetic")
print("  cost of one bit flip                 %7.3f" % -pen)
print("  team reward per unit of cov per step %7.5f" % per_step_team)
print("  a join holding %d cov units for %d steps is worth %+.1f"
      % (int(cs - ci), 200, per_step_team * (cs - ci) * 200 / N))
print("  ... so a PRODUCTIVE flip pays back ~%.0fx its cost"
      % (per_step_team * (cs - ci) * 200 / N / pen))
print("  an UNPRODUCTIVE flip is a flat %.1f loss" % -pen)
print("  total switch bill this policy pays: %.0f per episode" % (flips * pen))
