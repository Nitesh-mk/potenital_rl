"""How much can the join/leave action actually change the outcome?

probe_sense_radius.py showed the heuristic's covariance depends strongly on
sense_radius. That alone does not mean the RL policy has a lever: the policy
only picks cooperate vs force-solo. This drives the sim directly with the two
extreme constant policies and reports the spread between them. A small spread
means the action is a no-op at that radius and no reward tuning can help.
"""
from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np

from train_hybrid_v2 import depot1_kwargs
from swarm_pettingzoo_env import SwarmParallelEnv


def _sim_kwargs(sense_radius, seed, max_steps, dt):
    kw = depot1_kwargs(seed, dt, sense_radius, 64, 96, max_steps, 3000.0, 12.0)
    kw["record_history"] = True
    env = SwarmParallelEnv(seed=seed, **{**kw, "resample_seed": False})
    env.reset(seed=seed)
    out = dict(env._sim_kwargs)
    env.close()
    return out


def rollout(sense_radius, solo, noise_seed, seed=43, max_steps=2000, dt=1.0):
    from dynamic_swarm_rl import DynamicSwarmRL
    sk = _sim_kwargs(sense_radius, seed, max_steps, dt)
    np.random.seed(int(noise_seed))
    sim = DynamicSwarmRL(seed=seed, **sk)
    flags = [bool(solo)] * sim.N
    finish = max_steps
    for t in range(max_steps):
        sim.step_physics(force_solo_flags=flags)
        if all(sim.goal_reached):
            finish = t + 1
            break
    cov = float(np.mean([np.trace(sim.get_cov(i)) for i in range(sim.N)]))
    err = float(np.mean([h[-1] for h in sim.history["pos_err"] if h]))
    goals = int(np.sum(sim.goal_reached))
    return dict(cov=cov, err=err, finish=finish, goals=goals)


def main():
    seeds = [7, 11, 23]
    hdr = "%8s %9s %9s %9s %8s %9s %9s %9s %8s %10s"
    print(hdr % ("sense_m", "coop_cov", "coop_err", "coop_fin", "coop_g",
                 "solo_cov", "solo_err", "solo_fin", "solo_g", "cov_spread"))
    for sr in [50.0, 150.0, 250.0, 400.0]:
        res = {}
        for solo in (False, True):
            runs = [rollout(sr, solo, ns) for ns in seeds]
            res[solo] = {k: float(np.mean([r[k] for r in runs]))
                         for k in runs[0]}
        c, s = res[False], res[True]
        spread = abs(s["cov"] - c["cov"])
        print("%8.0f %9.1f %9.2f %9.0f %8.1f %9.1f %9.2f %9.0f %8.1f %10.1f" % (
            sr, c["cov"], c["err"], c["finish"], c["goals"],
            s["cov"], s["err"], s["finish"], s["goals"], spread))


if __name__ == "__main__":
    main()
