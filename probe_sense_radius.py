"""Is covariance actually controllable in this configuration?

Runs the heuristic potential-game controller (no RL) while sweeping
sense_radius. If final covariance barely responds, then the join/leave
decision the RL policy controls cannot matter either, and reward tuning is
the wrong lever.

Also reports how many steps at least one swarm survives, which is the
mechanism: with goals fanned +-560 m from one depot, robots outrun a 50 m
sensing radius long before the mission ends.
"""
from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np

from train_hybrid_v2 import depot1_kwargs
from swarm_pettingzoo_env import SwarmParallelEnv


def probe(sense_radius, noise_seed, seed=43, max_steps=2000, dt=1.0):
    kw = depot1_kwargs(seed, dt, sense_radius, 64, 96, max_steps, 3000.0, 12.0)
    kw["record_history"] = True
    # Build the env only to get the identical layout, then drive the sim
    # directly with the heuristic controller.
    env = SwarmParallelEnv(seed=seed, **{**kw, "resample_seed": False})
    env.reset(seed=seed)
    sim_kwargs = dict(env._sim_kwargs)
    env.close()

    from dynamic_swarm_rl import DynamicSwarmRL
    np.random.seed(int(noise_seed))
    sim = DynamicSwarmRL(seed=seed, **sim_kwargs)
    swarm_alive = 0
    finish = max_steps
    for t in range(max_steps):
        sim.step()
        if len(sim.swarms) > 0:
            swarm_alive += 1
        if all(sim.goal_reached):
            finish = t + 1
            break
    cov = float(np.mean([np.trace(sim.get_cov(i)) for i in range(sim.N)]))
    err = float(np.mean([h[-1] for h in sim.history["pos_err"] if h]))
    return dict(cov=cov, err=err, finish=finish, swarm_alive=swarm_alive,
                frac_alive=swarm_alive / max(finish, 1),
                leaves=int(getattr(sim, "leave_events", 0)))


def main():
    seeds = [7, 11, 23]
    print("%8s %10s %10s %9s %12s %8s" % (
        "sense_m", "cov", "err_final", "finish", "swarm_alive%", "leaves"))
    for sr in [50.0, 100.0, 150.0, 250.0, 400.0]:
        runs = [probe(sr, ns) for ns in seeds]
        m = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
        print("%8.0f %10.1f %10.2f %9.0f %11.1f%% %8.0f" % (
            sr, m["cov"], m["err"], m["finish"], 100 * m["frac_alive"],
            m["leaves"]))


if __name__ == "__main__":
    main()
