"""Is terminal covariance the right objective?

eval scores the covariance of every robot at the step the LAST one arrives.
A robot that arrives early then sits at its goal keeps dead-reckoning, so its
covariance grows while it waits. That charges cooperation twice: once for
being slower, and again for the extra waiting time it creates.

Two alternatives, measured on the same rollouts:
  arrival  - each robot's covariance at the moment IT reached its goal
  timeavg  - mean covariance averaged over the whole episode

If the ranking of policies changes, the metric was driving the result.
"""
from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np

from train_hybrid_v2 import depot1_kwargs
from swarm_pettingzoo_env import SwarmParallelEnv


def rollout(t_peel, noise_seed, seed=43, max_steps=1500):
    """t_peel < 0 means always solo; t_peel >= max_steps means always coop."""
    from dynamic_swarm_rl import DynamicSwarmRL
    kw = depot1_kwargs(seed, 1.0, 250.0, 64, 96, max_steps, 750.0, 400.0,
                       layout_mode="fixed", cov_cost_mode="delta")
    env = SwarmParallelEnv(seed=seed, **{**kw, "resample_seed": False})
    env.reset(seed=seed)
    sk = dict(env._sim_kwargs)
    env.close()

    np.random.seed(int(noise_seed))
    sim = DynamicSwarmRL(seed=seed, **sk)
    n = sim.N
    arrival = [None] * n
    cov_sum = np.zeros(n)
    finish = max_steps
    for t in range(max_steps):
        solo = t >= t_peel
        sim.step_physics(force_solo_flags=[solo] * n)
        traces = np.array([np.trace(sim.get_cov(i)) for i in range(n)])
        cov_sum += traces
        for i in range(n):
            if arrival[i] is None and sim.goal_reached[i]:
                arrival[i] = float(traces[i])
        if all(sim.goal_reached):
            finish = t + 1
            break
    final = np.array([np.trace(sim.get_cov(i)) for i in range(n)])
    arr = np.array([a if a is not None else f
                    for a, f in zip(arrival, final)])
    return dict(terminal=float(final.mean()),
                arrival=float(arr.mean()),
                timeavg=float((cov_sum / max(finish, 1)).mean()),
                goals=int(sum(sim.goal_reached)),
                finish=finish)


def main():
    seeds = [7, 11]
    rows = [("always-solo", -1), ("peel@100", 100), ("peel@200", 200),
            ("peel@300", 300), ("peel@500", 500), ("peel@700", 700),
            ("always-coop", 10**9)]
    print("%-13s %7s %8s %9s %9s %9s" % (
        "policy", "goals", "finish", "terminal", "arrival", "timeavg"))
    out = []
    for name, t in rows:
        rs = [rollout(t, ns) for ns in seeds]
        m = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
        out.append((name, m))
        print("%-13s %7.1f %8.0f %9.1f %9.1f %9.1f" % (
            name, m["goals"], m["finish"], m["terminal"], m["arrival"],
            m["timeavg"]), flush=True)

    print("\nbest policy under each covariance definition "
          "(score = 100*goals - 600*cov/750 - 0.15*finish):")
    for key in ("terminal", "arrival", "timeavg"):
        best = max(out, key=lambda r: 100 * r[1]["goals"]
                   - 600 * r[1][key] / 750.0 - 0.15 * r[1]["finish"])
        s = (100 * best[1]["goals"] - 600 * best[1][key] / 750.0
             - 0.15 * best[1]["finish"])
        print("  %-9s -> %-13s (%.1f)" % (key, best[0], s))


if __name__ == "__main__":
    main()
