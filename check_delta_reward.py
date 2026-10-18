"""Verify cov_cost_mode='delta' telescopes to the terminal covariance.

The whole point of the delta form is that sum(r_cov) over an episode equals
-w_cov * (cov_final - cov_initial) regardless of episode length. If the
clip fires, or prev-tracking is wrong, this breaks and we are back to
rewarding short episodes.
"""
from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np

from train_hybrid_v2 import depot1_kwargs
from swarm_pettingzoo_env import SwarmParallelEnv

W_COV = 400.0


def run(solo_prob, steps=500, cap=None):
    import swarm_pettingzoo_env as spe
    if cap is not None:
        spe._COV_DELTA_CAP = float(cap)
    kw = depot1_kwargs(43, 1.0, 250.0, 64, 96, 1500, 750.0, W_COV,
                       layout_mode="fixed", cov_cost_mode="delta",
                       cov_team_frac=0.5)
    env = SwarmParallelEnv(seed=43, **{**kw, "resample_seed": False})
    env.reset(seed=43)
    rng = np.random.default_rng(0)
    sums = {k: 0.0 for k in
            ("r_cov", "r_progress", "r_time", "r_join", "r_goal", "total")}
    n = 0
    peak = 0.0
    for t in range(steps):
        if not env.agents:
            break
        acts = {a: int(rng.random() < solo_prob) for a in env.agents}
        env.step(acts)
        p = env._last_reward_parts
        peak = max(peak, abs(float(p.get("r_cov", 0.0))))
        for k in sums:
            sums[k] += float(p.get(k, 0.0))
        n = t + 1
    sums["peak_r_cov"] = peak
    cov = float(np.mean([np.trace(env.sim.get_cov(i))
                         for i in range(env.sim.N)]))
    env.close()
    return sums, n, cov


def main():
    print("%-6s %-6s %6s %9s %10s %10s %8s %9s" % (
        "cap", "solo", "steps", "cov_end", "sum r_cov", "predicted",
        "err%", "peak|r|"))
    for cap in (0.05, 0.25, 1.0):
        for sp in (0.5, 1.0):
            s, n, cov = run(sp, cap=cap)
            # cov starts near 0, so the telescoped sum should be ~ -w*cov/750
            pred = -W_COV * min(cov / 750.0, 1.0)
            err = 100.0 * (s["r_cov"] - pred) / abs(pred)
            print("%-6.2f %-6.1f %6d %9.1f %10.1f %10.1f %7.0f%% %9.1f" % (
                cap, sp, n, cov, s["r_cov"], pred, err, s["peak_r_cov"]))


if __name__ == "__main__":
    main()
