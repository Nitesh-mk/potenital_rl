"""Does the new reward rank the hand-built policies the way the score does?

reward_mode='evalmatch' claims to be the eval score written per-step. If that
holds, the episode return of each policy should track its score, and the
ordering should put a transit-then-disperse policy above always-solo. If it
does not, training cannot find the right answer no matter how long it runs.
"""
from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np

from train_hybrid_v2 import depot1_kwargs, COV_REF
from swarm_pettingzoo_env import SwarmParallelEnv

HORIZON = 1500


def run(t_peel, noise_seed, seed=43):
    """t_peel < 0 -> always solo; t_peel >= HORIZON -> always cooperate."""
    kw = depot1_kwargs(seed, 1.0, 250.0, 64, 96, HORIZON, 750.0, 0.0,
                       layout_mode="fixed", reward_mode="evalmatch",
                       fixed_horizon=True)
    env = SwarmParallelEnv(seed=seed, **{**kw, "resample_seed": False})
    env.reset(seed=seed)
    np.random.seed(int(noise_seed))
    env.reset(seed=seed)

    ret = 0.0
    cov_sum, n_acc = 0.0, 0
    finish = HORIZON
    for t in range(HORIZON):
        if not env.agents:
            break
        solo = 1 if t >= t_peel else 0
        obs, rew, term, trunc, info = env.step(
            {a: solo for a in env.agents})
        ret += float(np.sum(list(rew.values())))
        cov_sum += float(np.mean([np.trace(env.sim.get_cov(i))
                                  for i in range(env.sim.N)]))
        n_acc += 1
        if all(env.sim.goal_reached) and finish == HORIZON:
            finish = t + 1
    goals = int(sum(env.sim.goal_reached))
    timeavg = cov_sum / max(n_acc, 1)
    leaves = int(env.sim.leave_events)
    score = (100.0 * goals - 600.0 * (timeavg / COV_REF) - 0.15 * finish
             + 0.25 * min(leaves, 18) - 1.0 * max(0, leaves - 20))
    env.close()
    return dict(ret=ret, score=score, goals=goals, timeavg=timeavg,
                finish=finish)


def main():
    rows = [("always-solo", -1), ("peel@100", 100), ("peel@300", 300),
            ("peel@500", 500), ("peel@700", 700), ("peel@900", 900),
            ("always-coop", 10 ** 9)]
    print("%-13s %10s %9s %7s %9s %8s" % (
        "policy", "return", "score", "goals", "timeavg", "finish"))
    res = []
    for name, t in rows:
        m = run(t, noise_seed=7)
        res.append((name, m))
        print("%-13s %10.1f %9.1f %7d %9.1f %8d" % (
            name, m["ret"], m["score"], m["goals"], m["timeavg"],
            m["finish"]), flush=True)

    br = max(res, key=lambda r: r[1]["ret"])
    bs = max(res, key=lambda r: r[1]["score"])
    print("\nbest by episode return : %s" % br[0])
    print("best by eval score     : %s" % bs[0])
    print("AGREE" if br[0] == bs[0] else "DISAGREE -- reward is not the score")


if __name__ == "__main__":
    main()
