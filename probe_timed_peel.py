"""Travel as a swarm for T steps, then everyone goes solo.

probe_mixed_policy.py tried to trigger the peel on the `progress` feature,
but progress stalls under 0.4 while the swarm is intact (the blob moves
toward a compromise heading), so every threshold above that never fired and
silently reduced to always-cooperate. A step counter has no such problem,
and `frames_norm` is already in the actor's observation, so a policy of this
shape is learnable.
"""
from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import torch

from train_hybrid_v2 import depot1_kwargs, task_eval, COV_REF


class TimedPeelActor:
    """Cooperate for the first `t_peel` calls, then solo forever."""

    def __init__(self, t_peel):
        self.t_peel = int(t_peel)
        self.t = 0

    def reset(self):
        self.t = 0

    def __call__(self, img, vec):
        n = img.shape[0]
        solo = 1 if self.t >= self.t_peel else 0
        self.t += 1
        p = torch.zeros(n, 2)
        p[:, solo] = 1.0
        return torch.distributions.Categorical(probs=p)


def main():
    kw = depot1_kwargs(43, 1.0, 250.0, 64, 96, 1500, 750.0, 400.0,
                       layout_mode="jitter", cluster_jitter=150.0,
                       cov_cost_mode="delta", cov_team_frac=0.5)
    dev = "cpu"

    print("%-14s %8s %7s %9s %8s %7s" % (
        "peel step", "score", "goals", "cov", "finish", "leaves"))
    best = (None, -1e9)
    for t in (0, 100, 200, 300, 400, 550, 700, 900):
        a = TimedPeelActor(t)
        # task_eval builds a fresh env per noise seed; reset the counter so
        # each of those runs peels at the same step.
        a.reset()
        ev = task_eval(a, kw, dev, eval_seed=43, max_eval_steps=1500,
                       n_noise_seeds=1)
        print("%-14d %8.1f %7.1f %9.1f %8.0f %7.1f" % (
            t, ev["score"], ev["goals"], ev["mean_cov"],
            ev["finish_step"], ev["leaves"]), flush=True)
        if ev["score"] > best[1]:
            best = (t, ev["score"])
    print("\nbest peel step %s at score %.1f   (always-solo = t=0)"
          % (best[0], best[1]))


if __name__ == "__main__":
    main()
