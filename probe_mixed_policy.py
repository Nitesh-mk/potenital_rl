"""Map the cooperate/solo frontier with hand-built mixed policies.

The two constant policies are the corners: always-solo finishes fast with bad
localization, always-cooperate localizes well and never arrives. If the task
is well posed, some mixture beats both, and RL has something worth finding.
This measures that frontier instead of assuming it.

Two families, both representable by the actor from its own observation:
  peel(p)  - travel as a swarm, go solo once progress > p
  anchor(k)- k robots stay cooperative throughout, the rest go solo
"""
from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import torch

from train_hybrid_v2 import depot1_kwargs, task_eval, COV_REF

# ACTOR_VEC_IDX_V2 = (1, 5, 7, 8, 9) -> ("goal_dist", "in_swarm",
# "frames_norm", "n_nbrs_norm", "progress"), so progress is column 4.
_PROGRESS_COL = 4


class PeelActor:
    """Cooperate until this robot is p of the way to its goal, then solo."""

    def __init__(self, p):
        self.p = float(p)

    def __call__(self, img, vec):
        prog = vec[:, _PROGRESS_COL]
        solo = (prog > self.p).long()
        p = torch.zeros(img.shape[0], 2)
        p[torch.arange(img.shape[0]), solo] = 1.0
        return torch.distributions.Categorical(probs=p)


class AnchorActor:
    """First k agents always cooperate; the rest always go solo.

    task_eval feeds agents in a stable order, so row index == agent index.
    """

    def __init__(self, k):
        self.k = int(k)

    def __call__(self, img, vec):
        n = img.shape[0]
        p = torch.zeros(n, 2)
        for i in range(n):
            p[i, 0 if i < self.k else 1] = 1.0
        return torch.distributions.Categorical(probs=p)


def main():
    kw = depot1_kwargs(43, 1.0, 250.0, 64, 96, 1500, 750.0, 400.0,
                       layout_mode="jitter", cluster_jitter=150.0,
                       cov_cost_mode="delta", cov_team_frac=0.5)
    dev = "cpu"

    cands = [("solo (peel 0.0)", PeelActor(-1.0))]
    cands += [("peel @ %.2f" % p, PeelActor(p))
              for p in (0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)]
    cands += [("anchor %d/12" % k, AnchorActor(k)) for k in (2, 4, 6)]
    cands += [("always-coop", PeelActor(2.0))]

    print("%-16s %8s %7s %9s %8s %7s" % (
        "policy", "score", "goals", "cov", "finish", "leaves"))
    best = (None, -1e9)
    for name, a in cands:
        ev = task_eval(a, kw, dev, eval_seed=43, max_eval_steps=1500,
                       n_noise_seeds=2)
        print("%-16s %8.1f %7.1f %9.1f %8.0f %7.1f" % (
            name, ev["score"], ev["goals"], ev["mean_cov"],
            ev["finish_step"], ev["leaves"]), flush=True)
        if ev["score"] > best[1]:
            best = (name, ev["score"])
    print("\nbest: %s at %.1f   (score = 100*goals - 600*cov/%.0f "
          "- 0.15*finish + leave terms)" % (best[0], best[1], COV_REF))


if __name__ == "__main__":
    main()
