"""Score the trained policy against the two constant policies it could have
collapsed to, in the same eval harness and on the same noise seeds.

task_eval reports a number but not a reference point. If always-solo scores
at least as well as the learned policy, 2M steps bought nothing.
"""
from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import torch

from train_hybrid_v2 import (depot1_kwargs, task_eval, COV_REF,
                             ACTOR_CH_V2, VEC_ACTOR_V2)
from train_mappo_hybrid import HybridActor


class ConstantActor:
    """Quacks like HybridActor(...).probs for task_eval's argmax."""

    def __init__(self, action):
        self.action = int(action)

    def __call__(self, img, vec):
        n = img.shape[0]
        p = torch.zeros(n, 2)
        p[:, self.action] = 1.0
        return torch.distributions.Categorical(probs=p)


def main():
    kw = depot1_kwargs(43, 1.0, 250.0, 64, 96, 1500, 750.0, 6.0,
                       layout_mode="jitter", cluster_jitter=150.0,
                       cov_cost_mode="linear")
    device = "cpu"

    actor = HybridActor(ACTOR_CH_V2, VEC_ACTOR_V2, 2).to(device)
    sd = torch.load("./models_sr250_jitter/best_actor.pt",
                    map_location=device)
    actor.load_state_dict(sd)
    actor.eval()

    cands = [("learned", actor),
             ("always-cooperate", ConstantActor(0)),
             ("always-solo", ConstantActor(1))]

    print("%-18s %8s %8s %9s %9s %8s" % (
        "policy", "score", "goals", "cov", "finish", "leaves"))
    for name, a in cands:
        ev = task_eval(a, kw, device, eval_seed=43,
                       max_eval_steps=1200, n_noise_seeds=3)
        print("%-18s %8.1f %8.1f %9.1f %9.0f %8.1f" % (
            name, ev["score"], ev["goals"], ev["mean_cov"],
            ev["finish_step"], ev["leaves"]))
    print("\n(score = 100*goals - 600*cov/%.0f - 0.15*finish + leave terms)"
          % COV_REF)


if __name__ == "__main__":
    main()
