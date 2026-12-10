"""Start policy for individual moves (--actor-vec v3m): accept probabilities per slot, computed from the observation.

Slot 0 (own swarm, accept = stay) and every slot of a solo robot: the two-action policy's cooperate probability p.
Outside slot of a robot in a swarm: p if the hand-made ranking keepK_DD allows that group, eps * p if it does not.
keepK_DD (test 1, 2026-12-01): a group that is better aligned than the robot's own by more than MARGIN, or a bigger
group, except that a robot whose group has K or more robots refuses groups worse aligned than its own by more than
0.DD. Alignment = cosine between the robot's goal direction and the mean goal direction of the group's members
(own group: the others), the same numbers as swarm_mean_align and cand_turn of v3m."""
import numpy as np, torch


def split_m(v, SPE):
    bd, k1, f = SPE.V3_DIM, SPE.CAND_K1, SPE.CANDM_F
    return v[:, :bd], v[:, bd:bd + k1 * f].reshape(-1, k1, f), v[:, bd + k1 * f:]


def targets(v, p, SPE, eps, kmin=3, dd=0.30, margin=0.05):
    """v: [B, CANDM_DIM] observations, p: [B] cooperate probabilities. Returns (target accept probability [B, K1],
    gated [B, K1] = outside slots the ranking refuses, mask [B, K1])."""
    base, feats, mask = split_m(v, SPE)
    insw = mask[:, 0] > 0.5
    a0 = base[:, 6:7]                                           # swarm_mean_align: own group (the others)
    big = feats[:, 0:1, 1] > float(np.log2(kmin - 0.5) / 6.0)   # own group has kmin or more robots
    ac = feats[:, :, 0]; bigger = feats[:, :, 4] > 0.5
    allowed = (ac > a0 + margin) | (bigger & ((~big) | (ac >= a0 - dd)))
    out = torch.ones_like(mask, dtype=torch.bool); out[:, 0] = False
    gated = out & insw[:, None] & ~allowed & (mask > 0.5)
    t = p[:, None].expand(-1, mask.shape[1])
    t = torch.where(gated, t * eps, t)
    return t, gated, mask
