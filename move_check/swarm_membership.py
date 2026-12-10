"""Single swarm join/leave manager with a pluggable decision rule.

Both dashboard tabs and both training paths go through `manage_swarms`. The
only thing that differs between them is who answers "leave / stay / join":

    force_solo is None   -> heuristic: goal-alignment gates (gamma_stay, gamma_join)
    force_solo is given  -> RL: the policy's per-agent cooperate/solo bit

Everything else is shared -- arrival release, connectivity, partner selection
by best goal alignment, and the cooldowns -- so a heuristic-vs-RL comparison
isolates the decision rule instead of also comparing two different amounts of
hysteresis.

Partner selection stays alignment-argmax in both modes because a single
cooperate/solo bit cannot name *which* swarm to join. In RL mode the bit only
gates whether a join happens at all; geometry and alignment still pick the
target, and every member of the target must also be cooperating.
"""
from __future__ import annotations

import numpy as np

# Shared hysteresis. One set of constants for both decision rules.
CD_JOIN = 30
CD_LEAVE = 30
CD_ARRIVE = 50
ARRIVE_RADIUS = 10.0
# --no-hold (2026-11-17): no 30 s cooldown after a join, merge or leave, so
# the decision rule (policy or heuristic) is applied every step. The arrival
# release cooldown is kept. Set by train_hybrid_v2 before any env is created.
NO_HOLD = False
# --fix-swarm-labels (2026-11-17): solo robots used their own index as group
# label, which collides with swarm ids 0..N-1. With the fix they use -(i+1).
FIX_LABELS = False
# Accepted course change (2026-11-19). OPEN = no limit (the plain cooperate bit).
OPEN = -2.0
# 'own': a robot whose limit is exceeded leaves and regroups with others inside their limits.
# 'resort': its whole swarm is re-sorted into best-aligned groups (prototype of 2026-11-19).
LIMIT_MODE = "own"
# Per-candidate consent (2026-11-26). gate[r] is None (robot r has no say) or a dict with the labels of
# the outside groups it judged ('seen'), those it accepted ('acc') and those in range it did not judge
# because of the cap ('capped'). A group robot r is in range of now but did not judge: 'block' or 'accept'.
GATE_UNSEEN = "block"
# Individual moves (2026-12-01). 'group': the rule above (whole groups merge when every robot in range
# consents). 'individual': groups never merge as a whole. A robot goes to another group only by its own
# choice: a solo robot, or a robot in a swarm that does not leave, moves to the best-aligned group among
# those it accepted (gate[r]['acc'], labels of the groups at the start of the step). A robot whose group
# was joined earlier in the same step does not move in that step (its answer was given before that).
# manage_swarms(move=...) overrides this module value (the environment passes it for --actor-vec v3m).
MOVE_MODE = "group"
# Who else has to agree to an individual move. 'none': nobody (a group with a member that chose solo is
# skipped, as always). 'single': a lone robot must have accepted the mover's group. 'local': every member
# within range of the mover must have accepted the mover's group.
MOVE_HOST = "none"


def _solo_label(i):
    return -(i + 1) if FIX_LABELS else i


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.zeros(2)


def group_candidates(positions, swarm_ids, R_sense, k_max):
    """Outside groups within R_sense of every robot, nearest first, with the labels manage_swarms uses.
    Returns (lists, capped): lists[i] = [(label, members, nearest member), ...] of at most k_max groups,
    capped[i] = labels of the groups in range beyond k_max."""
    n = len(positions)
    P = np.asarray([np.asarray(q, dtype=float) for q in positions])
    sid = [_solo_label(i) if swarm_ids[i] is None else int(swarm_ids[i]) for i in range(n)]
    g = {}
    for i in range(n):
        g.setdefault(sid[i], []).append(i)
    D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)
    lists, capped = [], []
    for i in range(n):
        c = []
        for lab, mem in g.items():
            if lab == sid[i]:
                continue
            j = mem[int(np.argmin(D[i, mem]))]
            if D[i, j] <= R_sense:
                c.append((float(D[i, j]), lab, list(mem), j))
        c.sort(key=lambda x: (x[0], x[1]))
        lists.append([(lab, mem, j) for _, lab, mem, j in c[:k_max]])
        capped.append({lab for _, lab, _, _ in c[k_max:]})
    return lists, capped


def _consents(r, atoms, gate, force_solo):
    """Did robot r say yes to a group made of the start-of-step groups `atoms`?"""
    q = gate[r]
    if q is None:
        return True
    if force_solo[r] or (atoms & q["capped"]):
        return False
    vis = atoms & q["seen"]
    if not vis:
        return GATE_UNSEEN == "accept"
    return vis <= q["acc"]


def manage_swarms(positions, goals, swarm_ids, cooldowns, R_sense,
                  gamma_join=0.95, gamma_stay=0.70, force_solo=None,
                  final_goals=None, arrive_radius=ARRIVE_RADIUS,
                  cd_join=CD_JOIN, cd_leave=CD_LEAVE, cd_arrive=CD_ARRIVE, limits=None, gate=None,
                  move=None):
    """Return (new_ids, cooldowns, mean_goals).

    `swarm_ids[i]` is None for solo. `new_ids[i]` is None for solo, otherwise a
    group label that is stable for groups which did not change membership.
    `goals` are the personal goals used for alignment -- never a swarm mean
    route, or every member trivially aligns with its own swarm.
    """
    rl = force_solo is not None
    # limits[i]: smallest cosine between robot i's goal direction and the direction to its group's
    # mean goal that the robot accepts. RL mode only; None or all OPEN = the plain cooperate bit.
    lim = None
    if rl and limits is not None and any(float(x) > OPEN for x in limits):
        lim = [float(x) for x in limits]
    resort = []
    gt = gate if (rl and gate is not None) else None
    indiv = gt is not None and (MOVE_MODE if move is None else move) == "individual"
    joined = set()      # labels of the groups a robot moved into during this step
    if NO_HOLD:
        cd_join = cd_leave = 0      # arrival release (cd_arrive) kept

    n = len(positions)
    positions = [np.asarray(p, dtype=float) for p in positions]
    goals = [np.asarray(g, dtype=float) for g in goals]
    final_goals = goals if final_goals is None else [
        np.asarray(g, dtype=float) for g in final_goals]
    cooldowns = list(cooldowns)

    # Solo robots are labelled with their own index, so a solo robot is just a
    # group of one and joining it needs no special case.
    sid = [_solo_label(i) if swarm_ids[i] is None else int(swarm_ids[i]) for i in range(n)]
    sid0 = list(sid)    # labels at the start of the step: the groups the robots answered about

    g = {}
    for i in range(n):
        g.setdefault(sid[i], []).append(i)
    mg = {s: np.mean([goals[m] for m in mem], axis=0) for s, mem in g.items()}
    # which start-of-step groups each current group is made of (the robots answered about those)
    atoms_of = {s: {s} for s in g}

    def detach(i):
        old = sid[i]
        g[old] = [m for m in g[old] if m != i]
        if g[old]:
            mg[old] = np.mean([goals[m] for m in g[old]], axis=0)
        lab = _solo_label(i)
        sid[i] = lab
        g[lab] = [i]
        mg[lab] = goals[i].copy()
        atoms_of[lab] = set()     # nobody answered about a robot that has just left

    for i in range(n):
        if cooldowns[i] > 0:
            cooldowns[i] -= 1
            continue

        members = g.get(sid[i], [i])
        in_swarm = len(members) > 1

        # Arrival release: identical in both modes, so the last leg is solo.
        if in_swarm and float(np.linalg.norm(
                final_goals[i] - positions[i])) < arrive_radius:
            detach(i)
            cooldowns[i] = cd_arrive
            continue

        g_hat = _unit(goals[i] - positions[i])

        if in_swarm:
            # Connectivity is physics, not strategy: a robot that drifted out
            # of range is out of the centralized EKF in both modes.
            if not any(float(np.linalg.norm(positions[i] - positions[m])) <= R_sense
                       for m in members if m != i):
                detach(i)
                cooldowns[i] = cd_leave
                continue

            objects = False
            if rl:
                leave = bool(force_solo[i])
                if (not leave) and lim is not None and lim[i] > OPEN:
                    if float(g_hat @ _unit(mg[sid[i]] - positions[i])) < lim[i]:
                        if LIMIT_MODE == "resort":
                            if sid[i] not in resort:
                                resort.append(sid[i])
                        else:
                            objects = True
            else:
                leave = float(g_hat @ _unit(mg[sid[i]] - positions[i])) < gamma_stay

            if leave:
                detach(i)
                cooldowns[i] = cd_leave
            if objects:
                # Its own limit is exceeded: it leaves, and may regroup at once with robots that
                # are inside their limits together with it (the solo branch below).
                detach(i)
                cooldowns[i] = cd_leave
                if cooldowns[i] > 0:
                    continue
            elif leave or not indiv or sid[i] in joined:
                continue
            # individual moves: a member that stays may go to a group it accepted (the branch below)

        # --- Solo: consider joining ---------------------------------------
        if rl and force_solo[i]:
            continue

        # Heuristic gates on alignment; RL takes the best-aligned reachable
        # group whatever the angle, so -2 is "no threshold".
        best_swarm = None
        best_align = gamma_join if not rl else -2.0
        for s, mem in g.items():
            if s == sid[i] or not mem:
                continue
            if not any(float(np.linalg.norm(positions[i] - positions[m])) <= R_sense
                       for m in mem):
                continue
            if rl and any(force_solo[m] for m in mem):
                continue  # joining needs consent from both sides
            if lim is not None and not _within_limits([i] + list(mem), positions, goals, lim):
                continue  # somebody's limit would be exceeded in the enlarged group
            if indiv:
                if gt[i] is None or s not in gt[i]["acc"]:
                    continue  # robot i did not choose this group
                if MOVE_HOST == "local" or (MOVE_HOST == "single" and len(mem) == 1):
                    if not all(gt[m] is not None and sid0[i] in gt[m]["acc"] for m in mem
                               if float(np.linalg.norm(positions[i] - positions[m])) <= R_sense):
                        continue  # a member that has a say did not accept the mover's group
            elif gt is not None:
                if not _consents(i, atoms_of[s], gt, force_solo):
                    continue  # robot i did not say yes to this group
                mine = atoms_of[sid[i]]
                if not all(_consents(m, mine, gt, force_solo) for m in mem
                           if float(np.linalg.norm(positions[i] - positions[m])) <= R_sense):
                    continue  # a member within range of robot i did not say yes to it
            align = float(g_hat @ _unit(mg[s] - positions[i]))
            if align > best_align:
                best_align, best_swarm = align, s

        if best_swarm is not None:
            old = sid[i]
            g[old] = [m for m in g.get(old, []) if m != i]
            if indiv and g[old]:
                mg[old] = np.mean([goals[m] for m in g[old]], axis=0)    # the swarm it moved out of
            atoms_of[best_swarm] = atoms_of[best_swarm] | atoms_of.get(old, set())
            joined.add(best_swarm)
            sid[i] = best_swarm
            g[best_swarm].append(i)
            mg[best_swarm] = np.mean([goals[m] for m in g[best_swarm]], axis=0)
            cooldowns[i] = cd_join

    # --- Merge established swarms ----------------------------------------
    # The pass above can only move a *solo* robot, so without this two groups
    # that are in range and heading the same way stay separate forever: a
    # field of co-directed robots freezes into several small swarms even with
    # the gates wide open.
    if lim is not None and resort:
        fresh = -(10 ** 6)
        for s_ in resort:
            mem = list(g.get(s_, []))
            if len(mem) < 2:
                continue
            parts = _resort(mem, positions, goals, lim, R_sense)
            parts.sort(key=len, reverse=True)
            for k, part in enumerate(parts):
                if k == 0:
                    lab = s_
                elif len(part) == 1:
                    lab = _solo_label(part[0])
                else:
                    fresh -= 1
                    lab = fresh
                for m in part:
                    sid[m] = lab
                g[lab] = list(part)
                mg[lab] = np.mean([goals[m] for m in part], axis=0)

    while (not indiv) and _merge_once(g, mg, sid, positions, goals, cooldowns, R_sense,
                                      gamma_join, force_solo, cd_join, lim, gt, atoms_of):
        pass

    g = {}
    for i in range(n):
        g.setdefault(sid[i], []).append(i)
    mg = {s: np.mean([goals[m] for m in mem], axis=0) for s, mem in g.items()}
    new_ids = [None if len(g[sid[i]]) < 2 else int(sid[i]) for i in range(n)]
    return new_ids, cooldowns, mg


def _within_limits(members, positions, goals, lim):
    """True if every member is inside its own limit against the mean goal of `members`."""
    comb = np.mean([goals[m] for m in members], axis=0)
    for m in members:
        if lim[m] > OPEN and float(
                _unit(goals[m] - positions[m]) @ _unit(comb - positions[m])) < lim[m]:
            return False
    return True


def _resort(mem, positions, goals, lim, R_sense):
    """Split one swarm into the largest groups in which every member is inside its limit,
    built bottom-up, best-aligned first."""
    parts = [[m] for m in mem]
    while len(parts) > 1:
        best = None
        for a in range(len(parts)):
            for b in range(a + 1, len(parts)):
                A, B = parts[a], parts[b]
                if not any(float(np.linalg.norm(positions[u] - positions[v])) <= R_sense
                           for u in A for v in B):
                    continue
                both = A + B
                comb = np.mean([goals[m] for m in both], axis=0)
                al = [float(_unit(goals[m] - positions[m]) @ _unit(comb - positions[m])) for m in both]
                if any(lim[m] > OPEN and x < lim[m] for m, x in zip(both, al)):
                    continue
                sc = min(al)
                if best is None or sc > best[0]:
                    best = (sc, a, b)
        if best is None:
            break
        _, a, b = best
        parts[a] = parts[a] + parts[b]
        del parts[b]
    return parts


def _can_merge(a_mem, b_mem, positions, goals, cooldowns, R_sense,
               gamma_join, force_solo, lim=None, gate=None, atoms_a=None, atoms_b=None):
    both = a_mem + b_mem
    if any(cooldowns[m] > 0 for m in both):
        return False
    if force_solo is not None:
        if any(force_solo[m] for m in both):
            return False
    if not any(float(np.linalg.norm(positions[u] - positions[v])) <= R_sense
               for u in a_mem for v in b_mem):
        return False
    if force_solo is not None:
        if lim is not None and not _within_limits(both, positions, goals, lim):
            return False
        if gate is not None:
            # every robot of either swarm that is within range of the other swarm must have said yes to it
            for X, Y, ay in ((a_mem, b_mem, atoms_b), (b_mem, a_mem, atoms_a)):
                for r in X:
                    if any(float(np.linalg.norm(positions[r] - positions[v])) <= R_sense for v in Y) \
                            and not _consents(r, ay, gate, force_solo):
                        return False
        return True

    # Every member must still clear the join bar against the *combined* mean
    # goal. Checking both sides (rather than one robot, as in the solo join)
    # is what stops a merge that would immediately shed half its members.
    combined = np.mean([goals[m] for m in both], axis=0)
    return all(
        float(_unit(goals[m] - positions[m]) @ _unit(combined - positions[m]))
        > gamma_join
        for m in both)


def _merge_once(g, mg, sid, positions, goals, cooldowns, R_sense,
                gamma_join, force_solo, cd_join, lim=None, gate=None, atoms_of=None):
    """Fold one mergeable pair of swarms together. True if anything merged."""
    keys = [s for s, mem in g.items() if len(mem) > 1]
    for ai in range(len(keys)):
        for bi in range(ai + 1, len(keys)):
            a, b = keys[ai], keys[bi]
            if not _can_merge(g[a], g[b], positions, goals, cooldowns,
                              R_sense, gamma_join, force_solo, lim, gate,
                              None if gate is None else atoms_of[a], None if gate is None else atoms_of[b]):
                continue
            if gate is not None:
                atoms_of[a] = atoms_of[a] | atoms_of[b]
            for m in g[b]:
                sid[m] = a
            g[a] = g[a] + g[b]
            del g[b]
            mg.pop(b, None)
            mg[a] = np.mean([goals[m] for m in g[a]], axis=0)
            for m in g[a]:
                cooldowns[m] = cd_join
            return True
    return False
