"""Accepted-course-change action, simulator side (prototype).

Each robot states a limit: the smallest cosine between its own goal direction and the direction to its
group's mean goal that it accepts (OPEN = no limit, the present 'cooperate'). A group can form, merge or
continue only while every member is inside its own limit. When a member's limit is exceeded the swarm is
re-sorted into best-aligned groups instead of that robot leaving alone.

With no limits given (or all OPEN) the code path is the present one, statement for statement.
Usage: python patch_levels.py REPO_DIR"""
import sys, os
repo = sys.argv[1]


def sub(s, old, new, count=1):
    assert s.count(old) == count, (old[:60], s.count(old))
    return s.replace(old, new)


p = os.path.join(repo, "swarm_membership.py"); s = open(p).read()
s = sub(s, "FIX_LABELS = False\n", "FIX_LABELS = False\n# No limit on the course change a robot accepts (the plain cooperate bit).\nOPEN = -2.0\n")
s = sub(s, "                  cd_join=CD_JOIN, cd_leave=CD_LEAVE, cd_arrive=CD_ARRIVE):\n",
        "                  cd_join=CD_JOIN, cd_leave=CD_LEAVE, cd_arrive=CD_ARRIVE, limits=None):\n")
s = sub(s, "    rl = force_solo is not None\n",
        "    rl = force_solo is not None\n"
        "    # limits[i]: smallest cosine between robot i's goal direction and the direction to its group's\n"
        "    # mean goal that the robot accepts. RL mode only; None or all OPEN = the plain cooperate bit.\n"
        "    lim = None\n"
        "    if rl and limits is not None and any(float(x) > OPEN for x in limits):\n"
        "        lim = [float(x) for x in limits]\n"
        "    resort = []\n")
s = sub(s, "            if rl:\n                leave = bool(force_solo[i])\n",
        "            if rl:\n                leave = bool(force_solo[i])\n"
        "                if (not leave) and lim is not None and lim[i] > OPEN:\n"
        "                    if float(g_hat @ _unit(mg[sid[i]] - positions[i])) < lim[i]:\n"
        "                        if sid[i] not in resort:\n"
        "                            resort.append(sid[i])     # the swarm re-sorts itself (below)\n")
s = sub(s, "            if rl and any(force_solo[m] for m in mem):\n                continue  # joining needs consent from both sides\n",
        "            if rl and any(force_solo[m] for m in mem):\n                continue  # joining needs consent from both sides\n"
        "            if lim is not None and not _within_limits([i] + list(mem), positions, goals, lim):\n"
        "                continue  # somebody's limit would be exceeded in the enlarged group\n")
s = sub(s, "    while _merge_once(g, mg, sid, positions, goals, cooldowns, R_sense,\n                      gamma_join, force_solo, cd_join):\n        pass\n",
        "    if lim is not None:\n"
        "        fresh = -(10 ** 6)\n"
        "        for s_ in resort:\n"
        "            mem = list(g.get(s_, []))\n"
        "            if len(mem) < 2:\n"
        "                continue\n"
        "            parts = _resort(mem, positions, goals, lim, R_sense)\n"
        "            parts.sort(key=len, reverse=True)\n"
        "            for k, part in enumerate(parts):\n"
        "                if k == 0:\n"
        "                    lab = s_                       # the largest part keeps the swarm\n"
        "                elif len(part) == 1:\n"
        "                    lab = _solo_label(part[0])\n"
        "                else:\n"
        "                    fresh -= 1\n"
        "                    lab = fresh\n"
        "                for m in part:\n"
        "                    sid[m] = lab\n"
        "                g[lab] = list(part)\n"
        "                mg[lab] = np.mean([goals[m] for m in part], axis=0)\n"
        "\n"
        "    while _merge_once(g, mg, sid, positions, goals, cooldowns, R_sense,\n                      gamma_join, force_solo, cd_join, lim):\n        pass\n")
s = sub(s, "def _can_merge(a_mem, b_mem, positions, goals, cooldowns, R_sense,\n               gamma_join, force_solo):\n",
        "def _within_limits(members, positions, goals, lim):\n"
        "    \"\"\"True if every member is inside its own limit against the mean goal of `members`.\"\"\"\n"
        "    comb = np.mean([goals[m] for m in members], axis=0)\n"
        "    for m in members:\n"
        "        if lim[m] > OPEN and float(\n"
        "                _unit(goals[m] - positions[m]) @ _unit(comb - positions[m])) < lim[m]:\n"
        "            return False\n"
        "    return True\n"
        "\n\n"
        "def _resort(mem, positions, goals, lim, R_sense):\n"
        "    \"\"\"Split one swarm into the largest groups in which every member is inside its limit.\n"
        "    Built bottom-up, best-aligned first: of all pairs of groups that are in range and allowed to\n"
        "    merge, merge the pair whose worst-aligned member is best aligned with the merged mean goal.\"\"\"\n"
        "    parts = [[m] for m in mem]\n"
        "    while len(parts) > 1:\n"
        "        best = None\n"
        "        for a in range(len(parts)):\n"
        "            for b in range(a + 1, len(parts)):\n"
        "                A, B = parts[a], parts[b]\n"
        "                if not any(float(np.linalg.norm(positions[u] - positions[v])) <= R_sense\n"
        "                           for u in A for v in B):\n"
        "                    continue\n"
        "                both = A + B\n"
        "                comb = np.mean([goals[m] for m in both], axis=0)\n"
        "                al = [float(_unit(goals[m] - positions[m]) @ _unit(comb - positions[m])) for m in both]\n"
        "                if any(lim[m] > OPEN and x < lim[m] for m, x in zip(both, al)):\n"
        "                    continue\n"
        "                sc = min(al)\n"
        "                if best is None or sc > best[0]:\n"
        "                    best = (sc, a, b)\n"
        "        if best is None:\n"
        "            break\n"
        "        _, a, b = best\n"
        "        parts[a] = parts[a] + parts[b]\n"
        "        del parts[b]\n"
        "    return parts\n"
        "\n\n"
        "def _can_merge(a_mem, b_mem, positions, goals, cooldowns, R_sense,\n               gamma_join, force_solo, lim=None):\n")
s = sub(s, "    if force_solo is not None:\n        return True\n",
        "    if force_solo is not None:\n"
        "        if lim is not None and not _within_limits(both, positions, goals, lim):\n"
        "            return False\n"
        "        return True\n")
s = sub(s, "def _merge_once(g, mg, sid, positions, goals, cooldowns, R_sense,\n                gamma_join, force_solo, cd_join):\n",
        "def _merge_once(g, mg, sid, positions, goals, cooldowns, R_sense,\n                gamma_join, force_solo, cd_join, lim=None):\n")
s = sub(s, "            if not _can_merge(g[a], g[b], positions, goals, cooldowns,\n                              R_sense, gamma_join, force_solo):\n",
        "            if not _can_merge(g[a], g[b], positions, goals, cooldowns,\n                              R_sense, gamma_join, force_solo, lim):\n")
open(p, "w").write(s)

p = os.path.join(repo, "dynamic_swarm_rl.py"); s = open(p).read()
s = sub(s, "            gamma_stay=self.stay_threshold,\n            force_solo=force_solo)\n",
        "            gamma_stay=self.stay_threshold,\n            force_solo=force_solo,\n"
        "            limits=(getattr(self, 'accept_limits', None) if force_solo is not None else None))\n")
open(p, "w").write(s)
print("patched", repo)
