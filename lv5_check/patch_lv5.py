"""5-valued action for the quick check (2026-11-19). Applies on top of the 9-input code state.
Action: 0 any (the old cooperate), 1 solo, 2 / 3 / 4 = accept a course change of at most 46 / 30 / 18 degrees.
A robot whose own limit is exceeded leaves its swarm and may at once regroup with others inside their limits
(LIMIT_MODE "own"); joins and merges need every robot involved to stay inside its limit.
With --actor-vec v3 / v3k9 and no limits the code path is the old one.   Usage: python patch_lv5.py REPO_DIR"""
import sys, os
repo = sys.argv[1]


def sub(s, old, new, count=1):
    assert s.count(old) == count, (old[:70], s.count(old))
    return s.replace(old, new)


# ---------------------------------------------------------------- swarm_membership.py
p = os.path.join(repo, "swarm_membership.py"); s = open(p).read()
s = sub(s, "FIX_LABELS = False\n", "FIX_LABELS = False\n"
        "# Accepted course change (2026-11-19). OPEN = no limit (the plain cooperate bit).\n"
        "OPEN = -2.0\n"
        "# 'own': a robot whose limit is exceeded leaves and regroups with others inside their limits.\n"
        "# 'resort': its whole swarm is re-sorted into best-aligned groups (prototype of 2026-11-19).\n"
        "LIMIT_MODE = \"own\"\n")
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
s = sub(s, "            if rl:\n                leave = bool(force_solo[i])\n            else:\n"
           "                leave = float(g_hat @ _unit(mg[sid[i]] - positions[i])) < gamma_stay\n\n"
           "            if leave:\n                detach(i)\n                cooldowns[i] = cd_leave\n            continue\n",
        "            objects = False\n"
        "            if rl:\n                leave = bool(force_solo[i])\n"
        "                if (not leave) and lim is not None and lim[i] > OPEN:\n"
        "                    if float(g_hat @ _unit(mg[sid[i]] - positions[i])) < lim[i]:\n"
        "                        if LIMIT_MODE == \"resort\":\n"
        "                            if sid[i] not in resort:\n"
        "                                resort.append(sid[i])\n"
        "                        else:\n"
        "                            objects = True\n"
        "            else:\n"
        "                leave = float(g_hat @ _unit(mg[sid[i]] - positions[i])) < gamma_stay\n\n"
        "            if leave:\n                detach(i)\n                cooldowns[i] = cd_leave\n"
        "            if not objects:\n                continue\n"
        "            # Its own limit is exceeded: it leaves, and may regroup at once with robots that\n"
        "            # are inside their limits together with it (the solo branch below).\n"
        "            detach(i)\n"
        "            cooldowns[i] = cd_leave\n"
        "            if cooldowns[i] > 0:\n                continue\n")
s = sub(s, "            if rl and any(force_solo[m] for m in mem):\n                continue  # joining needs consent from both sides\n",
        "            if rl and any(force_solo[m] for m in mem):\n                continue  # joining needs consent from both sides\n"
        "            if lim is not None and not _within_limits([i] + list(mem), positions, goals, lim):\n"
        "                continue  # somebody's limit would be exceeded in the enlarged group\n")
s = sub(s, "    while _merge_once(g, mg, sid, positions, goals, cooldowns, R_sense,\n                      gamma_join, force_solo, cd_join):\n        pass\n",
        "    if lim is not None and resort:\n"
        "        fresh = -(10 ** 6)\n"
        "        for s_ in resort:\n"
        "            mem = list(g.get(s_, []))\n"
        "            if len(mem) < 2:\n"
        "                continue\n"
        "            parts = _resort(mem, positions, goals, lim, R_sense)\n"
        "            parts.sort(key=len, reverse=True)\n"
        "            for k, part in enumerate(parts):\n"
        "                if k == 0:\n"
        "                    lab = s_\n"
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
        "    \"\"\"Split one swarm into the largest groups in which every member is inside its limit,\n"
        "    built bottom-up, best-aligned first.\"\"\"\n"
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

# ---------------------------------------------------------------- dynamic_swarm_rl.py
p = os.path.join(repo, "dynamic_swarm_rl.py"); s = open(p).read()
s = sub(s, "            gamma_stay=self.stay_threshold,\n            force_solo=force_solo)\n",
        "            gamma_stay=self.stay_threshold,\n            force_solo=force_solo,\n"
        "            limits=(getattr(self, 'accept_limits', None) if force_solo is not None else None))\n")
open(p, "w").write(s)

# ---------------------------------------------------------------- designed_maps.py
p = os.path.join(repo, "designed_maps.py"); s = open(p).read()
s = sub(s, "def make_depot_layout(rng, n=20, landmark_spacing=900.0):\n", "def make_depot_layout(rng, n=20, landmark_spacing=900.0, force_kind=None):\n")
s = sub(s, "    kind = str(rng.choice([\"fork\", \"merge\", \"cross\", \"shallow\"], p=[0.30, 0.25, 0.30, 0.15]))\n",
        "    kind = str(rng.choice([\"fork\", \"merge\", \"cross\", \"shallow\"], p=[0.30, 0.25, 0.30, 0.15]))\n"
        "    if force_kind:                                  # \"forks\": fork maps only (map mix v3f)\n"
        "        kind = str(force_kind)\n")
s = sub(s, "    if mode == \"depots\":\n        return make_depot_layout(rng, n=n, landmark_spacing=landmark_spacing)\n",
        "    if mode == \"depots\":\n        return make_depot_layout(rng, n=n, landmark_spacing=landmark_spacing)\n"
        "    if mode == \"forks\":\n        return make_depot_layout(rng, n=n, landmark_spacing=landmark_spacing, force_kind=\"fork\")\n")
s = sub(s, "    return mode in (\"hubs\", \"depots\") or str(mode).startswith(\"scen:\")\n",
        "    return mode in (\"hubs\", \"depots\", \"forks\") or str(mode).startswith(\"scen:\")\n")
open(p, "w").write(s)

# ---------------------------------------------------------------- swarm_pettingzoo_env.py
p = os.path.join(repo, "swarm_pettingzoo_env.py"); s = open(p).read()
s = sub(s, "V3K9_IDX = tuple(V3_NAMES.index(_n) for _n in V3K9_NAMES)\n",
        "V3K9_IDX = tuple(V3_NAMES.index(_n) for _n in V3K9_NAMES)\n"
        "# 5-valued action, --actor-vec v3lv5 (2026-11-19): the 16 v3 inputs, and the action is\n"
        "# 0 any (the old cooperate), 1 solo, 2 / 3 / 4 = accept a course change of at most 46 / 30 / 18 degrees\n"
        "# (smallest cosine between own goal direction and the direction to the group's mean goal).\n"
        "LV5_LIMITS = (-2.0, -2.0, 0.70, 0.87, 0.95)\n")
s = sub(s, "        (\"depots\",           0.15, (1.0, 1.0), (700.0, 1200.0), 700, 1.0),\n    ),\n}\n",
        "        (\"depots\",           0.15, (1.0, 1.0), (700.0, 1200.0), 700, 1.0),\n    ),\n"
        "    # \"v3f\" (2026-11-19): v3 with more forks, for the quick check of the 5-valued action.\n"
        "    # Fork maps 23% (20% + 3% inside depots) instead of 4.5%, one depot 15%.\n"
        "    \"v3f\": (\n"
        "        (\"hubs\",             0.30, (1.0, 1.0), (700.0, 1200.0), 700, 1.0),\n"
        "        (\"random_100\",       0.15, (0.7071, 0.7071), (700.0, 1200.0), 990, 1.0),\n"
        "        (\"random_encounter\", 0.10, (1.0, 1.0), (800.0, 1200.0), 700, 1.0),\n"
        "        (\"conic\",            0.15, (1.0, 1.0), (500.0, 1000.0), 700, 1.0),\n"
        "        (\"depots\",           0.10, (1.0, 1.0), (700.0, 1200.0), 700, 1.0),\n"
        "        (\"forks\",            0.20, (1.0, 1.0), (700.0, 1200.0), 700, 1.0),\n"
        "    ),\n}\n")
s = sub(s, "        self._act_space = spaces.Discrete(2)\n", "        self._act_space = spaces.Discrete(5 if str(actor_vec) == \"v3lv5\" else 2)\n")
s = sub(s, "                shape=(V3_DIM if str(actor_vec) == \"v3\"\n", "                shape=(V3_DIM if str(actor_vec) in (\"v3\", \"v3lv5\")\n")
s = sub(s, "        if self.actor_vec == \"v3\":\n            return self._get_vec_obs_v3(robot_idx)\n",
        "        if self.actor_vec in (\"v3\", \"v3lv5\"):\n            return self._get_vec_obs_v3(robot_idx)\n")
s = sub(s, "        force_solo = [False] * self.n_robots\n        self._switched_mode = [False] * self.n_robots\n",
        "        force_solo = [False] * self.n_robots\n        self._switched_mode = [False] * self.n_robots\n"
        "        lv5 = self.actor_vec == \"v3lv5\"\n        limits = [-2.0] * self.n_robots\n")
s = sub(s, "            self._prev_actions[i] = action\n            want_solo = (action == 1)\n",
        "            self._prev_actions[i] = action\n            want_solo = (action == 1)\n"
        "            if lv5 and 0 <= action < len(LV5_LIMITS):\n                limits[i] = LV5_LIMITS[action]\n")
s = sub(s, "        self.sim.step_physics(force_solo_flags=force_solo)\n",
        "        if lv5:\n            self.sim.accept_limits = limits\n"
        "        self.sim.step_physics(force_solo_flags=force_solo)\n")
open(p, "w").write(s)

# ---------------------------------------------------------------- train_hybrid_v2.py
p = os.path.join(repo, "train_hybrid_v2.py"); s = open(p).read()
s = sub(s, "            self.pi.bias.copy_(torch.tensor([0.35, 0.05]))\n",
        "            if act_dim == 2:\n                self.pi.bias.copy_(torch.tensor([0.35, 0.05]))\n"
        "            else:\n                self.pi.bias.zero_()\n")
s = sub(s, "    if mlp_only and actor_vec == \"v3\":\n", "    if mlp_only and actor_vec in (\"v3\", \"v3lv5\"):\n")
s = sub(s, "    with open(os.path.join(model_dir, \"obs_config.json\"), \"w\") as f:\n",
        "    n_act = 5 if actor_vec == \"v3lv5\" else 2      # v3lv5: any, solo, 46 / 30 / 18 degree limit\n"
        "    with open(os.path.join(model_dir, \"obs_config.json\"), \"w\") as f:\n")
s = sub(s, "        json.dump(dict(actor_vec=actor_vec, vec_actor_dim=vec_actor_dim,", "        json.dump(dict(actor_vec=actor_vec, n_actions=n_act, vec_actor_dim=vec_actor_dim,")
s = sub(s, "        actor = MLPActor(vec_dim=vec_actor_dim).to(device)\n", "        actor = MLPActor(vec_dim=vec_actor_dim, act_dim=n_act).to(device)\n")
s = sub(s, "        actor.load_state_dict(torch.load(a_path, map_location=device, weights_only=True))\n",
        "        a_sd = torch.load(a_path, map_location=device, weights_only=True)\n"
        "        if n_act == 5 and a_sd[\"pi.weight\"].shape[0] == 2:\n"
        "            # Start from a two-action policy: its solo probability is kept; its cooperate\n"
        "            # probability is shared out as 0.4 'any' and 0.2 for each of the three limits, so\n"
        "            # that robots with a limit meet others with a limit from the first update on.\n"
        "            w, b = a_sd[\"pi.weight\"], a_sd[\"pi.bias\"]\n"
        "            W = w[[0, 1, 0, 0, 0]].clone(); B = b[[0, 1, 0, 0, 0]].clone()\n"
        "            B[0] += float(np.log(0.4)); B[2:] += float(np.log(0.2))\n"
        "            a_sd[\"pi.weight\"], a_sd[\"pi.bias\"] = W, B\n"
        "            print(\"  5-valued action started from a two-action actor\", flush=True)\n"
        "        actor.load_state_dict(a_sd)\n")
s = sub(s, "choices=[\"v2\", \"v2unc\", \"full\", \"v3\", \"v3k9\"],", "choices=[\"v2\", \"v2unc\", \"full\", \"v3\", \"v3k9\", \"v3lv5\"],")
s = sub(s, "choices=[\"v1\", \"v2\", \"v3\"],", "choices=[\"v1\", \"v2\", \"v3\", \"v3f\"],")
open(p, "w").write(s)
print("patched", repo)
