"""Per-candidate action (2026-11-26), --actor-vec v3c. Applies on top of the five-choice code state (patch_lv5.py).

Each second a robot gives one accept/reject answer per "slot":
  slot 0      its own swarm (reject = leave and fly solo); exists only while it is in a swarm
  slots 1..8  the outside groups within sensing range, nearest first (a solo robot is a group of one)
The same small network answers every slot. Its inputs are the 16 v3 inputs plus four numbers about the group the
robot would be in if it said yes: the turn it would accept, the group's size, an own-swarm/outside flag and whether
the candidate is ahead.
Rule (swarm_membership.manage_swarms, gate=...): a join or a merge needs a yes from every robot of either group that
is within sensing range of the other group. Groups beyond the eight nearest are not judged and count as a no. A group
that came into range after the robot answered counts as a no for that second (GATE_UNSEEN = "block").
The action is one integer: bit k set = slot k rejected, so 0 = accept everything = the old "cooperate".
With every bit equal to the old cooperate/solo choice, no cap and GATE_UNSEEN = "accept" the rule is the old one.
Usage: python patch_cand.py REPO_DIR"""
import sys, os
repo = sys.argv[1]


def sub(s, old, new, count=1):
    assert s.count(old) == count, (old[:70], s.count(old))
    return s.replace(old, new)


# ---------------------------------------------------------------- swarm_membership.py
p = os.path.join(repo, "swarm_membership.py"); s = open(p).read()
s = sub(s, "LIMIT_MODE = \"own\"\n", "LIMIT_MODE = \"own\"\n"
        "# Per-candidate consent (2026-11-26). gate[r] is None (robot r has no say) or a dict with the labels of\n"
        "# the outside groups it judged ('seen'), those it accepted ('acc') and those in range it did not judge\n"
        "# because of the cap ('capped'). A group robot r is in range of now but did not judge: 'block' or 'accept'.\n"
        "GATE_UNSEEN = \"block\"\n")
s = sub(s, "def manage_swarms(positions, goals, swarm_ids, cooldowns, R_sense,\n",
        "def group_candidates(positions, swarm_ids, R_sense, k_max):\n"
        "    \"\"\"Outside groups within R_sense of every robot, nearest first, with the labels manage_swarms uses.\n"
        "    Returns (lists, capped): lists[i] = [(label, members, nearest member), ...] of at most k_max groups,\n"
        "    capped[i] = labels of the groups in range beyond k_max.\"\"\"\n"
        "    n = len(positions)\n"
        "    P = np.asarray([np.asarray(q, dtype=float) for q in positions])\n"
        "    sid = [_solo_label(i) if swarm_ids[i] is None else int(swarm_ids[i]) for i in range(n)]\n"
        "    g = {}\n"
        "    for i in range(n):\n"
        "        g.setdefault(sid[i], []).append(i)\n"
        "    D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)\n"
        "    lists, capped = [], []\n"
        "    for i in range(n):\n"
        "        c = []\n"
        "        for lab, mem in g.items():\n"
        "            if lab == sid[i]:\n"
        "                continue\n"
        "            j = mem[int(np.argmin(D[i, mem]))]\n"
        "            if D[i, j] <= R_sense:\n"
        "                c.append((float(D[i, j]), lab, list(mem), j))\n"
        "        c.sort(key=lambda x: (x[0], x[1]))\n"
        "        lists.append([(lab, mem, j) for _, lab, mem, j in c[:k_max]])\n"
        "        capped.append({lab for _, lab, _, _ in c[k_max:]})\n"
        "    return lists, capped\n"
        "\n\n"
        "def _consents(r, atoms, gate, force_solo):\n"
        "    \"\"\"Did robot r say yes to a group made of the start-of-step groups `atoms`?\"\"\"\n"
        "    q = gate[r]\n"
        "    if q is None:\n"
        "        return True\n"
        "    if force_solo[r] or (atoms & q[\"capped\"]):\n"
        "        return False\n"
        "    vis = atoms & q[\"seen\"]\n"
        "    if not vis:\n"
        "        return GATE_UNSEEN == \"accept\"\n"
        "    return vis <= q[\"acc\"]\n"
        "\n\n"
        "def manage_swarms(positions, goals, swarm_ids, cooldowns, R_sense,\n")
s = sub(s, "cd_arrive=CD_ARRIVE, limits=None):\n", "cd_arrive=CD_ARRIVE, limits=None, gate=None):\n")
s = sub(s, "    resort = []\n", "    resort = []\n    gt = gate if (rl and gate is not None) else None\n")
s = sub(s, "    mg = {s: np.mean([goals[m] for m in mem], axis=0) for s, mem in g.items()}\n\n    def detach(i):\n",
        "    mg = {s: np.mean([goals[m] for m in mem], axis=0) for s, mem in g.items()}\n"
        "    # which start-of-step groups each current group is made of (the robots answered about those)\n"
        "    atoms_of = {s: {s} for s in g}\n\n    def detach(i):\n")
s = sub(s, "        g[lab] = [i]\n        mg[lab] = goals[i].copy()\n",
        "        g[lab] = [i]\n        mg[lab] = goals[i].copy()\n        atoms_of[lab] = set()     # nobody answered about a robot that has just left\n")
s = sub(s, "            if lim is not None and not _within_limits([i] + list(mem), positions, goals, lim):\n"
           "                continue  # somebody's limit would be exceeded in the enlarged group\n",
        "            if lim is not None and not _within_limits([i] + list(mem), positions, goals, lim):\n"
        "                continue  # somebody's limit would be exceeded in the enlarged group\n"
        "            if gt is not None:\n"
        "                if not _consents(i, atoms_of[s], gt, force_solo):\n"
        "                    continue  # robot i did not say yes to this group\n"
        "                mine = atoms_of[sid[i]]\n"
        "                if not all(_consents(m, mine, gt, force_solo) for m in mem\n"
        "                           if float(np.linalg.norm(positions[i] - positions[m])) <= R_sense):\n"
        "                    continue  # a member within range of robot i did not say yes to it\n")
s = sub(s, "        if best_swarm is not None:\n            g[sid[i]] = [m for m in g.get(sid[i], []) if m != i]\n            sid[i] = best_swarm\n",
        "        if best_swarm is not None:\n            g[sid[i]] = [m for m in g.get(sid[i], []) if m != i]\n"
        "            atoms_of[best_swarm] = atoms_of[best_swarm] | atoms_of.get(sid[i], set())\n            sid[i] = best_swarm\n")
s = sub(s, "                      gamma_join, force_solo, cd_join, lim):\n        pass\n",
        "                      gamma_join, force_solo, cd_join, lim, gt, atoms_of):\n        pass\n")
s = sub(s, "def _can_merge(a_mem, b_mem, positions, goals, cooldowns, R_sense,\n               gamma_join, force_solo, lim=None):\n",
        "def _can_merge(a_mem, b_mem, positions, goals, cooldowns, R_sense,\n               gamma_join, force_solo, lim=None, gate=None, atoms_a=None, atoms_b=None):\n")
s = sub(s, "        if lim is not None and not _within_limits(both, positions, goals, lim):\n            return False\n        return True\n",
        "        if lim is not None and not _within_limits(both, positions, goals, lim):\n            return False\n"
        "        if gate is not None:\n"
        "            # every robot of either swarm that is within range of the other swarm must have said yes to it\n"
        "            for X, Y, ay in ((a_mem, b_mem, atoms_b), (b_mem, a_mem, atoms_a)):\n"
        "                for r in X:\n"
        "                    if any(float(np.linalg.norm(positions[r] - positions[v])) <= R_sense for v in Y) \\\n"
        "                            and not _consents(r, ay, gate, force_solo):\n"
        "                        return False\n"
        "        return True\n")
s = sub(s, "def _merge_once(g, mg, sid, positions, goals, cooldowns, R_sense,\n                gamma_join, force_solo, cd_join, lim=None):\n",
        "def _merge_once(g, mg, sid, positions, goals, cooldowns, R_sense,\n                gamma_join, force_solo, cd_join, lim=None, gate=None, atoms_of=None):\n")
s = sub(s, "            if not _can_merge(g[a], g[b], positions, goals, cooldowns,\n                              R_sense, gamma_join, force_solo, lim):\n                continue\n",
        "            if not _can_merge(g[a], g[b], positions, goals, cooldowns,\n                              R_sense, gamma_join, force_solo, lim, gate,\n"
        "                              None if gate is None else atoms_of[a], None if gate is None else atoms_of[b]):\n                continue\n"
        "            if gate is not None:\n                atoms_of[a] = atoms_of[a] | atoms_of[b]\n")
open(p, "w").write(s)

# ---------------------------------------------------------------- dynamic_swarm_rl.py
p = os.path.join(repo, "dynamic_swarm_rl.py"); s = open(p).read()
s = sub(s, "            limits=(getattr(self, 'accept_limits', None) if force_solo is not None else None))\n",
        "            limits=(getattr(self, 'accept_limits', None) if force_solo is not None else None),\n"
        "            gate=(getattr(self, 'gate', None) if force_solo is not None else None))\n")
open(p, "w").write(s)

# ---------------------------------------------------------------- swarm_pettingzoo_env.py
p = os.path.join(repo, "swarm_pettingzoo_env.py"); s = open(p).read()
s = sub(s, "LV5_LIMITS = (-2.0, -2.0, 0.70, 0.87, 0.95)\n", "LV5_LIMITS = (-2.0, -2.0, 0.70, 0.87, 0.95)\n"
        "# Per-candidate action, --actor-vec v3c (2026-11-26). Observation = the 16 v3 inputs, then CAND_F numbers\n"
        "# for each of CAND_K1 slots, then one flag per slot (1 = the slot exists). Slot 0 is the robot's own swarm,\n"
        "# slots 1..CAND_K the outside groups in range, nearest first. Action = integer, bit k set = slot k rejected.\n"
        "CAND_K = 8\n"
        "CAND_K1 = CAND_K + 1\n"
        "CAND_NAMES = (\"cand_turn\", \"cand_size\", \"cand_outside\", \"cand_ahead\")\n"
        "CAND_F = len(CAND_NAMES)\n"
        "CAND_DIM = V3_DIM + CAND_K1 * CAND_F + CAND_K1\n")
s = sub(s, "        self._act_space = spaces.Discrete(5 if str(actor_vec) == \"v3lv5\" else 2)\n",
        "        self._act_space = spaces.Discrete(2 ** CAND_K1 if str(actor_vec) == \"v3c\"\n"
        "                                          else (5 if str(actor_vec) == \"v3lv5\" else 2))\n")
s = sub(s, "                shape=(V3_DIM if str(actor_vec) in (\"v3\", \"v3lv5\")\n",
        "                shape=(CAND_DIM if str(actor_vec) == \"v3c\" else V3_DIM if str(actor_vec) in (\"v3\", \"v3lv5\")\n")
s = sub(s, "        self._prev_swarm_ids = [None] * self.n_robots\n        self._real_switches = 0\n        self._last_reward_parts = {}\n",
        "        self._prev_swarm_ids = [None] * self.n_robots\n        self._real_switches = 0\n        self._last_reward_parts = {}\n"
        "        self._cand_dirty = True\n")
s = sub(s, "        lv5 = self.actor_vec == \"v3lv5\"\n        limits = [-2.0] * self.n_robots\n",
        "        lv5 = self.actor_vec == \"v3lv5\"\n        limits = [-2.0] * self.n_robots\n"
        "        cand = self.actor_vec == \"v3c\"\n"
        "        if cand:\n"
        "            if self._cand_dirty:\n"
        "                self._cand_refresh()\n"
        "            gate = [None] * self.n_robots\n")
s = sub(s, "            action = int(actions.get(agent, 0))\n            self._prev_actions[i] = action\n            want_solo = (action == 1)\n",
        "            action = int(actions.get(agent, 0))\n            self._prev_actions[i] = action\n            want_solo = (action == 1)\n"
        "            if cand:\n"
        "                # bit 0: own swarm (reject = leave); bit k: the k-th outside group of the last observation\n"
        "                labs = [c[0] for c in self._cand_lists[i]]\n"
        "                acc = {lab for k, lab in enumerate(labs) if not (action >> (k + 1)) & 1}\n"
        "                if self._cand_in_swarm[i]:\n"
        "                    want_solo = bool(action & 1)\n"
        "                else:\n"
        "                    want_solo = bool(labs) and not acc\n"
        "                gate[i] = dict(seen=set(labs), acc=acc, capped=set(self._cand_capped[i]))\n"
        "                self._prev_actions[i] = int(want_solo)\n")
s = sub(s, "        if lv5:\n            self.sim.accept_limits = limits\n",
        "        if lv5:\n            self.sim.accept_limits = limits\n"
        "        if cand:\n            self.sim.gate = gate\n            self._cand_dirty = True\n")
s = sub(s, "        if self.actor_vec in (\"v3\", \"v3lv5\"):\n            return self._get_vec_obs_v3(robot_idx)\n",
        "        if self.actor_vec in (\"v3\", \"v3lv5\"):\n            return self._get_vec_obs_v3(robot_idx)\n"
        "        if self.actor_vec == \"v3c\":\n            return self._get_vec_obs_cand(robot_idx)\n")
s = sub(s, "    def critic_obs(self, robot_idx: int) -> np.ndarray:\n",
        "    def _cand_refresh(self):\n"
        "        \"\"\"Candidate groups of every robot for the current state (shared by the observation and the next step).\"\"\"\n"
        "        from swarm_membership import group_candidates\n"
        "        sim = self.sim\n"
        "        self._cand_lists, self._cand_capped = group_candidates(\n"
        "            sim.get_pos(true=False), sim.swarm_ids, sim.sense_radius, CAND_K)\n"
        "        self._cand_in_swarm = [s is not None for s in sim.swarm_ids]\n"
        "        self._cand_dirs = [sim.get_final_dir(j) for j in range(sim.N)]\n"
        "        self._cand_dirty = False\n"
        "\n"
        "    def _get_vec_obs_cand(self, robot_idx: int) -> np.ndarray:\n"
        "        \"\"\"The 16 v3 inputs, then for every slot: the turn the robot would accept (cosine between its goal\n"
        "        direction and the mean goal direction of the others in that group, as swarm_mean_align), the group's size\n"
        "        (log2 / 6, capped at 1), 0 for its own swarm / 1 for an outside group, and the cosine between its heading\n"
        "        and the direction to the nearest robot of the outside group. Then one flag per slot.\"\"\"\n"
        "        if self._cand_dirty:\n"
        "            self._cand_refresh()\n"
        "        sim = self.sim\n"
        "        i = robot_idx\n"
        "        base = self._get_vec_obs_v3(i)\n"
        "        feats = np.zeros((CAND_K1, CAND_F), dtype=np.float32)\n"
        "        mask = np.zeros(CAND_K1, dtype=np.float32)\n"
        "        sid = sim.swarm_ids[i]\n"
        "        mem = list(sim.swarms.get(sid, {}).get('members', [])) if sid is not None else [i]\n"
        "        others = [m for m in mem if m != i]\n"
        "        dirs = self._cand_dirs\n"
        "        size = lambda n: min(float(np.log2(max(n, 1))), 6.0) / 6.0\n"
        "        if sid is not None and others:\n"
        "            feats[0] = (base[6], size(len(mem)), 0.0, 0.0)\n"
        "            mask[0] = 1.0\n"
        "        if self._cand_lists[i]:\n"
        "            pos = sim.get_pos(true=False)\n"
        "            th = sim.get_heading_filtered()\n"
        "            hvec = np.array([np.cos(th[i]), np.sin(th[i])])\n"
        "            for k, (lab, cmem, j) in enumerate(self._cand_lists[i]):\n"
        "                md = np.mean([dirs[m] for m in others + list(cmem)], axis=0)\n"
        "                nmd = float(np.linalg.norm(md))\n"
        "                turn = float(np.dot(dirs[i], md / nmd)) if nmd > 1e-9 else 0.0\n"
        "                r = pos[j] - pos[i]\n"
        "                rn = float(np.linalg.norm(r))\n"
        "                ahead = float(hvec @ (r / rn)) if rn > 1e-6 else 0.0\n"
        "                feats[k + 1] = (turn, size(len(mem) + len(cmem)), 1.0, ahead)\n"
        "                mask[k + 1] = 1.0\n"
        "        return np.concatenate([base, feats.ravel(), mask]).astype(np.float32)\n"
        "\n"
        "    def critic_obs(self, robot_idx: int) -> np.ndarray:\n")
open(p, "w").write(s)

# ---------------------------------------------------------------- train_hybrid_v2.py
p = os.path.join(repo, "train_hybrid_v2.py"); s = open(p).read()
s = sub(s, "class MLPCritic(nn.Module):\n",
        "class SlotBits:\n"
        "    \"\"\"Action distribution of the per-candidate actor: one accept/reject choice per slot, slots that do not\n"
        "    exist are left out. The action is an integer, bit k set = slot k rejected (0 = accept everything).\n"
        "    Entropy is the mean over the existing slots, so the entropy bonus does not grow with the number of candidates.\"\"\"\n"
        "    def __init__(self, logits, mask):\n"
        "        self.logits = logits                              # [B, K1, 2]: accept, reject\n"
        "        self.mask = mask                                  # [B, K1]: 1 = slot exists\n"
        "        self.logp = torch.log_softmax(logits, dim=-1)\n"
        "        self._w = (2 ** torch.arange(logits.shape[1], device=logits.device)).long()\n"
        "\n"
        "    def _bits(self, a):\n"
        "        return (a.long().unsqueeze(-1) // self._w) % 2\n"
        "\n"
        "    def _pack(self, b):\n"
        "        return (b.long() * self.mask.long() * self._w).sum(-1)\n"
        "\n"
        "    def sample(self):\n"
        "        return self._pack(Categorical(logits=self.logits).sample())\n"
        "\n"
        "    def mode_action(self):\n"
        "        return self._pack(torch.argmax(self.logits, dim=-1))\n"
        "\n"
        "    def log_prob(self, a):\n"
        "        lp = self.logp.gather(-1, self._bits(a).unsqueeze(-1)).squeeze(-1)\n"
        "        return (lp * self.mask).sum(-1)\n"
        "\n"
        "    def entropy(self):\n"
        "        h = -(self.logp.exp() * self.logp).sum(-1)\n"
        "        return (h * self.mask).sum(-1) / self.mask.sum(-1).clamp(min=1)\n"
        "\n"
        "    @property\n"
        "    def probs(self):\n"
        "        \"\"\"One-hot of the most likely action, so that argmax(probs) is that action (as the evaluation uses it).\"\"\"\n"
        "        return torch.nn.functional.one_hot(self.mode_action(), 2 ** self.logits.shape[1]).float()\n"
        "\n\n"
        "class CandActor(nn.Module):\n"
        "    \"\"\"Per-candidate actor (--actor-vec v3c): the same MLP answers accept/reject for every slot from\n"
        "    [16 v3 inputs, 4 numbers about the group of that slot]. Same layer names as MLPActor.\"\"\"\n"
        "    def __init__(self, base_dim: int = 16, k1: int = 9, f: int = 4, hidden: int = 128):\n"
        "        super().__init__()\n"
        "        self.bd, self.k1, self.f = int(base_dim), int(k1), int(f)\n"
        "        self.net = nn.Sequential(\n"
        "            nn.Linear(self.bd + self.f, hidden), nn.Tanh(),\n"
        "            nn.Linear(hidden, hidden), nn.Tanh(),\n"
        "        )\n"
        "        self.pi = nn.Linear(hidden, 2)\n"
        "        self.net.apply(lambda m: _ortho(m, gain=np.sqrt(2)))\n"
        "        _ortho(self.pi, gain=0.01)\n"
        "        with torch.no_grad():\n"
        "            self.pi.bias.copy_(torch.tensor([0.35, 0.05]))\n"
        "\n"
        "    def forward(self, vec: torch.Tensor) -> SlotBits:\n"
        "        B = vec.shape[0]\n"
        "        base = vec[:, :self.bd]\n"
        "        feats = vec[:, self.bd:self.bd + self.k1 * self.f].reshape(B, self.k1, self.f)\n"
        "        mask = vec[:, self.bd + self.k1 * self.f:]\n"
        "        x = torch.cat([base.unsqueeze(1).expand(B, self.k1, self.bd), feats], dim=-1)\n"
        "        return SlotBits(self.pi(self.net(x)), mask)\n"
        "\n\n"
        "class MLPCritic(nn.Module):\n")
s = sub(s, "from swarm_pettingzoo_env import (SwarmParallelEnv, V3_DIM, V3_NAMES, V3K9_NAMES,",
        "from swarm_pettingzoo_env import CAND_DIM, CAND_K1, CAND_F, CAND_NAMES\n"
        "from swarm_pettingzoo_env import (SwarmParallelEnv, V3_DIM, V3_NAMES, V3K9_NAMES,")
s = sub(s, "    if mlp_only and actor_vec in (\"v3\", \"v3lv5\"):\n        vec_actor_dim = V3_DIM\n        vec_actor_names = V3_NAMES\n",
        "    if mlp_only and actor_vec == \"v3c\":        # per-candidate action (2026-11-26)\n"
        "        vec_actor_dim = CAND_DIM\n"
        "        vec_actor_names = tuple(V3_NAMES) + tuple(f\"{CAND_K1} slots x {CAND_NAMES}\".split(\"|\")) + (\"slot flags\",)\n"
        "    elif mlp_only and actor_vec in (\"v3\", \"v3lv5\"):\n        vec_actor_dim = V3_DIM\n        vec_actor_names = V3_NAMES\n")
s = sub(s, "        actor = MLPActor(vec_dim=vec_actor_dim, act_dim=n_act).to(device)\n",
        "        actor = (CandActor(base_dim=V3_DIM, k1=CAND_K1, f=CAND_F).to(device) if actor_vec == \"v3c\"\n"
        "                 else MLPActor(vec_dim=vec_actor_dim, act_dim=n_act).to(device))\n")
s = sub(s, "        actor.load_state_dict(a_sd)\n        critic.load_state_dict(torch.load(c_path, map_location=device, weights_only=True))\n",
        "        if actor_vec == \"v3c\" and a_sd[\"net.0.weight\"].shape[1] == V3_DIM:\n"
        "            # Start from a two-action actor: the weights of the four new inputs are zero, so every slot gets\n"
        "            # the old cooperate/solo answer and the policy starts exactly where the two-action policy is.\n"
        "            w = a_sd[\"net.0.weight\"]\n"
        "            a_sd[\"net.0.weight\"] = torch.cat([w, torch.zeros(w.shape[0], CAND_F, dtype=w.dtype, device=w.device)], dim=1)\n"
        "            print(\"  per-candidate actor started from a two-action actor\", flush=True)\n"
        "        actor.load_state_dict(a_sd)\n        critic.load_state_dict(torch.load(c_path, map_location=device, weights_only=True))\n")
s = sub(s, "                        solo_n += int(ai == 1)\n", "                        solo_n += int((ai & 1) if actor_vec == \"v3c\" else (ai == 1))\n")
s = sub(s, "choices=[\"v2\", \"v2unc\", \"full\", \"v3\", \"v3k9\", \"v3lv5\"],", "choices=[\"v2\", \"v2unc\", \"full\", \"v3\", \"v3k9\", \"v3lv5\", \"v3c\"],")
open(p, "w").write(s)
print("patched", repo)
