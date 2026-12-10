"""Individual moves (2026-12-01): patch for the per-candidate code state.
python patch_move.py REPO_DIR

Expects the four files of the per-candidate state (md5 prefixes: swarm_membership ee880a11, dynamic_swarm_rl
0fcfea65, swarm_pettingzoo_env 294a58d8, train_hybrid_v2 90adf1fc) and changes them in place.

swarm_membership.py  MOVE_MODE / manage_swarms(..., move=None). 'group' (default) is the per-candidate rule as
                     it was, bit for bit. 'individual': groups never merge as a whole; a robot goes to another
                     group only by its own choice (a group it accepted), also when it is in a swarm. RL mode with
                     the per-candidate gate only; the heuristic and the two-action rule are untouched.
dynamic_swarm_rl.py  passes sim.move_mode to manage_swarms.
swarm_pettingzoo_env.py  --actor-vec v3m: slots and action as v3c, the numbers of a slot describe the outside
                     group itself, plus cand_bigger; sets sim.move_mode = 'individual'.
train_hybrid_v2.py   --actor-vec v3m (per-candidate actor with five numbers per slot)."""
import sys, hashlib
repo = sys.argv[1]


def patch(name, md5, edits):
    f = f"{repo}/{name}"
    s = open(f).read()
    assert hashlib.md5(s.encode()).hexdigest().startswith(md5), f"unexpected {name}: {hashlib.md5(s.encode()).hexdigest()}"
    for old, new in edits:
        assert s.count(old) == 1, (name, s.count(old), old[:80])
        s = s.replace(old, new)
    open(f, "w").write(s)
    print("patched", name, hashlib.md5(s.encode()).hexdigest())


patch("swarm_membership.py", "ee880a11", [
    ('''GATE_UNSEEN = "block"
''', '''GATE_UNSEEN = "block"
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
'''),
    ('''                  cd_join=CD_JOIN, cd_leave=CD_LEAVE, cd_arrive=CD_ARRIVE, limits=None, gate=None):
''', '''                  cd_join=CD_JOIN, cd_leave=CD_LEAVE, cd_arrive=CD_ARRIVE, limits=None, gate=None,
                  move=None):
'''),
    ('''    gt = gate if (rl and gate is not None) else None
''', '''    gt = gate if (rl and gate is not None) else None
    indiv = gt is not None and (MOVE_MODE if move is None else move) == "individual"
    joined = set()      # labels of the groups a robot moved into during this step
'''),
    ('''    sid = [_solo_label(i) if swarm_ids[i] is None else int(swarm_ids[i]) for i in range(n)]

    g = {}
    for i in range(n):
        g.setdefault(sid[i], []).append(i)
    mg = {s: np.mean([goals[m] for m in mem], axis=0) for s, mem in g.items()}
    # which start-of-step groups''', '''    sid = [_solo_label(i) if swarm_ids[i] is None else int(swarm_ids[i]) for i in range(n)]
    sid0 = list(sid)    # labels at the start of the step: the groups the robots answered about

    g = {}
    for i in range(n):
        g.setdefault(sid[i], []).append(i)
    mg = {s: np.mean([goals[m] for m in mem], axis=0) for s, mem in g.items()}
    # which start-of-step groups'''),
    ('''            if not objects:
                continue
            # Its own limit is exceeded: it leaves, and may regroup at once with robots that
            # are inside their limits together with it (the solo branch below).
            detach(i)
            cooldowns[i] = cd_leave
            if cooldowns[i] > 0:
                continue
''', '''            if objects:
                # Its own limit is exceeded: it leaves, and may regroup at once with robots that
                # are inside their limits together with it (the solo branch below).
                detach(i)
                cooldowns[i] = cd_leave
                if cooldowns[i] > 0:
                    continue
            elif leave or not indiv or sid[i] in joined:
                continue
            # individual moves: a member that stays may go to a group it accepted (the branch below)
'''),
    ('''            if gt is not None:
                if not _consents(i, atoms_of[s], gt, force_solo):
                    continue  # robot i did not say yes to this group
                mine = atoms_of[sid[i]]
                if not all(_consents(m, mine, gt, force_solo) for m in mem
                           if float(np.linalg.norm(positions[i] - positions[m])) <= R_sense):
                    continue  # a member within range of robot i did not say yes to it
''', '''            if indiv:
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
'''),
    ('''        if best_swarm is not None:
            g[sid[i]] = [m for m in g.get(sid[i], []) if m != i]
            atoms_of[best_swarm] = atoms_of[best_swarm] | atoms_of.get(sid[i], set())
            sid[i] = best_swarm
''', '''        if best_swarm is not None:
            old = sid[i]
            g[old] = [m for m in g.get(old, []) if m != i]
            if indiv and g[old]:
                mg[old] = np.mean([goals[m] for m in g[old]], axis=0)    # the swarm it moved out of
            atoms_of[best_swarm] = atoms_of[best_swarm] | atoms_of.get(old, set())
            joined.add(best_swarm)
            sid[i] = best_swarm
'''),
    ('''    while _merge_once(g, mg, sid, positions, goals, cooldowns, R_sense,
                      gamma_join, force_solo, cd_join, lim, gt, atoms_of):
        pass
''', '''    while (not indiv) and _merge_once(g, mg, sid, positions, goals, cooldowns, R_sense,
                                      gamma_join, force_solo, cd_join, lim, gt, atoms_of):
        pass
'''),
])

patch("dynamic_swarm_rl.py", "0fcfea65", [
    ('''            gate=(getattr(self, 'gate', None) if force_solo is not None else None))
''', '''            gate=(getattr(self, 'gate', None) if force_solo is not None else None),
            move=(getattr(self, 'move_mode', None) if force_solo is not None else None))
'''),
])

patch("swarm_pettingzoo_env.py", "294a58d8", [
    ('''CAND_DIM = V3_DIM + CAND_K1 * CAND_F + CAND_K1
''', '''CAND_DIM = V3_DIM + CAND_K1 * CAND_F + CAND_K1
# Individual moves, --actor-vec v3m (2026-12-01). Slots and action as v3c, but groups never merge as a whole
# (swarm_membership MOVE_MODE 'individual', passed to the simulator by this environment). The numbers of an
# outside slot describe that group itself: cand_turn = cosine between the robot's goal direction and the mean
# goal direction of that group's members, cand_size = size of that group with the robot added, cand_bigger =
# 1 if that group is bigger than the robot's own (sizes now, ties go to the lower label; 1 for a solo robot).
CANDM_NAMES = CAND_NAMES + ("cand_bigger",)
CANDM_F = len(CANDM_NAMES)
CANDM_DIM = V3_DIM + CAND_K1 * CANDM_F + CAND_K1
'''),
    ('''        self._act_space = spaces.Discrete(2 ** CAND_K1 if str(actor_vec) == "v3c"
''', '''        self._act_space = spaces.Discrete(2 ** CAND_K1 if str(actor_vec) in ("v3c", "v3m")
'''),
    ('''                shape=(CAND_DIM if str(actor_vec) == "v3c" else V3_DIM if str(actor_vec) in ("v3", "v3lv5")
''', '''                shape=(CANDM_DIM if str(actor_vec) == "v3m" else
                       CAND_DIM if str(actor_vec) == "v3c" else V3_DIM if str(actor_vec) in ("v3", "v3lv5")
'''),
    ('''        cand = self.actor_vec == "v3c"
''', '''        cand = self.actor_vec in ("v3c", "v3m")
'''),
    ('''            self.sim.gate = gate
            self._cand_dirty = True
''', '''            self.sim.gate = gate
            self.sim.move_mode = "individual" if self.actor_vec == "v3m" else None
            self._cand_dirty = True
'''),
    ('''        if self.actor_vec == "v3c":
            return self._get_vec_obs_cand(robot_idx)
''', '''        if self.actor_vec == "v3c":
            return self._get_vec_obs_cand(robot_idx)
        if self.actor_vec == "v3m":
            return self._get_vec_obs_cand(robot_idx, moves=True)
'''),
    ('''    def _get_vec_obs_cand(self, robot_idx: int) -> np.ndarray:
''', '''    def _get_vec_obs_cand(self, robot_idx: int, moves: bool = False) -> np.ndarray:
'''),
    ('''        and the direction to the nearest robot of the outside group. Then one flag per slot."""
''', '''        and the direction to the nearest robot of the outside group. Then one flag per slot.
        moves=True (v3m): turn and size are those of the outside group itself (the robot would move there
        alone), and a fifth number says whether that group is bigger than the robot's own."""
'''),
    ('''        feats = np.zeros((CAND_K1, CAND_F), dtype=np.float32)
''', '''        feats = np.zeros((CAND_K1, CANDM_F if moves else CAND_F), dtype=np.float32)
'''),
    ('''            feats[0] = (base[6], size(len(mem)), 0.0, 0.0)
''', '''            feats[0, :4] = (base[6], size(len(mem)), 0.0, 0.0)
'''),
    ('''                md = np.mean([dirs[m] for m in others + list(cmem)], axis=0)
''', '''                md = np.mean([dirs[m] for m in (list(cmem) if moves else others + list(cmem))], axis=0)
'''),
    ('''                feats[k + 1] = (turn, size(len(mem) + len(cmem)), 1.0, ahead)
''', '''                feats[k + 1, :4] = (turn, size((1 if moves else len(mem)) + len(cmem)), 1.0, ahead)
                if moves:
                    feats[k + 1, 4] = 1.0 if not others else float((len(cmem), -lab) > (len(mem), -int(sid)))
'''),
])

patch("train_hybrid_v2.py", "90adf1fc", [
    ('''from swarm_pettingzoo_env import CAND_DIM, CAND_K1, CAND_F, CAND_NAMES
''', '''from swarm_pettingzoo_env import CAND_DIM, CAND_K1, CAND_F, CAND_NAMES
from swarm_pettingzoo_env import CANDM_DIM, CANDM_F, CANDM_NAMES
'''),
    ('''    if mlp_only and actor_vec == "v3c":        # per-candidate action (2026-11-26)
''', '''    if mlp_only and actor_vec == "v3m":        # individual moves (2026-12-01)
        vec_actor_dim = CANDM_DIM
        vec_actor_names = tuple(V3_NAMES) + tuple(f"{CAND_K1} slots x {CANDM_NAMES}".split("|")) + ("slot flags",)
    elif mlp_only and actor_vec == "v3c":      # per-candidate action (2026-11-26)
'''),
    ('''        json.dump(dict(actor_vec=actor_vec, n_actions=n_act, vec_actor_dim=vec_actor_dim,
''', '''        json.dump(dict(actor_vec=actor_vec, n_actions=n_act, vec_actor_dim=vec_actor_dim,
                       move_mode=("individual" if actor_vec == "v3m" else "group"),
'''),
    ('''        actor = (CandActor(base_dim=V3_DIM, k1=CAND_K1, f=CAND_F).to(device) if actor_vec == "v3c"
''', '''        actor = (CandActor(base_dim=V3_DIM, k1=CAND_K1, f=(CANDM_F if actor_vec == "v3m" else CAND_F)).to(device)
                 if actor_vec in ("v3c", "v3m")
'''),
    ('''        if actor_vec == "v3c" and a_sd["net.0.weight"].shape[1] == V3_DIM:
''', '''        if actor_vec == "v3m" and a_sd["net.0.weight"].shape[1] != V3_DIM + CANDM_F:
            # A two-action actor padded with zeros would accept every group in every slot, which under
            # individual moves means changing group every second. v3m has to start from a fitted actor.
            raise ValueError("--actor-vec v3m needs a start actor with "
                             f"{V3_DIM + CANDM_F} inputs per slot (fit_start_move.py), got "
                             f"{a_sd['net.0.weight'].shape[1]}")
        if actor_vec == "v3c" and a_sd["net.0.weight"].shape[1] == V3_DIM:
'''),
    ('''                        solo_n += int((ai & 1) if actor_vec == "v3c" else (ai == 1))
''', '''                        solo_n += int((ai & 1) if actor_vec in ("v3c", "v3m") else (ai == 1))
'''),
    ('''                   choices=["v2", "v2unc", "full", "v3", "v3k9", "v3lv5", "v3c"],
''', '''                   choices=["v2", "v2unc", "full", "v3", "v3k9", "v3lv5", "v3c", "v3m"],
'''),
])
