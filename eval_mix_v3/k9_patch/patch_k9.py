"""Add the 9-input actor ("--actor-vec v3k9") to the repo. Opt-in: with any other setting the code
behaves exactly as before.
  swarm_pettingzoo_env.py   V3K9_NAMES / V3K9_IDX; observation size and content for actor_vec "v3k9"
  train_hybrid_v2.py        actor size and names for "v3k9"; the command-line choice
    python patch_k9.py REPO_DIR"""
import sys, os
repo = sys.argv[1]


def edit(path, pairs):
    raw = open(path, encoding="utf-8", newline="").read()
    crlf = "\r\n" in raw                      # keep the file's own line endings
    s = raw.replace("\r\n", "\n")
    for old, new in pairs:
        n = s.count(old)
        assert n == 1, f"{os.path.basename(path)}: anchor found {n} times:\n{old[:160]}"
        s = s.replace(old, new)
    if crlf:
        s = s.replace("\n", "\r\n")
    open(path, "w", encoding="utf-8", newline="").write(s)


env = os.path.join(repo, "swarm_pettingzoo_env.py")
if "V3K9" not in open(env, encoding="utf-8").read():
    edit(env, [
        ("CRITIC_OWN_DIM = V3_DIM + 3\nCRITIC_OTHER_DIM = 13\n",
         "CRITIC_OWN_DIM = V3_DIM + 3\nCRITIC_OTHER_DIM = 13\n"
         "# 2026-11-18 \"v3k9\": the 9 of the 16 v3 inputs kept after the input study of the mixed-map\n"
         "# policies (project note claude/actor_input_importance_mix_v3.md). Removed: own uncertainty,\n"
         "# distance to goal, heading toward goal, time in swarm, arrived, swarm size, landmarks left on\n"
         "# route. Only the ACTOR changes; the critic still gets all 16 (critic_obs).\n"
         "V3K9_NAMES = (\"nbr_align\", \"goal_vs_nbr\", \"in_swarm\", \"swarm_mean_align\", \"n_nbrs\",\n"
         "              \"progress\", \"swarm_head_vs_goal\", \"route_first_lm\", \"route_max_gap\")\n"
         "V3K9_IDX = tuple(V3_NAMES.index(_n) for _n in V3K9_NAMES)\n"),
        ('                shape=(V3_DIM if str(actor_vec) == "v3" else 12,),\n',
         '                shape=(V3_DIM if str(actor_vec) == "v3"\n'
         '                       else (len(V3K9_IDX) if str(actor_vec) == "v3k9" else 12),),\n'),
        ('        if self.actor_vec == "v3":\n            return self._get_vec_obs_v3(robot_idx)\n        return self._get_vec_obs(robot_idx)\n',
         '        if self.actor_vec == "v3":\n            return self._get_vec_obs_v3(robot_idx)\n'
         '        if self.actor_vec == "v3k9":      # 9 of the 16 v3 inputs: same values, same order\n'
         '            return self._get_vec_obs_v3(robot_idx)[list(V3K9_IDX)]\n'
         '        return self._get_vec_obs(robot_idx)\n'),
    ])

tr = os.path.join(repo, "train_hybrid_v2.py")
if "V3K9" not in open(tr, encoding="utf-8").read():
    edit(tr, [
        ("from swarm_pettingzoo_env import (SwarmParallelEnv, V3_DIM, V3_NAMES,\n"
         "                                  CRITIC_OWN_DIM, CRITIC_OTHER_DIM)\n",
         "from swarm_pettingzoo_env import (SwarmParallelEnv, V3_DIM, V3_NAMES, V3K9_NAMES,\n"
         "                                  CRITIC_OWN_DIM, CRITIC_OTHER_DIM)\n"),
        ('    if mlp_only and actor_vec == "v3":\n        vec_actor_dim = V3_DIM\n        vec_actor_names = V3_NAMES\n    elif mlp_only:\n',
         '    if mlp_only and actor_vec == "v3":\n        vec_actor_dim = V3_DIM\n        vec_actor_names = V3_NAMES\n'
         '    elif mlp_only and actor_vec == "v3k9":      # 9 of the 16 v3 inputs (2026-11-18)\n'
         '        vec_actor_dim = len(V3K9_NAMES)\n        vec_actor_names = V3K9_NAMES\n'
         '    elif mlp_only:\n'),
        ('                   choices=["v2", "v2unc", "full", "v3"],\n',
         '                   choices=["v2", "v2unc", "full", "v3", "v3k9"],\n'),
    ])
print("patched", repo)
