# Prototype: each robot chooses how much course change it accepts (cloud copy only)

Nothing in the repo on this PC is changed by these files. `patch_levels.py REPO_DIR` applies the change to a
copy of the repo: `swarm_membership.py` (per-robot limits, re-sort of a swarm) and one line in
`dynamic_swarm_rl.py` (`_manage_membership` passes `self.accept_limits`). `swarm_membership_patched.py` is the
result. With no limits set, or all limits open, the code path is the present one.

| File | What it does |
|---|---|
| `ev_common.py` | Evaluation module (as `eval_mix_v3/ev_common.py`) plus rules `lv:POLICY:SPEC` = trained policy with a fixed rule on the limits |
| `lv_run.py` | Runner: `python lv_run.py TAG SHARD NSHARD RULES [heldout|fork|maps]` |
| `lv_table.py` | Table per map type against the earlier held-out episodes (`heldout_episodes.jsonl`) |
| `one_robot.py` | One robot alone holds the 18-degree limit |
| `bend_stats.py` | How far swarms pull robots off course, per map type, plain policy |

Specs: `open` = no limits (must equal the plain policy); `w95k3` = a cooperating robot in a swarm of 3 or more
accepts a course change down to cosine 0.95 (18 degrees); `o95r10` = only robot 10 holds that limit.

Results: `same_*.jsonl` (check against the earlier evaluation), `w95_*.jsonl` (196 episodes: 98 held-out maps,
both seeds, rule `w95k3`), `table_w95.txt`, `summary_w95_cost_tr.json`, `bend_*.jsonl`.
Write-up: project note `claude/action_space_course_limit.md`.
