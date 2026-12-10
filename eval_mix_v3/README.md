# Held-out evaluation of the mix-v3 policies (2026-11-18)

What is here:

- `heldout_episodes.jsonl`: one line per episode, 98 new maps x 10 rules = 980 episodes.
  Rules: `solo`, `g:JOIN/STAY` (alignment thresholds; `g:0.95/0.70` is the heuristic), `rl:mixA` / `rl:mixB`
  (policies trained on the map mix, seeds 71 / 72), `rl:conA` / `rl:conB` (policies trained on one-depot maps,
  seeds 61 / 62), `hs` (scripted: heuristic thresholds plus a one-second exchange with every robot not met before).
  `cost_tr` = 0.4 x arrival + sum of tr(P) / 630 (the training cost); `cost_true` uses the true error squared.
- `catalog.json`: map type of seeds 2000-2499 and the held-out set. `hubinfo.json`: for the hub maps, how many
  robots share their route with another robot.
- `summary_held_cost_tr.json`, `summary_held_cost_true.json`: the per-type tables.
- `training_eval_maps_check.jsonl`: solo, heuristic and both policies on the ten evaluation maps of the training;
  reproduces the numbers in the training logs.
- `ev_*.py`: the scripts (paths are those of the cloud workspace: repo in `/root/work/pgrl`, checkpoints in
  `/root/work/models`, output in `/root/impl/v3eval`).

To run again: Python with torch, gymnasium 1.2.3, pettingzoo, numba, stable_baselines3 and the repo's modules;
`ev_catalog.py`, `ev_hubinfo.py`, then `ev_run.py held SHARD NSHARD RULES heldout`, `ev_table.py held cost_tr`,
`ev_fig.py cost_tr`, `ev_verify.py`.
