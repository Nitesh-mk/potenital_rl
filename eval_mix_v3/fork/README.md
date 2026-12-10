# Fork maps: why the learned policy loses (mix_v3, 16-input policies, seeds 71 and 72)

Run in the cloud copy of the repo with the evaluation module one folder up (`ev_common.py`), same map and noise seeds as the held-out evaluation.
The scripts keep the cloud paths they were run with (`/root/impl/v3eval`, `/root/impl/fork`); change `OUT` and the `sys.path` lines to run them elsewhere.

| File | What it does |
|---|---|
| `trace.py MAP ...` | Records true positions, swarm ids, tr(P) and arrival for the heuristic and both policies; writes `trace_MAP_RULE.npz` |
| `fork_why.py a mixA MAP` | Step by step: route given to the big swarm, the policy's goal-agreement inputs and P(stay) per destination group, who leaves when |
| `fork_why.py b MAP ...` | All fork maps: geometry, cost split, break-up time, arrival of each group; writes `fork_all.json` |
| `fork_tests.py MAP ...` | Two tests: everybody forced solo for the first 15 / 30 / 60 s, and one carried robot forced solo for the whole trip |
| `fig_fork.py MAP POLICY` | The figure `fork_loss_paths.png` (thesis_ch_swarm/figs/swarm) |

Results: `fork_all.json`, `fork_all.log` (eight held-out fork maps), `fork_tests.log` (maps 2141 and 2027), `fork_why_2141_mixA.log`.
The write-up is the project note `claude/fork_loss_mechanism.md`.
