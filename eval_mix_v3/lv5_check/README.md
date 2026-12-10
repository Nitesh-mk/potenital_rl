# Evaluation of the 5-action check run (lv5_check_A), 2026-11-19

Policy: `lv5_check\models_lv5_check_A` (best checkpoint at about 629k steps, and the final one at 1.31M).
Maps: the 98 held-out maps of the v3 mix, same maps and noise as `eval_mix_v3\heldout_episodes.jsonl`.
Reference: heuristic and the starting policy (`models_mix_v3_A`, two actions) from that file.

| File | Content |
|---|---|
| `held5_*.jsonl` | 196 episodes: `rl:lv5` (best) and `rl:lv5final`, most likely action; `levels` = how often each choice (any, solo, 46, 30, 18 degrees) was taken |
| `samp_*.jsonl` | The eight fork maps with sampled actions: `rls:lv5` and `rls:mixA` |
| `ref_*.jsonl` | Heuristic, starting policy and solo on the ten evaluation maps of the training mix v3f |
| `table_cost_tr.txt`, `table_cost_true.txt` | Tables per map type (training cost, true-error cost) |
| `ev_common.py`, `lv_run.py`, `lv5_table.py` | Evaluation module (source folder = the patched code in `lv5_check`), runner, table |

Write-up: project note `claude/lv5_quick_check.md`.
