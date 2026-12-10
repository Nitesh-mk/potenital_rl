# Input study (ablation) of the mix-v3 policies (2026-11-18)

Which inputs the two mixed-map policies (seeds 71 and 72) use, on 36 new maps: 12 where robots travel alone,
12 with pairs or lanes, 12 with convoys.

- `scramble.json`: share of join and stay decisions that change when one input is shuffled, direction of each
  input, what cancels a leave decision, goal-angle tables and what-ifs; per policy and per situation.
- `extra.json`: swarm stints (length, goal angle to the partners) and correlations between inputs.
- `size_whatif.json`: leave decision against swarm size; the fork maps.
- `summary_ablate_*.json`, `summary_dropset_*.json`: change in cost when an input group (or a removal set) is
  replaced by its average (`means.json`), per situation. `cost_tr` = 0.4 x arrival + sum of tr(P) / 630 (the
  training cost); `cost_true` uses the true squared error.
- `noise_summary.json`, `episodes_noise.jsonl`: the same policies with extra noise seeds on the alone maps.
  The true-error cost of one episode varies by about 16% between noise seeds there, the training cost by 4%.
- `episodes_record.jsonl` (intact policies), `episodes_ablate.jsonl`, `episodes_dropset.jsonl`: one line per episode.
- `ab_*.py`, `queue.sh`: the scripts. They import `ev_common.py` from the folder above and expect the cloud
  layout described there. Order: `ab_run.py record`, `ab_run.py means`, `ab_scramble.py`, `ab_extra.py`,
  `ab_size.py`, `queue.sh` (hide runs), `ab_noise.py`, `ab_table.py`, `ab_report.py`, `ab_fig.py`, `ab_verify.py`.

The per-second recordings (`rec_*.npy`, about 75 MB) are not kept; `ab_run.py record 0 1` regenerates them.
