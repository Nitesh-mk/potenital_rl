"""Assemble the project note: prose below, tables from report_sections.json."""
import json
T = json.load(open("/root/impl/ablation_v3/report_sections.json"))
NOTE = r"""# Actor-input study for the mixed-map policies (2026-11-18)

Same method as `claude/actor_input_importance.md` (mix_B) and `claude/actor_input_importance_nohold.md` (conic no-hold), applied to the two policies trained on map mix v3 (best checkpoints of `mix_v3_A` = seed 71 and `mix_v3_B` = seed 72; see `claude/mix_v3_designed_maps_training.md`). New here: everything is split by situation, because the training maps are of nine types. Figure on the PC: `thesis_ch_swarm\figs\swarm\actor_inputs_mix_v3.png`, same layout and colours as `actor_inputs_nohold.png`.

## Outcome in short

- **Join rule:** a solo robot with someone in range joins about half the time (75% on maps where robots travel alone, 22–26% on convoy maps). The decision is driven by the landmarks on its own route (37–56% of the group importance) and by the neighbour (23–33%). Farther to the next landmark or a longer landmark-free stretch → joins more.
- **It joins robots heading elsewhere.** On alone maps it joins 70% / 93% of the time even when the nearest robot's goal is more than 90° away. This is the brief exchange.
- **Leave rule:** leaving depends on one thing, the angle between my goal and the swarm's goals. It never leaves below 45°, leaves in 7–13% of seconds at 60–90° and in 62–95% above 90°. The what-if threshold sits at about 75–90°. Scrambling that input cancels 92–95% of leave decisions.
- **Two kinds of swarm stints:** 63–74% last one second, with partners heading 95–107° away (median); the long ones (about 20%) carry 96–97% of the swarm time, with partners 16–17° away.
- **Cost, when a group is hidden** (training cost, all maps): swarm's goals vs mine +165% (only 20% of robots reach their goal), in-a-swarm flag +6.1% ± 1.1, landmarks on route +3.1% ± 1.0. Neighbour, trip stage, own uncertainty, swarm time and size: no measurable effect.
- **Input removal:** the earlier recommendation (keep 9, remove 7) also holds on the mixed maps. All seven hidden at once: −0.6% ± 0.7 overall; on alone maps with four noise seeds, +0.2% ± 0.9 (training cost) and +0.9% ± 2.4 (true-error cost).
- **Fork loss explained:** on fork maps robots sit in a swarm of 10 or more at a median goal angle of 31–34°, where the policy never leaves. Swarm size does not change the leave rule; if anything a large swarm makes it leave less.
- **Method warning:** on maps where the error term dominates, the true-error cost of one episode varies by 16.5% between noise seeds (training cost 4.3%). The standard noise seed happened to give the intact policies a low true-error cost on the alone maps, which made most hidden variants look 9–16% worse. The training cost and the four-noise-seed check do not show this.

## Setup

- **Environment = training environment exactly** (`ev_common.py`: patched repo, no hold, fixed labels, v3 map mix drawn by map seed, argmax actions). The 72 intact episodes recorded here are identical to the held-out evaluation.
- **36 held-out maps**, a subset of the 98 of the held-out evaluation, 12 per situation, in the proportions of the training mix inside each situation:
  - robots alone: 6 hub maps with every robot on its own route, 6 any-direction maps;
  - pairs and lanes: 7 hub maps with shared routes (4 four-hub, 3 with two robots per route), 5 east–west maps;
  - convoys: 5 one-depot, 2 fork, 2 merge, 2 crossing depots, 1 shallow crossing.
- **"All maps"** weights the three situations 0.40 / 0.35 / 0.25, as in training.
- **Moments:** per robot per second: inputs, P(cooperate), swarm before and after, live flag. 199,223 rows (seed 71) and 201,967 (seed 72); 99.9% are live decisions.
  - JOIN = solo, not arrived, another robot in range, all of them.
  - STAY = in a swarm, thinned to one per robot every 10 s for the flip rates; all in-swarm seconds for the leave analysis.
- **Scramble:** 50 shuffles per input within its set. The pooled numbers shuffle across all 36 maps; the per-situation numbers shuffle within the situation. Direction = change in P(cooperate) from the input's 10th to its 90th percentile.
- **Hide:** the group is replaced by its average over live, relevant decision moments (maps weighted like training; `means.json`), full episodes, both seeds: 464 episodes for the seven groups, 144 for the two removal sets. Effect = change in cost against the intact policy on the same map and seed.
  - The swarm-alignment group ran on 16 maps (32 episodes) only: with it hidden, robots stay in swarms to the end of the horizon, so episodes are slow and the effect is very large.
- **Cost:** the main measure is the training cost, 0.4 × arrival + Σ tr(P)/630. The true-error cost (with the true squared error) is given next to it. The earlier studies used the true-error cost; on conic maps the two agree, here they do not (see the noise check).
- **Noise seeds:** the simulator's step noise comes from the global numpy generator, the map only from the map seed. The trainer's k-th noise seed on a map is map seed + 101 k; k = 0 is the standard run. `ab_common.run_policy(..., noise=k)` does the same.
- **Checks:** recorded P(cooperate) equals the network output on the recorded inputs; flip rates recomputed with a fresh shuffle agree within 0.1 points (16 numbers); the hide tables recomputed by a separate script are identical.

## JOIN: solo, someone in range

{join_rates}

Share of decisions that change when one input is scrambled (pooled over the 36 maps; last three columns: mean of both seeds, shuffled within the situation):

{join_flips}

Joint group scramble, normalised shares:

{join_groups}

- For a solo robot "swarm heading toward my goal" equals "heading toward my goal" by construction; scrambling one alone breaks that tie.
- Seed 71 also uses the trip-stage inputs and the number of robots nearby; seed 72 leans on the landmark-free stretch. Their costs are the same.
- Own uncertainty: 5–9% of join decisions, more uncertain → joins slightly less, in both seeds.

**Does it join robots heading elsewhere?** Angle between my goal direction and the nearest robot's goal direction at join moments. Each cell: share of join moments and join rate, seed 71 ‖ seed 72.

{nbr_goal}

What-if, every join moment given the same angle to the nearest robot's goal (join share, seed 71 / seed 72):

{whatif_join}

- On alone maps both seeds join most robots they meet, whatever the neighbour's goal. The seeds disagree on the direction of that input (seed 71 joins aligned neighbours more, seed 72 opposed ones more), but both join at 53–95% across the whole range.
- On convoy maps seed 71 joins aligned neighbours (33%) and almost never opposed ones (4%); seed 72 joins opposed ones more (35%).

## STAY: already in a swarm

{stay_rates}

{stay_flips}

Joint group scramble, normalised shares:

{stay_groups}

**Leave decisions** (all in-swarm seconds):

{leave_rate}

Share of leave decisions cancelled when one input takes a random in-swarm value (all maps):

{leave_cancel}

**Goal angle to the swarm** = angle between my goal direction and the mean goal direction of the others. Each cell: share of in-swarm seconds and leave rate, seed 71 ‖ seed 72.

{angle}

What-if, every in-swarm second given the same goal angle (leave share, seed 71 / seed 72; in brackets with the swarm heading set to the same angle):

{whatif_stay}

- The heuristic's stay threshold is 0.70, about 46°. The policy's sits at about 75–90°: it tolerates partners heading up to about 60° away, and on alone maps it travels with them (long stints there: median goal angle 49–52°, median length about 50 s).

**Swarm size does not enter the leave rule.** Same what-if with the swarm size also set (leave share, seed 71 / seed 72):

{size}

**Fork maps:**

{fork}

- On a fork the convoy heads between the destinations, so each robot's goal angle starts small and grows slowly. Most seconds are below 45°, where the policy never leaves. This is the fork loss of the held-out evaluation (+13%, arrival 37–64 s later than the heuristic).
- A rule that used swarm size could leave a big convoy earlier, where one more partner adds little, and still stay in a pair. The policy has that input and does not use it (0.3–0.7% of stay decisions).

## Swarm stints

Seed 71 / seed 72. Goal angle = the angle seen at the first decision inside the stint.

{stints}

## Hide one input group (full episodes)

**Training cost**, change against the intact policy, mean ± SE over map-seed pairs:

{hide_tr}

**What changes in behaviour** (robots alone / pairs and lanes / convoys). "Policy vs heuristic" is in the training cost on the same maps.

{hide_behaviour}

- **Swarm's goals vs mine:** without it the robot cannot see that its partners head elsewhere, so it never leaves. Far worse than on conic maps (+33%, 83% reach their goal there), because this policy joins robots heading elsewhere.
- **In-a-swarm flag:** swarm stints halve and the position error rises by 1.1–1.7 m. The advantage over the heuristic shrinks from −21% to −16% on alone maps and from −9% to −2% on pairs and lanes.
- **Landmarks on route:** more joining and leaving (stints up by a third to double) and later arrival (4–11 s).
- **Neighbour:** nothing changes, although scrambling any one of these inputs changes 7–20% of join decisions. With them at their averages the policy joins as often as before.

**True-error cost at the standard noise seed** (for comparison with the earlier studies; noisy here, see below):

{hide_true}

### Noise check on the alone maps

The true-error column above shows +9% to +16% on alone maps for five of the six ordinary groups and for both removal sets (+4% for swarm time and size), while the training cost shows nothing for most of them. The cause is the intact baseline, not the hidden inputs:

{noise}

- Per-episode spread between noise seeds (median coefficient of variation): true-error cost 16.5%, training cost 4.3%.
- At the standard noise seed the intact policies' true-error cost on these 12 maps is 7% below their four-seed mean. Every hidden variant is a different realisation and regresses to that mean.
- With four noise seeds for both the intact and the hidden policy:

{noise2}

- True-error cost of the other groups on alone maps against the four-seed intact baseline (hidden variant at one noise seed): neighbour +0.7% ± 2.9, landmarks +4.6% ± 4.3, trip stage −0.5% ± 3.8, in-a-swarm flag +7.1% ± 5.1, swarm time and size −4.8% ± 2.5, removal set of 6 −0.3% ± 3.5. These agree with the training-cost table.
- **Rule for later studies:** compare in the training cost, or use several noise seeds, whenever the position-error term dominates the cost (maps where robots travel alone). The held-out evaluation is not affected in its conclusions: it has 98 maps, reports the training cost first and gives SEs.

## Which inputs can be removed

- **Removal set of 6** = time already in the swarm, arrived, distance to my goal, heading toward my goal, swarm size, own uncertainty. **Removal set of 7** = those plus landmarks left on my route. Same sets as in the conic no-hold study.
- Hidden at once, neither costs anything measurable: −1.3% ± 0.6 and −0.6% ± 0.7 overall in the training cost, every situation at or below zero; all robots reach their goal; the advantage over the heuristic is unchanged in every situation.
- **Recommendation unchanged: keep 9, remove 7.**
  - Keep: swarm's goals agree, swarm heading toward my goal, in-a-swarm flag, distance to next landmark, longest landmark-free stretch, share of trip done, robots nearby, neighbour is ahead, neighbour's goal agrees.
  - Remove: time already in the swarm, arrived, distance to my goal, heading toward my goal, swarm size, own uncertainty, landmarks left on my route.
- The worry from the conic study, that own uncertainty might matter where it varies independently of the trip, did not come true: it changes 5–9% of join decisions, and hiding it changes no cost (−0.7% ± 0.7).
- "Neighbour" and "trip stage" also show no cost when hidden, but they were not tested for removal as whole groups together with the others, and the neighbour inputs carry the join decision in the scramble test. They stay.

**Redundancy on these maps** (Spearman):

{spearman}

- Distance to goal and share of trip done are no longer the same thing (−0.91 / −0.94 at join moments, against −1.00 on conic maps), because trips differ in length. Still close to redundant.
- For a solo robot swarm size is constant (0.1) and swarm heading equals own heading.
- Own uncertainty is not redundant with any other input (|ρ| ≤ 0.41).

## Comparison with the conic no-hold policies

| | Conic no-hold (seeds 61 / 62), 18 conic maps | Mixed-map (seeds 71 / 72), 36 mixed maps |
|---|---|---|
| Joins at join moments | 12% / 19% | 50% / 46% (alone 75% / 76%, convoys 26% / 22%) |
| JOIN group shares: landmarks / neighbour / trip stage / swarm / uncertainty | 47 / 29 / 20 / 3 / 1 and 39 / 30 / 25 / 5 / 2 | 37 / 33 / 14 / 10 / 6 and 56 / 23 / 5 / 5 / 11 |
| Stays (thinned in-swarm moments) | 98.9% / 98.3% | 97.1% / 97.0% |
| Leave rate per in-swarm second | 0.65% / 0.96% | 2.87% / 2.89% |
| What-if leave share at a goal angle of 90° / 180° | 19% / 26% and 71% / 82% | 54% / 37% and 100% / 100% |
| Top canceller of leave decisions | swarm's goals agree, 97% / 94% | swarm's goals agree, 95% / 92% |
| Hide swarm's goals vs mine (true-error cost) | +32.8%, 83% reach goal | +173%, 20% reach goal |
| Hide in-a-swarm flag (true-error cost) | +3.2% ± 1.0 | +9.8% ± 2.5 (training cost +6.1% ± 1.1) |
| Removal set of 7 hidden (training cost) | −0.3% | −0.6% ± 0.7 |

- Same structure: landmarks and neighbour decide joining, goal agreement decides leaving.
- The mixed-map numbers are measured on maps with many more join moments between robots heading different ways, so the higher join and leave rates reflect the maps as much as the policy. The held-out evaluation showed that the conic-trained policies score the same on these maps.

## Caveats

- Hiding is not the same as training without the inputs; the removal should be confirmed by a 9-input training.
- One noise seed for most cells of the hide tables. The training cost is precise enough for that (SE 0.6–1.5 points); the true-error cost is not.
- Swarm-alignment hiding ran on a subset (16 maps).
- `frames_norm` ("time already in the swarm") is always 0 (known bug), so its group measures swarm size only.
- The pooled scramble mixes map types; the per-situation columns shuffle within a situation.
- Two fork maps only. The fork reading rests on their in-swarm seconds (13,677 and 14,625) and on the what-if curves, not on a fork-specific hide test.

## Files

- **PC:** `eval_mix_v3\ablation\` in the repo: scripts `ab_common.py`, `ab_run.py`, `ab_noise.py`, `ab_scramble.py`, `ab_extra.py`, `ab_size.py`, `ab_table.py`, `ab_report.py`, `ab_fig.py`, `ab_verify.py`, `queue.sh`; results `scramble.json`, `extra.json`, `size_whatif.json`, `means.json`, `noise_summary.json`, `summary_ablate_cost_tr.json`, `summary_ablate_cost_true.json`, `summary_dropset_cost_tr.json`, `summary_dropset_cost_true.json`, `episodes_record.jsonl`, `episodes_ablate.jsonl`, `episodes_dropset.jsonl`, `episodes_noise.jsonl`, `README.md`. The scripts need `ev_common.py` from `eval_mix_v3\` (rebuild steps in `claude/mix_v3_designed_maps_training.md`).
- **Not kept:** the per-second recordings `rec_<seed>_<map>.npy` (about 75 MB). `ab_run.py record 0 1` regenerates them in about 10 min on one core.
- **Run time:** recording 5 min, scramble 2 min, hide runs 50 min, noise check 8 min, on 2 cores.
"""
out = NOTE
for k, v in T.items():
    out = out.replace("{" + k + "}", v)
import re
left = re.findall(r"\{[a-z_0-9]+\}", out)
assert not left, left
open("/home/claude/project_notes/actor_input_importance_mix_v3.md", "w").write(out)
print(len(out), "chars;", out.count("\n"), "lines")
