"""Tables of the input study as markdown sections (numbers straight from the result files).
Writes report_sections.json: {section name: markdown}."""
import json, io, contextlib
OUT = "/root/impl/ablation_v3"
S = json.load(open(f"{OUT}/scramble.json")); X = json.load(open(f"{OUT}/extra.json")); Z = json.load(open(f"{OUT}/size_whatif.json"))
AB = json.load(open(f"{OUT}/summary_ablate_cost_tr.json")); ABX = json.load(open(f"{OUT}/summary_ablate_cost_true.json"))
DS = json.load(open(f"{OUT}/summary_dropset_cost_tr.json")); DSX = json.load(open(f"{OUT}/summary_dropset_cost_true.json"))
NS = json.load(open(f"{OUT}/noise_summary.json"))
LAB = {"nbr_align": "neighbour is ahead of me", "goal_vs_nbr": "neighbour's goal agrees with mine", "n_nbrs": "robots nearby",
       "route_first_lm": "distance to next landmark on my route", "route_max_gap": "longest landmark-free stretch ahead", "route_n_lm": "landmarks left on my route",
       "progress": "share of trip done", "goal_dist_km": "distance to my goal", "goal_align": "heading toward my goal",
       "swarm_mean_align": "swarm's goals agree with mine", "swarm_head_vs_goal": "swarm heading toward my goal", "frames_norm": "time already in the swarm (always 0)",
       "swarm_size": "swarm size", "log_unc": "own position uncertainty"}
SC = [("all", "All maps"), ("alone", "Robots alone"), ("lanes", "Pairs and lanes"), ("convoy", "Convoys")]
M = chr(0x2212)
sg = lambda v, d=1: ("0" if round(v, d) == 0 else f"{v:+.{d}f}".replace("-", M))
pc = lambda v, d=1: f"{100 * v:.{d}f}%"
SEC = {}


@contextlib.contextmanager
def section(name):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        yield
    SEC[name] = buf.getvalue().strip("\n")


P = print


def direction(a, b):
    if abs(a) < 0.02 and abs(b) < 0.02:
        return "none"
    if a * b < 0 and min(abs(a), abs(b)) >= 0.02:
        return f"seeds disagree ({sg(a, 2)} / {sg(b, 2)})"
    return ("higher → cooperates more" if a + b > 0 else "higher → cooperates less") + f" ({sg(a, 2)} / {sg(b, 2)})"


for st in ("join", "stay"):
    a, b = S["A"][st], S["B"][st]
    with section(f"{st}_flips"):
        P("| Input | Seed 71 | Seed 72 | Direction (change in P(cooperate), 10th → 90th percentile; seed 71 / 72) | Robots alone | Pairs and lanes | Convoys |")
        P("|---|---|---|---|---|---|---|")
        for k in sorted(LAB, key=lambda k: -(a["all"]["flips"][k] + b["all"]["flips"][k])):
            P(f"| {LAB[k]} | {pc(a['all']['flips'][k])} | {pc(b['all']['flips'][k])} | {direction(a['all']['dir'][k], b['all']['dir'][k])} | "
              + " | ".join(pc((a[sc]['flips'][k] + b[sc]['flips'][k]) / 2) for sc in ("alone", "lanes", "convoy")) + " |")
    with section(f"{st}_rates"):
        P("| Situation | Moments (seed 71 / 72) | " + ("Joins" if st == "join" else "Stays") + " |"); P("|---|---|---|")
        for sc, nm in SC:
            P(f"| {nm} | {a[sc]['n']:,} / {b[sc]['n']:,} | {pc(a[sc]['coop_rate'])} / {pc(b[sc]['coop_rate'])} |")
    with section(f"{st}_groups"):
        P("| Group | Seed 71 | Seed 72 | Robots alone | Pairs and lanes | Convoys |"); P("|---|---|---|---|---|---|")
        for g, nm in (("landmarks", "Landmarks on route"), ("neighbour", "Neighbour"), ("trip", "Trip stage"), ("swarm", "Swarm"), ("uncertainty", "Own uncertainty")):
            P(f"| {nm} | {pc(a['all']['group_share'][g], 0)} | {pc(b['all']['group_share'][g], 0)} | "
              + " | ".join(pc((a[sc]['group_share'][g] + b[sc]['group_share'][g]) / 2, 0) for sc in ("alone", "lanes", "convoy")) + " |")

with section("nbr_goal"):
    P("| Angle to the nearest robot's goal | " + " | ".join(nm for _, nm in SC[1:]) + " |"); P("|---|---|---|---|")
    for k in range(6):
        r0 = S["A"]["nbr_goal"]["all"][k]; cells = []
        for sc, _ in SC[1:]:
            ra, rb = S["A"]["nbr_goal"][sc][k], S["B"]["nbr_goal"][sc][k]
            j = lambda r: "n/a" if r["join"] is None else pc(r["join"], 0)
            cells.append(f"{pc(ra['share'], 0)}, joins {j(ra)} ‖ {pc(rb['share'], 0)}, joins {j(rb)}")
        P(f"| {r0['lo']:.0f}–{r0['hi']:.0f}° | " + " | ".join(cells) + " |")
with section("whatif_join"):
    angs = ("0", "18", "45", "90", "135", "180")
    P("| Situation | " + " | ".join(f"{a}°" for a in angs) + " |"); P("|---|" + "---|" * len(angs))
    for sc, nm in SC:
        P(f"| {nm} | " + " | ".join(f"{pc(S['A']['whatif_join'][sc][a], 0)} / {pc(S['B']['whatif_join'][sc][a], 0)}" for a in angs) + " |")
with section("leave_rate"):
    P("| Situation | In-swarm seconds (seed 71 / 72) | Leave decisions | Leave rate |"); P("|---|---|---|---|")
    for sc, nm in SC:
        a, b = S["A"]["leave_cancel"][sc], S["B"]["leave_cancel"][sc]
        P(f"| {nm} | {S['A']['counts'][sc]['stay_all']:,} / {S['B']['counts'][sc]['stay_all']:,} | {a['n_leave']:,} / {b['n_leave']:,} | {pc(a['leave_rate'], 2)} / {pc(b['leave_rate'], 2)} |")
with section("leave_cancel"):
    P("| Input | Seed 71 | Seed 72 |"); P("|---|---|---|")
    ca, cb = S["A"]["leave_cancel"]["all"]["cancel"], S["B"]["leave_cancel"]["all"]["cancel"]
    for k in sorted(ca, key=lambda k: -(ca[k] + cb[k])):
        P(f"| {LAB[k]} | {pc(ca[k], 0)} | {pc(cb[k], 0)} |")
with section("angle"):
    P("| Goal angle | " + " | ".join(nm for _, nm in SC) + " |"); P("|---|---|---|---|---|")
    for k in range(6):
        r0 = S["A"]["angle"]["all"][k]; cells = []
        for sc, _ in SC:
            ra, rb = S["A"]["angle"][sc][k], S["B"]["angle"][sc][k]
            j = lambda r: "n/a" if r["leave"] is None else pc(r["leave"], 1)
            cells.append(f"{pc(ra['share'], 0)}, leaves {j(ra)} ‖ {pc(rb['share'], 0)}, leaves {j(rb)}")
        P(f"| {r0['lo']:.0f}–{r0['hi']:.0f}° | " + " | ".join(cells) + " |")
with section("whatif_stay"):
    angs = ("45", "60", "75", "90", "120", "180")
    P("| Situation | " + " | ".join(f"{a}°" for a in angs) + " |"); P("|---|" + "---|" * len(angs))
    for sc, nm in SC:
        w = lambda t, a, k: pc(S[t]["whatif_stay"][sc][a][k], 0)
        P(f"| {nm} | " + " | ".join(f"{w('A', a, 'leave')} / {w('B', a, 'leave')} [{w('A', a, 'leave_with_heading')} / {w('B', a, 'leave_with_heading')}]" for a in angs) + " |")
with section("size"):
    P("| Goal angle | Size as recorded | Size 2 | Size 10 or more |"); P("|---|---|---|---|")
    for a in ("45", "60", "75", "90"):
        P(f"| {a}° | " + " | ".join(f"{pc(Z['A']['whatif'][a][k], 0)} / {pc(Z['B']['whatif'][a][k], 0)}" for k in ("as recorded", "size 2", "size 10+")) + " |")
with section("fork"):
    fa, fb = Z["A"]["fork"], Z["B"]["fork"]
    P("| Fork maps (2 maps) | Seed 71 | Seed 72 |"); P("|---|---|---|")
    P(f"| In-swarm seconds | {fa['n']:,} | {fb['n']:,} |")
    P(f"| Goal angle, 10th / 50th / 90th percentile | {fa['angle_pct'][0]:.0f}° / {fa['angle_pct'][1]:.0f}° / {fa['angle_pct'][2]:.0f}° | {fb['angle_pct'][0]:.0f}° / {fb['angle_pct'][1]:.0f}° / {fb['angle_pct'][2]:.0f}° |")
    P(f"| Seconds with goal angle below 45° | {pc(fa['share_below_45'], 0)} | {pc(fb['share_below_45'], 0)} |")
    P(f"| Seconds at 45–60° | {pc(fa['share_45_60'], 0)} | {pc(fb['share_45_60'], 0)} |")
    P(f"| Seconds at 60–90° | {pc(fa['share_60_90'], 0)} | {pc(fb['share_60_90'], 0)} |")
    P(f"| Leave rate | {pc(fa['leave_rate'], 1)} | {pc(fb['leave_rate'], 1)} |")
    P(f"| Median swarm size | 10 or more | 10 or more |")
with section("stints"):
    P("| Situation | Stints per robot | Last 1 s | Last over 10 s | Median length of those; their share of swarm time | Short stints (≤ 2 s): median goal angle; share over 60° | Long stints: median goal angle; share over 45° | \"Cooperate\" leads to a join |")
    P("|---|---|---|---|---|---|---|---|")
    for sc, nm in SC:
        f = lambda t: X[t]["stints"][sc]; c = lambda t: X[t]["coop_leads_to_join"][sc]
        P(f"| {nm} | {f('A')['per_robot']:.1f} / {f('B')['per_robot']:.1f} | {pc(f('A')['share_1s'], 0)} / {pc(f('B')['share_1s'], 0)} | {pc(f('A')['share_gt10'], 0)} / {pc(f('B')['share_gt10'], 0)} | "
          f"{f('A')['median_len_long']:.0f} s; {pc(f('A')['time_share_long'], 0)} / {f('B')['median_len_long']:.0f} s; {pc(f('B')['time_share_long'], 0)} | "
          f"{f('A')['short_median_angle']:.0f}°; {pc(f('A')['short_share_gt60'], 0)} / {f('B')['short_median_angle']:.0f}°; {pc(f('B')['short_share_gt60'], 0)} | "
          f"{f('A')['long_median_angle']:.0f}°; {pc(f('A')['long_share_gt45'], 0)} / {f('B')['long_median_angle']:.0f}°; {pc(f('B')['long_share_gt45'], 0)} | {pc(c('A')['share'], 0)} / {pc(c('B')['share'], 0)} |")

HIDE = [("swarm_alignment", "Swarm's goals vs mine (swarm's goals agree, swarm heading)"), ("in_swarm_flag", "In-a-swarm flag"), ("route_landmarks", "Landmarks on route (3 inputs)"),
        ("neighbour", "Neighbour (3 inputs)"), ("goal_progress", "Trip stage (distance to goal, heading to goal, share of trip done, arrived)"),
        ("own_uncertainty", "Own uncertainty"), ("swarm_time_size", "Swarm time and size"), ("drop6", "Removal set of 6"), ("drop7", "Removal set of 7")]
pm = lambda x: f"{sg(x['mean'])}% ± {x['se']:.1f}"
get = lambda D1, D2, k: D1[k] if k in D1 else D2[k]
with section("hide_tr"):
    P("| Hidden | Episodes | All maps (weighted) | Seed 71 | Seed 72 | Robots alone | Pairs and lanes | Convoys | Robots reaching goal |")
    P("|---|---|---|---|---|---|---|---|---|")
    for k, nm in HIDE:
        s = get(AB, DS, k)
        P(f"| {nm} | {s['n']} | {pm(s['all'])} | {sg(s['all']['A'])}% | {sg(s['all']['B'])}% | {pm(s['alone'])} | {pm(s['lanes'])} | {pm(s['convoy'])} | {pc(s['all']['goals'], 0)} |")
with section("hide_true"):
    P("| Hidden | All maps (weighted) | Robots alone | Pairs and lanes | Convoys |"); P("|---|---|---|---|---|")
    for k, nm in HIDE:
        s = get(ABX, DSX, k)
        P(f"| {nm.split(' (')[0]} | {pm(s['all'])} | {pm(s['alone'])} | {pm(s['lanes'])} | {pm(s['convoy'])} |")
with section("hide_behaviour"):
    P("| Hidden | Arrival change [s] | Position error change [m] | Stints per robot, intact → hidden | Time in a swarm, intact → hidden | Policy vs heuristic, intact | Policy vs heuristic, hidden |")
    P("|---|---|---|---|---|---|---|")
    for k, nm in HIDE:
        s = get(AB, DS, k); q = ("alone", "lanes", "convoy")
        P(f"| {nm.split(' (')[0]} | " + " / ".join(sg(s[x]['arr'], 0) for x in q) + " | " + " / ".join(sg(s[x]['err']) for x in q) + " | "
          + " / ".join(f"{s[x]['stints0']:.1f} → {s[x]['stints']:.1f}" for x in q) + " | " + " / ".join(f"{pc(s[x]['insw0'], 0)} → {pc(s[x]['insw'], 0)}" for x in q) + " | "
          + " / ".join(sg(s[x]['vs_heur0'], 0) + "%" for x in q) + " | " + " / ".join(sg(s[x]['vs_heur'], 0) + "%" for x in q) + " |")
with section("noise"):
    P("| Alone maps, 12 maps × 2 seeds | Noise seed 0 (standard) | Noise seed 1 | Noise seed 2 | Noise seed 3 | Mean |"); P("|---|---|---|---|---|---|")
    for key, nm in (("cost_true", "Intact policy, true-error cost"), ("cost_tr", "Intact policy, training cost")):
        v = NS[f"intact_{key}_by_k"]
        P(f"| {nm} | " + " | ".join(f"{x:.1f}" for x in v) + f" | {sum(v) / 4:.1f} |")
with section("noise2"):
    P("| Hidden, alone maps, 4 noise seeds each | True-error cost vs intact | Training cost vs intact |"); P("|---|---|---|")
    for g, nm in (("drop7", "Removal set of 7"), ("own_uncertainty", "Own uncertainty")):
        a, b = NS[f"{g}_cost_true"], NS[f"{g}_cost_tr"]
        P(f"| {nm} | {sg(a['mean'])}% ± {a['se']:.1f} (seed 71 {sg(a['A'])}%, seed 72 {sg(a['B'])}%) | {sg(b['mean'])}% ± {b['se']:.1f} (seed 71 {sg(b['A'])}%, seed 72 {sg(b['B'])}%) |")
with section("spearman"):
    P("| Pair | At join moments (seed 71 / 72) | In a swarm (seed 71 / 72) |"); P("|---|---|---|")
    for k in X["A"]["spearman"]:
        a, b = k.split("~"); va, vb = X["A"]["spearman"][k], X["B"]["spearman"][k]
        f = lambda v: "constant" if v is None else sg(v, 2)
        P(f"| {LAB[a]} ~ {LAB[b]} | {f(va['join'])} / {f(vb['join'])} | {f(va['stay'])} / {f(vb['stay'])} |")
json.dump(SEC, open(f"{OUT}/report_sections.json", "w"), indent=1)
print("sections:", list(SEC))
print(SEC["hide_tr"]); print(); print(SEC["noise"]); print(SEC["noise2"])
