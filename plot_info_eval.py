"""Summarize info_rule_eval results: held-out paired deltas + tuning-map feature effects."""
import json, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import info_rule_eval as E

CFG = [c for c in ("re12_lm640", "any50_lm640", "flows60_lm500", "flows60_S1.5_lm1000") if __import__("os").path.exists(f"info_eval/{c}_selected.json")]
TITLE = {"re12_lm640": "12 robots, east–west routes\n(sparse landmarks, 640 m)",
         "any50_lm640": "50 robots, any direction\n(sparse landmarks, 640 m)",
         "flows60_lm500": "60 robots, big map (flows)\n(landmarks 500 m)",
         "flows60_S1.5_lm1000": "60 robots, 1.5x big map, trips 2.5-4.5 km\n(sparse landmarks, 1000 m)"}
COL = {"best gate": "#eb6834", "best info": "#7c4dbd", "RL": "#2a78d6"}
summary = {}
COL2 = {"tuned": "#eb6834", "best info": "#7c4dbd", "RL": "#2a78d6"}
fig, axs = plt.subplots(1, len(CFG), figsize=(4.6 * len(CFG), 4.4), squeeze=False)
for ax, c in zip(axs[0], CFG):
    res = json.load(open(f"info_eval/{c}.json"))
    sel = json.load(open(f"info_eval/{c}_selected.json"))
    names = list(sel) + ["RL"]
    tuned = [n for n in names if n.startswith("tuned")][0]
    gate = [n for n in names if n.startswith("best gate")][0]
    def vals(n, f):
        return np.array([res[f"{ms}|{ns}|{n}"][f] for ms, ns in E.HELD_MAPS])
    rows = {}
    for n in names:
        d = vals(n, "phys_4x") - vals(tuned, "phys_4x")
        dg = vals(n, "phys_4x") - vals(gate, "phys_4x")
        rows[n] = dict(d4=float(d.mean()), se4=float(d.std(ddof=1) / np.sqrt(len(d))),
                       dg4=float(dg.mean()), seg4=float(dg.std(ddof=1) / np.sqrt(len(dg))),
                       d1=float((vals(n, "phys_1x") - vals(tuned, "phys_1x")).mean()),
                       arrival=float(vals(n, "arrival").mean()), rms=float(vals(n, "rms_err").mean()),
                       phys4x=float(vals(n, "phys_4x").mean()), goals=float(vals(n, "goals_frac").mean()),
                       in_swarm=float(vals(n, "in_swarm").mean()))
    summary[c] = rows
    show = [(tuned, "tuned"), ([n for n in names if n.startswith("best info")][0], "best info"), ("RL", "RL")]
    labs = []
    for k, (n, key) in enumerate(show):
        r = rows[n]
        ax.bar(k, r["dg4"], yerr=r["seg4"], color=COL2[key], capsize=4, width=0.6)
        labs.append(f"{'tuned gate' if key == 'tuned' else key}\n{r['dg4']:+.1f} ± {r['seg4']:.1f}")
    ax.axhline(0, color="#555", lw=1.2)
    ax.set_xticks(range(len(show))); ax.set_xticklabels(labs, fontsize=9)
    ax.set_title(TITLE[c] + f"\nzero = best re-tuned gate ({gate.split(': ')[1]})", fontsize=9.5)
    ax.set_ylabel("Δ phys_4x vs best re-tuned gate")
    ax.grid(axis="y", alpha=.25)
fig.suptitle("Held-out maps (8 maps × 2 noise seeds, paired, ±1 SE). Above zero = beats the re-tuned heuristic.", fontsize=11)
fig.tight_layout(); fig.savefig("info_eval/info_value_heldout.png", dpi=150)

# Feature effects on the tuning maps (stage B, one feature at a time, vs best gate)
feat = {}
for c in CFG:
    res = json.load(open(f"info_eval/{c}.json"))
    sc = lambda nm: np.mean([res[f"{ms}|{ns}|{nm}"]["phys_4x"] for ms, ns in E.TUNE_MAPS])
    A = {E.rule_name(R): sc(E.rule_name(R)) for R in E.stage_rules("A", res)}
    bA = max(A.values())
    fams = {}
    for R in E.stage_rules("B", res):
        nm = E.rule_name(R)
        f = ("own sigma" if R["s_need"] is not None else "landmark gap" if R["G_need"] is not None
             else "partner sigma" if R["rho"] is not None else "ride length" if R["Lmin"] is not None
             else "pick best-localized")
        fams.setdefault(f, []).append((sc(nm) - bA, nm))
    feat[c] = {f: max(v) for f, v in fams.items()}
json.dump({"heldout": summary, "tuning_feature_best_delta": feat}, open("info_eval/summary.json", "w"), indent=1)
for c in CFG:
    print("==", c)
    for n, r in summary[c].items():
        print(f"  {n:75s} Δ4x {r['d4']:+6.1f} ± {r['se4']:.1f}  Δ1x {r['d1']:+6.1f}  arr {r['arrival']:6.1f}  rms {r['rms']:5.1f}  goals {r['goals']:.3f}  inSw {r['in_swarm']:.2f}")
    for f, (d, nm) in feat[c].items():
        print(f"    tuning: best {f:20s} {d:+6.1f}  ({nm})")
