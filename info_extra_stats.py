import json, sys, numpy as np, info_rule_eval as E
for c in sys.argv[1:]:
    res = json.load(open(f"info_eval/{c}.json")); sel = json.load(open(f"info_eval/{c}_selected.json"))
    nm = {k.split(":")[0]: k for k in sel}; nm["RL"] = "RL"
    v = lambda n, f="phys_4x": np.array([res[f"{ms}|{ns}|{n}"][f] for ms, ns in E.HELD_MAPS])
    g = v(nm["best gate"])
    print("==", c)
    for k in ("best info", "RL"):
        d = v(nm[k]) - g; d1 = v(nm[k], "phys_1x") - v(nm["best gate"], "phys_1x")
        print(f"  {k:10s} - best gate: phys4x {d.mean():+5.1f} ± {d.std(ddof=1)/np.sqrt(len(d)):.1f}   "
              f"phys1x {d1.mean():+5.1f} ± {d1.std(ddof=1)/np.sqrt(len(d1)):.1f}  wins {int((d>0).sum())}/{len(d)}")
    # hindsight bound: best stage-A gate chosen per tuning map vs one global best gate
    A = [E.rule_name(R) for R in E.stage_rules("A", res)]
    M = np.array([[res[f"{ms}|{ns}|{a}"]["phys_4x"] for a in A] for ms, ns in E.TUNE_MAPS])
    print(f"  hindsight per-map best gate vs global best gate (tuning maps): {(M.max(1) - M[:, M.mean(0).argmax()]).mean():+.1f}")
